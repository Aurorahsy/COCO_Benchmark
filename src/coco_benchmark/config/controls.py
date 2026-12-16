"""Optional steady controls shared by CLI, Studio and saved plans."""

import csv
import io
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml

from coco_benchmark.metrics.sla import SlaThresholds

from .connection import normalize_endpoint


def read_dataset(text, fmt, columns):
    if (
        not isinstance(columns, list)
        or not columns
        or any(not isinstance(c, str) or not c.strip() for c in columns)
    ):
        raise ValueError("请提供文本字段列表，例如 question 或 input.question")
    if not isinstance(text, str):
        raise TypeError("expected UTF-8 text")
    text = text.removeprefix("\ufeff")
    if fmt == "csv":
        rows = csv.DictReader(io.StringIO(text))
    elif fmt == "jsonl":
        rows = (json.loads(line) for line in text.splitlines() if line.strip())
    elif fmt == "json":
        rows = json.loads(text)
        if not isinstance(rows, list):
            raise ValueError("JSON 顶层须为数组")
    else:
        raise ValueError("支持 CSV、JSON 数组和 JSONL")
    result = []
    for number, row in enumerate(rows, 1):
        parts = []
        for field in columns:
            value = row
            for key in [field] if isinstance(row, dict) and field in row else field.split("."):
                if isinstance(value, list) and key.isdecimal() and int(key) < len(value):
                    value = value[int(key)]
                elif isinstance(value, dict) and key in value:
                    value = value[key]
                else:
                    raise ValueError(f"数据第 {number} 条缺少字段 {field}")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"数据第 {number} 条的 {field} 须为非空文本")
            parts.append(" ".join(value.splitlines()))
        result.append(" ".join(parts))
        if number > 20000:
            raise ValueError("数据集超过 20000 条")
    if not result:
        raise ValueError("数据集为空")
    return result


def dataset_config(raw, base):
    if "dataset" not in raw:
        return raw
    cfg = raw["dataset"]
    if (
        "texts" in raw
        or not isinstance(cfg, dict)
        or set(cfg) - {"path", "fields", "format"}
        or not isinstance(cfg.get("path"), str)
    ):
        raise ValueError("dataset 需配置 path、fields 和可选 format，不能同时使用 texts")
    path = base / Path(cfg["path"]).expanduser()
    fmt = cfg.get("format", path.suffix[1:].lower())
    texts = read_dataset(path.read_text("utf-8-sig"), fmt, cfg.get("fields", ["text"]))
    return {k: v for k, v in raw.items() if k != "dataset"} | {"texts": texts}


def thresholds(value):
    if value is None:
        return SlaThresholds()
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(SlaThresholds)}:
        raise ValueError("请检查 sla 字段")
    limits = {k: v for k, v in value.items() if v is not None}
    if any(type(v) not in (int, float) for v in limits.values()):
        raise ValueError("SLA 阈值须为数字或留空")
    return SlaThresholds(**limits)


def at_concurrency(plan, n):
    return replace(plan, concurrency=n, rounds=None if plan.total_requests else plan.rounds)


@dataclass(frozen=True)
class AdaptiveSearch:
    start: int
    max_step: int
    minimum: int
    maximum: int

    def probe(self, passed=None, failed=None):
        """Probe an integer strictly inside the known SLA bracket, or finish."""
        if failed is None:
            if passed is None:
                return self.start
            return min(passed + self.max_step, self.maximum) if passed < self.maximum else None
        if passed is None:
            if failed == self.minimum:
                return None
            # The start itself exceeded an SLA. Find a passing lower bound.
            return failed - min(self.max_step, (failed - self.minimum + 1) // 2)
        if failed - passed <= 1:
            return None
        return failed - (failed - passed) // 2

    def bounds(self, plan, retries):
        # Every possible sequence of decisions narrows to a distinct cut between
        # integer concurrencies. Include the all-fail and all-pass paths.
        max_runs = max_requests = 0
        for cut in range(self.minimum - 1, self.maximum + 1):
            passed = failed = None
            runs = requests = 0
            while (n := self.probe(passed, failed)) is not None:
                runs += retries + 1
                requests += self.total(plan, n) * (retries + 1)
                if n <= cut:
                    passed = n
                else:
                    failed = n
            if passed is not None:
                runs += 1
                requests += self.total(plan, passed)
            max_runs = max(max_runs, runs)
            max_requests = max(max_requests, requests)
        return {
            "max_runs": max_runs,
            "max_requests": max_requests,
            "start": self.start,
            "max_step": self.max_step,
            "min_concurrency": self.minimum,
            "max_concurrency": self.maximum,
        }

    @staticmethod
    def total(plan, n):
        return plan.total_requests or max(n, len(plan.cells)) + n * plan.rounds


def adaptive_search(value, plan, text_count):
    step = value.get("max_step")
    ceiling = value.get("max_concurrency", 128)
    if (
        set(value) - {"max_step", "max_concurrency"}
        or type(step) is not int
        or not 1 <= step <= 128
    ):
        raise ValueError("search.max_step 必须是 1–128 的整数，可另设 max_concurrency")
    if type(ceiling) is not int or not plan.concurrency <= ceiling <= 128:
        raise ValueError("搜索上限须为不低于起始并发且不超过 128 的整数")

    def boundary(direction, end):
        # Do not skip an infeasible point and mistake it for an SLA violation.
        n = plan.concurrency
        while n != end:
            try:
                candidate = at_concurrency(plan, n + direction)
            except ValueError:
                break
            if candidate.total - candidate.warmup < text_count:
                break
            n += direction
        return n

    minimum = boundary(-1, 1)
    maximum = boundary(1, ceiling)
    if "max_concurrency" in value and maximum < ceiling:
        raise ValueError(f"当前负载只能连续搜索至并发 {maximum}，请调整总条数、数据量或上限")
    return AdaptiveSearch(plan.concurrency, step, minimum, maximum)


@dataclass(frozen=True)
class Controls:
    sla: SlaThresholds
    search: tuple | AdaptiveSearch
    retries: int
    endpoint: str | None
    interval: float
    metric_model: str | None

    def plans(self, plan):
        if not self.search or isinstance(self.search, AdaptiveSearch):
            return [plan]
        return [at_concurrency(plan, n) for n in self.search]

    def bounds(self, plan):
        if isinstance(self.search, AdaptiveSearch):
            return self.search.bounds(plan, self.retries)
        plans = self.plans(plan)
        runs = len(plans) * (self.retries + 1) + int(bool(self.search))
        maximum = sum(p.total for p in plans) * (self.retries + 1)
        return {
            "max_runs": runs,
            "max_requests": maximum + (max(p.total for p in plans) if self.search else 0),
            "levels": [p.concurrency for p in plans],
        }


def controls(raw, plan):
    search = raw.get("search", [])
    if isinstance(search, dict):
        search = adaptive_search(search, plan, len(raw.get("texts") or []))
    elif (
        not isinstance(search, list)
        or any(type(n) is not int or not 1 <= n <= 128 for n in search)
        or sorted(set(search)) != search
        or len(search) > 16
    ):
        raise ValueError("search 须为递增并发列表，最多 16 档，范围 1–128")
    else:
        search = tuple(search)
    retries = raw.get("cache_retries", 0)
    if type(retries) is not int or not 0 <= retries <= 5:
        raise ValueError("cache_retries 需为 0–5 的整数")
    metrics = raw.get("metrics")
    if metrics is None:
        metrics = {}
    if not isinstance(metrics, dict) or set(metrics) - {"endpoint", "interval", "model"}:
        raise ValueError("metrics 仅接受 endpoint、interval、model")
    endpoint = None
    if metrics:
        if not isinstance(metrics.get("endpoint"), str):
            raise ValueError("需要 Prometheus 指标地址")
        endpoint = normalize_endpoint(metrics["endpoint"], exact=True)
    interval = metrics.get("interval", 1)
    model = metrics.get("model")
    if (
        type(interval) not in (int, float)
        or not 0.2 <= interval <= 60
        or (model is not None and not isinstance(model, str))
    ):
        raise ValueError("指标采样间隔需在 0.2–60 秒内，model 为文本")
    cfg = Controls(thresholds(raw.get("sla")), search, retries, endpoint, interval, model)
    for p in cfg.plans(plan):
        if len(raw.get("texts") or []) > p.total - p.warmup:
            raise ValueError(f"并发 {p.concurrency} 档测量条数不足以覆盖文本")
    return cfg


def cli_sla(args, default=None):
    value = default
    if args.sla:
        data = yaml.safe_load(args.sla.read_text("utf-8-sig"))
        value = data.get("sla", data) if isinstance(data, dict) else data
    if value is not None and not isinstance(value, dict):
        raise ValueError("SLA 配置须为 YAML 字段表或留空")
    limits = dict(value or {})
    for field in fields(SlaThresholds):
        override = getattr(args, field.name, None)
        if override is not None:
            limits[field.name] = override
    thresholds(limits)
    return limits
