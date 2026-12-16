"""Cache evidence and latency are independent gates. No averaging over waves."""

import random
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cached_property

from coco_benchmark.domain.budgets import quotas, weighted_tokens

from .sla import SlaThresholds, aggregate_sla, percentile, request_decision
from .throughput import in_flight
from .window import Observation

MAX_REQUESTS = 20_000
MAX_INPUT_TOKENS = 16_777_216


@dataclass(frozen=True)
class LengthBucket:
    input_tokens: int
    weight: float
    max_output_tokens: int | None = None

    def __post_init__(self):
        for n in (
            self.input_tokens,
            self.max_output_tokens if self.max_output_tokens is not None else 1,
        ):
            if type(n) is not int or not 1 <= n <= 131072:
                raise ValueError("每档输入和输出必须为 1 到 131072 的整数")
        if type(self.weight) not in (int, float) or not 0 < self.weight <= 1:
            raise ValueError("每档占比必须为正数")


@dataclass(frozen=True)
class SteadyPlan:
    concurrency: int = 2
    rounds: int | None = None
    input_tokens: int = 512
    max_output_tokens: int = 32
    ratio: float = 0.75
    tolerance: float = 0.02

    total_requests: int | None = None
    force_max: bool = False
    schedule: str = "continuous"
    requests_per_second: float | None = None
    seed: int = 42
    buckets: tuple[LengthBucket, ...] | None = None
    stages: tuple[int, ...] | None = None
    session_turns: int = 1
    think_ms: int = 0
    session_limit: int = 131072
    prefix_offset: float = 0.0

    @classmethod
    def from_load(cls, load):
        """Reject ambiguous user settings. Internal receipts include resolved defaults."""
        if not isinstance(load, dict):
            raise TypeError("load must be a mapping")
        if "prefix_offset" in load:
            raise ValueError("prefix_offset 仅供内部校准使用")
        if "buckets" in load:
            if "input_tokens" in load or load["buckets"] is None:
                raise ValueError("请在定长输入和长短混合之间选择一种")
            if isinstance(load["buckets"], (list, tuple)):
                for b in load["buckets"]:
                    if isinstance(b, dict) and "max_output_tokens" in b:
                        if b["max_output_tokens"] is None:
                            raise ValueError("请填写每档的输出上限")
                        if "max_output_tokens" in load:
                            raise ValueError("请在统一上限和逐档输出之间选择一种")
        return cls(**load)

    def __post_init__(self):
        for key, minimum, limit in [
            ("session_turns", 1, 100),
            ("think_ms", 0, 3600000),
            ("session_limit", 1, 131072),
        ]:
            v = getattr(self, key)
            if type(v) is not int or not minimum <= v <= limit:
                raise ValueError(f"{key} 必须为 {minimum}–{limit} 的整数")
        if self.think_ms and self.session_turns == 1:
            raise ValueError("多轮会话才能设置思考时间")
        if type(self.prefix_offset) not in (float, int) or not -0.25 <= self.prefix_offset <= 0.25:
            raise ValueError("invalid prefix offset")
        if self.schedule not in ("continuous", "waves", "steady", "poisson"):
            raise ValueError("请选择持续并发、同步轮次、等间隔或泊松到达")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be an integer in [0, 4294967295]")
        rate = self.requests_per_second
        if self.paced:
            if type(rate) not in (float, int) or not 0.000001 <= rate <= 1e9:
                raise ValueError("按速率到达需要 0.000001 到 10⁹ 之间的 requests_per_second")
        elif rate is not None:
            raise ValueError("只有等间隔或泊松到达模式可设置 requests_per_second")
        if type(self.force_max) is not bool:
            raise ValueError("force_max must be boolean")
        if type(self.concurrency) is not int or self.concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        if self.buckets is not None:
            if not isinstance(self.buckets, (list, tuple)) or not 2 <= len(self.buckets) <= 128:
                raise ValueError("长短混合需要 2 到 128 个输入档位")
            try:
                buckets = tuple(
                    b if isinstance(b, LengthBucket) else LengthBucket(**b) for b in self.buckets
                )
            except TypeError:
                raise ValueError(
                    "每档需要 input_tokens、weight 和可选的 max_output_tokens"
                ) from None
            object.__setattr__(self, "buckets", buckets)
            if len(self.weights) != len(buckets):
                raise ValueError("各档输入长度必须不同")
            if len({b.max_output_tokens is None for b in buckets}) > 1:
                raise ValueError("请统一设置输出上限，或逐档填写所有输出上限")
        if self.stages is not None:
            if (
                not isinstance(self.stages, (list, tuple))
                or len(self.stages) < 2
                or any(type(v) is not int or not 1 <= v <= 100 for v in self.stages)
                or sorted(set(self.stages)) != list(self.stages)
                or self.stages[-1] != 100
            ):
                raise ValueError("阶段须为递增的正整数百分比，至少两段，最后为 100")
            object.__setattr__(self, "stages", tuple(self.stages))
            if len(self.stages) * len(self.weights) > 128:
                raise ValueError("档位数与阶段数的乘积不能超过 128")
        if self.total_requests is not None:
            if type(self.total_requests) is not int or self.total_requests <= self.warmup:
                raise ValueError("总条数须大于预热条数，至少保留一条测量请求。")
            rounds = (self.total_requests - self.warmup - 1) // self.concurrency + 1
            if self.rounds is not None and (type(self.rounds) is not int or self.rounds != rounds):
                raise ValueError("total_requests conflicts with rounds")
            object.__setattr__(self, "rounds", rounds)
        elif self.rounds is None:
            object.__setattr__(self, "rounds", 3)
        for name, limit in (
            ("rounds", MAX_REQUESTS if self.total_requests else 999),
            ("input_tokens", 131072),
            ("max_output_tokens", 131072),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"{name} must be an integer in [1, {limit}]")
        if self.total > MAX_REQUESTS:
            raise ValueError("plan exceeds 16M input tokens or 20000 requests")
        for name in ("ratio", "tolerance"):
            x = getattr(self, name)
            if type(x) not in (float, int) or not 0 <= x < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.stages and any(
            len({self.stage_length(n, t) for t in self.stages}) != len(self.stages)
            for n in self.weights
        ):
            raise ValueError("部分阶段取整后长度相同，请调整阶段或输入长度")
        for n, t in self.cells:
            length = self.stage_length(n, t)
            shared = self.prefix(length)
            if not 0 < shared < length:
                raise ValueError("ratio must leave a shared prefix and a private suffix")
            if not self.prefix_offset and not self.matches(shared, length):
                raise ValueError("target ratio is unreachable at this length and tolerance")
        if self.grouped:
            try:
                counts = quotas(self.total - self.warmup, self.weights)
            except ValueError:
                raise ValueError("各档占比之和必须等于 100%") from None
            if min(counts.values()) < len(self.steps):
                raise ValueError("部分档位或阶段分配不到测量请求，请增加总条数或调整占比")
        if self.session_turns > 1:
            if max(self.weights) > self.session_limit:
                raise ValueError("会话上限小于计划输入长度")
            longest = max(counts.values()) if self.grouped else self.total - self.warmup
            if longest <= (self.concurrency if self.schedule == "waves" else 1):
                raise ValueError("测量条数不足以形成多轮会话，请增加总条数")
        # Do not build thousands of assignments for every possible concurrency.
        if max(self.weights) * self.total > MAX_INPUT_TOKENS:
            if not self.grouped:
                raise ValueError("plan exceeds 16M input tokens or 20000 requests")
            # Exact for unstaged loads, conservative for staged loads. Only
            # generate the shuffled stages if the upper bound is inconclusive.
            extra = quotas(self.warmup - len(self.cells), self.weights)
            upper = sum(n * (counts[n] + extra[n] + len(self.steps)) for n in counts)
            if upper > MAX_INPUT_TOKENS and (
                not self.stages or sum(self.lengths) > MAX_INPUT_TOKENS
            ):
                raise ValueError("plan exceeds 16M input tokens or 20000 requests")

    def settings(self):
        """Omit inactive fixed-length defaults from previews, exports and receipts."""
        settings = asdict(self)
        for key, default in {
            "session_turns": 1,
            "think_ms": 0,
            "session_limit": 131072,
            "prefix_offset": 0.0,
        }.items():
            if settings[key] == default:
                settings.pop(key)
        if self.stages:
            settings["stages"] = list(self.stages)
        else:
            settings.pop("stages")
        if self.buckets:
            settings.pop("input_tokens")
            settings["buckets"] = [
                {k: v for k, v in b.items() if v is not None} for b in settings["buckets"]
            ]
            if self.buckets[0].max_output_tokens is not None:
                settings.pop("max_output_tokens")
        else:
            settings.pop("buckets")
        return settings

    @property
    def weights(self):
        return (
            {b.input_tokens: b.weight for b in self.buckets}
            if self.buckets
            else {self.input_tokens: 1}
        )

    @property
    def steps(self):
        return self.stages or (100,)

    @property
    def grouped(self):
        return bool(self.buckets or self.stages)

    @cached_property
    def cells(self):
        # Different targets can coincide at an intermediate length. Keep their
        # cache prefixes and output caps separate throughout replay.
        return tuple((n, t) for t in self.steps for n in self.weights)

    @property
    def warmup(self):
        return max(self.concurrency, len(self.cells))

    @staticmethod
    def stage_length(n, t):
        return round(Fraction(n * t, 100))

    @cached_property
    def assignments(self):
        if not self.stages:
            warm = sorted(self.weights) + weighted_tokens(
                self.warmup - len(self.cells), self.weights, "warmup"
            )
            measured = weighted_tokens(self.total - self.warmup, self.weights, "measurement")
            return tuple((n, 100) for n in warm + measured)
        warm = list(self.cells)
        for i, n in enumerate(
            weighted_tokens(self.warmup - len(self.cells), self.weights, "warmup")
        ):
            warm.append((n, self.steps[i % len(self.steps)]))
        warm.sort(key=lambda pair: pair[1])
        counts = quotas(self.total - self.warmup, self.weights)
        measured = []
        for i, t in enumerate(self.steps):
            stage = []
            for n, count in counts.items():
                base, extra = divmod(count, len(self.steps))
                stage.extend([(n, t)] * (base + (i < extra)))
            random.Random(f"measurement:{t}").shuffle(stage)
            measured.extend(stage)
        return tuple(warm + measured)

    @cached_property
    def parents(self):
        """Interleave independent chains per final length, never link warmups."""
        parents = {}
        if self.session_turns > 1:
            groups = {}
            for i in range(self.warmup, self.total):
                groups.setdefault(self.assignments[i][0], []).append(i)
            for group in groups.values():
                width = self.concurrency
                if self.schedule != "waves":
                    width = min(width, (len(group) + self.session_turns - 1) // self.session_turns)
                for j, index in enumerate(group):
                    if (j // width) % self.session_turns:
                        parents[index] = group[j - width]
        return parents

    def prefix_group(self, index):
        n, t = self.assignments[index]
        if self.stages:
            return f"{n}-s{t}"
        if self.buckets:
            return str(n)
        return str(index % self.concurrency if self.schedule == "waves" else 0)

    @cached_property
    def lengths(self):
        targets = {pair: self.stage_length(*pair) for pair in self.cells}
        return tuple(targets[pair] for pair in self.assignments)

    @cached_property
    def caps(self):
        limits = {b.input_tokens: b.max_output_tokens for b in self.buckets or ()}
        return tuple(limits.get(n) or self.max_output_tokens for n, _ in self.assignments)

    def prefix(self, length):
        return round(length * (Fraction(str(self.ratio)) + Fraction(str(self.prefix_offset))))

    def distribution(self):
        warm = Counter(self.assignments[: self.warmup])
        measured = Counter(self.assignments[self.warmup :])
        limits = dict(zip(self.assignments, self.caps, strict=True))
        weights = self.weights
        rows = []
        for n, t in self.cells:
            length = self.stage_length(n, t)
            rows.append(
                {
                    **({"maximum": n, "stage": t} if self.stages else {}),
                    "input_tokens": length,
                    "weight": weights[n],
                    "shared": self.prefix(length),
                    "max_output_tokens": limits[n, t],
                    "warmup": warm[n, t],
                    "measured": measured[n, t],
                }
            )
        return {
            "warmup": self.warmup,
            "input_total": sum(self.lengths),
            "output_limit": sum(self.caps),
            "distribution": rows,
        }

    def group(self, index):
        return 0 if index < self.warmup else 1 + (index - self.warmup) // self.concurrency

    @property
    def paced(self):
        return self.schedule in ("steady", "poisson")

    def arrivals_ms(self):
        """Seeded absolute offsets avoid drift when a slot is occupied."""
        if not self.paced:
            return None
        rng = random.Random(self.seed)
        offsets = [0]
        elapsed = 0.0
        for i in range(1, self.total):
            if self.schedule == "poisson":
                elapsed += rng.expovariate(self.requests_per_second)
            else:
                elapsed = i / self.requests_per_second
            offsets.append(round(elapsed * 1000))
        return offsets

    @property
    def shared(self):
        return None if self.grouped else self.prefix(self.input_tokens)

    @property
    def total(self):
        return self.total_requests or self.warmup + self.concurrency * self.rounds

    def request_id(self, index):
        group = self.group(index)
        lane = index if group == 0 else (index - self.warmup) % self.concurrency
        return f"w{group:03d}-lane{lane:03d}"

    def wave_size(self, index):
        return (
            self.warmup
            if index == 0
            else min(self.concurrency, self.total - self.warmup - (index - 1) * self.concurrency)
        )

    def matches(self, cached, total):
        return abs(Fraction(cached, total) - Fraction(str(self.ratio))) <= Fraction(
            str(self.tolerance)
        )


def cache_decision(item, plan):
    if not item.success:
        return "fail"
    n, c = item.input_tokens, item.cached_input_tokens
    if type(n) is not int or type(c) is not int or not 0 <= c <= n or not n:
        return "unknown"
    return "pass" if plan.matches(c, n) else "fail"


def client_decision(result):
    """Do not promote an unhealthy load generator or incomplete evidence."""
    if result["failed"] or result.get("session", {}).get("blocked") or result["sla"] == "fail":
        return "fail"
    if result.get("early_stop") or not result["healthy"] or result.get("warmup_ok") is not True:
        return "unknown"
    return result["sla"]


def trial_decision(result, require_cache):
    """Use identical acceptance criteria for replay, search and the report viewer."""
    gates = [client_decision(result), result.get("forced_output", "pass")]
    if require_cache:
        gates.append(result["cache"])
    return _all(gates)


def _all(states):
    return "fail" if "fail" in states else "unknown" if "unknown" in states else "pass"


def evaluate_waves(
    rows: list[Observation],
    plan: SteadyPlan,
    slo: SlaThresholds,
    *,
    partial=False,
    blocked=None,
    adjustments=(),
    batch_ends=None,
) -> dict:
    by_id = {r.summary.request_id: r for r in rows}
    blocked = blocked or {}
    if set(blocked) & by_id.keys() or not set(blocked) <= {
        plan.request_id(i) for i in plan.parents
    }:
        raise ValueError("invalid blocked session turns")
    for child, parent in plan.parents.items():
        row = by_id.get(plan.request_id(child))
        prior = by_id.get(plan.request_id(parent))
        if row and (
            not prior
            or not prior.summary.success
            or row.started < prior.terminal + plan.think_ms * 1_000_000
        ):
            raise ValueError("invalid session dependency or think time")
    if (
        len(by_id) != len(rows)
        or (not partial and len(rows) + len(blocked) != plan.total)
        or not by_id.keys() <= {plan.request_id(i) for i in range(plan.total)}
    ):
        raise ValueError("incomplete steady waves")
    ceiling = plan.concurrency
    prior_target = ceiling
    previous_time = 0
    previous_sla = None
    for change in adjustments:
        target = change["concurrency"]
        if change["at_ns"] < previous_time or (
            previous_sla is not None and previous_sla != change["previous_sla"]
        ):
            raise ValueError("inconsistent runtime adjustment sequence")
        previous_time = change["at_ns"]
        previous_sla = change["sla"]
        SlaThresholds(**previous_sla)
        if (
            type(target) is not int
            or not 1 <= target <= plan.total
            or change["previous_concurrency"] != prior_target
        ):
            raise ValueError("invalid runtime concurrency")
        ceiling = max(ceiling, target)
        prior_target = target
    if batch_ends is not None:
        if not adjustments or plan.schedule != "waves":
            raise ValueError("unexpected batch boundaries")
        begin = last_end = 0
        for end in batch_ends:
            if not begin < end <= min(plan.total, begin + ceiling) or begin < plan.warmup < end:
                raise ValueError("invalid runtime wave size")
            group = [
                by_id[plan.request_id(i)] for i in range(begin, end) if plan.request_id(i) in by_id
            ]
            if group:
                if min(o.started for o in group) < last_end:
                    raise ValueError("runtime wave barrier violated")
                last_end = max(o.terminal for o in group)
            begin = end
        if not partial and begin != plan.total:
            raise ValueError("missing runtime wave")
    waves = []
    previous = 0
    if rows and plan.schedule != "waves":
        spans = [(r.started, r.terminal) for r in rows]
        duration = max(r.terminal for r in rows) - min(r.started for r in rows)
        rates = in_flight(spans, max(1, duration), percentiles=False)
        if rates["peak_in_flight"] > ceiling:
            raise ValueError("steady concurrency exceeded")
        offsets = plan.arrivals_ms()
        if offsets is not None:
            base = None
            for index, offset in enumerate(offsets):
                row = by_id.get(plan.request_id(index))
                if row is None:
                    continue
                if base is None:
                    base = row.planned - offset * 1_000_000
                if row.planned != base + offset * 1_000_000:
                    raise ValueError("inconsistent arrival schedule")
    warmed = None
    ratios = []
    for i in range(plan.rounds + 1):
        start = 0 if i == 0 else plan.warmup + (i - 1) * plan.concurrency
        cohort = [
            row
            for index in range(start, start + plan.wave_size(i))
            if (row := by_id.get(plan.request_id(index))) is not None
        ]
        if not cohort:
            continue
        if min(r.started for r in cohort) < previous:
            raise ValueError("request started before its warmup or wave barrier")
        if plan.schedule == "waves" and batch_ends is None:
            previous = max(r.terminal for r in cohort)
        elif i == 0:
            # Each length also checks its own first terminal in _bucket_results.
            previous = min(r.terminal for r in cohort)
        if i == 0:
            warmed = all(r.summary.success for r in cohort)
            if warmed and len(cohort) < plan.warmup:
                warmed = None
            continue
        cache = [cache_decision(r.summary, plan) for r in cohort]
        latency = [request_decision(r.summary, slo) for r in cohort]
        measured = [
            r.summary.cached_input_tokens / r.summary.input_tokens
            for r, c in zip(cohort, cache)
            if r.summary.success and c != "unknown"
        ]
        ratios.extend(measured)
        waves.append(
            {
                "wave": i,
                **({"size": len(cohort)} if partial or plan.total_requests is not None else {}),
                "cache": _all(cache),
                "sla": _all(["fail" if v == "error" else v for v in latency]),
                "hits": cache.count("pass"),
                "unknown": cache.count("unknown"),
                "low": min(measured, default=None),
                "high": max(measured, default=None),
                "skew_ms": (max(r.started for r in cohort) - min(r.started for r in cohort)) / 1e6,
            }
        )
    cache = _all([w["cache"] for w in waves]) if waves else "unknown"
    latency = _all([w["sla"] for w in waves]) if waves else "unknown"
    output = {}
    if plan.force_max:
        caps = {plan.request_id(i): cap for i, cap in enumerate(plan.caps)}
        missing = sum(r.summary.output_tokens is None for r in rows)
        mismatch = sum(
            r.summary.output_tokens not in (None, caps[r.summary.request_id]) for r in rows
        )
        output = {
            "forced_output": "fail" if mismatch else "unknown" if missing or not rows else "pass",
            "output_mismatch": mismatch,
            "output_unknown": missing,
        }
    if plan.session_turns > 1:
        output["session"] = {
            "turns": plan.session_turns,
            "think_ms": plan.think_ms,
            "blocked": len(blocked),
            "continued": sum(plan.request_id(i) in by_id for i in plan.parents),
            "reasons": dict(Counter(blocked.values())),
        }
    if slo.ttft_p90_ms is not None or slo.min_goodput_ratio is not None:
        gates = aggregate_sla([r.summary for r in rows], slo)["window_checks"]
        output["aggregate_checks"] = gates
        latency = _all([latency, *gates.values()])
    if plan.grouped:
        output["buckets"] = _bucket_results(by_id, plan)
    return {
        **output,
        "warmup_ok": warmed,
        "cache": cache,
        "sla": latency,
        "decision": _all(
            [
                cache,
                latency,
                output.get("forced_output", "pass"),
                "fail" if warmed is False or blocked else "pass",
                "unknown" if partial else "pass",
            ]
        ),
        "observed": len(ratios),
        "low": min(ratios, default=None),
        "high": max(ratios, default=None),
        "waves": waves,
    }


def _bucket_results(by_id, plan):
    warm = {n: [] for n in plan.cells}
    measured = {n: [] for n in plan.cells}
    for i, n in enumerate(plan.assignments):
        row = by_id.get(plan.request_id(i))
        if row:
            (warm if i < plan.warmup else measured)[n].append(row)
    results = []
    for bucket in plan.distribution()["distribution"]:
        n = bucket["input_tokens"]
        cell = (bucket.get("maximum", n), bucket.get("stage", 100))
        samples = measured[cell]
        if samples and (
            not warm[cell] or min(r.started for r in samples) < min(r.terminal for r in warm[cell])
        ):
            raise ValueError("measurement started before this length was warmed")
        items = [r.summary for r in samples]
        ok = [x for x in items if x.success]
        states = [cache_decision(x, plan) for x in items]
        results.append(
            {
                **bucket,
                "warmup_completed": len(warm[cell]),
                "completed": len(items),
                "successful": len(ok),
                "hits": states.count("pass"),
                "unknown": states.count("unknown"),
                "input_mismatch": sum(x.input_tokens not in (n, None) for x in ok),
                "input_unknown": sum(x.input_tokens is None for x in ok),
                "output_mismatch": sum(
                    x.output_tokens not in (None, bucket["max_output_tokens"]) for x in ok
                )
                if plan.force_max
                else None,
                "output_unknown": sum(x.output_tokens is None for x in ok),
                "ttft_p90_ms": percentile([x.ttft_ms for x in ok if x.ttft_ms is not None], 0.9),
                "tpot_p90_ms": percentile([x.tpot_ms for x in ok if x.tpot_ms is not None], 0.9),
            }
        )
    return results
