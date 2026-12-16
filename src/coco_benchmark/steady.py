"""Build once, then explicitly execute the same validated inputs from CLI or Web."""

import asyncio
import json
import signal
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import fields, replace
from pathlib import Path
from statistics import median
from uuid import uuid4

import httpx
import yaml

from coco_benchmark.config.connection import resolve_api_key
from coco_benchmark.config.controls import AdaptiveSearch, at_concurrency, cli_sla, dataset_config
from coco_benchmark.config.profiles import (
    credential_catalog,
    get_key,
    remove_key,
    save_key,
    target_url,
)
from coco_benchmark.config.steady import Experiment, prepare, presets
from coco_benchmark.config.templates import import_yaml, save_template
from coco_benchmark.domain.budgets import OutputPlan
from coco_benchmark.domain.request import RequestProfile, SamplingIntent
from coco_benchmark.metrics.live import LiveMetrics
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.metrics.sla import SlaThresholds, request_checks
from coco_benchmark.metrics.steady import client_decision, trial_decision
from coco_benchmark.metrics.summary import RequestMetricSummary
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.replay.sessions import Sessions
from coco_benchmark.workload.synthetic.steady import build_waves


async def _trial(exp: Experiment, specs, key, *, transport=None, live=None, search_info=None):
    @asynccontextmanager
    async def connect():
        async with httpx.AsyncClient(
            transport=transport,
            timeout=120,
            trust_env=False,
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=100),
        ) as client:
            yield OpenAIChatAdapter(client, key, exact_url=exp.exact)

    run_id = str(uuid4())
    path = exp.output / run_id
    target = RuntimeTarget(
        exp.endpoint,
        exp.model,
        RequestProfile(
            SamplingIntent(exp.plan.max_output_tokens, ignore_eos=exp.plan.force_max),
            output=OutputPlan(exp.plan.caps),
        ),
    )
    async with connect() as adapter:
        runner = MvpRunner(
            adapter,
            target,
            path,
            max_in_flight=exp.plan.concurrency,
            steady=exp.plan,
            lane_factory=connect,
            live=live,
            thresholds=exp.controls.sla,
            sessions=Sessions(exp) if exp.plan.session_turns > 1 else None,
            run_metadata={
                "sla_source": "client",
                **({"adaptive_search": search_info} if search_info else {}),
                "tokenizer": exp.tokenizer.fingerprint,
                "exact_api_url": exp.exact,
            },
        )
        await runner.run(specs, run_id)
    audit = inspect_run(path)
    if audit["status"] != "verified":
        raise ValueError("steady report verification failed")
    result = dict(run_id=run_id, **audit["report"]["sla"]["steady"])
    report = audit["report"]
    result.update(
        peak_in_flight=report["throughput"]["peak_in_flight"],
        goodput_qps=report["throughput"]["goodput_qps"],
        successful_qps=report["throughput"]["successful_qps"],
        output_tps=report["throughput"]["output_tps"],
        healthy=report["client_self_check"]["healthy"],
        stable=report["stability"]["stable"],
        failed=report["request_counts"]["failed"],
    )
    if "early_stop" in report:
        result["early_stop"] = report["early_stop"]
    result["client_sla"] = client_decision(result)
    result["decision"] = trial_decision(result, require_cache=True)
    if live and live.changes:
        result["adjustments"] = live.changes
    if isinstance(exp.controls.search, AdaptiveSearch) and result["sla"] == "fail":
        result["violations"] = _violations(path, exp, report["sla"])
    return result


def _violations(path, exp, sla):
    """Show worst measured values so a single breach is visible next to the mean."""
    limits = SlaThresholds(**sla["thresholds"])
    failures = {}
    with (path / "requests.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["plan_index"] < exp.plan.warmup or not row["success"]:
                continue
            item = RequestMetricSummary(
                **{f.name: row.get(f.name) for f in fields(RequestMetricSummary)}
            )
            for key, value, state in request_checks(item, limits):
                if state == "fail":
                    worst = min if key == "min_decode_tps" else max
                    failures[key] = worst(value, failures.get(key, value))
    for key, metric in (("ttft_p90_ms", "ttft_p90_ms"), ("min_goodput_ratio", "goodput_ratio")):
        if sla["window_checks"].get(key) == "fail":
            failures[key] = sla[metric]
    return failures


def _correct(plan, path):
    ratios = []
    for line in (path / "requests.jsonl").read_text("utf-8").splitlines():
        row = json.loads(line)
        if row["plan_index"] < plan.warmup:
            continue
        n, c = row["input_tokens"], row["cached_input_tokens"]
        if not row["success"] or not n or c is None or not 0 <= c <= n:
            return None
        ratios.append(c / n)
    if not ratios:
        return None
    error = plan.ratio - median(ratios)
    if abs(error) <= plan.tolerance:
        return None
    offset = round(min(0.25, max(-0.25, plan.prefix_offset + min(0.05, max(-0.05, error)))), 8)
    if not 0 < plan.ratio + offset < 1 or offset == plan.prefix_offset:
        return None
    try:
        adjusted = replace(plan, prefix_offset=offset)
    except ValueError:
        return None
    if all(adjusted.prefix(n) == plan.prefix(n) for n in set(plan.lengths)):
        return None
    return adjusted


async def execute(exp: Experiment, specs, key, *, transport=None, live=None):
    opts = exp.controls
    if not opts.search and not opts.retries:
        return await _trial(exp, specs, key, transport=transport, live=live)
    live = live or LiveMetrics(exp.plan)
    rows = []
    adaptive = opts.search if isinstance(opts.search, AdaptiveSearch) else None
    winner = None
    result = None
    search_id = uuid4().hex
    lower = upper = None
    budget = opts.bounds(exp.plan)
    remaining = budget["max_requests"]
    current_sla = opts.sla
    exhausted = False

    async def run(plan, confirm=False):
        nonlocal remaining, current_sla, exhausted
        if len(rows) >= budget["max_runs"] or remaining < plan.total:
            exhausted = True
            return None
        if rows and live.stopping():
            return None
        if rows or plan != exp.plan:
            try:
                built = await asyncio.to_thread(build_waves, plan, exp.tokenizer, exp.context)
            except ValueError:
                # A corrected prefix may no longer leave room for the suffix.
                if plan.prefix_offset and not confirm:
                    rows[-1]["correction_skipped"] = "prefix_does_not_fit"
                    return None
                raise
        else:
            built = specs
        if rows and live.stopping():
            return None
        live.next_trial(plan, rows)
        info = None
        if adaptive:
            info = {
                "series": search_id,
                "trial": len(rows) + 1,
                "start": adaptive.start,
                "max_step": adaptive.max_step,
                "require_cache": opts.require_cache,
                "max_concurrency": adaptive.maximum,
                "min_concurrency": adaptive.minimum,
                "highest_pass": lower,
                "lowest_fail": upper,
                "confirmation": confirm,
            }
        outcome = await _trial(
            replace(exp, plan=plan, controls=replace(opts, sla=current_sla)),
            built,
            key,
            transport=transport,
            live=live,
            search_info=info,
        )
        if adaptive:
            outcome["joint_decision"] = outcome["decision"]
            outcome["client_sla"] = client_decision(outcome)
            outcome["decision"] = trial_decision(outcome, opts.require_cache)
        remaining -= plan.total
        changes = outcome.get("adjustments", [])
        if changes:
            current_sla = SlaThresholds(**changes[-1]["sla"])
        valid = (
            not outcome.get("early_stop")
            and outcome["healthy"]
            and not outcome["failed"]
            and not outcome.get("session", {}).get("blocked")
        )
        # A short response can finish before the next client slot even starts.
        # Such a trial cannot establish a sustained-concurrency boundary.
        underfilled = bool(
            adaptive
            and plan.schedule == "continuous"
            and not changes
            and (outcome.get("peak_in_flight") or 0) < plan.concurrency
        )
        if underfilled:
            valid = False
        rows.append(
            {
                "run_id": outcome["run_id"],
                "underfilled": underfilled,
                "concurrency": plan.concurrency,
                "prefix_offset": plan.prefix_offset,
                "adjusted": bool(changes),
                "final_concurrency": changes[-1]["concurrency"] if changes else plan.concurrency,
                "decision": outcome["decision"],
                "valid": valid,
                "peak_in_flight": outcome.get("peak_in_flight"),
                "client_sla": outcome.get("client_sla"),
                "sla": outcome["sla"],
                "cache": outcome["cache"],
                "violations": outcome.get("violations", {}),
                "successful_qps": outcome.get("successful_qps"),
                "stable": outcome["stable"],
                "goodput_qps": outcome["goodput_qps"],
                "output_tps": outcome["output_tps"],
                "confirmation": confirm,
            }
        )
        live.trials = list(rows)
        return outcome

    async def measure(plan):
        nonlocal result
        for attempt in range(opts.retries + 1):
            trial = await run(plan)
            if trial is None:
                return None
            result = trial
            if (
                live.stopping()
                or not rows[-1]["valid"]
                or trial.get("adjustments")
                or trial["cache"] != "fail"
                or attempt == opts.retries
            ):
                break
            adjusted = _correct(plan, exp.output / trial["run_id"])
            if not adjusted:
                break
            plan = adjusted
        return plan

    async def confirm_winner():
        nonlocal result
        confirmation = await run(winner[1], True)
        if confirmation is None:
            return None
        result = confirmation
        last = rows[-1]
        if (
            last["valid"]
            and last["decision"] == "pass"
            and not last["adjusted"]
            and not live.stopping()
        ):
            return {
                **winner[0],
                "confirmed_run_id": last["run_id"],
                "confirmed_qps": last["goodput_qps"],
                "confirmed_peak": last["peak_in_flight"],
                "confirmed_successful_qps": last["successful_qps"],
                "confirmed_output_tps": last["output_tps"],
                "stable": winner[0]["stable"] and last["stable"],
            }
        return None

    capacity = best = None
    if adaptive:
        reason = "inconclusive"
        while True:
            n = adaptive.probe(lower, upper)
            if n is None:
                if winner is None:
                    reason = "no_pass"
                    break
                best = await confirm_winner()
                if best:
                    reason = "ceiling" if upper is None else "boundary"
                    break
                if not rows[-1]["adjusted"] or exhausted:
                    reason = "unconfirmed"
                    break
            else:
                plan = await measure(at_concurrency(exp.plan, n))
                if plan is None:
                    break
            if live.stopping() or not rows[-1]["valid"]:
                break
            if rows[-1]["adjusted"]:
                # Never mix observations across manual interventions. Restart
                # from the new target, within the originally confirmed budget.
                adaptive = replace(adaptive, start=rows[-1]["final_concurrency"])
                lower = upper = winner = None
                continue
            if (opts.require_cache and result["cache"] != "pass") or result.get(
                "forced_output", "pass"
            ) != "pass":
                break
            if result["decision"] == "pass":
                lower = n
                winner = (rows[-1], plan)
            elif result["sla"] == "fail":
                upper = n
            else:
                break
        if live.stopping():
            reason = "stopped"
        elif exhausted:
            reason = "budget"
        elif rows[-1]["underfilled"]:
            reason = "underfilled"
        capacity = {
            "status": reason,
            "highest_pass": lower,
            "lowest_fail": upper,
            "max_concurrency": adaptive.maximum,
            "min_concurrency": adaptive.minimum,
            "start": adaptive.start,
            "max_step": adaptive.max_step,
        }
        result["capacity"] = capacity
    else:
        # Explicit lists remain readable for previously saved workloads.
        for candidate in opts.plans(exp.plan):
            plan = await measure(candidate)
            if rows[-1]["adjusted"]:
                winner = None
                break
            if (
                plan is None
                or live.stopping()
                or not rows[-1]["valid"]
                or rows[-1]["decision"] != "pass"
            ):
                break
            if opts.search:
                winner = (rows[-1], plan)
        if (
            winner
            and not live.stopping()
            and rows[-1]["valid"]
            and rows[-1]["decision"] != "unknown"
        ):
            best = await confirm_winner()
    result.update(trials=rows, best=best, series_id=search_id)
    if opts.search and not best and result["decision"] == "pass":
        result["decision"] = "unknown"
    summary = {
        "id": search_id,
        "trials": rows,
        "best": best,
        "capacity": capacity,
        "target_ratio": exp.plan.ratio,
        "sla_source": "client",
        "require_cache": opts.require_cache,
        "stopped": live.stopping(),
    }
    (exp.output / ("series-" + search_id + ".json")).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return result


async def watch_controls(metrics, path):
    last = None
    while True:
        await asyncio.sleep(0.25)
        state = metrics.snapshot()
        if not state["adjustable"] or state["stopping"]:
            continue
        try:
            if not path.is_file():
                last = None
                continue
            with path.open("rb") as f:
                data = f.read(8193)
            if data == last:
                continue
            last = data
            if len(data) > 8192:
                raise ValueError("文件过大")
            edit = yaml.safe_load(data)
            if not isinstance(edit, dict) or not edit or set(edit) - {"sla", "concurrency"}:
                raise ValueError("只允许 concurrency 和 sla")
            result = metrics.adjust(dict(edit, trial=state["trial"], revision=state["revision"]))
            print(
                f"运行参数已更新 · 第 {result['trial']} 轮 · 并发 {result['concurrency']} · SLA {result['sla']}",
                file=sys.stderr,
            )
        except (OSError, ValueError, TypeError, yaml.YAMLError, OverflowError, RecursionError):
            print("控制文件无效或轮次已切换，保留原参数。请检查后重新保存。", file=sys.stderr)


async def _run_progress(exp, specs, key, control_file=None):
    metrics = LiveMetrics(exp.plan)
    tasks = [asyncio.create_task(metrics.watch())]
    if control_file:
        print(f"运行中读取 {control_file} 的 concurrency 和 sla 更新。", file=sys.stderr)
        tasks.append(asyncio.create_task(watch_controls(metrics, control_file)))
    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGINT, lambda *_: metrics.request_stop())
    try:
        return await execute(exp, specs, key, live=metrics)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
        metrics.print_progress()


def _parse_bucket(value):
    try:
        length, weight, *output = value.split(":")
        if len(output) > 1:
            raise ValueError
        bucket = {"input_tokens": int(length), "weight": float(weight)}
        if output:
            bucket["max_output_tokens"] = int(output[0])
        return bucket
    except ValueError:
        raise ValueError("请按 --bucket 输入长度:占比[:输出上限] 填写，例如 512:0.7:128") from None


def cli(args):
    if args.command == "keys":
        if args.action == "list":
            for name, info in credential_catalog().items():
                if args.owner is None or args.owner == info["owner"]:
                    print(name, "属主", info["owner"], info["endpoint"])
            return 0
        if not args.name:
            raise ValueError("请指定密钥名称")
        if args.action == "remove":
            if args.owner is not None:
                raise ValueError("keys remove 请仅指定密钥名称")
            remove_key(args.name)
        else:
            url = target_url(
                {"api_url": args.api_url} if args.api_url else {"endpoint": args.endpoint}
            )
            save_key(args.name, url, resolve_api_key(prompt=True), owner=args.owner)
        print(args.action, args.name)
        return 0
    available = presets()
    if args.command == "presets":
        if args.import_path or args.name:
            if not args.import_path or not args.name or args.save or args.query:
                raise ValueError("presets --import PATH --name NAME")
            save_template(args.name, import_yaml(args.import_path.read_text("utf-8")))
            print(args.name)
            return 0
        if args.save:
            if args.query not in available:
                raise ValueError("specify the exact preset name to save")
            with args.save.open("x", encoding="utf-8") as f:
                yaml.safe_dump(available[args.query], f, allow_unicode=True, sort_keys=False)
            print(args.save)
            return 0
        for name, raw in presets(args.query).items():
            print(f"{name:12} {raw['description']}  {raw['model']}")
        return 0
    base = Path.cwd()
    if args.config:
        raw = yaml.safe_load(args.config.read_text("utf-8"))
        base = args.config.resolve().parent
        if args.preset:
            raise ValueError("choose a preset or --config")
    else:
        raw = available.get(args.preset or "smoke")
        if raw is None:
            raise ValueError("unknown preset. Search with coco-benchmark presets")
    if not isinstance(raw, dict):
        raise TypeError("expected YAML mapping")
    if args.endpoint:
        raw.pop("api_url", None)
        raw["endpoint"] = args.endpoint
        # A changed host must not inherit a credential reference from a saved plan.
        raw["auth"] = {"prompt": True}
    if args.model:
        raw["model"] = args.model
    if args.alias:
        raw["tokenizer"] = {"alias": args.alias}
    load = raw.setdefault("load", {})
    if not isinstance(load, dict):
        raise TypeError("load must be a mapping")
    limits = cli_sla(args, raw.get("sla"))
    if limits or args.sla:
        raw["sla"] = limits
    if args.search:
        raw["search"] = [int(n) for n in args.search.split(",")]
    if args.max_step is not None or args.max_concurrency is not None:
        settings = raw.get("search")
        if not isinstance(settings, dict):
            if args.max_step is None:
                raise ValueError("--max-concurrency requires --max-step or adaptive search in YAML")
            settings = {}
        if args.max_step is not None:
            settings["max_step"] = args.max_step
        if args.max_concurrency is not None:
            settings["max_concurrency"] = args.max_concurrency
        raw["search"] = settings
    if args.cache_retries is not None:
        raw["cache_retries"] = args.cache_retries
    if args.require_cache is not None:
        if not isinstance(raw.get("search"), dict):
            raise ValueError("--require-cache 需要 --max-step 或 YAML 自适应搜索配置")
        raw["search"]["require_cache"] = args.require_cache
    if (
        raw.pop("metrics", None)
        or args.metrics_endpoint
        or args.metrics_model
        or args.metrics_interval is not None
    ):
        print("steady 只采集客户端指标，已忽略旧版 metrics 配置。", file=sys.stderr)
    if args.dataset:
        if args.texts_file:
            raise ValueError("请选择一个数据文件")
        raw.pop("texts", None)
        raw["dataset"] = {"path": str(args.dataset.resolve())}
    if args.fields:
        if "dataset" not in raw:
            raise ValueError("--fields requires a dataset")
        raw["dataset"]["fields"] = [f.strip() for f in args.fields.split(",")]
    if args.texts_file:
        raw.pop("dataset", None)
        raw["texts"] = [
            line for line in args.texts_file.read_text("utf-8-sig").splitlines() if line.strip()
        ]
    if args.stages is not None:
        load["stages"] = [int(t) for t in args.stages.split(",")]
    if args.auto_tools:
        raw["context"] = {"auto": True}
    elif args.tool_context:
        raw["context"] = json.loads(args.tool_context.read_text("utf-8-sig"))
    elif args.no_tools:
        raw.pop("context", None)
    if args.grow_tools is not None:
        raw.setdefault("context", {})["grow"] = args.grow_tools
    if args.input_tokens is not None:
        load.pop("buckets", None)
        load["input_tokens"] = args.input_tokens
    if args.bucket:
        load.pop("input_tokens", None)
        load["buckets"] = [_parse_bucket(value) for value in args.bucket]
        if all("max_output_tokens" in b for b in load["buckets"]):
            load.pop("max_output_tokens", None)
    if args.max_output_tokens is not None and load.get("buckets"):
        for bucket in load["buckets"]:
            if isinstance(bucket, dict):
                bucket.pop("max_output_tokens", None)
    if args.schedule:
        load["schedule"] = args.schedule
        if args.schedule in ("continuous", "waves"):
            load.pop("requests_per_second", None)
            load.pop("seed", None)
    if args.rps is not None:
        load["requests_per_second"] = args.rps
    if args.seed is not None:
        load["seed"] = args.seed
    if args.total_requests is not None:
        load.pop("rounds", None)
    if args.rounds is not None:
        load.pop("total_requests", None)
    for field in (
        "session_turns",
        "think_ms",
        "session_limit",
        "total_requests",
        "rounds",
        "force_max",
        "max_output_tokens",
        "concurrency",
    ):
        value = getattr(args, field)
        if value is not None:
            load[field] = value
    if args.key_owner:
        raw["auth"] = {"owner": args.key_owner}
    if args.key_profile:
        raw["auth"] = {"profile": args.key_profile}
    if args.save_template:
        save_template(args.save_template, dataset_config(raw, base))
        print("已保存模板", args.save_template, file=sys.stderr)
        if not args.execute:
            return 0
    print("正在校验词表和请求计划…", file=sys.stderr)
    exp = prepare(raw, base)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    print(json.dumps(exp.preview(specs), ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        print("预览完成。加 --execute 才会请求推理服务。")
        return 0
    key = (
        get_key(exp.auth["profile"], exp.preview()["endpoint"])
        if "profile" in exp.auth
        else resolve_api_key(**exp.auth)
    )
    print("压测期间按 Ctrl+C 可提前终止并生成部分报告。", file=sys.stderr)
    result = asyncio.run(_run_progress(exp, specs, key, args.control_file))
    print(json.dumps(result, indent=2))
    if client_sla := result.get("client_sla"):
        print(
            f"客户端 SLA {client_sla} · 实测峰值在途 {result['peak_in_flight']} · 缓存 {result['cache']}",
            file=sys.stderr,
        )
    if capacity := result.get("capacity"):
        if best := result["best"]:
            label = (
                "最大达标并发"
                if capacity["status"] == "boundary"
                else "已到搜索上限，最高已验证并发"
            )

            def metric(name):
                value = best[name]
                return "—" if value is None else f"{value:.2f}"

            print(
                f"{label} {best['concurrency']} · 复测成功 QPS {metric('confirmed_successful_qps')} "
                f"· 输出 TPS {metric('confirmed_output_tps')} · 有效 QPS {metric('confirmed_qps')}"
                + ("" if best["stable"] else " · 稳定性证据不足"),
                file=sys.stderr,
            )
        else:
            reason = capacity["status"]
            if reason == "underfilled":
                reason = "客户端在途峰值未达到目标并发"
            print(f"未确认最大达标并发 · {reason}", file=sys.stderr)
    print(exp.output / result["run_id"])
    if result.get("capacity", {}).get("status") == "stopped" and not result.get("early_stop"):
        print("已在轮次之间终止搜索，保留已完成的报告。", file=sys.stderr)
        return 130
    if stop := result.get("early_stop"):
        print(
            f"已提前终止，部分报告已核验。完成 {stop['completed']}/{stop['planned']}，"
            f"取消 {stop['cancelled']}，未发出 {stop['not_started']}。",
            file=sys.stderr,
        )
        return 130
    return {"pass": 0, "fail": 1, "unknown": 3}[result["decision"]]
