"""Read-only verification of local OpenAI Chat trace evidence."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from coco_benchmark.domain.budgets import budget_status
from coco_benchmark.domain.common import content_hash, to_primitive
from coco_benchmark.domain.response import ErrorCategory, ResponseEvent, ResponseEventType
from coco_benchmark.domain.run import MeasurementWindow
from coco_benchmark.protocols.openai_chat import OpenAIChatAdapter
from coco_benchmark.replay.validation import client_self_check, validate_stability

from .sla import SlaThresholds, aggregate_sla
from .steady import SteadyPlan, evaluate_waves
from .summary import summarize_request
from .throughput import aggregate_throughput
from .window import Observation, measure


def _compare(actual, expected, path, issues):
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key not in actual:
                issues.append(f"{path}.{key}: missing")
            else:
                _compare(actual[key], value, f"{path}.{key}", issues)
    elif actual != expected or type(actual) is not type(expected):
        issues.append(f"{path}: mismatch")


def _lines(path, reference, issues):
    digest = sha256(b'"')
    count = 0
    with path.open(encoding="utf-8") as source:
        for count, line in enumerate(source, 1):
            digest.update(json.dumps(line, ensure_ascii=False)[1:-1].encode("utf-8"))
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{count}: invalid JSON") from exc
            yield row
    digest.update(b'"')
    _compare(
        reference,
        {"records": count, "content_hash": "sha256:" + digest.hexdigest()},
        path.name,
        issues,
    )


def _attempts(lines, run_id):
    pending = {}
    closed = set()
    for number, data in enumerate(lines, 1):
        data["event_type"] = ResponseEventType(data["event_type"])
        event = ResponseEvent(**data)
        key = event.attempt_id
        group = pending.setdefault(key, [])
        if (
            event.run_id != run_id
            or key != f"{event.request_id}:1"
            or key in closed
            or event.sequence_no != len(group)
            or (not group) != (event.event_type is ResponseEventType.ATTEMPT_STARTED)
            or (group and group[-1].client_monotonic_ns > event.client_monotonic_ns)
        ):
            raise ValueError(f"events.jsonl:{number}: invalid identity, sequence or time for {key}")
        group.append(event)
        if event.event_type in (
            ResponseEventType.STREAM_CLOSED,
            ResponseEventType.ATTEMPT_ERROR,
            ResponseEventType.ATTEMPT_CANCELLED,
        ):
            closed.add(key)
            yield pending.pop(key)
    if pending:
        raise ValueError(f"events.jsonl: missing terminal for {next(iter(pending))}")


def _rebuild(path, receipt, refs, start, minimal, issues):
    records = {}
    stop = receipt["metadata"].get("early_stop")
    replay = receipt["input_contract"]["replay"]
    plan = SteadyPlan(**{"schedule": "waves", **replay["steady"]}) if "steady" in replay else None
    if plan:
        allowed = {plan.request_id(i): i for i in range(plan.total)}
    if stop is not None:
        if not plan:
            raise ValueError("invalid early stop plan")
        if not isinstance(stop, dict) or type(stop["end_ns"]) is not int or stop["end_ns"] < start:
            raise ValueError("invalid early stop time")
        cancelled = 0
    budget = receipt["input_contract"]["replay"].get("output_budget")
    caps = {}
    for row in _lines(path / "requests.jsonl", refs["requests"], issues):
        key = row["attempt_id"]
        if key in records:
            raise ValueError(f"requests.jsonl: duplicate {key}")
        records[key] = row
        if budget is not None:
            idx, cap = row["plan_index"], row["max_output_tokens"]
            if type(idx) is not int or type(cap) is not int or cap <= 0 or idx in caps:
                raise ValueError(f"requests.jsonl: invalid plan index or cap for {key}")
            if plan and (allowed.get(row["request_id"]) != idx or cap != plan.caps[idx]):
                raise ValueError("requests.jsonl: inconsistent steady plan")
            if plan and idx in plan.parents:
                tags = row["workload_tags"]
                if (
                    tags.get("parent") != plan.request_id(plan.parents[idx])
                    or not 0 < int(tags["actual_input"]) <= plan.session_limit
                ):
                    raise ValueError("invalid session history")
            if plan and plan.grouped:
                n = plan.lengths[idx]
                tags = row["workload_tags"]
                expected_tags = {
                    "target_tokens": str(n),
                    "prefix_group": plan.prefix_group(idx),
                    "wave": str(plan.group(idx)),
                    "lcp_tokens": str(plan.prefix(n))
                    if idx >= plan.warmup and idx not in plan.parents
                    else "",
                }
                if plan.stages:
                    maximum, stage = plan.assignments[idx]
                    expected_tags.update(stage=str(stage), maximum=str(maximum))
                if any(tags.get(k) != v for k, v in expected_tags.items()):
                    raise ValueError("requests.jsonl: inconsistent length bucket")
            caps[idx] = cap
    if budget is not None:
        if stop is not None or (plan and receipt["metadata"].get("blocked")):
            # The input contract covers every planned request, even unsent ones.
            caps = dict(enumerate(plan.caps))
        elif set(caps) != set(range(len(records))):
            raise ValueError("requests.jsonl: incomplete output plan")
        _compare(
            budget,
            {
                "caps_hash": content_hash([caps[i] for i in range(len(caps))]),
                "counts": dict(Counter(str(cap) for cap in caps.values())),
            },
            "input_contract.replay.output_budget",
            issues,
        )
    observations = []
    budget_counts = Counter()
    lines = _lines(path / "events.jsonl", refs["events"], issues)
    for events in _attempts(lines, receipt["run_id"]):
        first = events[0]
        if stop is not None:
            if first.request_id not in allowed or first.client_monotonic_ns < start:
                raise ValueError("events.jsonl: unexpected stopped attempt")
            if events[-1].event_type is ResponseEventType.ATTEMPT_CANCELLED:
                if events[-1].client_monotonic_ns < stop["end_ns"]:
                    raise ValueError("events.jsonl: cancellation before stop")
                cancelled += 1
                continue
            if events[-1].client_monotonic_ns > stop["end_ns"]:
                raise ValueError("events.jsonl: completion after stop")
        row = records.pop(first.attempt_id, None)
        if row is None:
            raise ValueError(f"requests.jsonl: missing {first.attempt_id}")
        response = OpenAIChatAdapter.finalize(events)
        if minimal and events[-1].event_type is ResponseEventType.STREAM_CLOSED:
            # Missing deltas prevent validation of emptiness or tool arguments.
            category = row["error_category"]
            response = replace(
                response,
                error_category=ErrorCategory(category) if category else None,
                error_message=row["error_message"],
            )
        summary = summarize_request(first.request_id, first.attempt_id, events, response)
        planned = start + row["arrival_offset_ms"] * 1_000_000
        sent = first.client_monotonic_ns
        terminal = events[-1].client_monotonic_ns
        if not start <= planned <= sent:
            raise ValueError(f"requests.jsonl: invalid plan for {first.attempt_id}")
        expected = {**to_primitive(summary), "dispatch_lag_ms": (sent - planned) / 1e6}
        if not minimal and "tool_call_count" in row:
            expected["tool_call_count"] = len(response.tool_calls)
        if budget is not None:
            expected["output_budget_status"] = budget_status(
                summary.output_tokens, row["max_output_tokens"], budget["ignore_eos"]
            )
            budget_counts[expected["output_budget_status"]] += 1
        if receipt["schema_version"] == "1.1" or "planned_ns" in row:
            eligible, acquired = row["eligible_ns"], row["slot_acquired_ns"]
            if not planned <= eligible <= acquired <= sent:
                raise ValueError(f"requests.jsonl: invalid dispatch order for {first.attempt_id}")
            expected.update(
                planned_ns=planned,
                attempt_started_ns=sent,
                terminal_ns=terminal,
                first_output_ns=None
                if summary.ttft_ms is None
                else sent + round(summary.ttft_ms * 1e6),
                dependency_wait_ms=(eligible - planned) / 1e6,
                queue_wait_ms=(acquired - eligible - round(row["stockout_wait_ms"] * 1e6)) / 1e6,
            )
        _compare(row, expected, f"requests.jsonl[{first.attempt_id}]", issues)
        observations.append(Observation(summary, planned, sent, terminal))
    if stop is not None:
        done = len(observations)
        if done >= plan.total or cancelled > plan.concurrency:
            raise ValueError("invalid early stop counts")
        expected_stop = {
            "planned": plan.total,
            "started": done + cancelled,
            "completed": done,
            "cancelled": cancelled,
            "not_started": plan.total - done - cancelled,
            "end_ns": stop["end_ns"],
        }
        _compare(stop, expected_stop, "metadata.early_stop", issues)
        if set(stop) != set(expected_stop):
            raise ValueError("unexpected early stop fields")
    if records or (not observations and stop is None):
        raise ValueError("events.jsonl: missing attempts")
    if budget is not None and receipt["metadata"].get("output_budget_status") != dict(
        budget_counts
    ):
        issues.append("receipt.metadata.output_budget_status: mismatch")
    return observations


def _inspect(path: Path, issues: list[str], limitations: list[str]) -> dict:
    raw = (path / "receipt.json").read_bytes()
    receipt = json.loads(raw)
    version = receipt["schema_version"]
    if version not in ("1.0", "1.1"):
        raise ValueError("unsupported receipt schema")
    if version == "1.0":
        limitations.append("legacy receipt without independent seal")
    seal = path / "receipt.sha256"
    if (version == "1.1" or seal.exists()) and (
        not seal.exists() or seal.read_text(encoding="ascii").strip() != sha256(raw).hexdigest()
    ):
        issues.append("receipt.sha256: missing or mismatch")
    refs = {item["kind"]: item for item in receipt["artifacts"]}
    names = {"events": "events.jsonl", "requests": "requests.jsonl", "run": "run.json"}
    if set(refs) != set(names) or len(receipt["artifacts"]) != len(names):
        raise ValueError("receipt.artifacts: expected events, requests and run")
    for key, name in names.items():
        _compare(refs[key], {"path": name}, f"receipt.artifacts.{key}", issues)
    text = (path / "run.json").read_text(encoding="utf-8")
    _compare(refs["run"], {"records": 1, "content_hash": content_hash(text)}, "run.json", issues)
    run = json.loads(text)
    contract = receipt["input_contract"]
    replay = contract["replay"]
    start = receipt["metadata"]["trace_start_ns"]
    config = replay.get("measurement_window")
    if version == "1.1":
        _compare(
            run,
            {
                "trace_start_ns": start,
                "measurement_window": config,
                "thresholds": contract["evaluation"],
            },
            "run.json",
            issues,
        )
    mode = replay.get("capture", {}).get("sample", "full")
    if mode not in ("minimal", "full"):
        raise ValueError("unsupported capture mode")
    if mode == "minimal":
        limitations.append("minimal capture: content and tool validity rely on recorded outcomes")
    rows = _rebuild(path, receipt, refs, start, mode == "minimal", issues)
    slo = SlaThresholds(**contract["evaluation"])
    items = [r.summary for r in rows]
    stop = receipt["metadata"].get("early_stop")
    if stop is not None:
        _compare(run, {"early_stop": stop}, "run.json", issues)
    duration = (stop["end_ns"] if stop else max(r.terminal for r in rows)) - start
    sla = aggregate_sla(items, slo)
    if "steady" in replay:
        # Receipts written before schedule selection always used a barrier.
        plan = SteadyPlan(**{"schedule": "waves", **replay["steady"]})
        if replay.get("mode") != f"threaded_{plan.schedule}":
            raise ValueError("inconsistent steady replay mode")
        if plan.force_max != replay["output_budget"]["ignore_eos"] or replay["output_budget"][
            "counts"
        ] != dict(Counter(str(cap) for cap in plan.caps)):
            raise ValueError("inconsistent steady output budget")
        runtime = {k: replay[k] for k in ("adjustments", "batch_ends") if k in replay}
        if runtime or "adjustments" in run:
            if runtime != {k: run[k] for k in ("adjustments", "batch_ends") if k in run}:
                raise ValueError("runtime controls differ from run.json")
            result_changes = runtime["adjustments"]
            if not result_changes or result_changes[-1]["sla"] != contract["evaluation"]:
                raise ValueError("invalid final SLA")
        sla["steady"] = evaluate_waves(
            rows,
            plan,
            slo,
            partial=bool(stop),
            blocked=receipt["metadata"].get("blocked"),
            **runtime,
        )
        sla["window_checks"]["steady"] = sla["steady"]["decision"]
    elif str(replay.get("mode")).startswith("threaded_") or "steady" in receipt["sla"]:
        raise ValueError("inconsistent steady replay mode")
    rates = aggregate_throughput(
        items, [(r.started, r.terminal) for r in rows], duration, int(sla["goodput_requests"])
    )
    success = sum(x.success for x in items)
    counts = {"total": len(items), "successful": success, "failed": len(items) - success}
    errors = dict(Counter(x.error_category or "unknown" for x in items if not x.success))
    stability = validate_stability(items)
    client = client_self_check([(r.started - r.planned) / 1e6 for r in rows])
    healthy = (
        not errors
        and stability["stable"]
        and client["healthy"]
        and all(v == "pass" for v in sla["window_checks"].values())
    )
    result = {
        "run_id": run["run_id"],
        "request_counts": counts,
        "error_counts": errors,
        "status": "completed" if healthy else "degraded",
        "time_window": {
            "duration_ms": duration / 1e6,
            "started_at": run["started_at"],
            "finished_at": run["finished_at"],
        },
        "sla": sla,
        "throughput": rates,
        "stability": stability,
        "client_self_check": client,
    }
    if version == "1.1":
        result["measurement"] = (
            measure(rows, start, MeasurementWindow(**config), slo) if config is not None else None
        )
    _compare(receipt, result, "receipt", issues)
    planned = stop["planned"] if stop else len(items) + len(receipt["metadata"].get("blocked", {}))
    _compare(contract, {"request_count": planned, **run["target"]}, "input_contract", issues)
    if stop:
        result["early_stop"] = stop
    _compare(run, {f"{k}_requests": v for k, v in counts.items()}, "run.json", issues)
    if receipt["error_counts"] != errors:
        issues.append("receipt.error_counts: mismatch")
    return result


def inspect_run(path: Path) -> dict:
    """Compare the local trace only. Neither endpoint nor artifact paths are followed."""
    issues, limitations = [], []
    try:
        report = _inspect(path, issues, limitations)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
    ) as exc:
        issues.append(f"invalid evidence: {exc}")
        report = None
    return {
        "status": "invalid" if issues else "partial" if limitations else "verified",
        "issues": issues,
        "limitations": limitations,
        "report": report,
    }
