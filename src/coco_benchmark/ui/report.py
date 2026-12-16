"""Project verified results to an allowlist. Never return a raw event or receipt."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.metrics.sla import SlaThresholds, request_decision
from coco_benchmark.metrics.steady import client_decision, trial_decision
from coco_benchmark.metrics.summary import RequestMetricSummary

ARTIFACTS = ("receipt.json", "receipt.sha256", "requests.jsonl", "events.jsonl", "run.json")


def directories(root: Path) -> list[Path]:
    if not root.is_dir():
        raise ValueError(f"results directory not found: {root}")
    paths = (
        [root]
        if (root / "receipt.json").is_file()
        else [d for d in root.iterdir() if not d.is_symlink() and (d / "receipt.json").is_file()]
    )
    if not paths:
        raise ValueError("no saved runs found (expected receipt.json)")
    return sorted(paths, key=lambda d: (d / "receipt.json").lstat().st_mtime_ns, reverse=True)


def check_files(path: Path) -> None:
    if path.is_symlink() or any((path / name).is_symlink() for name in ARTIFACTS):
        raise ValueError("symbolic links are not supported for run artifacts")


def _request(row, origin, thresholds):
    summary = RequestMetricSummary(
        **{f.name: row.get(f.name) for f in fields(RequestMetricSummary)}
    )
    tags = row.get("workload_tags") or {}
    sent = row.get(
        "attempt_started_ns",
        origin + round((row["arrival_offset_ms"] + row["dispatch_lag_ms"]) * 1e6),
    )
    end = row.get("terminal_ns", sent + round((summary.e2e_ms or 0) * 1e6))
    return {
        "id": summary.request_id,
        "chain": row["chain_id"],
        "attempt": summary.attempt_id,
        "plan": row["arrival_offset_ms"],
        "start": (sent - origin) / 1e6,
        "end": (end - origin) / 1e6,
        "wait": row.get("queue_wait_ms"),
        "lag": row["dispatch_lag_ms"],
        "ttft": summary.ttft_ms,
        "tpot": summary.tpot_ms,
        "e2e": summary.e2e_ms,
        "gap": summary.inter_output_p99_ms,
        "kind": summary.output_granularity,
        "target": tags.get("target_tokens"),
        "group": tags.get("prefix_group"),
        "stage": tags.get("stage"),
        "parent": tags.get("parent"),
        "actual_input": tags.get("actual_input"),
        "history_calls": tags.get("history_calls"),
        "text_row": tags.get("text_row"),
        "cache": summary.cached_input_tokens / summary.input_tokens
        if summary.input_tokens
        and summary.cached_input_tokens is not None
        and 0 <= summary.cached_input_tokens <= summary.input_tokens
        and summary.success
        else None,
        "input": summary.input_tokens,
        "output": summary.output_tokens,
        "calls": row.get("tool_call_count"),
        "cap": row.get("max_output_tokens"),
        "budget": row.get("output_budget_status"),
        "error": summary.error_category,
        "decision": request_decision(summary, thresholds),
    }


def report_data(path: Path) -> dict:
    check_files(path)
    audit = inspect_run(path)
    if audit["status"] == "invalid":
        return {"status": "invalid", "issues": audit["issues"], "id": path.name}
    receipt = json.loads((path / "receipt.json").read_bytes())
    report = audit["report"]
    origin = receipt["metadata"]["trace_start_ns"]
    thresholds = SlaThresholds(**report["sla"]["thresholds"])
    with (path / "requests.jsonl").open(encoding="utf-8") as source:
        rows = [_request(json.loads(line), origin, thresholds) for line in source]
    rows.sort(key=lambda r: (r["plan"], r["start"]))
    window = report.get("measurement")
    if window:
        for key in ("start_ns", "end_ns", "drain_end_ns"):
            value = window.pop(key)
            window[key.replace("_ns", "")] = None if value is None else (value - origin) / 1e6
    trace = {k: report[k] for k in ("throughput", "sla", "request_counts")}
    if stop := report.get("early_stop"):
        trace["early_stop"] = {
            k: stop[k] for k in ("planned", "started", "completed", "cancelled", "not_started")
        }
    changes = receipt["input_contract"]["replay"].get("adjustments", [])
    if changes:
        trace["adjustments"] = [
            {
                "elapsed_ms": (change["at_ns"] - origin) / 1e6,
                "completed": change["completed"],
                "previous_concurrency": change["previous_concurrency"],
                "concurrency": change["concurrency"],
                "sla_changes": {
                    k: [change["previous_sla"][k], change["sla"][k]]
                    for k in change["sla"]
                    if change["previous_sla"][k] != change["sla"][k]
                },
            }
            for change in changes
        ]
    if search := receipt["metadata"].get("adaptive_search"):
        trace["adaptive_search"] = {
            k: search.get(k)
            for k in (
                "trial",
                "start",
                "max_step",
                "max_concurrency",
                "highest_pass",
                "lowest_fail",
                "confirmation",
                "require_cache",
            )
        }
    if server := receipt["metadata"].get("server_concurrency"):
        trace["server"] = {
            k: server.get(k) for k in ("running", "waiting", "peak", "samples", "missed")
        }
    if "steady" in trace["sla"]:
        evidence = {
            **trace["sla"]["steady"],
            "early_stop": stop,
            "healthy": report["client_self_check"]["healthy"],
            "failed": trace["request_counts"]["failed"],
        }
        # Historical searches always required cache evidence.
        trace["require_cache"] = (search or {}).get("require_cache", True)
        trace["client_sla"] = client_decision(evidence)
        trace["decision"] = trial_decision(evidence, trace["require_cache"])
        plan = receipt["input_contract"]["replay"]["steady"]
        trace["cache_target"] = {k: plan[k] for k in ("ratio", "tolerance", "concurrency")}
        trace["cache_target"]["prefix_offset"] = plan.get("prefix_offset", 0)
        trace["cache_target"]["schedule"] = plan.get("schedule", "waves")
        trace["cache_target"]["requests_per_second"] = plan.get("requests_per_second")
    trace["duration_ms"] = report["time_window"]["duration_ms"]
    checks = trace["sla"]["window_checks"].values()
    trace.setdefault(
        "decision",
        "fail"
        if trace["request_counts"]["failed"] or "fail" in checks
        else "unknown"
        if "unknown" in checks or trace["sla"]["goodput_unknown"]
        else "pass",
    )
    return {
        "id": report["run_id"],
        "model": receipt["input_contract"]["model"],
        "date": report["time_window"]["started_at"],
        "status": audit["status"],
        "limitations": audit["limitations"],
        "trace": trace,
        "window": window,
        "client": report["client_self_check"],
        "rows": rows,
        "backpressure": "event_queue_backpressure" in receipt.get("warnings", []),
        "demo": receipt["metadata"].get("simulated") is True,
    }


def timeline(path: Path, attempt: str | None = None) -> dict:
    """Only send relative timestamps, sequence numbers and event types."""
    check_files(path)
    groups = {}
    origins = {}
    with (path / "events.jsonl").open(encoding="utf-8") as source:
        for line in source:
            event = json.loads(line)
            key = event["attempt_id"]
            if attempt is not None and key != attempt:
                continue
            time = event["client_monotonic_ns"]
            offset = (time - origins.setdefault(key, time)) / 1e6
            groups.setdefault(key, []).append([event["sequence_no"], event["event_type"], offset])
            if attempt and event["event_type"] in (
                "stream_closed",
                "attempt_error",
                "attempt_cancelled",
            ):
                break
    return groups
