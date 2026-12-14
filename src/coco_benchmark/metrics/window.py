"""Measurement cohorts and event-time rates have different denominators."""

from dataclasses import dataclass, replace

from coco_benchmark.domain.run import MeasurementWindow

from .sla import SlaThresholds, aggregate_sla
from .summary import RequestMetricSummary
from .throughput import aggregate_throughput


@dataclass(frozen=True, slots=True)
class Observation:
    summary: RequestMetricSummary
    planned: int
    started: int
    terminal: int


def measure(
    rows: list[Observation], origin_ns: int, window: MeasurementWindow, slo: SlaThresholds
) -> dict:
    start, end, cutoff = window.bounds(origin_ns)
    duration = end - start
    cohort = [r for r in rows if start <= r.planned < end]
    completed = [r for r in rows if start <= r.terminal < end]
    starts = sum(start <= r.started < end for r in rows)
    spans = [
        (max(start, r.started), min(end, r.terminal))
        for r in rows
        if r.started < end and r.terminal > start
    ]
    items = [r.summary for r in completed]
    good = aggregate_sla(items, slo)["goodput_requests"]
    rates = aggregate_throughput(
        items, [(r.started, r.terminal) for r in completed], duration, int(good), active_spans=spans
    )
    rates.update(planned_qps=len(cohort) * 1e9 / duration, started_qps=starts * 1e9 / duration)

    # Keep every planned request in the SLA denominator. Do not use late outcomes.
    observed = []
    unfinished = not_started = failed = timeouts = drained = 0
    for r in cohort:
        if cutoff is not None and r.terminal >= cutoff:
            unfinished += 1
            not_started += int(r.started >= cutoff)
            observed.append(replace(r.summary, success=False))
        else:
            observed.append(r.summary)
            failed += int(not r.summary.success)
            timeouts += int(r.summary.error_category == "timeout")
            drained += int(r.terminal >= end)
    sla = aggregate_sla(observed, slo)
    if not cohort:
        sla["goodput_ratio"] = None
    gates = sla["window_checks"].values()
    decision = "pass"
    if failed or unfinished or "fail" in gates:
        decision = "fail"
    elif not cohort or sla["goodput_unknown"] or "unknown" in gates:
        decision = "unknown"
    return {
        "start_ns": start,
        "end_ns": end,
        "drain_end_ns": cutoff,
        "duration_ms": window.measure_ms,
        "token_source": "successful_completion_usage",
        "events": {
            "planned": len(cohort),
            "started": starts,
            "completed": len(completed),
            "successful": sum(x.success for x in items),
            "goodput": good,
            "warmup_completions": sum(r.terminal < start for r in rows),
            "post_window_completions": sum(r.terminal >= end for r in rows),
        },
        "cohort": {
            "planned": len(cohort),
            "successful": len(cohort) - unfinished - failed,
            "failed": failed,
            "timeouts": timeouts,
            "unfinished": unfinished,
            "not_started_by_cutoff": not_started,
            "completed_in_drain": drained,
            "completion_ratio": (len(cohort) - unfinished) / len(cohort) if cohort else None,
        },
        "throughput": rates,
        "sla": sla,
        "decision": decision,
        "passed": decision == "pass",
    }
