from collections import Counter

from .summary import RequestMetricSummary


def aggregate_throughput(
    items: list[RequestMetricSummary],
    spans_ns: list[tuple[int, int]],
    duration_ns: int,
    goodput_requests: int,
) -> dict[str, float | int | None]:
    """Whole-trace rates. Count attempts as active on [start, terminal)."""
    if duration_ns < 0 or len(spans_ns) != len(items):
        raise ValueError("invalid trace window or missing attempt span")
    seconds = duration_ns / 1e9
    changes: Counter[int] = Counter()
    busy_ns = 0
    for start, end in spans_ns:
        if end < start:
            raise ValueError("attempt ended before it started")
        changes[start] += 1
        changes[end] -= 1
        busy_ns += end - start
    active = peak = 0
    for timestamp in sorted(changes):
        active += changes[timestamp]
        peak = max(peak, active)
    ok = [item for item in items if item.success]
    result: dict[str, float | int | None] = {
        "completed_qps": len(items) / seconds if seconds else None,
        "successful_qps": len(ok) / seconds if seconds else None,
        "goodput_qps": goodput_requests / seconds if seconds else None,
        "completed_qpm": len(items) * 60 / seconds if seconds else None,
        "mean_in_flight": busy_ns / duration_ns if duration_ns else None,
        "peak_in_flight": peak if duration_ns else None,
    }
    for name in ("input", "output"):
        counts = [getattr(item, f"{name}_tokens") for item in ok]
        known = [count for count in counts if count is not None]
        total = sum(known) if known and len(known) == len(ok) else None
        result[f"{name}_usage_samples"] = len(known)
        result[f"{name}_tokens"] = total
        result[f"{name}_tps"] = total / seconds if total is not None and seconds else None
        result[f"{name}_tpm"] = total * 60 / seconds if total is not None and seconds else None
    return result
