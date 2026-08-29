from __future__ import annotations

from collections import Counter

from coco_benchmark.metrics import RequestMetricSummary


def validate_stability(items: list[RequestMetricSummary]) -> dict[str, object]:
    errors = Counter(x.error_category or "success" for x in items)
    success = errors["success"] / len(items) if items else 0.0
    values = [x.e2e_ms for x in items if x.e2e_ms is not None]
    mean = sum(values) / len(values) if values else 0.0
    variance = sum((x - mean) ** 2 for x in values) / len(values) if values else 0.0
    cv = variance**0.5 / mean if mean else 0.0
    reasons = []
    if success < 0.99:
        reasons.append("success_rate_below_99_percent")
    if len(items) < 30:
        reasons.append("sample_size_below_30")
    if cv > 0.5:
        reasons.append("e2e_cv_above_0_5")
    return {
        "stable": not reasons,
        "success_rate": success,
        "e2e_cv": cv,
        "sample_size": len(items),
        "reasons": reasons,
    }


def client_self_check(lags: list[float], threshold_ms: float = 100) -> dict[str, object]:
    violations = sum(x > threshold_ms for x in lags)
    return {
        "healthy": violations == 0,
        "max_dispatch_lag_ms": max(lags, default=0.0),
        "dispatch_lag_violations": violations,
        "threshold_ms": threshold_ms,
    }
