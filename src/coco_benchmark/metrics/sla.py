from __future__ import annotations

import math
from dataclasses import dataclass

from .summary import RequestMetricSummary


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


@dataclass(frozen=True, slots=True)
class SlaThresholds:
    ttft_ms: float = 2000
    e2e_ms: float = 30000
    inter_output_p99_ms: float = 200
    tpot_ms: float = 200


def aggregate_sla(items: list[RequestMetricSummary], slo: SlaThresholds) -> dict[str, object]:
    ok = [x for x in items if x.success]
    ttft = [x.ttft_ms for x in ok if x.ttft_ms is not None]
    e2e = [x.e2e_ms for x in ok if x.e2e_ms is not None]
    itl = [x.inter_output_p99_ms for x in ok if x.inter_output_p99_ms is not None]
    tpot = [x.tpot_ms for x in ok if x.tpot_ms is not None]
    compliant = [
        x
        for x in ok
        if x.ttft_ms is not None
        and x.ttft_ms <= slo.ttft_ms
        and x.e2e_ms is not None
        and x.e2e_ms <= slo.e2e_ms
        and (x.inter_output_p99_ms is None or x.inter_output_p99_ms <= slo.inter_output_p99_ms)
        and (x.tpot_ms is None or x.tpot_ms <= slo.tpot_ms)
    ]
    return {
        "thresholds": {
            "ttft_ms": slo.ttft_ms,
            "e2e_ms": slo.e2e_ms,
            "inter_output_p99_ms": slo.inter_output_p99_ms,
            "tpot_ms": slo.tpot_ms,
        },
        "ttft_p50_ms": percentile(ttft, 0.5),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "ttft_p99_ms": percentile(ttft, 0.99),
        "e2e_p50_ms": percentile(e2e, 0.5),
        "e2e_p95_ms": percentile(e2e, 0.95),
        "e2e_p99_ms": percentile(e2e, 0.99),
        "inter_output_p50_ms": percentile(itl, 0.50),
        "inter_output_p95_ms": percentile(itl, 0.95),
        "inter_output_p99_ms": percentile(itl, 0.99),
        "tpot_p50_ms": percentile(tpot, 0.50),
        "tpot_p95_ms": percentile(tpot, 0.95),
        "tpot_p99_ms": percentile(tpot, 0.99),
        "goodput_requests": len(compliant),
        "goodput_ratio": len(compliant) / len(items) if items else 0.0,
    }
