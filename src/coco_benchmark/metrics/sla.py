from __future__ import annotations

import math
from dataclasses import dataclass

from .summary import RequestMetricSummary


def percentile(values: list[float], q: float) -> float | None:
    return _quantile(sorted(values), q)


def _quantile(ordered: list[float], q: float) -> float | None:
    if not ordered:
        return None
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


@dataclass(frozen=True, slots=True)
class SlaThresholds:
    ttft_ms: float = 2000
    e2e_ms: float = 30000
    inter_output_p99_ms: float = 200
    tpot_ms: float = 200
    min_decode_tps: float | None = None
    ttft_p90_ms: float | None = None
    min_goodput_ratio: float | None = None

    def __post_init__(self) -> None:
        for value in (
            self.ttft_ms,
            self.tpot_ms,
            self.inter_output_p99_ms,
            self.e2e_ms,
            self.min_decode_tps,
            self.ttft_p90_ms,
        ):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("SLA time and rate limits must be finite and positive")
        if self.min_goodput_ratio is not None and not 0 <= self.min_goodput_ratio <= 1:
            raise ValueError("min_goodput_ratio must be between 0 and 1")


def aggregate_sla(items: list[RequestMetricSummary], slo: SlaThresholds) -> dict[str, object]:
    ok = [x for x in items if x.success]
    groups = {x.output_granularity for x in ok if x.output_granularity != "unknown"}
    granularity = next(iter(groups)) if len(groups) == 1 else "mixed" if groups else "unknown"
    result: dict[str, object] = {
        "thresholds": {
            "ttft_ms": slo.ttft_ms,
            "e2e_ms": slo.e2e_ms,
            "inter_output_p99_ms": slo.inter_output_p99_ms,
            "tpot_ms": slo.tpot_ms,
            "min_decode_tps": slo.min_decode_tps,
            "ttft_p90_ms": slo.ttft_p90_ms,
            "min_goodput_ratio": slo.min_goodput_ratio,
        },
        "output_granularity": granularity,
    }
    metrics = {
        "ttft": [x.ttft_ms for x in ok],
        "e2e": [x.e2e_ms for x in ok],
        "tpot": [x.tpot_ms for x in ok],
        "inter_output": [x.inter_output_p99_ms for x in ok] if len(groups) == 1 else [],
        "decode": [x.decode_tps for x in ok],
    }
    for group in ("token", "chunk"):
        metrics[group] = [x.inter_output_p99_ms for x in ok if x.output_granularity == group]
    for name, samples in metrics.items():
        values = sorted(v for v in samples if v is not None)
        result[f"{name}_samples"] = len(values)
        unit = "tps" if name == "decode" else "ms"
        for q in (50, 90, 95, 99):
            result[f"{name}_p{q}_{unit}"] = _quantile(values, q / 100)

    decisions = [request_decision(x, slo) for x in ok]
    passed = decisions.count("pass")
    unknown = decisions.count("unknown")
    result["goodput_requests"] = passed
    result["goodput_unknown"] = unknown
    ratio = passed / len(items) if items else 0.0
    result["goodput_ratio"] = ratio
    gates = {}
    if slo.ttft_p90_ms is not None:
        p90 = result["ttft_p90_ms"]
        gates["ttft_p90_ms"] = (
            "unknown"
            if p90 is None or result["ttft_samples"] != len(ok)
            else "pass"
            if p90 <= slo.ttft_p90_ms
            else "fail"
        )
    if slo.min_goodput_ratio is not None:
        gates["min_goodput_ratio"] = (
            "unknown"
            if unknown or not items
            else "pass"
            if ratio >= slo.min_goodput_ratio
            else "fail"
        )
    result["window_checks"] = gates
    return result


def request_checks(x: RequestMetricSummary, slo: SlaThresholds):
    """One set of gates for classification and adaptive search explanations."""

    def check(name, value, lower=False):
        limit = getattr(slo, name)
        if value is None:
            return name, value, "unknown"
        passed = value >= limit if lower else value <= limit
        return name, value, "pass" if passed else "fail"

    yield check("ttft_ms", x.ttft_ms)
    yield check("e2e_ms", x.e2e_ms)
    if x.output_tokens != 1:
        yield check("tpot_ms", x.tpot_ms)
    if x.inter_output_count:
        yield check("inter_output_p99_ms", x.inter_output_p99_ms)
    if slo.min_decode_tps is not None:
        yield check("min_decode_tps", x.decode_tps, lower=True)


def request_decision(x: RequestMetricSummary, slo: SlaThresholds) -> str:
    """Classify one request using the same rules for the viewer and joint goodput."""
    if not x.success:
        return "error"
    states = {state for _, _, state in request_checks(x, slo)}
    return "fail" if "fail" in states else "unknown" if "unknown" in states else "pass"
