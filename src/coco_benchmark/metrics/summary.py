from __future__ import annotations

import math
from dataclasses import dataclass

from coco_benchmark.domain.response import CanonicalResponse, ResponseEvent

from .latency import derive_attempt_latency


def _percentile(values: tuple[float, ...], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


@dataclass(frozen=True, slots=True)
class RequestMetricSummary:
    request_id: str
    attempt_id: str
    success: bool
    e2e_ms: float | None
    ttft_ms: float | None
    tpot_ms: float | None
    output_granularity: str
    inter_output_count: int
    inter_output_p50_ms: float | None
    inter_output_p95_ms: float | None
    inter_output_p99_ms: float | None
    max_inter_output_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    finish_reason: str | None
    error_category: str | None
    error_message: str | None
    decode_tps: float | None = None


def summarize_request(
    request_id: str,
    attempt_id: str,
    events: list[ResponseEvent],
    response: CanonicalResponse,
) -> RequestMetricSummary:
    latency = derive_attempt_latency(events)
    intervals = latency.inter_output_ms
    output_tokens = response.usage.output_tokens if response.usage else None
    tpot_ms = None
    if (
        response.error_category is None
        and latency.e2e_ms is not None
        and latency.ttft_ms is not None
        and output_tokens is not None
        and output_tokens > 1
        and latency.e2e_ms >= latency.ttft_ms
    ):
        tpot_ms = (latency.e2e_ms - latency.ttft_ms) / (output_tokens - 1)
    return RequestMetricSummary(
        request_id=request_id,
        attempt_id=attempt_id,
        success=response.error_category is None,
        e2e_ms=latency.e2e_ms,
        ttft_ms=latency.ttft_ms,
        tpot_ms=tpot_ms,
        decode_tps=1000 / tpot_ms if tpot_ms else None,
        output_granularity=latency.output_granularity,
        inter_output_count=len(intervals),
        inter_output_p50_ms=_percentile(intervals, 0.50),
        inter_output_p95_ms=_percentile(intervals, 0.95),
        inter_output_p99_ms=_percentile(intervals, 0.99),
        max_inter_output_ms=max(intervals) if intervals else None,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=output_tokens,
        cached_input_tokens=response.usage.cached_input_tokens if response.usage else None,
        finish_reason=response.finish_reason,
        error_category=response.error_category.value if response.error_category else None,
        error_message=response.error_message,
    )
