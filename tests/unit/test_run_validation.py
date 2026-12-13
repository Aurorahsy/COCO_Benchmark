from dataclasses import replace

from coco_benchmark.metrics import RequestMetricSummary, SlaThresholds, aggregate_sla
from coco_benchmark.metrics.throughput import aggregate_throughput
from coco_benchmark.replay.validation import client_self_check, validate_stability


def summary(request_id: str, *, success: bool = True) -> RequestMetricSummary:
    return RequestMetricSummary(
        request_id=request_id,
        attempt_id=f"{request_id}:1",
        success=success,
        e2e_ms=100,
        ttft_ms=20,
        tpot_ms=40,
        output_granularity="token",
        inter_output_count=2,
        inter_output_p50_ms=5,
        inter_output_p95_ms=6,
        inter_output_p99_ms=7,
        max_inter_output_ms=8,
        input_tokens=10,
        output_tokens=2,
        cached_input_tokens=0,
        finish_reason="stop",
        error_category=None if success else "timeout",
        error_message=None,
    )


def test_sla_and_stability_are_derived_from_request_summaries() -> None:
    items = [summary(str(index)) for index in range(30)]
    sla = aggregate_sla(items, SlaThresholds(ttft_ms=50, e2e_ms=200, inter_output_p99_ms=10))
    assert sla["goodput_ratio"] == 1
    assert validate_stability(items)["stable"] is True


def test_client_self_check_detects_dispatch_lag() -> None:
    result = client_self_check([1, 120], threshold_ms=100)
    assert result["healthy"] is False
    assert result["dispatch_lag_violations"] == 1


def test_whole_trace_rates_and_half_open_concurrency() -> None:
    items = [summary("a"), summary("b"), summary("c", success=False)]
    rates = aggregate_throughput(
        items,
        [(0, 1_000_000_000), (500_000_000, 1_500_000_000), (1_000_000_000, 2_000_000_000)],
        2_000_000_000,
        1,
    )
    assert rates["mean_in_flight"] == 1.5
    assert rates["peak_in_flight"] == 2
    assert rates["completed_qps"] == 1.5
    assert rates["successful_qps"] == 1
    assert rates["goodput_qps"] == 0.5
    assert rates["completed_qpm"] == 90
    assert rates["output_tps"] == 2
    assert rates["input_tpm"] == 600


def test_missing_usage_and_mixed_intervals() -> None:
    items = [
        summary("a"),
        replace(
            summary("b"), output_tokens=None, tpot_ms=None, output_granularity="chunk", ttft_ms=30
        ),
    ]
    sla = aggregate_sla(items, SlaThresholds())
    assert sla["ttft_p90_ms"] == 29
    assert sla["goodput_unknown"] == sla["goodput_requests"] == 1
    assert sla["inter_output_p99_ms"] is None
    assert sla["token_samples"] == sla["chunk_samples"] == 1
    rates = aggregate_throughput(items, [(0, 1), (0, 2)], 2, 1)
    assert rates["output_tps"] is None
    assert rates["output_usage_samples"] == 1


def test_zero_duration_is_not_a_rate():
    rates = aggregate_throughput([summary("a")], [(1, 1)], 0, 1)
    assert rates["output_tps"] is None
    assert rates["completed_qps"] is None
    assert rates["mean_in_flight"] is None


def test_window_and_per_request_gates_are_independent():
    items = [
        replace(summary("a"), decode_tps=25),
        replace(summary("b"), decode_tps=50, tpot_ms=20, ttft_ms=40),
    ]
    sla = aggregate_sla(
        items, SlaThresholds(min_decode_tps=30, ttft_p90_ms=39, min_goodput_ratio=0.9)
    )
    assert sla["ttft_p90_ms"] == 38
    assert sla["goodput_ratio"] == 0.5
    assert sla["window_checks"] == {"ttft_p90_ms": "pass", "min_goodput_ratio": "fail"}
    unknown = aggregate_sla(
        [replace(summary("a"), output_tokens=1, tpot_ms=None)],
        SlaThresholds(min_decode_tps=30, min_goodput_ratio=0.9),
    )
    assert unknown["window_checks"]["min_goodput_ratio"] == "unknown"
