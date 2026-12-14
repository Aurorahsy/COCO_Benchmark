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


def test_window_separates_plans_completions_and_clipped_concurrency():
    from coco_benchmark.domain.run import MeasurementWindow
    from coco_benchmark.metrics.window import Observation, measure

    def row(name, plan, start, end, success=True):
        return Observation(
            summary(name, success=success), plan * 1_000_000, start * 1_000_000, end * 1_000_000
        )

    rows = [
        row("warm", 0, 0, 50),
        row("left", 0, 50, 100),
        row("cross", 50, 50, 150),
        row("drain", 100, 100, 200),
        row("timeout", 120, 150, 175, False),
        row("cutoff", 150, 175, 250),
        row("waiting", 199, 250, 275),
        row("next", 200, 200, 225),
    ]
    result = measure(rows, 0, MeasurementWindow(100, 100, 50), SlaThresholds(min_goodput_ratio=0.5))
    assert result["events"] == {
        "planned": 4,
        "started": 3,
        "completed": 3,
        "successful": 2,
        "goodput": 2,
        "warmup_completions": 1,
        "post_window_completions": 4,
    }
    assert result["cohort"] == {
        "planned": 4,
        "successful": 1,
        "failed": 1,
        "timeouts": 1,
        "unfinished": 2,
        "not_started_by_cutoff": 1,
        "completed_in_drain": 1,
        "completion_ratio": 0.5,
    }
    rates = result["throughput"]
    assert rates["completed_qps"] == 30 and rates["goodput_qps"] == 20
    assert rates["started_qps"] == 30 and rates["planned_qps"] == 40
    assert rates["input_tps"] == 200
    assert rates["mean_in_flight"] == rates["peak_in_flight"] == 2
    assert result["sla"]["goodput_ratio"] == 0.25
    assert result["sla"]["window_checks"]["min_goodput_ratio"] == "fail"
    assert not result["passed"]
    zero = measure(rows, 0, MeasurementWindow(100, 100, 0), SlaThresholds())
    assert zero["cohort"]["unfinished"] == 3
    unlimited = measure(rows, 0, MeasurementWindow(100, 100), SlaThresholds())
    assert unlimited["cohort"]["completed_in_drain"] == 3
    empty = measure(rows, 0, MeasurementWindow(100, 300), SlaThresholds())
    assert not empty["passed"] and empty["sla"]["goodput_ratio"] is None


def test_idle_time_contributes_to_concurrency_quantiles():
    from coco_benchmark.domain.run import MeasurementWindow
    from coco_benchmark.metrics.window import Observation, measure

    row = Observation(replace(summary("a"), output_tokens=None, tpot_ms=None), 0, 0, 5_000_000)
    report = measure([row], 0, MeasurementWindow(100), SlaThresholds())
    assert report["throughput"]["in_flight_p90"] == 0
    assert report["throughput"]["in_flight_p99"] == 1
    assert report["decision"] == "unknown"
