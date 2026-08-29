from coco_benchmark.metrics import RequestMetricSummary, SlaThresholds, aggregate_sla
from coco_benchmark.replay.validation import client_self_check, validate_stability


def summary(request_id: str, *, success: bool = True) -> RequestMetricSummary:
    return RequestMetricSummary(
        request_id,
        f"{request_id}:1",
        success,
        100,
        20,
        "token",
        2,
        5,
        6,
        7,
        8,
        10,
        2,
        0,
        "stop",
        None if success else "timeout",
        None,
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
