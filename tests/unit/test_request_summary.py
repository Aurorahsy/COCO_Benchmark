from coco_benchmark.domain.response import (
    CanonicalResponse,
    ResponseEvent,
    ResponseEventType,
    Usage,
)
from coco_benchmark.metrics import summarize_request


def test_tpot_uses_usage_token_count_not_chunk_count() -> None:
    events = [
        ResponseEvent("run", "r", "a", 0, ResponseEventType.ATTEMPT_STARTED, 0, "now"),
        ResponseEvent("run", "r", "a", 1, ResponseEventType.TEXT_DELTA, 100_000_000, "now"),
        ResponseEvent("run", "r", "a", 2, ResponseEventType.STREAM_CLOSED, 500_000_000, "now"),
    ]
    result = summarize_request("r", "a", events, CanonicalResponse(usage=Usage(output_tokens=5)))
    assert result.tpot_ms == 100


def test_tpot_is_unavailable_for_single_output_token() -> None:
    events = [
        ResponseEvent("run", "r", "a", 0, ResponseEventType.ATTEMPT_STARTED, 0, "now"),
        ResponseEvent("run", "r", "a", 1, ResponseEventType.TEXT_DELTA, 100_000_000, "now"),
        ResponseEvent("run", "r", "a", 2, ResponseEventType.STREAM_CLOSED, 200_000_000, "now"),
    ]
    result = summarize_request("r", "a", events, CanonicalResponse(usage=Usage(output_tokens=1)))
    assert result.tpot_ms is None
