import unittest

from coco_benchmark.domain.response import ResponseEvent, ResponseEventType
from coco_benchmark.metrics.latency import derive_attempt_latency


def event(sequence: int, event_type: ResponseEventType, timestamp_ns: int) -> ResponseEvent:
    return ResponseEvent(
        "run", "request", "attempt", sequence, event_type, timestamp_ns, "2026-08-28T00:00:00+00:00"
    )


class LatencyMetricTests(unittest.TestCase):
    def test_token_events_produce_real_itl(self) -> None:
        result = derive_attempt_latency(
            [
                event(0, ResponseEventType.ATTEMPT_STARTED, 0),
                event(1, ResponseEventType.TOKEN_EMITTED, 100_000_000),
                event(2, ResponseEventType.TOKEN_EMITTED, 130_000_000),
                event(3, ResponseEventType.TOKEN_EMITTED, 180_000_000),
                event(4, ResponseEventType.STREAM_CLOSED, 200_000_000),
            ]
        )
        self.assertEqual(result.output_granularity, "token")
        self.assertEqual(result.ttft_ms, 100)
        self.assertEqual(result.e2e_ms, 200)
        self.assertEqual(result.inter_output_ms, (30, 50))

    def test_chunks_are_not_reported_as_tokens(self) -> None:
        result = derive_attempt_latency(
            [
                event(0, ResponseEventType.ATTEMPT_STARTED, 0),
                event(1, ResponseEventType.CHUNK_RECEIVED, 10_000_000),
                event(2, ResponseEventType.TEXT_DELTA, 11_000_000),
                event(3, ResponseEventType.REASONING_DELTA, 12_000_000),
                event(4, ResponseEventType.CHUNK_RECEIVED, 30_000_000),
                event(5, ResponseEventType.TEXT_DELTA, 31_000_000),
                event(6, ResponseEventType.STREAM_CLOSED, 40_000_000),
            ]
        )
        self.assertEqual(result.output_granularity, "chunk")
        self.assertEqual(result.inter_output_ms, (20,))
