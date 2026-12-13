from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from coco_benchmark.domain.response import ResponseEvent, ResponseEventType


@dataclass(frozen=True, slots=True)
class AttemptLatency:
    e2e_ms: float | None
    ttft_ms: float | None
    output_granularity: str
    inter_output_ms: tuple[float, ...]


def _sorted(events: Iterable[ResponseEvent]) -> list[ResponseEvent]:
    ordered = sorted(events, key=lambda event: event.sequence_no)
    if len({event.attempt_id for event in ordered}) > 1:
        raise ValueError("latency derivation requires events from one attempt")
    return ordered


def inter_event_latencies_ms(events: Iterable[ResponseEvent]) -> tuple[float, ...]:
    timestamps = [event.client_monotonic_ns for event in _sorted(events)]
    return tuple((right - left) / 1_000_000 for left, right in pairwise(timestamps))


def derive_attempt_latency(events: Iterable[ResponseEvent]) -> AttemptLatency:
    ordered = _sorted(events)
    if not ordered:
        return AttemptLatency(None, None, "unknown", ())
    started = next(
        (event for event in ordered if event.event_type is ResponseEventType.ATTEMPT_STARTED),
        ordered[0],
    )
    terminal_types = {
        ResponseEventType.STREAM_CLOSED,
        ResponseEventType.ATTEMPT_ERROR,
        ResponseEventType.ATTEMPT_CANCELLED,
    }
    terminal = next(
        (event for event in reversed(ordered) if event.event_type in terminal_types), None
    )
    token_events = [
        event for event in ordered if event.event_type is ResponseEventType.TOKEN_EMITTED
    ]
    if token_events:
        outputs, granularity = token_events, "token"
    else:
        visible_types = {
            ResponseEventType.TEXT_DELTA,
            ResponseEventType.REASONING_DELTA,
            ResponseEventType.TOOL_CALL_DELTA,
        }
        # A single SSE chunk can contain several deltas, or only metadata.
        outputs = []
        chunk = None
        for event in ordered:
            if event.event_type is ResponseEventType.CHUNK_RECEIVED:
                chunk = event
            elif event.event_type in visible_types:
                arrival = chunk or event
                if not outputs or outputs[-1] is not arrival:
                    outputs.append(arrival)
        granularity = "chunk" if outputs else "unknown"
    ttft_ms = (
        (outputs[0].client_monotonic_ns - started.client_monotonic_ns) / 1_000_000
        if outputs
        else None
    )
    e2e_ms = (
        (terminal.client_monotonic_ns - started.client_monotonic_ns) / 1_000_000
        if terminal
        else None
    )
    return AttemptLatency(e2e_ms, ttft_ms, granularity, inter_event_latencies_ms(outputs))
