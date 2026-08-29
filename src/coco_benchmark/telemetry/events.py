from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from coco_benchmark.domain.response import ResponseEvent, ResponseEventType

from .clocks import Clock


class EventRecorder:
    def __init__(self, run_id: str, clock: Clock) -> None:
        self._run_id = run_id
        self._clock = clock
        self._sequences: dict[str, int] = defaultdict(int)

    def record(
        self,
        request_id: str,
        attempt_id: str,
        event_type: ResponseEventType,
        payload: Mapping[str, Any] | None = None,
        native_event_type: str | None = None,
    ) -> ResponseEvent:
        sequence = self._sequences[attempt_id]
        self._sequences[attempt_id] += 1
        return ResponseEvent(
            self._run_id,
            request_id,
            attempt_id,
            sequence,
            event_type,
            self._clock.monotonic_ns(),
            self._clock.wall_time(),
            payload or {},
            native_event_type,
        )
