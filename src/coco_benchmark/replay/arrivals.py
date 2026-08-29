from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from coco_benchmark.domain.workload import RequestSpec


@dataclass(frozen=True, slots=True)
class ScheduledRequest:
    planned_offset_ns: int
    request: RequestSpec


class TraceReplaySchedule:
    def build(self, requests: Iterable[RequestSpec]) -> Iterator[ScheduledRequest]:
        for request in sorted(requests, key=lambda item: item.arrival_offset_ms):
            yield ScheduledRequest(request.arrival_offset_ms * 1_000_000, request)
