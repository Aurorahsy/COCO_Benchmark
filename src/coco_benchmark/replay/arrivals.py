from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from heapq import heapify, heappush

from coco_benchmark.domain.workload import RequestSpec


@dataclass(frozen=True, slots=True)
class ScheduledRequest:
    planned_offset_ns: int
    request: RequestSpec


class TraceReplaySchedule:
    def build(self, requests: Iterable[RequestSpec]) -> Iterator[ScheduledRequest]:
        for request in sorted(requests, key=lambda item: item.arrival_offset_ms):
            yield ScheduledRequest(request.arrival_offset_ms * 1_000_000, request)


class ArrivalPlan:
    """Stable heap of independent requests and children released by terminal events."""

    def __init__(self, requests: list[RequestSpec], wait_for_parent: bool):
        self.pending: list[tuple[int, int]] = []
        self.children: dict[str, list[int]] = defaultdict(list)
        self.requests = requests
        by_id = {r.request_id: r for r in requests}
        if len(by_id) != len(requests):
            raise ValueError("duplicate request_id")
        for index, spec in enumerate(requests):
            parent = spec.parent_request_id if wait_for_parent else None
            if parent is None:
                self.pending.append((spec.arrival_offset_ms * 1_000_000, index))
            else:
                if parent not in by_id or by_id[parent].chain_id != spec.chain_id:
                    raise ValueError(f"invalid parent for {spec.request_id}")
                self.children[parent].append(index)
        if self.children:
            reachable = [i for _, i in self.pending]
            for i in reachable:
                reachable.extend(self.children.get(requests[i].request_id, ()))
            if len(reachable) != len(requests):
                raise ValueError("cyclic parent dependency")
        heapify(self.pending)

    def release(self, index: int, terminal_offset_ns: int) -> None:
        for child in self.children.get(self.requests[index].request_id, ()):
            planned = self.requests[child].arrival_offset_ms * 1_000_000
            heappush(self.pending, (max(planned, terminal_offset_ns), child))
