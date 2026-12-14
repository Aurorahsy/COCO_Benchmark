from __future__ import annotations

import asyncio
from bisect import insort
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from heapq import heappop, heappush
from time import perf_counter_ns

from coco_benchmark.protocols.base import CompiledRequest

from .arrivals import ArrivalPlan
from .assembly import ReplayLimits

Key = tuple[int, int]  # earliest dispatch offset, original input index


@dataclass(frozen=True, slots=True)
class Dispatch:
    eligible_ns: int
    acquired_ns: int
    depth: int
    stockout_ns: int


Send = Callable[[int, CompiledRequest, Dispatch], Awaitable[int]]


class ReplayScheduler:
    """One preparation worker and a bounded set of active attempts."""

    def __init__(
        self, plan: ArrivalPlan, limits: ReplayLimits, compile_one: Callable[[int], CompiledRequest]
    ):
        self.plan = plan
        self.limits = limits
        self.compile_one = compile_one
        self.sizes: dict[int, int] = {}
        self.ready: list[tuple[Key, CompiledRequest]] = []
        self.buffered = 0
        self.peak_depth = self.peak_bytes = self.peak_active_bytes = 0
        self.stockouts = self.starved_ns = 0

    def _put(self, key: Key, request: CompiledRequest) -> None:
        size = len(request.encoded_body)
        if size != self.sizes[key[1]]:
            raise ValueError("encoded request size changed after preflight")
        insort(self.ready, (key, request))
        self.buffered += size
        self.peak_depth = max(self.peak_depth, len(self.ready))
        self.peak_bytes = max(self.peak_bytes, self.buffered)

    def preflight(self) -> None:
        # Validate even the tail before sending anything. Keep only the initial window.
        pending = self.plan.pending
        for i, spec in sorted(
            enumerate(self.plan.requests), key=lambda pair: pair[1].arrival_offset_ms
        ):
            request = self.compile_one(i)
            size = len(request.encoded_body)
            if size > min(self.limits.prepared_bytes, self.limits.in_flight_bytes):
                raise ValueError(f"{spec.request_id}: encoded body exceeds byte limit ({size})")
            self.sizes[i] = size
            if (
                pending
                and pending[0][1] == i
                and len(self.ready) < self.limits.max_in_flight + self.limits.candidates
                and self.buffered + size <= self.limits.prepared_bytes
            ):
                self._put(heappop(pending), request)
            del request

    def _can_prepare(self, active: int) -> bool:
        pending = self.plan.pending
        if not pending:
            return False
        key = pending[0]
        # A newly released child may precede already buffered future arrivals.
        while (
            len(self.ready) + active >= self.limits.max_in_flight + self.limits.candidates
            or self.buffered + self.sizes[key[1]] > self.limits.prepared_bytes
        ):
            if not self.ready or self.ready[-1][0] < key:
                return False
            later, _ = self.ready.pop()
            self.buffered -= self.sizes[later[1]]
            heappush(pending, later)
        return True

    async def run(self, start: int, send: Send) -> dict:
        active: dict[asyncio.Task, int] = {}
        used = 0
        pending = self.plan.pending
        loading: Key | None = None
        done = set()
        preparing = None
        missing_since = None
        try:
            while pending or self.ready or active or preparing:
                if preparing is not None:
                    done.discard(preparing)
                for task in done:
                    index = active.pop(task)
                    used -= self.sizes[index]
                    self.plan.release(index, task.result() - start)
                done.clear()
                if preparing and preparing.done():
                    assert loading is not None
                    self._put(loading, preparing.result())
                    preparing = None

                if not preparing and self._can_prepare(len(active)):
                    loading = heappop(pending)
                    preparing = asyncio.create_task(asyncio.to_thread(self.compile_one, loading[1]))

                heads = []
                if pending:
                    heads.append(pending[0])
                if preparing:
                    assert loading is not None
                    heads.append(loading)
                if self.ready:
                    heads.append(self.ready[0][0])
                timeout = None
                if heads and len(active) < self.limits.max_in_flight:
                    key = min(heads)
                    offset, index = key
                    size = self.sizes[index]
                    now = perf_counter_ns()
                    eligible = start + offset
                    if used + size <= self.limits.in_flight_bytes:
                        if now < eligible:
                            timeout = (eligible - now) / 1e9
                        elif self.ready and self.ready[0][0] == key:
                            _, compiled = self.ready.pop(0)
                            self.buffered -= size
                            used += size
                            self.peak_active_bytes = max(self.peak_active_bytes, used)
                            stockout_ns = 0
                            if missing_since is not None:
                                stockout_ns = now - missing_since
                                self.starved_ns += stockout_ns
                                missing_since = None
                            dispatch = Dispatch(eligible, now, len(self.ready), stockout_ns)
                            attempt = send(index, compiled, dispatch)
                            active[asyncio.create_task(attempt)] = index
                            del compiled, attempt
                            continue
                        elif missing_since is None:
                            missing_since = now
                            self.stockouts += 1

                waiting = set(active)
                if preparing:
                    waiting.add(preparing)
                if waiting:
                    done, still_running = await asyncio.wait(
                        waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                    )
                    del still_running, waiting
                elif timeout is not None:
                    await asyncio.sleep(timeout)
        finally:
            remaining = list(active)
            if preparing:
                remaining.append(preparing)
            for task in remaining:
                task.cancel()
            await asyncio.gather(*remaining, return_exceptions=True)

        return {
            "peak_prepared_count": self.peak_depth,
            "peak_prepared_bytes": self.peak_bytes,
            "peak_in_flight_bytes": self.peak_active_bytes,
            "stockouts": self.stockouts,
            "stockout_ratio": self.stockouts / len(self.sizes),
            "stockout_wait_ms": self.starved_ns / 1e6,
        }
