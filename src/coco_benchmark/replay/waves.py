"""Async request slots on a bounded set of worker loops, with optional barriers."""

import asyncio
from contextlib import ExitStack
from heapq import heappop, heappush
from itertools import accumulate
from threading import Thread
from time import perf_counter_ns

from .scheduler import Dispatch

# Bound worker overhead, not the number of simultaneous HTTP requests.
WORKER_THREADS = 32


class Lane:
    def __init__(self, factory):
        self.factory = factory
        self.current = set()
        self.loop = asyncio.new_event_loop()
        self.thread = Thread(target=self.loop.run_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def submit(self, coro):
        return asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, self.loop))

    async def dispatch(self, send, index, request, dispatch, stopping):
        if stopping():
            return
        task = asyncio.current_task()
        self.current.add(task)
        try:
            await send(index, request, dispatch, self.adapter)
        finally:
            self.current.discard(task)

    def interrupt(self):
        for task in self.current:
            task.cancel()

    async def connect(self):
        self.context = self.factory()
        self.adapter = await self.context.__aenter__()

    async def close(self):
        tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if hasattr(self, "adapter"):
            await self.context.__aexit__(None, None, None)
        await self.loop.shutdown_asyncgens()
        await self.loop.shutdown_default_executor()

    def __exit__(self, *exc):
        try:
            asyncio.run_coroutine_threadsafe(self.close(), self.loop).result()
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.loop.close()


class WaveScheduler:
    def __init__(self, plan, limits, compile_one, factory, stopping=lambda: False, live=None):
        self.live = live
        self.ceiling = plan.concurrency
        self.stopping = stopping
        self.interrupt = asyncio.Event()
        self.plan, self.limits, self.compile_one, self.factory = plan, limits, compile_one, factory

    @property
    def target(self):
        return self.live.target if self.live else self.plan.concurrency

    def preflight(self):
        self.initial = {}
        self.sizes = []
        self.prepared = 0
        limit = min(self.limits.prepared_bytes, self.limits.in_flight_bytes)
        for index in range(self.plan.total):
            if self.stopping():
                return
            request = self.compile_one(index)
            self.sizes.append(len(request.encoded_body))
            if index < self.plan.concurrency and self.plan.schedule != "waves":
                self.prepared += self.sizes[index]
                self.initial[index] = request
        sizes = sorted(self.sizes, reverse=True)
        self.ceiling = sum(total <= limit for total in accumulate(sizes))
        if self.ceiling < self.plan.concurrency:
            if self.plan.schedule != "waves":
                raise ValueError("concurrent requests exceed replay byte limit")
            # A fixed barrier can still be feasible even if arbitrary groups are not.
            for begin, end in [(0, self.plan.warmup), (self.plan.warmup, self.plan.total)]:
                for i in range(begin, end, self.plan.concurrency):
                    if sum(self.sizes[i : min(i + self.plan.concurrency, end)]) > limit:
                        raise ValueError("wave exceeds replay byte limit")
            self.ceiling = self.plan.concurrency
            self.fixed_width = True

    async def grow(self, target):
        if target <= len(self.lanes):
            return
        new = [
            self.stack.enter_context(Lane(self.factory))
            for _ in range(len(self.workers), min(target, WORKER_THREADS))
        ]
        self.workers.extend(new)
        await asyncio.gather(*(lane.submit(lane.connect()) for lane in new))
        self.lanes.extend(
            self.workers[i % len(self.workers)] for i in range(len(self.lanes), target)
        )

    async def _watch(self, lanes):
        while not self.stopping():
            await asyncio.sleep(0.05)
        self.interrupt.set()
        # Cancel inside the owning loop and await dispatch to completion so the
        # final event reaches the telemetry queue before it is closed.
        for lane in lanes:
            lane.loop.call_soon_threadsafe(lane.interrupt)

    async def _refill(self, lanes, send):
        # Only the owner loop mutates these queues. A slow warmup blocks its
        # own prefix, while other lengths can immediately refill free slots.
        ready = list(range(self.plan.warmup))
        waiting = {}
        for i in range(self.plan.warmup, self.plan.total):
            waiting.setdefault(self.plan.assignments[i], []).append(i)

        warmed = set()
        finished = set()
        dependent = {}

        def release(index):
            # Keep stages ordered within a target, even when its later
            # warmups finish first. Other targets keep refilling independently.
            maximum, stage = self.plan.assignments[index]
            warmed.add((maximum, stage))
            for step in self.plan.steps:
                key = (maximum, step)
                if key not in warmed:
                    break
                for i in waiting.pop(key, ()):
                    heappush(ready, i)

        offsets = self.plan.arrivals_ms()
        origin = perf_counter_ns()
        active_bytes = peak_bytes = 0
        peak_prepared = self.prepared
        pending = {}
        free = list(lanes)
        try:
            while pending or ready:
                for future in list(pending):
                    if not future.done():
                        continue
                    lane, index = pending.pop(future)
                    future.result()
                    free.append(lane)
                    active_bytes -= self.sizes[index]
                    if self.plan.parents:
                        finished.add(index)
                        if index in dependent:
                            heappush(ready, dependent.pop(index))
                    if waiting and index < self.plan.warmup:
                        release(index)
                if self.stopping():
                    if pending:
                        await asyncio.gather(*pending)
                    break
                # Change the admission limit only. Existing attempts drain on
                # their original lanes, and unused lanes remain available.
                target = self.target
                if ready and target > len(lanes):
                    before = len(lanes)
                    await self.grow(target)
                    free.extend(lanes[before:])
                delay = 0.05
                while ready and len(pending) < self.target and free and not self.stopping():
                    index = ready[0]
                    parent = self.plan.parents.get(index)
                    if parent is not None and parent not in finished:
                        dependent[parent] = heappop(ready)
                        continue
                    eligible = (
                        perf_counter_ns()
                        if offsets is None
                        else origin + offsets[index] * 1_000_000
                    )
                    remaining = (eligible - perf_counter_ns()) / 1e9
                    if remaining > 0:
                        delay = min(delay, remaining)
                        break
                    heappop(ready)
                    request = self.initial.pop(index, None)
                    size = self.sizes[index]
                    if request is None:
                        request = self.compile_one(index)
                        peak_prepared = max(peak_prepared, self.prepared + size)
                    else:
                        self.prepared -= size
                    if size != len(request.encoded_body):
                        raise ValueError("encoded request size changed after preflight")
                    if self.stopping():
                        break
                    dispatch = Dispatch(eligible, perf_counter_ns(), len(self.initial), 0)
                    active_bytes += size
                    peak_bytes = max(peak_bytes, active_bytes)
                    lane = free.pop()
                    future = lane.submit(
                        lane.dispatch(send, index, request, dispatch, self.stopping)
                    )
                    pending[future] = lane, index
                    del request
                if pending:
                    await asyncio.wait(pending, timeout=delay, return_when=asyncio.FIRST_COMPLETED)
                elif ready:
                    try:
                        await asyncio.wait_for(self.interrupt.wait(), delay)
                    except TimeoutError:
                        pass
        finally:
            for future in pending:
                future.cancel()
        return {
            "threads": len(self.workers),
            "slots": len(lanes),
            "schedule": self.plan.schedule,
            "peak_in_flight_bytes": peak_bytes,
            "peak_prepared_bytes": peak_prepared,
        }

    async def run(self, start, send):
        if self.stopping():
            return {
                "threads": 0,
                "schedule": self.plan.schedule,
                "peak_in_flight_bytes": 0,
                "peak_prepared_bytes": 0,
            }
        with ExitStack() as stack:
            self.stack = stack
            self.workers = []
            self.lanes = lanes = []
            await self.grow(self.plan.concurrency)
            watcher = asyncio.create_task(self._watch(self.workers))
            try:
                if self.plan.schedule != "waves":
                    return await self._refill(lanes, send)
                return await self._waves(lanes, send)
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

    async def _waves(self, lanes, send):
        batches = []
        start = peak = 0
        while start < self.plan.total and not self.stopping():
            width = self.target
            end = min(
                start + width, self.plan.warmup if start < self.plan.warmup else self.plan.total
            )
            # A child must never share a batch with its own parent.
            for i in range(start, end):
                if self.plan.parents.get(i, -1) >= start:
                    end = i
                    break
            await self.grow(end - start)
            batch = [self.compile_one(i) for i in range(start, end)]
            peak = max(peak, sum(len(req.encoded_body) for req in batch))
            release = perf_counter_ns()
            pending = []
            for depth, req in enumerate(batch):
                lane = lanes[depth]
                dispatch = Dispatch(release, perf_counter_ns(), len(batch) - depth - 1, 0)
                pending.append(
                    lane.submit(lane.dispatch(send, start + depth, req, dispatch, self.stopping))
                )
            await asyncio.gather(*pending)
            batches.append(end)
            start = end
        return {
            "threads": len(self.workers),
            "slots": len(lanes),
            "waves": len(batches),
            "batch_ends": batches,
            "peak_in_flight_bytes": peak,
            "peak_prepared_bytes": peak,
        }
