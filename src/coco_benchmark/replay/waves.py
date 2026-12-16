"""A thread and HTTP session per slot, with a shared queue or optional barriers."""

import asyncio
from contextlib import ExitStack
from heapq import heappop, heappush
from threading import Thread
from time import perf_counter_ns

from .scheduler import Dispatch


class Lane:
    def __init__(self, factory):
        self.factory = factory
        self.current = None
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
        self.current = asyncio.current_task()
        try:
            await send(index, request, dispatch, self.adapter)
        finally:
            self.current = None

    def interrupt(self):
        if self.current:
            self.current.cancel()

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
    def __init__(self, plan, limits, compile_one, factory, stopping=lambda: False):
        self.stopping = stopping
        self.interrupt = asyncio.Event()
        self.changed = asyncio.Event()
        self.plan, self.limits, self.compile_one, self.factory = plan, limits, compile_one, factory

    def batches(self):
        start = 0
        while start < self.plan.total:
            boundary = self.plan.warmup if start < self.plan.warmup else self.plan.total
            end = min(start + self.plan.concurrency, boundary)
            if self.stopping():
                return
            batch = [(i, self.compile_one(i)) for i in range(start, end)]
            size = sum(len(req.encoded_body) for _, req in batch)
            if size > min(self.limits.prepared_bytes, self.limits.in_flight_bytes):
                raise ValueError("wave exceeds replay byte limit")
            yield batch, size
            start = end

    def preflight(self):
        if self.plan.schedule == "waves":
            self.peak = max((size for _, size in self.batches()), default=0)
            return
        # Completions can interleave arbitrarily. Bound any possible active set.
        self.initial = {}
        self.sizes = []
        self.prepared = 0
        for index in range(self.plan.total):
            if self.stopping():
                return
            request = self.compile_one(index)
            self.sizes.append(len(request.encoded_body))
            if index < self.plan.concurrency:
                self.prepared += self.sizes[index]
                if self.prepared > self.limits.prepared_bytes:
                    raise ValueError("initial requests exceed replay byte limit")
                self.initial[index] = request
        if sum(sorted(self.sizes, reverse=True)[: self.plan.concurrency]) > min(
            self.limits.prepared_bytes, self.limits.in_flight_bytes
        ):
            raise ValueError("concurrent requests exceed replay byte limit")

    async def _watch(self, lanes):
        while not self.stopping():
            await asyncio.sleep(0.05)
        self.interrupt.set()
        self.changed.set()
        # Cancel inside the owning loop and await dispatch to completion so the
        # final event reaches the telemetry queue before it is closed.
        for lane in lanes:
            lane.loop.call_soon_threadsafe(lane.interrupt)

    async def _refill(self, lanes, send):
        # Only the owner loop mutates these queues. A slow warmup blocks its
        # own prefix, while other lengths can immediately refill free slots.
        ready = list(range(self.plan.warmup if self.plan.grouped else self.plan.total))
        waiting = {}
        if self.plan.grouped:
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
            self.changed.set()

        async def next_index():
            while not self.stopping():
                while ready:
                    index = heappop(ready)
                    parent = self.plan.parents.get(index)
                    if parent is None or parent in finished:
                        return index
                    # Leave the slot available to independent sessions.
                    dependent[parent] = index
                if not waiting and not dependent:
                    return None
                self.changed.clear()
                await self.changed.wait()
            return None

        offsets = self.plan.arrivals_ms()
        origin = perf_counter_ns()
        active_bytes = peak_bytes = 0
        prepared_bytes = peak_prepared = self.prepared

        async def worker(lane):
            nonlocal active_bytes, peak_bytes, prepared_bytes, peak_prepared
            while (index := await next_index()) is not None:
                eligible = (
                    perf_counter_ns() if offsets is None else origin + offsets[index] * 1_000_000
                )
                request = self.initial.pop(index, None)
                if request is None:
                    request = self.compile_one(index)
                    prepared_bytes += self.sizes[index]
                    peak_prepared = max(peak_prepared, prepared_bytes)
                size = len(request.encoded_body)
                if size != self.sizes[index]:
                    raise ValueError("encoded request size changed after preflight")
                while (remaining := eligible - perf_counter_ns()) > 0:
                    try:
                        await asyncio.wait_for(self.interrupt.wait(), remaining / 1e9)
                        return
                    except TimeoutError:
                        pass
                if self.stopping():
                    return
                dispatch = Dispatch(eligible, perf_counter_ns(), len(self.initial), 0)
                prepared_bytes -= size
                active_bytes += size
                peak_bytes = max(peak_bytes, active_bytes)
                try:
                    await lane.submit(lane.dispatch(send, index, request, dispatch, self.stopping))
                finally:
                    active_bytes -= size
                    del request
                if self.plan.parents:
                    finished.add(index)
                    if index in dependent:
                        heappush(ready, dependent.pop(index))
                        self.changed.set()
                if waiting and index < self.plan.warmup:
                    release(index)

        workers = [asyncio.create_task(worker(lane)) for lane in lanes]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        return {
            "threads": len(lanes),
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
            lanes = [stack.enter_context(Lane(self.factory)) for _ in range(self.plan.concurrency)]
            await asyncio.gather(*(lane.submit(lane.connect()) for lane in lanes))
            watcher = asyncio.create_task(self._watch(lanes))
            try:
                if self.plan.schedule != "waves":
                    return await self._refill(lanes, send)
                return await self._waves(lanes, send)
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

    async def _waves(self, lanes, send):
        waves = 0
        for batch, _ in self.batches():
            if self.stopping():
                break
            waves += 1
            release = perf_counter_ns()
            pending = []
            for depth, (lane, (i, req)) in enumerate(zip(lanes[: len(batch)], batch, strict=True)):
                dispatch = Dispatch(release, perf_counter_ns(), len(batch) - depth - 1, 0)
                pending.append(lane.submit(lane.dispatch(send, i, req, dispatch, self.stopping)))
            await asyncio.gather(*pending)
        return {
            "threads": self.plan.concurrency,
            "waves": waves,
            "peak_in_flight_bytes": self.peak,
            "peak_prepared_bytes": self.peak,
        }
