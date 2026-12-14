"""A thread and HTTP session per slot, with a shared queue or optional barriers."""

import asyncio
from contextlib import ExitStack
from threading import Thread
from time import perf_counter_ns

from .scheduler import Dispatch


class Lane:
    def __init__(self, factory):
        self.factory = factory
        self.loop = asyncio.new_event_loop()
        self.thread = Thread(target=self.loop.run_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def submit(self, coro):
        return asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, self.loop))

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
    def __init__(self, plan, limits, compile_one, factory):
        self.plan, self.limits, self.compile_one, self.factory = plan, limits, compile_one, factory

    def batches(self):
        for start in range(0, self.plan.total, self.plan.concurrency):
            batch = [
                (i, self.compile_one(i))
                for i in range(start, min(start + self.plan.concurrency, self.plan.total))
            ]
            size = sum(len(req.encoded_body) for _, req in batch)
            if size > min(self.limits.prepared_bytes, self.limits.in_flight_bytes):
                raise ValueError("wave exceeds replay byte limit")
            yield batch, size

    def preflight(self):
        if self.plan.schedule == "waves":
            self.peak = max(size for _, size in self.batches())
            return
        # Completions can interleave arbitrarily. Bound any possible active set.
        self.initial = {}
        self.sizes = []
        self.prepared = 0
        for index in range(self.plan.total):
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

    async def _refill(self, lanes, send):
        # Only the owner loop advances this iterator. Fast workers can consume all
        # remaining work even when another worker is still on its first request.
        pending = iter(range(self.plan.total))
        offsets = self.plan.arrivals_ms()
        origin = perf_counter_ns()
        active_bytes = peak_bytes = 0
        prepared_bytes = peak_prepared = self.prepared

        async def worker(lane):
            nonlocal active_bytes, peak_bytes, prepared_bytes, peak_prepared
            for index in pending:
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
                    await asyncio.sleep(remaining / 1e9)
                dispatch = Dispatch(eligible, perf_counter_ns(), len(self.initial), 0)
                prepared_bytes -= size
                active_bytes += size
                peak_bytes = max(peak_bytes, active_bytes)
                try:
                    await lane.submit(send(index, request, dispatch, lane.adapter))
                finally:
                    active_bytes -= size
                    del request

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
        with ExitStack() as stack:
            lanes = [stack.enter_context(Lane(self.factory)) for _ in range(self.plan.concurrency)]
            await asyncio.gather(*(lane.submit(lane.connect()) for lane in lanes))
            if self.plan.schedule != "waves":
                return await self._refill(lanes, send)
            for batch, _ in self.batches():
                release = perf_counter_ns()
                pending = []
                for depth, (lane, (i, req)) in enumerate(
                    zip(lanes[: len(batch)], batch, strict=True)
                ):
                    dispatch = Dispatch(release, perf_counter_ns(), len(batch) - depth - 1, 0)
                    pending.append(lane.submit(send(i, req, dispatch, lane.adapter)))
                await asyncio.gather(*pending)
        return {
            "threads": self.plan.concurrency,
            "waves": self.plan.rounds + 1,
            "peak_in_flight_bytes": self.peak,
            "peak_prepared_bytes": self.peak,
        }
