"""Barriered closed-loop replay. Each lane owns a thread, loop and HTTP session."""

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
        self.peak = max(size for _, size in self.batches())

    async def run(self, start, send):
        with ExitStack() as stack:
            lanes = [stack.enter_context(Lane(self.factory)) for _ in range(self.plan.concurrency)]
            await asyncio.gather(*(lane.submit(lane.connect()) for lane in lanes))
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
