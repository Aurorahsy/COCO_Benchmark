"""Bounded event capture with one ordered consumer and incremental v1 hashes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from typing import Generic, TypeVar

from coco_benchmark.domain.run import ArtifactReference

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True, slots=True)
class CaptureConfig:
    capacity: int = 4096
    batch_size: int = 128
    sample: str = "full"

    def __post_init__(self):
        if min(self.capacity, self.batch_size) < 1:
            raise ValueError("event queue capacity and batch size must be positive")
        if self.sample not in ("full", "minimal"):
            raise ValueError("invalid event sample mode")


class JsonlArtifact:
    def __init__(self, path: Path):
        self.path = path
        self.digest = sha256(b'"')
        self.records = 0
        self.handle = path.open("wb")

    def write(self, rows: list[dict]) -> None:
        if not rows:
            return
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        self.handle.write(text.encode("utf-8"))
        # content_hash(file_text) hashes a JSON string, including its outer quotes.
        self.digest.update(json.dumps(text, ensure_ascii=False)[1:-1].encode("utf-8"))
        self.records += len(rows)

    def reference(self) -> ArtifactReference:
        digest = self.digest.copy()
        digest.update(b'"')
        return ArtifactReference(
            self.path.stem, self.path.name, "sha256:" + digest.hexdigest(), self.records
        )


class BatchPipeline(Generic[T]):
    def __init__(
        self,
        config: CaptureConfig,
        consume: Callable[[list[T]], list[bool]],
        progress: Callable[[bool], None],
    ):
        self.config = config
        self.queue: asyncio.Queue[T | None] = asyncio.Queue(config.capacity)
        self.consume = consume
        self.progress = progress
        self.accepted = 0
        self.high_water = self.blocked_ns = self.blocks = self.batches = 0

    async def put(self, item: T) -> None:
        if self.queue.full():
            start = perf_counter_ns()
            self.blocks += 1
            await self.queue.put(item)
            self.blocked_ns += perf_counter_ns() - start
        else:
            self.queue.put_nowait(item)
        self.accepted += 1
        self.high_water = max(self.high_water, self.queue.qsize())

    async def _drain(self) -> None:
        while True:
            item = await self.queue.get()
            batch = []
            while item is not None:
                batch.append(item)
                if len(batch) >= self.config.batch_size or self.queue.empty():
                    break
                item = self.queue.get_nowait()
            if batch:
                results = await asyncio.to_thread(self.consume, batch)
                self.batches += 1
                for success in results:
                    self.progress(success)
            if item is None:
                return

    async def run(self, produce: Awaitable[R]) -> R:
        producer = asyncio.ensure_future(produce)
        consumer = asyncio.create_task(self._drain())

        async def finish():
            if not producer.done():
                producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
            if not consumer.done():
                # A failing writer may exit while the sentinel is waiting for space.
                stop = asyncio.create_task(self.queue.put(None))
                try:
                    await asyncio.wait((consumer, stop), return_when=asyncio.FIRST_COMPLETED)
                finally:
                    stop.cancel()
                    await asyncio.gather(stop, return_exceptions=True)
            await consumer

        try:
            await asyncio.wait((producer, consumer), return_when=asyncio.FIRST_COMPLETED)
        finally:
            cleanup = asyncio.create_task(finish())
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await cleanup
                raise
        return producer.result()

    def stats(self) -> dict:
        return {
            "accepted_events": self.accepted,
            "queue_high_water": self.high_water,
            "blocked_puts": self.blocks,
            "blocked_ms": self.blocked_ns / 1e6,
            "batches": self.batches,
            "dropped_events": 0,
            "sequence_gaps": 0,
        }
