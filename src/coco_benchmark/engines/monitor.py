from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from coco_benchmark.domain.common import to_primitive

from .prometheus import PrometheusEngineAdapter


class EngineMetricsMonitor:
    def __init__(
        self, adapter: PrometheusEngineAdapter, path: Path, interval_seconds: float
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("metrics interval must be positive")
        self._adapter = adapter
        self._path = path
        self._interval = interval_seconds
        self.errors: list[str] = []

    async def run(self, run_id: str, stop: asyncio.Event) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as handle:
            while True:
                try:
                    for metric in await self._adapter.scrape(run_id):
                        handle.write(json.dumps(to_primitive(metric), ensure_ascii=False) + "\n")
                    handle.flush()
                except (httpx.HTTPError, ValueError) as error:
                    self.errors.append(str(error))
                if stop.is_set():
                    break
                try:
                    await asyncio.wait_for(stop.wait(), timeout=self._interval)
                except TimeoutError:
                    pass
