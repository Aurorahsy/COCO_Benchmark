"""Optional, unauthenticated Prometheus sampling independent of inference."""

import asyncio
import json
import math
import time
from contextlib import asynccontextmanager

import httpx

from .prometheus import PrometheusEngineAdapter


@asynccontextmanager
async def observe(options, path, run_id, live, transport=None):
    if not options.endpoint:
        yield {}
        return
    stats = {"samples": 0, "missed": 0, "peak": None, "running": None, "waiting": None}
    path.mkdir(exist_ok=True, parents=True)
    async with httpx.AsyncClient(timeout=2, trust_env=False, transport=transport) as client:
        adapter = PrometheusEngineAdapter(client, "prometheus", options.endpoint)

        async def sample():
            with (path / "concurrency.jsonl").open("w", encoding="utf-8") as f:
                while True:
                    values = {}
                    try:
                        for m in await adapter.scrape(run_id):
                            if (
                                options.metric_model
                                and m.labels.get("model_name", m.labels.get("model"))
                                != options.metric_model
                            ):
                                continue
                            if (
                                m.semantic_name in ("requests.running", "requests.waiting")
                                and math.isfinite(m.value)
                                and m.value >= 0
                            ):
                                name = m.semantic_name.split(".")[1]
                                values[name] = values.get(name, 0) + m.value
                    except (httpx.HTTPError, ValueError, TypeError, OverflowError):
                        values = {}
                    stats.update(running=values.get("running"), waiting=values.get("waiting"))
                    if "running" in values:
                        stats["peak"] = max(stats["peak"] or 0, values["running"])
                        stats["samples"] += 1
                    else:
                        stats["missed"] += 1
                    if live:
                        live.server = dict(stats)
                    f.write(json.dumps({"time": time.time(), **values}) + "\n")
                    f.flush()
                    await asyncio.sleep(options.interval)

        task = asyncio.create_task(sample())
        try:
            yield {"server_concurrency": stats}
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
