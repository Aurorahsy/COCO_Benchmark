"""Run each capture mode in a fresh process with the same local SSE stream."""

import asyncio
import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from statistics import quantiles
from time import process_time

import httpx

from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.telemetry.pipeline import CaptureConfig
from coco_benchmark.workload.sources.jsonl import parse_request_spec


async def measure(mode):
    spec = parse_request_spec(
        {"request_id": "0", "chain_id": "c", "messages": [{"role": "user", "content": "hello"}]}
    )
    items = [replace(spec, request_id=str(i)) for i in range(200)]
    chunk = 'data: {"choices":[{"delta":{"content":"' + "x" * 256 + '"}}]}\n\n'
    stream = chunk * 16 + 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'

    async def serve(request):
        await asyncio.sleep(0)
        return httpx.Response(200, text=stream)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            runner = MvpRunner(
                OpenAIChatAdapter(client),
                RuntimeTarget("http://mock", "demo"),
                path,
                max_in_flight=32,
                capture=CaptureConfig(sample=mode),
            )
            start = process_time()
            result = await runner.run(items)
            cpu = process_time() - start
            assert result.successful_requests == len(items)
        receipt = json.loads((path / "receipt.json").read_text(encoding="utf-8"))
        rows = [
            json.loads(line)
            for line in (path / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        lag = quantiles([row["dispatch_lag_ms"] for row in rows], n=100, method="inclusive")
        span = (
            max(row["attempt_started_ns"] for row in rows) - receipt["metadata"]["trace_start_ns"]
        )
        rss = None
        if sys.platform in ("darwin", "linux"):
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
                1024**2 if sys.platform == "darwin" else 1024
            )
        print(
            json.dumps(
                {
                    "sample": mode,
                    "cpu_s": cpu,
                    "peak_rss_mib": rss,
                    "dispatch_qps": len(items) * 1e9 / span,
                    "lag_p50_ms": lag[49],
                    "lag_p95_ms": lag[94],
                    "event_bytes": (path / "events.jsonl").stat().st_size,
                    **receipt["metadata"]["telemetry"],
                }
            )
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for mode in ("minimal", "full"):
            subprocess.run([sys.executable, __file__, mode], check=True)
    else:
        asyncio.run(measure(sys.argv[1]))
