"""Generate six synthetic viewer fixtures using only MockTransport."""

import asyncio
import json
import math
import random
import sys
from pathlib import Path

import httpx

from coco_benchmark.domain.budgets import OutputPlan
from coco_benchmark.domain.request import RequestProfile
from coco_benchmark.domain.run import MeasurementWindow
from coco_benchmark.metrics import SlaThresholds
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.telemetry.pipeline import CaptureConfig
from coco_benchmark.workload.sources.jsonl import parse_request_spec


class MockStream(httpx.AsyncByteStream):
    def __init__(self, i, usage):
        self.i = i
        self.usage = usage

    async def __aiter__(self):
        for j in range(4):
            if j:
                await asyncio.sleep(0.006 + self.i % 7 * 0.002)
            chunk = {
                "choices": [
                    {"delta": {"content": "sample"}, "finish_reason": "stop" if j == 3 else None}
                ]
            }
            if self.usage and j == 3:
                chunk["usage"] = {"prompt_tokens": 512 * (1 + self.i % 3), "completion_tokens": 4}
            yield ("data: " + json.dumps(chunk) + "\n\n").encode()


async def demo(root, name, n=16):
    rng = random.Random(42)
    window = name == "06-window"
    total = 6000 if window else 150
    items = []
    for i in range(n):
        t = i / n
        offset = round(total * (t + 0.024 * math.sin(6 * math.pi * t)) + rng.random() * 3)
        items.append(
            parse_request_spec(
                {
                    "request_id": f"qa-{i + 1:06d}",
                    "chain_id": f"case-{i + 1:03d}",
                    "arrival_offset_ms": offset,
                    "messages": [{"role": "user", "content": str(i)}],
                    "workload_tags": {
                        "target_tokens": str(512 * (1 + i % 3)),
                        "prefix_group": str(i % 5),
                    },
                }
            )
        )

    async def handler(request):
        i = int(json.loads(request.content)["messages"][0]["content"])
        await asyncio.sleep(0.018 + (i * 23 % 67) / 1000 + (0.075 if i % 13 == 0 else 0))
        if name == "05-errors" and i % 4 == 0:
            return httpx.Response(429, text="simulated rate limit")
        return httpx.Response(200, stream=MockStream(i, name != "03-no-usage"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        runner = MvpRunner(
            OpenAIChatAdapter(client),
            RuntimeTarget(
                "http://mock",
                "Demo-Chat-8B",
                RequestProfile(output=OutputPlan((128, 256), (0.7, 0.3))),
            ),
            root / name,
            max_in_flight=32,
            run_metadata={"simulated": True},
            thresholds=SlaThresholds(ttft_ms=100, min_goodput_ratio=0.85),
            capture=CaptureConfig(sample="minimal" if name == "02-minimal" else "full"),
            window=MeasurementWindow(4400, 800, 800) if window else None,
        )
        await runner.run(items, run_id=name)
    if name == "01-invalid":
        path = root / name / "events.jsonl"
        data = path.read_bytes()
        path.write_bytes(data.replace(b"sample", b"edited", 1))


async def main(root):
    for name in ["01-invalid", "02-minimal", "03-no-usage", "04-normal", "05-errors", "06-window"]:
        await demo(root, name, 240 if name == "06-window" else 16)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else "results/viewer-demo")))
