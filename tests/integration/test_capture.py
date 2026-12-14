import asyncio
import json
import threading

import httpx
import pytest

from coco_benchmark.domain.common import content_hash
from coco_benchmark.domain.response import ResponseEventType
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.telemetry.pipeline import BatchPipeline, CaptureConfig, JsonlArtifact
from coco_benchmark.workload.sources.jsonl import parse_request_spec

pytestmark = pytest.mark.asyncio
TARGET = RuntimeTarget("http://test", "demo")
SPEC = parse_request_spec(
    {"request_id": "x", "chain_id": "c", "messages": [{"role": "user", "content": "hi"}]}
)


def reply(request):
    return httpx.Response(
        200, text='data: {"choices":[{"delta":{"content":"你好"},"finish_reason":"stop"}]}\n\n'
    )


@pytest.mark.parametrize("sample", ["minimal", "full"])
async def test_capture_hashes_and_backpressure(tmp_path, sample):
    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        runner = MvpRunner(
            OpenAIChatAdapter(client), TARGET, tmp_path, capture=CaptureConfig(1, 1, sample)
        )
        assert (await runner.run([SPEC])).successful_requests == 1
        with pytest.raises(ValueError, match="receipt"):
            await runner.run([SPEC])
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    stats = receipt["metadata"]["telemetry"]
    assert stats["queue_high_water"] == 1 and stats["blocked_puts"] > 0
    assert stats["blocked_ms"] > 0
    for artifact in receipt["artifacts"]:
        text = (tmp_path / artifact["path"]).read_text(encoding="utf-8")
        assert artifact["content_hash"] == content_hash(text)
        if artifact["kind"] == "events":
            assert ("你好" in text) == (sample == "full")
            assert len(text.splitlines()) == artifact["records"] == stats["batches"]


@pytest.mark.parametrize(
    "missing", [ResponseEventType.CHUNK_RECEIVED, ResponseEventType.STREAM_CLOSED]
)
async def test_incomplete_evidence_invalidates_run(tmp_path, missing):
    class Broken(OpenAIChatAdapter):
        async def execute(self, request, context):
            async for event in super().execute(request, context):
                if event.event_type != missing:
                    yield event

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        with pytest.raises(ValueError, match="gap|terminal"):
            await MvpRunner(Broken(client), TARGET, tmp_path).run([SPEC])
    assert not (tmp_path / "receipt.json").exists()


async def test_worker_failure_unblocks_full_queue(tmp_path, monkeypatch):
    def fail(self, rows):
        raise OSError("disk full")

    monkeypatch.setattr(JsonlArtifact, "write", fail)
    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        runner = MvpRunner(OpenAIChatAdapter(client), TARGET, tmp_path, capture=CaptureConfig(1, 1))
        async with asyncio.timeout(3):
            with pytest.raises(OSError, match="disk full"):
                await runner.run([SPEC])
    assert not (tmp_path / "receipt.json").exists()


async def test_cancel_drains_accepted_events_while_worker_is_blocked():
    gate = threading.Event()
    full = asyncio.Event()
    consumed = []
    stopped = asyncio.Event()

    def consume(batch):
        assert gate.wait(3)
        consumed.extend(batch)
        return []

    pipeline = BatchPipeline(CaptureConfig(1, 1), consume, lambda _: None)

    async def produce():
        try:
            await pipeline.put(1)
            await pipeline.put(2)
            full.set()
            await pipeline.put(3)
        finally:
            stopped.set()

    async with asyncio.timeout(5):
        task = asyncio.create_task(pipeline.run(produce()))
        try:
            await full.wait()
            assert pipeline.queue.full() and not consumed
            task.cancel()
            await stopped.wait()
            assert not task.done()
        finally:
            gate.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert consumed == [1, 2]
