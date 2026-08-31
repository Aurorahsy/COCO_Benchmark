import json

import httpx
import pytest

from coco_benchmark.domain.request import RequestProfile
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.workload.sources import JsonlWorkloadSource


@pytest.mark.asyncio
async def test_mvp_runner_writes_recomputable_outputs(tmp_path) -> None:
    workload_path = tmp_path / "workload.jsonl"
    workload_path.write_text(
        json.dumps(
            {
                "request_id": "r1",
                "chain_id": "c1",
                "arrival_offset_ms": 0,
                "messages": [{"role": "user", "content": "hello"}],
                "sampling": {"max_output_tokens": 8},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        stream = (
            'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream)

    output = tmp_path / "run"
    progress = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        target = RuntimeTarget(
            "http://test",
            "runtime-model",
            RequestProfile(tool_choice="none"),
        )
        runner = MvpRunner(
            OpenAIChatAdapter(client),
            target,
            output,
            max_in_flight=1,
            progress_callback=lambda *values: progress.append(values),
        )
        result = await runner.run(JsonlWorkloadSource(workload_path).load(), run_id="run-1")

    assert result.successful_requests == 1
    assert (output / "events.jsonl").exists()
    request_record = json.loads((output / "requests.jsonl").read_text(encoding="utf-8"))
    assert request_record["request_id"] == "r1"
    assert request_record["output_granularity"] == "chunk"
    assert request_record["input_tokens"] == 3
    assert request_record["tpot_ms"] is None
    run_record = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run_record["run_id"] == "run-1"
    assert run_record["target"]["model"] == "runtime-model"
    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["run_id"] == "run-1"
    assert receipt["input_contract"]["request_count"] == 1
    assert receipt["error_counts"] == {}
    assert receipt["metadata"]["error_samples"] == []
    assert {artifact["kind"] for artifact in receipt["artifacts"]} == {"events", "requests", "run"}
    assert progress == [(1, 1, 1, 0)]
