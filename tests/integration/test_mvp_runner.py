import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from coco_benchmark.cli.main import _run, build_parser
from coco_benchmark.cli.table import render_run_summary
from coco_benchmark.domain.request import RequestProfile
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.workload.sources import JsonlWorkloadSource
from coco_benchmark.workload.sources.jsonl import parse_request_spec
from coco_benchmark.workload.synthetic import build_protocol_dataset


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
    table = render_run_summary(receipt, str(output))
    assert "Chunk gap" in table and "ITL" not in table
    assert "Completed QPS / QPM" in table and "p90" in table
    for section in table.split("\n\n"):
        assert len({len(line) for line in section.splitlines()}) == 1


@pytest.mark.asyncio
async def test_queue_delay_is_included_in_dispatch_lag(tmp_path):
    spec = parse_request_spec(
        {"request_id": "one", "chain_id": "x", "messages": [{"role": "user", "content": "hi"}]}
    )

    async def handler(request):
        await asyncio.sleep(0.02)
        return httpx.Response(200, content=b"")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        runner = MvpRunner(
            OpenAIChatAdapter(client), RuntimeTarget("http://test", "m"), tmp_path, max_in_flight=1
        )
        result = await runner.run([spec, replace(spec, request_id="two")])
    assert result.failed_requests == 2
    rows = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert rows[1]["dispatch_lag_ms"] >= rows[1]["queue_wait_ms"] > 0
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["throughput"]["peak_in_flight"] == 1
    assert receipt["client_self_check"]["max_dispatch_lag_ms"] == rows[1]["dispatch_lag_ms"]


@pytest.mark.asyncio
async def test_cli_sla_failure_and_json_receipt(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "data"
    build_protocol_dataset(
        {
            "shape": {"mode": "single", "requests": 2},
            "timing": {"mode": "steady", "requests_per_second": 100},
        },
        dataset,
        "openai-chat",
        "qa",
    )
    original = httpx.AsyncClient

    async def handler(request):
        assert "tools" not in json.loads(request.content)
        await asyncio.sleep(0.005)
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                'data: {"usage":{"completion_tokens":3,"prompt_tokens":100}}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)
    )
    args = build_parser().parse_args(
        [
            "run",
            "test",
            "openai-chat",
            "--model",
            "demo",
            "--dataset",
            str(dataset),
            "--dataset-id",
            "qa",
            "--run-id",
            "test",
            "--output-dir",
            str(tmp_path),
            "--output-format",
            "json",
            "--ttft-ms",
            "0.001",
            "--ttft-p90-ms",
            "10000",
            "--min-goodput-ratio",
            "0.90",
            "--min-decode-tps",
            "30",
        ]
    )
    assert await _run(args) == 1
    result = json.loads(capsys.readouterr().out)
    receipt = json.loads((tmp_path / "test" / "receipt.json").read_text(encoding="utf-8"))
    assert result["throughput"] == receipt["throughput"]
    assert result["sla"]["window_checks"] == {"ttft_p90_ms": "pass", "min_goodput_ratio": "fail"}
    assert receipt["input_contract"]["evaluation"]["min_decode_tps"] == 30
    assert result["successful_requests"] == 2 and result["throughput"]["goodput_qps"] == 0
    assert "Run min_goodput_ratio" in render_run_summary(receipt, "output")
