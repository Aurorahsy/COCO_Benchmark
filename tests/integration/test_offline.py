import asyncio
import json
import sys
from dataclasses import replace
from hashlib import sha256

import httpx
import pytest

from coco_benchmark.cli.main import main
from coco_benchmark.cli.table import render_run_summary
from coco_benchmark.domain.common import content_hash
from coco_benchmark.domain.run import MeasurementWindow
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.telemetry.pipeline import CaptureConfig
from coco_benchmark.workload.sources.jsonl import parse_request_spec


async def capture(path, mode="full", window=None):
    async def serve(request):
        await asyncio.sleep(0)
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"content":"测试"},"finish_reason":"stop"}]}\n\n'
                'data: {"usage":{"prompt_tokens":4,"completion_tokens":1}}\n\n'
            ),
        )

    spec = parse_request_spec(
        {"request_id": "r", "chain_id": "c", "messages": [{"role": "user", "content": "hi"}]}
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        runner = MvpRunner(
            OpenAIChatAdapter(client),
            RuntimeTarget("http://test", "demo"),
            path,
            capture=CaptureConfig(3, 2, mode),
            window=window,
        )
        await runner.run([spec, replace(spec, request_id="r2")])
    return json.loads((path / "receipt.json").read_bytes())


def seal(path, receipt):
    data = json.dumps(receipt).encode()
    (path / "receipt.json").write_bytes(data)
    (path / "receipt.sha256").write_text(sha256(data).hexdigest())


@pytest.mark.parametrize("mode,status,code", [("full", "verified", 0), ("minimal", "partial", 3)])
def test_offline_cli_never_connects(tmp_path, mode, status, code, monkeypatch, capsys):
    receipt = asyncio.run(capture(tmp_path, mode, MeasurementWindow(10)))
    assert "Measurement window" in render_run_summary(receipt, str(tmp_path))
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: pytest.fail("offline client created")
    )
    for command in ("verify", "report"):
        monkeypatch.setattr(sys, "argv", ["coco-benchmark", command, str(tmp_path)])
        actual = main()
        result = json.loads(capsys.readouterr().out)
        assert actual == code, result["issues"]
        assert result["status"] == status
        if command == "verify":
            assert "report" not in result
        else:
            assert result["report"]["measurement"] == receipt["measurement"]
            assert result["report"]["sla"] == receipt["sla"]
            assert result["report"]["throughput"] == receipt["throughput"]


def test_recompute_even_if_receipt_resealed(tmp_path):
    receipt = asyncio.run(capture(tmp_path, window=MeasurementWindow(10)))
    receipt["measurement"]["cohort"]["planned"] += 1
    receipt["throughput"]["completed_qps"] += 10
    seal(tmp_path, receipt)
    result = inspect_run(tmp_path)
    assert result["status"] == "invalid"
    assert "receipt.measurement.cohort.planned: mismatch" in result["issues"]
    assert "receipt.throughput.completed_qps: mismatch" in result["issues"]


def test_modified_event_even_if_artifact_rehashed(tmp_path):
    receipt = asyncio.run(capture(tmp_path))
    events = tmp_path / "events.jsonl"
    text = events.read_text(encoding="utf-8").replace('"prompt_tokens": 4', '"prompt_tokens": 9')
    events.write_text(text, encoding="utf-8")
    assert "events.jsonl.content_hash: mismatch" in inspect_run(tmp_path)["issues"]
    receipt["artifacts"][0]["content_hash"] = content_hash(text)
    seal(tmp_path, receipt)
    result = inspect_run(tmp_path)
    assert result["status"] == "invalid"
    assert "requests.jsonl[r:1].input_tokens: mismatch" in result["issues"]


def test_missing_terminal_or_receipt_seal(tmp_path):
    asyncio.run(capture(tmp_path))
    (tmp_path / "receipt.sha256").unlink()
    assert inspect_run(tmp_path)["status"] == "invalid"
    path = tmp_path / "events.jsonl"
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
    result = inspect_run(tmp_path)
    assert "missing terminal" in str(result["issues"])


@pytest.mark.parametrize("values", [(0,), (-1,), (10, -1), (10, 0, -1)])
def test_invalid_durations(values):
    with pytest.raises(ValueError):
        MeasurementWindow(*values)


def test_legacy_trace_has_limited_evidence(tmp_path):
    receipt = asyncio.run(capture(tmp_path))
    assert inspect_run(tmp_path)["status"] == "verified"
    receipt["schema_version"] = "1.0"
    del receipt["measurement"]
    del receipt["input_contract"]["replay"]["measurement_window"]
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    (tmp_path / "receipt.sha256").unlink()
    audit = inspect_run(tmp_path)
    assert audit["status"] == "partial"
    assert audit["report"]["request_counts"]["total"] == 2


def test_cli_measured_cohort_excludes_warmup_error(tmp_path, monkeypatch, capsys):
    from coco_benchmark.workload.synthetic import build_protocol_dataset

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
    replies = iter(
        [
            httpx.Response(503),
            httpx.Response(
                200,
                text=(
                    'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                    'data: {"usage":{"prompt_tokens":4,"completion_tokens":1}}\n\n'
                ),
            ),
        ]
    )
    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(lambda _: next(replies)), **kw),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco-benchmark",
            "run",
            "test",
            "openai-chat",
            "--dataset",
            str(dataset),
            "--dataset-id",
            "qa",
            "--model",
            "demo",
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "sample",
            "--warmup-ms",
            "5",
            "--measure-ms",
            "20",
            "--output-format",
            "json",
        ],
    )
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["failed_requests"] == 1
    assert result["measurement"]["cohort"]["planned"] == 1
    assert result["measurement"]["decision"] == "pass"
    audit = inspect_run(tmp_path / "sample")
    assert audit["status"] == "verified", audit["issues"]
