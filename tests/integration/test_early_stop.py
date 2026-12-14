"""Interrupt slow local streams without losing sealed results or charging a real API."""

import asyncio
import json
import signal
import sys
import threading
import time
from hashlib import sha256

import httpx
import pytest
import yaml

from coco_benchmark.cli.main import main
from coco_benchmark.config.steady import prepare, presets
from coco_benchmark.metrics.live import LiveMetrics
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.steady import build_waves, execute
from coco_benchmark.ui.report import report_data
from coco_benchmark.ui.studio import Studio


def config(**load):
    raw = presets()["smoke"]
    raw.update(auth={"disabled": True}, load={"concurrency": 2, "total_requests": 8, **load})
    return raw


def reply():
    return httpx.Response(
        200,
        text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        'data: {"usage":{"prompt_tokens":512,"completion_tokens":32,'
        '"prompt_tokens_details":{"cached_tokens":384}}}\n\n',
    )


class SlowStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"incomplete"}}]}\n\n'
        await asyncio.sleep(10)
        raise AssertionError("stream was not cancelled")


def test_studio_stop_keeps_out_of_order_completions(tmp_path, monkeypatch):
    app = Studio(tmp_path, [])
    with pytest.raises(ValueError):
        app.post("/stop", {})
    preview = app.post("/preview", config(force_max=True))

    async def mocked(exp, specs, key, *, live):
        # Keep the very first warmup open even while the second slot refills.
        first = specs[0].payload
        slow = threading.Event()
        count = 0
        lock = threading.Lock()

        async def respond(request):
            nonlocal count
            with lock:
                count += 1
                n = count
            if (
                json.loads(request.content)["messages"][-1]["content"]
                == first.messages[-1].content[0].value
            ):
                slow.set()
            else:
                assert slow.wait(2)
                if n <= 4:
                    return reply()
            return httpx.Response(200, stream=SlowStream())

        return await execute(exp, specs, key, live=live, transport=httpx.MockTransport(respond))

    monkeypatch.setattr("coco_benchmark.ui.studio.execute", mocked)
    job = app.post("/execute", {"ticket": preview["ticket"]})
    handle = {"job_id": job["job_id"]}
    try:
        with pytest.raises(ValueError):
            app.post("/stop", {"job_id": "stale"})
        for _ in range(300):
            state = app.status()
            if state["firsts"] == 5 or state["state"] != "running":
                break
            time.sleep(0.01)
        assert state["done"] == 3 and state["active"] == 2 and state["firsts"] == 5
    finally:
        app.post("/stop", handle)
    assert app.post("/stop", handle)["stopping"]
    for _ in range(300):
        state = app.post("/status", {})
        if state["state"] != "running":
            break
        time.sleep(0.01)
    assert state["state"] == "finished" and state["index"] == 0
    assert state["done"] == state["firsts"] == state["usage"] == 3
    assert state["active"] == state["failed"] == 0 and state["started"] == 5
    assert state["elapsed"] == app.status()["elapsed"]
    path = app.paths[0]
    assert inspect_run(path)["status"] == "verified"
    report = report_data(path)
    assert len(report["rows"]) == 3 and report["rows"][0]["id"] == "w000-lane001"
    trace = report["trace"]
    assert trace["early_stop"] == {
        "planned": 8,
        "started": 5,
        "completed": 3,
        "cancelled": 2,
        "not_started": 3,
    }
    assert trace["decision"] == "unknown" and trace["sla"]["steady"]["observed"] == 2
    assert trace["sla"]["steady"]["warmup_ok"] is None
    assert trace["throughput"]["output_tokens"] == 96
    assert trace["throughput"]["output_tps"] == pytest.approx(96 / state["elapsed"])
    assert trace["sla"]["ttft_samples"] == 3
    follow = Studio(tmp_path, [], follow_run=path.name)
    assert follow.status()["done"] == 3 and follow.status()["failed"] == 0
    with pytest.raises(ValueError):
        follow.post("/stop", {"job_id": path.name})
    receipt = path / "receipt.json"
    doc = json.loads(receipt.read_bytes())
    doc["metadata"]["early_stop"]["cancelled"] = 0
    receipt.write_text(json.dumps(doc))
    (path / "receipt.sha256").write_text(sha256(receipt.read_bytes()).hexdigest())
    assert inspect_run(path)["status"] == "invalid"


@pytest.mark.parametrize("schedule", ["steady", "poisson", "waves", "continuous"])
def test_interrupt_waiting_or_warming_up(tmp_path, schedule):
    paced = schedule in ("steady", "poisson")
    exp = prepare(
        config(schedule=schedule, **({"requests_per_second": 0.001} if paced else {})), tmp_path
    )
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    live = LiveMetrics(exp.plan)

    async def respond(request):
        if paced:
            return httpx.Response(429, text="busy")
        return httpx.Response(200, stream=SlowStream())

    async def run():
        task = asyncio.create_task(
            execute(exp, specs, None, transport=httpx.MockTransport(respond), live=live)
        )
        for _ in range(200):
            s = live.snapshot()
            if s["done"] == 1 if paced else s["firsts"] == 2:
                break
            await asyncio.sleep(0.01)
        live.request_stop()
        return await asyncio.wait_for(task, 2)

    result = asyncio.run(run())
    trace = report_data(exp.output / result["run_id"])["trace"]
    assert trace["request_counts"] == {"total": int(paced), "successful": 0, "failed": int(paced)}
    assert trace["early_stop"]["cancelled"] == (0 if paced else 2)
    assert trace["early_stop"]["not_started"] == (7 if paced else 6)
    assert trace["decision"] == ("fail" if paced else "unknown")
    assert trace["sla"]["steady"]["cache"] == "unknown"
    assert live.snapshot()["firsts"] == 0


def test_cli_interrupt_before_first_send(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(config()))
    monkeypatch.setattr(
        sys, "argv", ["coco-benchmark", "steady", "--config", str(path), "--execute"]
    )
    previous = signal.getsignal(signal.SIGINT)

    async def interrupted(exp, specs, key, *, live):
        signal.raise_signal(signal.SIGINT)
        return await execute(
            exp,
            specs,
            key,
            live=live,
            transport=httpx.MockTransport(lambda _: pytest.fail("unexpected call")),
        )

    monkeypatch.setattr("coco_benchmark.steady.execute", interrupted)
    assert main() == 130
    assert signal.getsignal(signal.SIGINT) == previous
    captured = capsys.readouterr()
    assert "部分报告已核验" in captured.err and "未发出 8" in captured.err
    assert '"cancelled": 0' in captured.out


def test_completion_after_stop_does_not_change_totals(tmp_path):
    exp = prepare(config(concurrency=1), tmp_path)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    live = LiveMetrics(exp.plan)

    def reply_while_stopping(request):
        live.request_stop()
        return reply()

    result = asyncio.run(
        execute(exp, specs, None, live=live, transport=httpx.MockTransport(reply_while_stopping))
    )
    assert result["early_stop"]["cancelled"] == 1
    assert live.snapshot()["done"] == live.snapshot()["firsts"] == 0
    assert result["decision"] == "unknown"
