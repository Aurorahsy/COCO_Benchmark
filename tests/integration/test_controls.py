"""Optional controls tested against deterministic local transports."""

import asyncio
import json
import sys

import httpx
import pytest

from coco_benchmark.cli.main import main
from coco_benchmark.config.steady import prepare, presets
from coco_benchmark.config.templates import portable
from coco_benchmark.steady import build_waves, execute
from coco_benchmark.ui.report import report_data
from coco_benchmark.ui.studio import Studio


def reply(text="actual response", cached=384):
    usage = {
        "prompt_tokens": 512,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": cached},
    }
    return httpx.Response(
        200,
        text="data: "
        + json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]})
        + "\n\ndata: "
        + json.dumps({"usage": usage})
        + "\n\n",
    )


async def overlapping_reply(req, cached=384):
    await asyncio.sleep(0.02)
    return reply(cached=cached)


def local(path, raw, respond):
    exp = prepare(raw, path)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    result = asyncio.run(execute(exp, specs, None, transport=httpx.MockTransport(respond)))
    view = report_data(exp.output / result["run_id"])
    assert view["status"] == "verified"
    return result, view


def test_sla_cli_and_data(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = '{"q":{"text":"A"},"parts":["B"]}\n'
    (tmp_path / "items.jsonl").write_text(data)
    (tmp_path / "limits.yaml").write_text("ttft_ms: 333\ntpot_ms: 50")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco-benchmark",
            "steady",
            "smoke",
            "--sla",
            "limits.yaml",
            "--ttft-ms",
            "250",
            "--dataset",
            "items.jsonl",
            "--fields",
            "q.text,parts.0",
        ],
    )
    assert main() == 0
    preview, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert (
        preview["text_rows"] == 1
        and preview["sla"]["ttft_ms"] == 250
        and preview["sla"]["tpot_ms"] == 50
    )
    app = Studio(tmp_path, [])
    for fmt, text, fields in [
        ("jsonl", data, ["q.text", "parts.0"]),
        ("csv", "col,other\nA,B", ["col", "other"]),
        ("json", '[{"text":"A B"}]', ["text"]),
    ]:
        assert app.post("/dataset", {"format": fmt, "text": text, "fields": fields}) == {
            "texts": ["A B"]
        }
    with pytest.raises(ValueError):
        app.post("/dataset", {"format": "json", "text": "[{}]", "fields": ["missing"]})
    raw = presets()["smoke"]
    for empty in (None, {}, {"ttft_ms": None}):
        assert prepare({**raw, "sla": empty}).controls.sla.ttft_ms == 2000
    for extra in [
        {"sla": {"tpot_ms": False}},
        {"sla": {"min_goodput_ratio": 2}},
        {"search": [2, 1]},
        {"dataset": {"path": "file"}},
        {"cache_retries": 6},
    ]:
        with pytest.raises(ValueError):
            portable({**raw, **extra})
    raw.update(sla={"ttft_p90_ms": 0.0000001, "min_goodput_ratio": 0.5})
    result, view = local(tmp_path, raw, lambda _: reply())
    assert (
        result["decision"] == "fail"
        and view["trace"]["sla"]["window_checks"]["ttft_p90_ms"] == "fail"
    )


@pytest.mark.parametrize("schedule", ["continuous", "waves", "poisson"])
def test_sessions(tmp_path, schedule):
    raw = presets()["smoke"]
    raw.update(texts=["a", "b", "c", "d", "e", "f"])
    raw["load"].update(session_turns=3, think_ms=2, schedule=schedule)
    if schedule == "poisson":
        raw["load"]["requests_per_second"] = 200
    calls = []

    def respond(request):
        messages = json.loads(request.content)["messages"]
        calls.append(messages)
        suffix = messages[-1]["content"][-1]
        if len(messages) > 1:
            assert messages[-2]["role"] == "assistant"
            assert messages[-2]["content"] == "reply " + chr(ord(suffix) - 2)
        return reply("reply " + suffix)

    result, view = local(tmp_path, raw, respond)
    assert sorted(len(x) for x in calls) == [1, 1, 1, 1, 3, 3, 5, 5]
    assert result["session"]["continued"] == 4
    assert sum(bool(r["parent"]) for r in view["rows"]) == 4


def test_blocking_does_not_fabricate_requests(tmp_path):
    raw = presets()["smoke"]
    raw["load"].update(session_turns=3, session_limit=512)
    result, view = local(tmp_path, raw, lambda _: reply())
    assert result["session"]["blocked"] == 4 and result["decision"] == "fail"
    assert len(view["rows"]) == 4


def test_search_and_feedback(tmp_path):
    raw = presets()["smoke"]
    raw.update(search=[1, 2], cache_retries=1)

    def respond(request):
        return reply(cached=350 if len(calls) < 4 else 384)

    calls = []

    def send(req):
        response = respond(req)
        calls.append(req)
        return response

    result, _ = local(tmp_path, raw, send)
    trials = result["trials"]
    assert [t["concurrency"] for t in trials[:3]] == [1, 1, 2]
    assert trials[1]["prefix_offset"] == 0.05
    assert trials[-1]["confirmation"] and result["best"]["confirmed_qps"] > 0
    assert len(calls) <= prepare(raw).preview()["budget"]["max_requests"]
    assert list((tmp_path / "results").glob("series-*.json"))


def test_client_only_ignores_legacy_metrics(tmp_path):
    raw = presets()["smoke"]
    raw["metrics"] = {"endpoint": "http://observed.invalid/metrics", "model": "A"}
    assert "metrics" not in portable(raw)
    calls = []

    def respond(req):
        calls.append((req.method, req.url.host))
        return reply()

    result, view = local(tmp_path, raw, respond)
    assert calls == [("POST", "api.siliconflow.cn")] * 8
    assert "server_concurrency" not in result and "server" not in view["trace"]
    assert result["client_sla"] == view["trace"]["client_sla"] == "pass"


def test_client_sla_and_optional_cache_gate(tmp_path):
    raw = presets()["smoke"]
    raw.update(search={"max_step": 2, "max_concurrency": 4})
    result, view = local(tmp_path, raw, lambda req: overlapping_reply(req, cached=None))
    assert result["best"]["concurrency"] == 4
    assert result["cache"] == result["joint_decision"] == "unknown"
    assert result["decision"] == view["trace"]["client_sla"] == view["trace"]["decision"] == "pass"
    raw["search"]["require_cache"] = True
    strict, _ = local(tmp_path, raw, lambda req: overlapping_reply(req, cached=None))
    assert strict["best"] is None and strict["capacity"]["status"] == "inconclusive"
    raw["search"]["require_cache"] = False
    raw["sla"] = {"ttft_ms": 1e-7}
    failed, view = local(tmp_path, raw, lambda req: overlapping_reply(req, cached=None))
    assert failed["best"] is None and failed["capacity"]["status"] == "no_pass"
    assert (
        failed["client_sla"] == view["trace"]["client_sla"] == view["trace"]["decision"] == "fail"
    )


def test_more_than_128_requests_in_flight(tmp_path):
    from threading import Event, Lock, get_ident

    raw = presets()["smoke"]
    raw["load"].update(concurrency=160, rounds=1, input_tokens=128)
    lock, release = Lock(), Event()
    threads = []

    async def send(req):
        with lock:
            threads.append(get_ident())
            if len(threads) == 160:
                release.set()
        async with asyncio.timeout(6):
            while not release.is_set():
                await asyncio.sleep(0.005)
        return reply()

    result, view = local(tmp_path, raw, send)
    assert len(threads) == 320 and len(set(threads)) < 160
    assert result["peak_in_flight"] == view["trace"]["throughput"]["peak_in_flight"] == 160
    assert result["failed"] == 0


def test_large_search_and_four_digit_request_ids():
    raw = presets()["smoke"]
    raw["load"] = {"concurrency": 256, "total_requests": 1026, "input_tokens": 128}
    raw["search"] = {"max_step": 256, "max_concurrency": None}
    assert prepare(portable(raw)).preview()["budget"]["max_concurrency"] == 1025
    raw["search"]["max_concurrency"] = 512
    assert prepare(portable(raw)).preview()["budget"]["max_concurrency"] == 512
    raw["load"]["concurrency"] = 1024
    raw.pop("search")
    exp = prepare(raw)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    assert [r.request_id for r in specs] == [exp.plan.request_id(i) for i in range(1026)]


def test_spawn_queue_cancel_and_finish(tmp_path):
    import os
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Event, Thread

    wait = Event()

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            wait.wait(10)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(reply().content)

    with ThreadingHTTPServer(("127.0.0.1", 0), Fake) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        app = Studio(tmp_path, [], isolated=True)
        raw = presets()["smoke"]
        raw.update(endpoint=f"http://127.0.0.1:{server.server_port}", auth={"disabled": True})

        def start():
            preview = app.post("/preview", raw)
            return app.post("/execute", {"ticket": preview["ticket"], "queue": True})

        try:
            one, two, three = start(), start(), start()
            assert one["state"] == "running" and two["position"] == 1 and three["position"] == 2
            app.post("/cancel", {"job_id": three["job_id"]})
            assert len(app.status()["queue"]) == 1
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and not app.status()["started"]:
                time.sleep(0.05)
            first = app.status()
            assert first["pid"] and first["pid"] != os.getpid() and first["started"]
            edit = {
                "job_id": one["job_id"],
                "trial": first["trial"],
                "revision": first["revision"],
                "concurrency": 3,
                "sla": {"tpot_ms": 20},
            }
            with pytest.raises(ValueError):
                app.post("/adjust", {**edit, "job_id": two["job_id"]})
            ack = app.post("/adjust", edit)
            assert ack["revision"] == 1 and ack["concurrency"] == 3 and ack["sla"]["tpot_ms"] == 20
            assert "error" in app.post("/adjust", edit)
            app.post("/stop", {"job_id": one["job_id"]})
            while time.monotonic() < deadline and app.status()["job_id"] == one["job_id"]:
                time.sleep(0.05)
            wait.set()
            while time.monotonic() < deadline and app.status()["state"] == "running":
                time.sleep(0.05)
            state = app.status()
            assert state["state"] == "finished" and state["pid"] != first["pid"]
            assert state["job_id"] == two["job_id"] and not state["queue"]
            assert len(app.paths) == 2
            assert report_data(app.paths[0])["trace"]["early_stop"]["completed"] == 0
            assert report_data(app.paths[0])["trace"]["adjustments"][0]["concurrency"] == 3
            assert "adjustments" not in report_data(app.paths[1])["trace"]
            assert report_data(app.paths[1])["status"] == "verified"
        finally:
            wait.set()
            server.shutdown()


def test_optional_sla_replaces_file_and_search_previews_first_level(tmp_path, monkeypatch, capsys):
    import yaml

    raw = presets()["smoke"]
    raw["sla"] = {"ttft_ms": 17}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(raw))
    (tmp_path / "empty.yaml").write_text("sla:\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco-benchmark",
            "steady",
            "--config",
            "plan.yaml",
            "--sla",
            "empty.yaml",
            "--search",
            "1,2,4",
            "--total-requests",
            "24",
            "--cache-retries",
            "1",
        ],
    )
    assert main() == 0
    preview, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert preview["sla"]["ttft_ms"] == 2000
    assert preview["plan"]["concurrency"] == 1
    assert preview["budget"] == {"levels": [1, 2, 4], "max_runs": 7, "max_requests": 168}


def test_parent_failure_and_stop_search(tmp_path):
    raw = presets()["smoke"]
    raw.update(search=[1, 2, 4], cache_retries=2)
    raw["load"].update(session_turns=3)
    result, view = local(tmp_path, raw, lambda _: httpx.Response(503))
    assert result["session"]["reasons"] == {"parent_unavailable": 2}
    assert result["failed"] == len(view["rows"]) == 2
    assert len(result["trials"]) == 1 and result["best"] is None


def test_search_without_cache_evidence(tmp_path):
    raw = presets()["smoke"]
    raw.update(search=[1, 2, 4], cache_retries=1)
    result, _ = local(tmp_path, raw, lambda _: reply(cached=None))
    assert len(result["trials"]) == 1
    assert result["decision"] == "unknown" and result["best"] is None


def test_incomplete_confirmation_has_no_winner(tmp_path):
    raw = presets()["smoke"]
    raw.update(search=[1, 2])
    calls = []

    def mock(req):
        calls.append(req)
        return reply(cached=384 if len(calls) <= 4 else 50)

    result, _ = local(tmp_path, raw, mock)
    assert [t["concurrency"] for t in result["trials"]] == [1, 2, 1]
    assert result["best"] is None and result["decision"] == "fail"


def test_dataset_multiline_stays_one_measurement(tmp_path):
    app = Studio(tmp_path, [])
    assert app.post(
        "/dataset", {"text": 'question\n"one\ntwo"\n', "format": "csv", "fields": ["question"]}
    ) == {"texts": ["one two"]}


def test_staged_sessions_and_think_time(tmp_path):
    raw = presets()["smoke"]
    raw["load"].update(session_turns=3, stages=[50, 75, 100], think_ms=110)
    raw["load"].pop("rounds")
    raw["load"].update(total_requests=9)
    calls = []

    def respond(request):
        messages = json.loads(request.content)["messages"]
        calls.append(len(messages))
        return reply()

    result, view = local(tmp_path, raw, respond)
    assert result["session"]["continued"] == 4
    assert sorted(calls) == [1] * 5 + [3] * 2 + [5] * 2
    assert len(view["rows"]) == 9
    assert result["healthy"]


def test_live_session_does_not_run_model_tools(tmp_path):
    raw = presets()["smoke"]
    raw.update(context={"auto": True})
    raw["load"].update(session_turns=3)

    def respond(req):
        call = {
            "index": 0,
            "id": "next",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        }
        data = {
            "choices": [
                {"delta": {"content": "text", "tool_calls": [call]}, "finish_reason": "tool_calls"}
            ]
        }
        return httpx.Response(200, text="data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n")

    result, view = local(tmp_path, raw, respond)
    assert result["session"]["reasons"] == {"parent_unavailable": 4}
    assert len(view["rows"]) == 4


def test_adaptive_verified_trials_and_report(tmp_path):
    raw = presets()["smoke"]
    raw.update(search={"max_step": 2, "max_concurrency": 4})
    result, view = local(tmp_path, raw, overlapping_reply)
    assert result["capacity"]["status"] == "ceiling"
    assert [r["concurrency"] for r in result["trials"]] == [2, 4, 4]
    assert result["best"]["confirmed_output_tps"] == view["trace"]["throughput"]["output_tps"]
    assert view["trace"]["adaptive_search"]["confirmation"]
    assert view["trace"]["adaptive_search"]["highest_pass"] == 4
    raw["sla"] = {"ttft_ms": 1e-7, "ttft_p90_ms": 1e-7}
    failed, _ = local(tmp_path, raw, overlapping_reply)
    assert failed["capacity"]["status"] == "no_pass"
    assert failed["trials"][-1]["concurrency"] == 1
    assert failed["trials"][-1]["violations"].keys() == {"ttft_ms", "ttft_p90_ms"}


@pytest.mark.parametrize("schedule", ["continuous", "steady", "waves"])
def test_adjust_active_slots_and_recheck_final_sla(tmp_path, schedule):
    from threading import Event, Lock

    from coco_benchmark.metrics.live import LiveMetrics

    raw = presets()["smoke"]
    raw["load"].update(schedule=schedule, rounds=6)
    if schedule == "steady":
        raw["load"]["requests_per_second"] = 1000
    exp = prepare(raw, tmp_path)
    live = LiveMetrics(exp.plan)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    lock = Lock()
    held = Event()
    targets = []
    running = 0

    def send(req):
        nonlocal running
        with lock:
            running += 1
            targets.append(running)
            idx = len(targets)
        if 3 <= idx <= 6:
            assert held.wait(5)
        with lock:
            running -= 1
        return reply()

    async def drive():
        run = asyncio.create_task(
            execute(exp, specs, None, transport=httpx.MockTransport(send), live=live)
        )

        async def wait_for(n):
            async with asyncio.timeout(5):
                while len(targets) < n:
                    await asyncio.sleep(0.005)

        try:
            await wait_for(4)
            update = {"trial": 1, "revision": 0, "concurrency": 4}
            with pytest.raises(ValueError):
                live.adjust({**update, "concurrency": exp.plan.total + 1})
            live.adjust(update)
            if schedule == "waves":
                held.set()
            else:
                await wait_for(6)
                assert targets[5] == 4
                with pytest.raises(ValueError):
                    live.adjust(update)
            live.adjust(
                {"trial": 1, "revision": 1, "concurrency": 1, "sla": {"ttft_ms": 0.0000001}}
            )
        finally:
            held.set()
        return await run

    result = asyncio.run(drive())
    assert len(targets) == exp.plan.total
    assert max(targets[6:]) == 1
    assert result["sla"] == "fail"
    assert live.snapshot()["client_checks"] == {
        "passed": 0,
        "failed": 12,
        "unknown": 0,
        "measured": 12,
    }
    trace = report_data(exp.output / result["run_id"])["trace"]
    assert len(trace["adjustments"]) == 2
    assert trace["adjustments"][1]["sla_changes"]["ttft_ms"] == [2000, 0.0000001]
    assert trace["sla"]["goodput_requests"] == 0


def test_adaptive_restarts_after_manual_edit(tmp_path):
    import threading

    from coco_benchmark.metrics.live import LiveMetrics

    raw = presets()["smoke"]
    raw.update(search={"max_step": 2, "max_concurrency": 4})
    exp = prepare(raw, tmp_path)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    live = LiveMetrics(exp.plan)
    calls = []
    lock = threading.Lock()

    async def send(req):
        with lock:
            calls.append(1)
            if len(calls) == 1:
                live.adjust({"trial": 1, "revision": 0, "concurrency": 3, "sla": {"ttft_ms": 3000}})
        return await overlapping_reply(req)

    result = asyncio.run(execute(exp, specs, None, transport=httpx.MockTransport(send), live=live))
    assert [t["concurrency"] for t in result["trials"]][:2] == [2, 3]
    assert result["trials"][0]["adjusted"]
    assert len(calls) <= exp.preview()["budget"]["max_requests"]
    assert result["best"] is None and result["capacity"]["status"] == "budget"
    assert (
        report_data(exp.output / result["run_id"])["trace"]["sla"]["thresholds"]["ttft_ms"] == 3000
    )


def test_cli_controls_apply_only_changed_file(tmp_path):
    from coco_benchmark.metrics.live import LiveMetrics
    from coco_benchmark.steady import watch_controls

    exp = prepare(presets()["smoke"], tmp_path)
    live = LiveMetrics(exp.plan)
    live.activate(exp.controls.sla, 8)
    path = tmp_path / "control.yaml"
    path.write_text("concurrency: 4\nsla: {tpot_ms: 20}")

    async def read():
        watcher = asyncio.create_task(watch_controls(live, path))
        try:
            async with asyncio.timeout(3):
                while not live.changes:
                    await asyncio.sleep(0.01)
                path.write_text("concurrency: 1\nsla: {tpot_ms: null}")
                while len(live.changes) < 2:
                    await asyncio.sleep(0.01)
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

    asyncio.run(read())
    assert live.changes[0]["concurrency"] == 4 and live.changes[0]["sla"]["tpot_ms"] == 20
    assert live.target == 1 and live.limits["tpot_ms"] == 200
