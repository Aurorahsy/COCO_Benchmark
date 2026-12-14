import asyncio
import io
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from coco_benchmark.cli.main import main
from coco_benchmark.domain.run import MeasurementWindow
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.telemetry.pipeline import CaptureConfig
from coco_benchmark.ui.report import directories, report_data, timeline
from coco_benchmark.ui.server import serve, view
from coco_benchmark.workload.sources.jsonl import parse_request_spec


async def capture(path, mode="full"):
    def respond(request):
        if json.loads(request.content)["messages"][0]["content"] == "second":
            return httpx.Response(429, text="private-diagnostic")
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"content":"private-output"},"finish_reason":"stop"}]}\n\n'
                'data: {"usage":{"prompt_tokens":12,"completion_tokens":1}}\n\n'
            ),
        )

    specs = [
        parse_request_spec(
            {
                "request_id": name,
                "chain_id": "case",
                "messages": [{"role": "user", "content": name}],
                "workload_tags": {
                    "prefix_group": "3",
                    "target_tokens": "512",
                    "other": "private-tag",
                },
            }
        )
        for name in ("first", "second")
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        runner = MvpRunner(
            OpenAIChatAdapter(client, "private-key"),
            RuntimeTarget("http://private-host", "</script>"),
            path,
            window=MeasurementWindow(5),
            capture=CaptureConfig(sample=mode),
        )
        await runner.run(specs, run_id="example")


def test_viewer_matches_cli_and_projects_only_metadata(tmp_path):
    asyncio.run(capture(tmp_path))
    ui = report_data(tmp_path)
    cli = inspect_run(tmp_path)["report"]
    assert ui["status"] == "verified"
    assert ui["window"]["decision"] == "fail"
    assert ui["window"]["throughput"] == cli["measurement"]["throughput"]
    assert ui["trace"]["sla"] == cli["sla"]
    assert ui["window"]["start"] == 0 and ui["window"]["end"] == 5
    assert [r["decision"] for r in ui["rows"]] == ["pass", "error"]
    assert ui["rows"][1]["group"] == "3"
    events = timeline(tmp_path, "first:1")
    assert list(events) == ["first:1"]
    assert events["first:1"][0] == [0, "attempt_started", 0]
    assert events["first:1"][-1][1] == "stream_closed"
    assert "private-" not in json.dumps([ui, events])


def test_export_partial_invalid_and_html_safety(tmp_path, monkeypatch):
    partial = tmp_path / "partial"
    bad = tmp_path / "bad"
    asyncio.run(capture(partial, "minimal"))
    asyncio.run(capture(bad))
    (bad / "events.jsonl").write_text("{}", encoding="utf-8")
    assert set(directories(tmp_path)) == {partial, bad}
    assert report_data(partial)["status"] == "partial"
    assert "rows" not in report_data(bad)
    target = tmp_path / "report.html"
    monkeypatch.setattr(
        sys, "argv", ["coco-benchmark", "ui", str(tmp_path), "--export", str(target)]
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: pytest.fail("network client"))
    assert main() == 0
    page = target.read_text(encoding="utf-8")
    assert "private-" not in page
    assert page.count("</script>") == 2
    embedded = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
    assert {r["status"] for r in embedded} == {"partial", "invalid"}
    assert "/*SCRIPT*/" not in page and "/*STYLE*/" not in page
    with pytest.raises(FileExistsError):
        view(tmp_path, 0, target)


def test_reject_unrelated_files_and_links(tmp_path):
    with pytest.raises(ValueError, match="no saved"):
        directories(tmp_path)
    with pytest.raises(ValueError, match="port"):
        view(tmp_path, 65536, None)
    (tmp_path / "events.jsonl").symlink_to(tmp_path / "receipt.json")
    with pytest.raises(ValueError, match="symbolic"):
        report_data(tmp_path)


def test_http_routes_read_only_and_local(tmp_path, monkeypatch):
    asyncio.run(capture(tmp_path))

    # Exercise the real HTTP request parser without binding a port in CI.
    def server(address, handler):
        assert address[0] == "127.0.0.1"
        return SimpleNamespace(server_port=address[1], handler=handler)

    monkeypatch.setattr("coco_benchmark.ui.server.ThreadingHTTPServer", server)
    app = serve(tmp_path, 8100)

    def get(route, host="127.0.0.1:8100"):
        request = f"GET {route} HTTP/1.0\r\nHost: {host}\r\n\r\n".encode()
        response = io.BytesIO()
        sock = SimpleNamespace(makefile=lambda *a: io.BytesIO(request), sendall=response.write)
        app.handler(sock, ("127.0.0.1", 12345), app)
        return response.getvalue().split(b"\r\n\r\n", 1)

    assert b"text/html" in get("/")[0]
    assert json.loads(get("/runs")[1]) == [tmp_path.name]
    assert json.loads(get("/run/0")[1])["status"] == "verified"
    assert json.loads(get("/run/0/events/1")[1])[-1][1] == "attempt_error"
    assert b"403" in get("/runs", "outside.example")[0]
    assert b"404" in get("/../receipt.json")[0]
    assert b"404" in get("/run/1")[0]
