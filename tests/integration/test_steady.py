import asyncio
import json
import sys
import threading
import time
from hashlib import sha256
from types import SimpleNamespace

import httpx
import pytest
import yaml

from coco_benchmark.cli.main import main
from coco_benchmark.config.steady import aliases, prepare, presets, save_alias
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.steady import build_waves, execute
from coco_benchmark.ui.report import report_data
from coco_benchmark.ui.studio import Studio, handle_post
from coco_benchmark.workload.synthetic.lengths import lcp
from coco_benchmark.workload.tokenization import HuggingFaceTokenizer


def test_presets_search_yaml(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["coco-benchmark", *args])
        assert main() == 0
        return capsys.readouterr().out

    assert "silicon" in run("presets", "硅基")
    assert "tools" in run("presets", "JSON")
    run("presets", "smoke", "--save", "demo.yaml")
    assert '"shared": 384' in run("steady", "--config", "demo.yaml")
    assert not (tmp_path / "results").exists()
    raw = yaml.safe_load((tmp_path / "demo.yaml").read_text("utf-8"))
    raw.update(auth={"file": "key.txt"}, output_dir="out")
    exp = prepare(raw, tmp_path)
    assert exp.auth["file"] == tmp_path / "key.txt"
    assert exp.output == tmp_path / "out"
    with pytest.raises(ValueError):
        prepare({**raw, "api_key": "forbidden"})


def test_studio_preview_alias_and_ticket(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = Studio(tmp_path, [])
    app.post("/alias", {"name": "中文模型", "repo": "team/model"})
    assert aliases()["中文模型"] == "https://huggingface.co/team/model"
    with pytest.raises(ValueError):
        save_alias("中文模型", "other/model")
    with pytest.raises(ValueError):
        save_alias("k", "https://hub.example/a/b?key=unsafe")
    raw = presets()["smoke"]
    data = {k: raw[k] for k in ("model", "endpoint", "load", "tokenizer")}
    with pytest.raises(ValueError):
        app.post("/preview", {**data, "tokenizer": {"path": "/tmp"}})
    saved = app.post("/preview", data)
    assert saved["total"] == 8 and "ticket" not in saved["yaml"]
    assert prepare(yaml.safe_load(saved["yaml"])).preview() == prepare(raw).preview()
    with pytest.raises(ValueError):
        app.post("/execute", {"ticket": "invalid"})

    async def fake(exp, specs, key, *, live):
        assert len(specs) == 8 and key == "fake"
        return {"run_id": "abc", "decision": "unknown"}

    monkeypatch.setattr("coco_benchmark.ui.studio.execute", fake)
    args = {"ticket": saved["ticket"], "key": "fake"}
    assert app.post("/execute", args)["state"] == "running"
    for _ in range(100):
        if app.post("/status", {})["state"] == "finished":
            break
        time.sleep(0.01)
    assert app.post("/status", {})["index"] == 0
    with pytest.raises(ValueError):
        app.post("/execute", args)
    errors = []
    handler = SimpleNamespace(
        server=SimpleNamespace(server_port=1234),
        headers={"Host": "127.0.0.1:1234", "Origin": "https://outside.invalid"},
        send_error=errors.append,
    )
    handle_post(handler, app)
    assert errors == [403]


def test_repo_selection_and_cache(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.chdir(tmp_path)
    save_alias("saved", "https://huggingface.co/team/model")

    def download(**kwargs):
        assert kwargs["endpoint"] == "https://mirror.example"
        assert kwargs["token"] is False and kwargs["repo_id"] == "team/model"
        assert kwargs["cache_dir"] == tmp_path / "custom"
        assert "tokenizer.json" in kwargs["allow_patterns"]
        assert "*.safetensors" not in kwargs["allow_patterns"]
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", download)
    monkeypatch.setattr(
        "coco_benchmark.config.steady.HuggingFaceTokenizer", lambda path, **kwargs: path
    )
    raw = {
        "model": "demo",
        "tokenizer": {
            "alias": "saved",
            "endpoint": "https://mirror.example",
            "cache_dir": "custom",
        },
    }
    assert prepare(raw, tmp_path).tokenizer == str(tmp_path)
    raw["tokenizer"] = {"path": "local"}
    assert prepare(raw, tmp_path).tokenizer == str(tmp_path / "local")


@pytest.mark.parametrize(
    ("rates", "decision"),
    [([75, 75, 73, 77], "pass"), ([50, 100, 75, 75], "fail"), ([75, 75, None, 75], "unknown")],
)
def test_thread_barriers_cache_and_tools(tmp_path, rates, decision):
    raw = presets()["tools"]
    raw["tokenizer"] = {"simple": True}
    raw["load"].update(rounds=2, input_tokens=512, schedule="waves")
    exp = prepare(raw, tmp_path)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    ids = []
    threads = set()
    barrier = threading.Barrier(2, timeout=4)
    received = []

    def respond(request):
        assert request.headers["authorization"] == "Bearer test-secret"
        assert str(request.url) == "https://api.siliconflow.cn/v1/chat/completions"
        body = json.loads(request.content)
        messages = body["messages"]
        assert messages[2]["tool_call_id"] == "call_01"
        fn = messages[1]["tool_calls"][0]["function"]
        assert json.loads(fn["arguments"]) == {"team": "operations"}
        assert body["tools"][0]["function"]["name"] == "lookup"
        tokens = exp.tokenizer.token_ids(messages, body["tools"])
        assert len(tokens) == 512
        ids.append(tokens)
        threads.add(threading.get_ident())
        received.append(body)
        index = len(received) - 1
        barrier.wait()
        cached = 0 if index < 2 else rates[index - 2]
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 9,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        delta = {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call2",
                    "function": {"name": "lookup", "arguments": '{"team":"ops"}'},
                }
            ]
        }
        parts = [{"choices": [{"delta": delta, "finish_reason": "tool_calls"}]}, {"usage": usage}]
        return httpx.Response(200, text="".join("data: " + json.dumps(p) + "\n\n" for p in parts))

    result = asyncio.run(execute(exp, specs, "test-secret", transport=httpx.MockTransport(respond)))
    assert result["decision"] == decision and result["sla"] == "pass"
    assert len(threads) == 2 and len(ids) == 6
    for i in range(2, 6):
        assert max(lcp(ids[i], other) for other in ids[:i]) == 384
    path = exp.output / result["run_id"]
    assert all(b"test-secret" not in p.read_bytes() for p in path.iterdir())
    report = report_data(path)
    assert report["trace"]["sla"]["steady"]["decision"] == decision
    assert all(r["output"] == 9 and r["calls"] == 1 for r in report["rows"])
    receipt = path / "receipt.json"
    doc = json.loads(receipt.read_bytes())
    doc["sla"]["steady"]["waves"][0]["hits"] = 99
    receipt.write_text(json.dumps(doc))
    (path / "receipt.sha256").write_text(sha256(receipt.read_bytes()).hexdigest())
    assert inspect_run(path)["status"] == "invalid"


def test_ignoring_tool_json_is_rejected():
    raw = presets()["tools"]["context"]
    tok = object.__new__(HuggingFaceTokenizer)
    tok._checked_layouts = set()

    def render(messages, tools, **kw):
        return (
            str(tools)
            + str([m.get("content") for m in messages])
            + messages[1]["tool_calls"][0]["function"]["name"]
        )

    tok._tokenizer = SimpleNamespace(apply_chat_template=render)
    with pytest.raises(ValueError, match="ignores tool arguments"):
        tok.token_ids(raw["history"], raw["tools"])
