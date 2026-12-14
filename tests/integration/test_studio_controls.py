import asyncio
import json
import sys
import threading
import time
from uuid import uuid4

import httpx
import pytest
import yaml

from coco_benchmark.cli.main import main
from coco_benchmark.config import profiles
from coco_benchmark.config.steady import prepare, presets
from coco_benchmark.config.templates import import_yaml
from coco_benchmark.metrics.live import LiveMetrics
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.metrics.steady import SteadyPlan
from coco_benchmark.steady import build_waves, execute
from coco_benchmark.ui.studio import Studio


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_templates_and_overrides(tmp_path, monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["coco-benchmark", *args])
        assert main() == 0
        return capsys.readouterr().out

    run(
        "steady",
        "smoke",
        "--total-requests",
        "7",
        "--concurrency",
        "2",
        "--force-max",
        "--max-output-tokens",
        "12",
        "--save-template",
        "短测",
    )
    run("presets", "短测", "--save", "plan.yaml")
    run("presets", "--import", "plan.yaml", "--name", "copy")
    assert "copy" in run("presets", "cop")
    studio = Studio(tmp_path, [])
    raw = studio.post("/options", {})["presets"]["copy"]
    assert raw["load"] == {
        "concurrency": 2,
        "total_requests": 7,
        "schedule": "continuous",
        "max_output_tokens": 12,
        "input_tokens": 512,
        "force_max": True,
        "ratio": 0.75,
        "tolerance": 0.02,
    }
    cfg = studio.post("/import", {"yaml": (tmp_path / "plan.yaml").read_text("utf-8")})
    assert studio.post("/preview", cfg)["total"] == 7
    out = run("steady", "copy", "--no-force-max", "--rounds", "2")
    assert '"total": 6' in out and '"force_max": false' in out
    assert not (tmp_path / "results").exists()
    with pytest.raises(ValueError, match="已存在"):
        studio.post("/template", {"name": "copy", "config": cfg})
    (tmp_path / ".private/templates/damaged.yaml").write_text("broken: [")
    assert "copy" in presets()


@pytest.mark.parametrize(
    "extra",
    [
        {"api_key": "never"},
        {"auth": {"file": "/tmp/private"}},
        {"auth": {"env": "HOME"}},
        {"auth": {"prompt": 1}},
        {"tokenizer": {"path": "/tmp"}},
        {"output_dir": "/tmp"},
        {"endpoint": "https://test.invalid/?key=secret"},
        {"auth": {"profile": "../secret"}},
    ],
)
def test_import_rejects_sensitive_sources(extra):
    with pytest.raises(ValueError):
        import_yaml(yaml.safe_dump({**presets()["smoke"], **extra}))


def test_invalid_load_and_alias():
    with pytest.raises(ValueError, match="引用"):
        import_yaml("a: &v []\nb: *v")
    for fields in [{"total_requests": 2}, {"rounds": 3, "total_requests": 4}, {"force_max": 1}]:
        with pytest.raises(ValueError):
            SteadyPlan(**fields)


class Vault:
    def __init__(self):
        self.items = {}

    def set_password(self, service, uid, value):
        self.items[service, uid] = value

    def get_password(self, service, uid):
        return self.items[service, uid]

    def delete_password(self, service, uid):
        del self.items[service, uid]


def test_vault_and_reconnect(tmp_path, monkeypatch):
    vault = Vault()
    monkeypatch.setattr(profiles, "_backend", lambda: vault)
    app = Studio(tmp_path, [])
    raw = presets()["smoke"]
    secret = "fake-credential-for-test"
    target = {"endpoint": raw["endpoint"]}
    url = profiles.target_url(target)
    assert app.post("/key", {"name": "qa", "target": target, "key": secret}) == {"qa": url}
    raw["auth"] = {"profile": "qa"}
    app.post("/template", {"name": "routine", "config": raw})
    with pytest.raises(ValueError, match="不一致"):
        app.post("/preview", {**raw, "endpoint": "https://different.invalid"})
    with pytest.raises(ValueError):
        profiles.get_key("qa", url + "/other")
    preview = app.post("/preview", raw)
    assert "profile: qa" in preview["yaml"]
    assert secret not in json.dumps([preview, app.post("/options", {})])
    assert all(secret not in p.read_text("utf-8") for p in tmp_path.rglob("*") if p.is_file())
    release = threading.Event()
    calls = []

    async def wait_for_finish(exp, specs, key, *, live):
        calls.append(key)
        assert release.wait(timeout=5)
        return {"run_id": "result", "decision": "pass"}

    monkeypatch.setattr("coco_benchmark.ui.studio.execute", wait_for_finish)
    info = {"ticket": preview["ticket"]}
    job = app.post("/execute", info)
    try:
        for _ in range(3):
            state = app.post("/status", {})
            assert state["job_id"] == job["job_id"] and state["state"] == "running"
            assert state["total"] == 8 and secret not in json.dumps(state)
            assert "routine" in app.post("/options", {})["presets"]
        with pytest.raises(ValueError, match="进行"):
            app.post("/execute", info)
    finally:
        release.set()
    for _ in range(100):
        if app.status()["state"] == "finished":
            break
        time.sleep(0.01)
    assert calls == [secret]
    assert app.status()["index"] == 0
    profiles.remove_key("qa")
    assert not vault.items and not profiles.profiles()
    monkeypatch.setattr(profiles, "_backend", lambda: None)
    with pytest.raises(ValueError, match="凭据库"):
        profiles.save_key("blocked", url, secret)
    assert not profiles.profiles()


@pytest.mark.parametrize(
    ("forced", "tokens", "expected"),
    [(True, 32, "pass"), (True, 8, "fail"), (True, None, "unknown"), (False, 8, "pass")],
)
def test_partial_wave_and_live_metrics(tmp_path, forced, tokens, expected, capsys):
    raw = presets()["smoke"]
    raw["load"].pop("rounds")
    raw["load"].update(total_requests=5, force_max=forced)
    exp = prepare(raw, tmp_path)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    assert [s.request_id[:4] for s in specs] == ["w000", "w000", "w001", "w001", "w002"]
    live = LiveMetrics(exp.plan)
    assert live.snapshot()["ttft_ms"] is None
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        usage = {"prompt_tokens": 512, "prompt_tokens_details": {"cached_tokens": 384}}
        if tokens is not None:
            usage["completion_tokens"] = tokens
        chunks = [
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
            {"usage": usage},
        ]
        return httpx.Response(200, text="".join("data: " + json.dumps(c) + "\n\n" for c in chunks))

    result = asyncio.run(
        execute(exp, specs, None, transport=httpx.MockTransport(respond), live=live)
    )
    assert len(requests) == 5 and all(r.get("ignore_eos", False) is forced for r in requests)
    assert result["decision"] == expected
    assert result["waves"][-1]["size"] == 1
    if forced:
        assert result["forced_output"] == expected
    state = live.snapshot()
    assert state["active"] == 0 and state["done"] == state["firsts"] == 5
    assert state["wave"] == 2 and state["failed"] == 0 and state["completed_qps"] > 0
    assert (state["tpot_ms"] is None) == (tokens is None)
    assert (state["output_tps"] is None) == (tokens is None)
    live.print_progress()
    assert "完成 5/5" in capsys.readouterr().err
    assert inspect_run(exp.output / result["run_id"])["status"] == "verified"
    watch = Studio(exp.output, [], follow_run=result["run_id"])
    for _ in range(2):
        check = watch.status()
        assert check["state"] == "finished" and check["done"] == 5 and check["index"] == 0
        assert check["active"] == 0 and check["ttft_ms"] == pytest.approx(state["ttft_ms"])


def test_follow_partial_and_complete(tmp_path):
    run_id = str(uuid4())
    folder = tmp_path / run_id
    folder.mkdir()
    events = folder / "events.jsonl"
    row = {
        "request_id": "w000-lane000",
        "event_type": "attempt_started",
        "run_id": run_id,
        "client_monotonic_ns": time.perf_counter_ns(),
    }
    events.write_text(json.dumps(row) + "\n" + "{")
    (folder / "requests.jsonl").touch()
    watch = Studio(tmp_path, [], follow_run=run_id)
    assert watch.status()["active"] == 1
    with events.open("a") as f:
        f.write(json.dumps({**row, "event_type": "attempt_error"})[1:] + "\n")
    state = watch.status()
    assert state["active"] == 0 and state["done"] == state["failed"] == 1
    assert watch.status()["done"] == 1
