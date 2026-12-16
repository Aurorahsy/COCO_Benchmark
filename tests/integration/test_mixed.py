"""Mixed steady plans, including independent warmup and interrupted runs."""

import asyncio
import json
import sys
import threading
from hashlib import sha256

import httpx
import pytest

from coco_benchmark.cli.main import main
from coco_benchmark.config.steady import prepare, presets
from coco_benchmark.config.templates import portable
from coco_benchmark.metrics.live import LiveMetrics
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.metrics.steady import SteadyPlan
from coco_benchmark.steady import build_waves, execute
from coco_benchmark.ui.report import report_data
from coco_benchmark.ui.studio import Studio
from coco_benchmark.workload.synthetic.lengths import lcp


def test_mixed_preview_and_template(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = Studio(tmp_path, [])
    raw = presets()["mixed"]
    estimate = app.post("/distribution", raw["load"])
    preview = app.post("/preview", raw)
    assert all(preview[k] == v for k, v in estimate.items())
    assert preview["input_total"] == 99840 and preview["output_limit"] == 10080
    assert [b["measured"] for b in preview["distribution"]] == [70, 30]
    assert [b["warmup"] for b in preview["distribution"]] == [1, 1]
    assert app.post("/import", {"yaml": preview["yaml"]}) == portable(raw)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco-benchmark",
            "steady",
            "smoke",
            "--total-requests",
            "102",
            "--bucket",
            "512:0.7:128",
            "--bucket",
            "2048:0.3:32",
            "--save-template",
            "team",
        ],
    )
    assert main() == 0
    team = presets()["team"]
    assert team["load"] == raw["load"]
    for override, expected in [("--max-output-tokens", 64), ("--input-tokens", 512)]:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "coco-benchmark",
                "steady",
                "team",
                override,
                str(expected),
                "--save-template",
                "test" + str(expected),
            ],
        )
        assert main() == 0
        plan = prepare(presets()["test" + str(expected)]).plan
        assert set(plan.caps if expected == 64 else plan.lengths) == {expected}


def test_quotas_and_context():
    raw = presets()["mixed"]
    raw["context"] = presets()["tools"]["context"]
    raw["load"]["total_requests"] = 7
    exp = prepare(raw)
    assert [b["measured"] for b in exp.plan.distribution()["distribution"]] == [4, 1]
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    assert exp.preview(specs)["context_delta_tokens"][0] > 0
    assert [int(r.workload_tags["target_tokens"]) for r in specs] == list(exp.plan.lengths)
    raw["load"]["buckets"][0]["input_tokens"] = 16
    exp = prepare(raw)
    with pytest.raises(ValueError):
        build_waves(exp.plan, exp.tokenizer, exp.context)


@pytest.mark.parametrize(
    "change",
    [
        {"weight": 0.3},
        {"weight": 0.0},
        {"input_tokens": 2048},
        {"input_tokens": True},
        {"max_output_tokens": None},
        {"max_output_tokens": -1},
    ],
)
def test_invalid_bucket(change):
    raw = presets()["mixed"]
    raw["load"]["buckets"][0].update(change)
    with pytest.raises(ValueError):
        portable(raw)


def test_invalid_load():
    raw = presets()["mixed"]
    for change in ({"input_tokens": 512}, {"max_output_tokens": 32}, {"total_requests": 3}):
        with pytest.raises(ValueError):
            SteadyPlan.from_load({**raw["load"], **change})
    del raw["load"]["buckets"][0]["max_output_tokens"]
    with pytest.raises(ValueError):
        portable(raw)


def run_mixed(tmp_path, schedule, *, interrupt=False, uniform=False, mismatch=False):
    raw = presets()["mixed"]
    load = raw["load"]
    load.update(schedule=schedule, total_requests=12, force_max=True)
    if uniform:
        for bucket in load["buckets"]:
            del bucket["max_output_tokens"]
        load["max_output_tokens"] = 64
    if schedule in ("steady", "poisson"):
        load["requests_per_second"] = 500
    if schedule == "waves":
        load["concurrency"] = 1
    exp = prepare(raw, tmp_path)
    plan = exp.plan
    assert (
        plan.lengths
        == SteadyPlan.from_load({**presets()["mixed"]["load"], "total_requests": 12}).lengths
    )
    specs = build_waves(plan, exp.tokenizer, exp.context)
    indices = {spec.payload.messages[-1].content[0].value: i for i, spec in enumerate(specs)}
    live = LiveMetrics(plan)
    short_ready = threading.Event()
    anchors = {}
    for i, spec in enumerate(specs):
        ids = exp.tokenizer.token_ids(
            [{"role": "user", "content": spec.payload.messages[-1].content[0].value}], ()
        )
        length = plan.lengths[i]
        assert len(ids) == length
        if length in anchors:
            assert lcp(ids, anchors[length]) == plan.prefix(length)
        anchors[length] = ids

    async def respond(req):
        body = json.loads(req.content)
        i = indices[body["messages"][-1]["content"]]
        n = plan.lengths[i]
        cap = 64 if uniform else (128 if n == 512 else 32)
        assert body["max_tokens"] == cap and body["ignore_eos"]
        if schedule == "continuous":
            if i == 1:
                assert short_ready.wait(3)
            elif i >= plan.warmup and n == 512:
                short_ready.set()
        if interrupt and live.snapshot()["done"] >= 4:
            live.request_stop()
            await asyncio.sleep(3)
        usage = {
            "prompt_tokens": n,
            "completion_tokens": cap - int(mismatch and i == 2),
            "prompt_tokens_details": {"cached_tokens": plan.prefix(n)},
        }
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            + "data: "
            + json.dumps({"usage": usage})
            + "\n\n",
        )

    result = asyncio.run(
        execute(exp, specs, None, transport=httpx.MockTransport(respond), live=live)
    )
    path = exp.output / result["run_id"]
    assert inspect_run(path)["status"] == "verified"
    assert report_data(path)["trace"]["sla"]["steady"]["buckets"] == result["buckets"]
    assert live.snapshot()["warmup_done"] == 2
    return result, path


@pytest.mark.parametrize("schedule", ["continuous", "waves", "poisson", "steady"])
def test_mixed_schedules(tmp_path, schedule):
    result, _ = run_mixed(tmp_path, schedule, uniform=schedule == "poisson")
    assert result["forced_output"] == result["cache"] == "pass"
    assert [b["hits"] for b in result["buckets"]] == [7, 3]
    assert all(b["ttft_p90_ms"] is not None for b in result["buckets"])


def test_partial_and_tampering(tmp_path):
    result, path = run_mixed(tmp_path, "continuous", interrupt=True)
    assert sum(b["completed"] for b in result["buckets"]) == result["early_stop"]["completed"] - 2
    assert result["decision"] != "pass"
    receipt = path / "receipt.json"
    doc = json.loads(receipt.read_bytes())
    doc["input_contract"]["replay"]["steady"]["buckets"][0]["max_output_tokens"] = 65
    receipt.write_text(json.dumps(doc))
    (path / "receipt.sha256").write_text(sha256(receipt.read_bytes()).hexdigest())
    assert inspect_run(path)["status"] == "invalid"


def test_forced_output_per_bucket(tmp_path):
    result, _ = run_mixed(tmp_path, "continuous", mismatch=True)
    assert result["forced_output"] == result["decision"] == "fail"
    assert sum(b["output_mismatch"] for b in result["buckets"]) == 1
