"""Composable text, growth, timing, budgets and tool context in one steady run."""

import asyncio
import json
import sys
from collections import Counter

import httpx
import pytest

from coco_benchmark.cli.main import main
from coco_benchmark.config.steady import prepare, presets
from coco_benchmark.config.templates import portable
from coco_benchmark.domain.chat import history_messages
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.steady import build_waves, execute
from coco_benchmark.ui.report import report_data
from coco_benchmark.ui.studio import Studio
from coco_benchmark.workload.synthetic.lengths import lcp


def scenario():
    raw = presets()["mixed"]
    raw["load"].update(
        stages=[50, 75, 100], schedule="poisson", requests_per_second=200, total_requests=26
    )
    raw.update(context={"auto": True, "grow": True}, texts=["请总结", "比较结果", "列出差异"])
    return raw


def test_staged_web_cli_roundtrip(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    app = Studio(tmp_path, [])
    raw = scenario()
    estimate = app.post("/distribution", raw["load"])
    preview = app.post("/preview", raw)
    assert preview["warmup"] == 6 and preview["total"] == 26
    assert preview["text_rows"] == 3
    assert preview["history_call_range"] == [1, 3]
    assert [r["history_calls"] for r in preview["distribution"]] == [1, 1, 2, 2, 3, 3]
    assert preview["input_total"] == estimate["input_total"] == 20224
    assert preview["output_limit"] == estimate["output_limit"] == 2464
    assert app.post("/import", {"yaml": preview["yaml"]}) == portable(raw)
    app.post("/template", {"name": "mine", "config": raw})
    assert presets()["mine"]["texts"] == raw["texts"]
    assert presets()["mine"]["context"] == raw["context"]
    (tmp_path / "input.txt").write_text("\n".join(raw["texts"]), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco-benchmark",
            "steady",
            "mixed",
            "--texts-file",
            "input.txt",
            "--stages",
            "50,75,100",
            "--auto-tools",
            "--grow-tools",
            "--schedule",
            "poisson",
            "--rps",
            "200",
            "--total-requests",
            "26",
        ],
    )
    assert main() == 0
    info, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert info["distribution"] == preview["distribution"]
    assert info["plan"] == preview["plan"]
    assert "请总结" not in str(info)
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("schedule", ["waves", "continuous", "steady", "poisson"])
def test_composed_execution(tmp_path, schedule):
    raw = scenario()
    raw["load"]["schedule"] = schedule
    if schedule in ("waves", "continuous"):
        del raw["load"]["requests_per_second"]
    exp = prepare(raw, tmp_path)
    plan = exp.plan
    specs = build_waves(plan, exp.tokenizer, exp.context)
    assert plan.assignments == prepare(scenario()).plan.assignments
    assert Counter(n for n, _ in plan.assignments[plan.warmup :]) == {512: 14, 2048: 6}
    assert [t for _, t in plan.assignments[plan.warmup :]] == sorted(
        t for _, t in plan.assignments[plan.warmup :]
    )
    indices = {s.payload.messages[-1].content[0].value: i for i, s in enumerate(specs)}
    assert len(indices) == 26
    prompts = {}

    def respond(req):
        body = json.loads(req.content)
        msgs = body["messages"]
        content = msgs[-1]["content"]
        i = indices[content]
        maximum, stage = plan.assignments[i]
        step = plan.steps.index(stage) + 1
        history = history_messages(msgs[:-1])
        ids = [c["id"] for m in history for c in m.get("tool_calls", ())]
        assert len(set(ids)) == len(ids) == step
        assert body["tools"][0]["function"]["name"] == "lookup"
        assert body["max_tokens"] == (128 if maximum == 512 else 32)
        results = [json.loads(m["content"]) for m in history if m["role"] == "tool"]
        assert [x["value"] for x in results] == list(range(1, step + 1))
        if maximum == 2048:
            assert len(results[-1]["records"]) > 100
        if i >= plan.warmup:
            assert content.endswith(raw["texts"][(i - plan.warmup) % 3])
        tokens = exp.tokenizer.token_ids(msgs, body["tools"])
        assert len(tokens) == plan.lengths[i]
        prompts[i] = tokens
        usage = {
            "prompt_tokens": len(tokens),
            "completion_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": plan.prefix(len(tokens))},
        }
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            + "data: "
            + json.dumps({"usage": usage})
            + "\n\n",
        )

    result = asyncio.run(execute(exp, specs, None, transport=httpx.MockTransport(respond)))
    assert result["cache"] == "pass" and result["observed"] == 20
    assert len(prompts) == 26
    for i in range(plan.warmup, plan.total):
        anchor = plan.assignments.index(plan.assignments[i])
        assert lcp(prompts[i], prompts[anchor]) == plan.prefix(plan.lengths[i])
    path = exp.output / result["run_id"]
    assert inspect_run(path)["status"] == "verified"
    view = report_data(path)
    assert "比较结果" not in str(view)
    assert {r["stage"] for r in view["rows"]} == {"50", "75", "100"}
    assert sum(r["text_row"] is not None for r in view["rows"]) == 20
    assert [b["completed"] for b in result["buckets"]] == [5, 2, 5, 2, 4, 2]


def test_manual_history_and_colliding_stage_lengths(tmp_path):
    raw = scenario()
    raw["load"]["buckets"][0]["input_tokens"] = 1024
    raw["load"]["stages"] = [50, 100]
    raw["context"] = {**presets()["tools"]["context"], "grow": True}
    raw["context"]["history"].insert(0, {"role": "system", "content": "Keep this once"})
    exp = prepare(raw, tmp_path)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    assert exp.plan.lengths[1:3] == (1024, 1024)
    assert exp.plan.caps[1:3] == (32, 128)
    first, second = specs[1:3]
    assert first.workload_tags["prefix_group"] != second.workload_tags["prefix_group"]
    assert first.workload_tags["history_calls"] == "1"
    assert second.workload_tags["history_calls"] == "2"
    assert sum(m.role.value == "system" for m in second.payload.messages) == 1
    calls = [c for m in second.payload.messages for c in m.tool_calls]
    assert [c["id"] for c in calls] == [
        m.tool_call_id for m in second.payload.messages if m.tool_call_id
    ]
    assert all(json.loads(c["function"]["arguments"]) == {"team": "operations"} for c in calls)
    assert raw["context"]["history"][2]["tool_calls"][0]["id"] == "call_01"


def test_fixed_or_no_history_remains_independent():
    raw = scenario()
    del raw["load"]["buckets"]
    raw["load"]["input_tokens"] = 1024
    for context, expected in [({}, 0), ({"auto": True}, 1), ({"auto": True, "grow": True}, 3)]:
        exp = prepare({**raw, "context": context})
        specs = build_waves(exp.plan, exp.tokenizer, exp.context)
        assert int(specs[-1].workload_tags["history_calls"]) == expected
        assert exp.plan.lengths[-1] == 1024


@pytest.mark.parametrize(
    "stages", [[50], [100, 50], [50, 50, 100], [0, 100], [50.5, 100], [True, 100], [30, 80]]
)
def test_invalid_stages(stages):
    raw = scenario()
    raw["load"]["stages"] = stages
    with pytest.raises(ValueError):
        portable(raw)


def test_reject_incomplete_or_oversized_inputs():
    raw = scenario()
    for extra in (
        {"texts": []},
        {"texts": ["question"] * 21},
        {"context": {"grow": True}},
        {"context": {"auto": True, "history": [{}]}},
    ):
        with pytest.raises(ValueError):
            portable({**raw, **extra})
    raw["texts"] = ["never truncate this " * 1024]
    exp = prepare(raw)
    with pytest.raises(ValueError, match="文本第 1 行"):
        build_waves(exp.plan, exp.tokenizer, exp.context)
    with pytest.raises(ValueError):
        prepare({**raw, "load": {"input_tokens": 2048}})
