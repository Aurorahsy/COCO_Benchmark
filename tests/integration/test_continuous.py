"""Exercise slot refill with real lane threads and a controlled local transport."""

import asyncio
import json
import sys
import threading
from hashlib import sha256

import httpx
import pytest
import yaml

from coco_benchmark.cli.main import main
from coco_benchmark.config.steady import prepare, presets
from coco_benchmark.metrics.live import LiveMetrics
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.metrics.steady import SteadyPlan
from coco_benchmark.steady import build_waves, execute
from coco_benchmark.ui.report import report_data
from coco_benchmark.ui.studio import Studio
from coco_benchmark.workload.synthetic.lengths import lcp


def reply():
    return httpx.Response(
        200,
        text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        'data: {"usage":{"prompt_tokens":512,"completion_tokens":32,'
        '"prompt_tokens_details":{"cached_tokens":384}}}\n\n',
    )


def run_local(tmp_path, load, respond):
    raw = presets()["smoke"]
    raw.update(load=load, auth={"disabled": True})
    exp = prepare(raw, tmp_path)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    metrics = LiveMetrics(exp.plan)
    result = asyncio.run(
        execute(exp, specs, None, transport=httpx.MockTransport(respond), live=metrics)
    )
    path = exp.output / result["run_id"]
    assert inspect_run(path)["status"] == "verified"
    rows = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    return path, sorted(rows, key=lambda r: r["plan_index"]), metrics.snapshot()


def test_ten_slots_refill_before_two_slow_warmups_end(tmp_path):
    # Hold two warmups until the entire queue has been dispatched. A barrier
    # scheduler or fixed request quotas per thread would deadlock here.
    first = threading.Barrier(10, timeout=5)
    replacements = threading.Barrier(8, timeout=5)
    final = threading.Event()
    lock = threading.Lock()
    count = active = 0
    at_refill = []
    prompts = []
    tokenizer = prepare(presets()["smoke"]).tokenizer

    def respond(request):
        nonlocal count, active
        prompt = tokenizer.token_ids(json.loads(request.content)["messages"], ())
        with lock:
            prompts.append(prompt)
            count += 1
            active += 1
            n = count
            if n == 18:
                at_refill.append(active)
            if n == 40:
                final.set()
        if n <= 10:
            first.wait()
            if n <= 2:
                assert final.wait(5)
        elif n <= 18:
            replacements.wait()
        with lock:
            active -= 1
        return reply()

    path, rows, live = run_local(tmp_path, {"concurrency": 10, "total_requests": 40}, respond)
    assert at_refill == [10] and count == 40 and active == 0
    assert live["started"] == live["done"] == 40 and live["warmup_done"] == 10
    assert live["peak"] == 10 and live["active"] == 0
    assert live["schedule"] == "continuous"
    assert len({row["request_id"] for row in rows}) == 40
    assert max(r["attempt_started_ns"] for r in rows) <= max(r["terminal_ns"] for r in rows[:10])
    for i, prompt in enumerate(prompts):
        assert len(prompt) == 512 and all(lcp(prompt, prev) == 384 for prev in prompts[:i])
    report = report_data(path)["trace"]
    assert report["cache_target"]["schedule"] == "continuous"
    assert report["sla"]["steady"]["observed"] == 30
    assert report["throughput"]["peak_in_flight"] == 10


@pytest.mark.parametrize("schedule", ["steady", "poisson"])
def test_paced_arrivals_and_templates(tmp_path, schedule, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco-benchmark",
            "steady",
            "smoke",
            "--schedule",
            schedule,
            "--rps",
            "50",
            "--seed",
            "10",
            "--save-template",
            "paced",
        ],
    )
    assert main() == 0
    studio = Studio(tmp_path, [])
    raw = studio.post("/options", {})["presets"]["paced"]
    preview = studio.post("/preview", raw)
    load = yaml.safe_load(preview["yaml"])["load"]
    assert load["schedule"] == schedule and load["requests_per_second"] == 50
    plan = SteadyPlan(**load)
    offsets = plan.arrivals_ms()
    assert offsets == plan.arrivals_ms()
    if schedule == "poisson":
        assert offsets != SteadyPlan(**{**load, "seed": 11}).arrivals_ms()
    else:
        assert offsets == list(range(0, 160, 20))
    path, rows, live = run_local(tmp_path, load, lambda request: reply())
    assert live["peak"] <= plan.concurrency
    assert [r["arrival_offset_ms"] - rows[0]["arrival_offset_ms"] for r in rows] == offsets
    assert all(r["attempt_started_ns"] >= r["planned_ns"] for r in rows)
    assert report_data(path)["trace"]["cache_target"]["schedule"] == schedule
    receipt = path / "receipt.json"
    doc = json.loads(receipt.read_bytes())
    doc["input_contract"]["replay"]["steady"]["requests_per_second"] = 100
    receipt.write_text(json.dumps(doc))
    (path / "receipt.sha256").write_text(sha256(receipt.read_bytes()).hexdigest())
    assert inspect_run(path)["status"] == "invalid"


def test_legacy_wave_receipt(tmp_path):
    path, rows, _ = run_local(tmp_path, {"schedule": "waves"}, lambda request: reply())
    for i in range(2, len(rows), 2):
        assert min(r["attempt_started_ns"] for r in rows[i : i + 2]) >= max(
            r["terminal_ns"] for r in rows[i - 2 : i]
        )
    receipt = path / "receipt.json"
    doc = json.loads(receipt.read_bytes())
    for key in ("schedule", "requests_per_second", "seed"):
        del doc["input_contract"]["replay"]["steady"][key]
    receipt.write_text(json.dumps(doc))
    (path / "receipt.sha256").write_text(sha256(receipt.read_bytes()).hexdigest())
    assert inspect_run(path)["status"] == "verified"
    assert report_data(path)["trace"]["cache_target"]["schedule"] == "waves"


@pytest.mark.parametrize(
    "fields",
    [
        {"schedule": "unknown"},
        {"schedule": "poisson"},
        {"schedule": "steady", "requests_per_second": 0},
        {"schedule": "poisson", "requests_per_second": float("inf")},
        {"requests_per_second": 2},
        {"seed": True},
    ],
)
def test_invalid_schedule(fields):
    with pytest.raises(ValueError):
        SteadyPlan(**fields)
