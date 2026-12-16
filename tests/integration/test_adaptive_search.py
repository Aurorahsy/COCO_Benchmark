"""Find the last passing concurrency, independently of throughput ranking."""

import asyncio
import json
import sys
from dataclasses import replace

import pytest

import coco_benchmark.steady as runner
from coco_benchmark.cli.main import main
from coco_benchmark.config.controls import AdaptiveSearch
from coco_benchmark.config.steady import prepare, presets
from coco_benchmark.config.templates import portable
from coco_benchmark.metrics.steady import evaluate_waves
from coco_benchmark.metrics.summary import RequestMetricSummary
from coco_benchmark.metrics.window import Observation


def config():
    raw = presets()["smoke"]
    raw["load"].update(concurrency=16, rounds=1)
    raw.update(search={"max_step": 16, "max_concurrency": 64}, sla={"tpot_ms": 20, "ttft_ms": 200})
    return raw


def simulate(tmp_path, monkeypatch, cutoff=31, mode="normal"):
    raw = config()
    if mode in ("cache", "missing"):
        raw["search"]["require_cache"] = True
    exp = prepare(raw, tmp_path)
    exp.output.mkdir()
    monkeypatch.setattr(runner, "build_waves", lambda *_: [])
    levels = []

    async def trial(exp, specs, key, *, transport, live, search_info):
        plan = exp.plan
        n = plan.concurrency
        repeated = n in levels
        levels.append(n)
        tpot = 19 if n <= cutoff else 21
        sample = RequestMetricSummary(
            request_id="",
            attempt_id="1",
            success=True,
            e2e_ms=300,
            ttft_ms=200,
            tpot_ms=tpot,
            output_granularity="chunk",
            inter_output_count=1,
            inter_output_p50_ms=tpot,
            inter_output_p95_ms=tpot,
            inter_output_p99_ms=tpot,
            max_inter_output_ms=tpot,
            input_tokens=512,
            output_tokens=3,
            cached_input_tokens=384,
            finish_reason="stop",
            error_category=None,
            error_message=None,
        )
        rows = []
        for i in range(plan.total):
            start = (i // n) * 1000000000
            item = replace(sample, request_id=plan.request_id(i))
            if mode == "ttft" and n > 25 and i == plan.warmup:
                item = replace(item, ttft_ms=201)
            if mode == "confirm_fail" and repeated:
                item = replace(item, tpot_ms=21)
            if mode == "missing" and n == 32:
                item = replace(item, cached_input_tokens=None)
            if mode == "cache" and n == 32:
                item = replace(item, cached_input_tokens=0)
            rows.append(Observation(item, start, start, start + 300000000))
        report = evaluate_waves(rows, plan, exp.controls.sla)
        if mode == "stop" and n == 32:
            live.request_stop()
        return dict(
            report,
            run_id=str(len(levels)),
            healthy=not (mode == "client" and n == 32),
            peak_in_flight=n - int(mode == "underfilled" and n == 32),
            failed=0,
            stable=True,
            goodput_qps=100 - n,
            successful_qps=110 - n,
            output_tps=5 * n + int(repeated),
        )

    monkeypatch.setattr(runner, "_trial", trial)
    result = asyncio.run(runner.execute(exp, [], None))
    summary = json.loads(next(exp.output.glob("series-*.json")).read_text())
    assert result["capacity"] == summary["capacity"] and result["best"] == summary["best"]
    assert len(levels) <= exp.preview()["budget"]["max_runs"]
    return levels, result


def test_tpot_20ms_chooses_31_over_32_despite_lower_goodput(tmp_path, monkeypatch):
    levels, result = simulate(tmp_path, monkeypatch)
    assert levels == [16, 32, 24, 28, 30, 31, 31]
    assert result["capacity"]["lowest_fail"] == 32
    assert result["capacity"]["status"] == "boundary"
    assert result["best"]["concurrency"] == 31
    assert result["best"]["confirmed_output_tps"] == 156
    assert result["best"]["confirmed_qps"] == 69
    assert result["trials"][-1]["confirmation"]


def test_earliest_constraint_wins_even_for_one_slow_request(tmp_path, monkeypatch):
    _, result = simulate(tmp_path, monkeypatch, mode="ttft")
    assert result["best"]["concurrency"] == 25
    assert result["capacity"]["lowest_fail"] == 26


@pytest.mark.parametrize(
    "cutoff,status,best", [(0, "no_pass", None), (5, "boundary", 5), (64, "ceiling", 64)]
)
def test_start_too_high_and_ceiling(tmp_path, monkeypatch, cutoff, status, best):
    levels, result = simulate(tmp_path, monkeypatch, cutoff)
    assert result["capacity"]["status"] == status
    assert (result["best"] or {}).get("concurrency") == best
    assert min(levels) >= 1 and max(levels) <= 64


@pytest.mark.parametrize(
    "mode,status",
    [
        ("stop", "stopped"),
        ("missing", "inconclusive"),
        ("cache", "inconclusive"),
        ("client", "inconclusive"),
        ("underfilled", "underfilled"),
        ("confirm_fail", "unconfirmed"),
    ],
)
def test_invalid_round_does_not_establish_boundary(tmp_path, monkeypatch, mode, status):
    levels, result = simulate(tmp_path, monkeypatch, mode=mode)
    assert result["capacity"]["status"] == status
    assert result["best"] is None
    if mode != "confirm_fail":
        assert levels == [16, 32] and result["capacity"]["lowest_fail"] is None


@pytest.mark.parametrize("step", [1, 3, 7, 16, 128])
def test_search_covers_every_integer_within_preview_budget(step):
    plan = prepare(config()).plan
    search = AdaptiveSearch(16, step, 1, 64)
    budget = search.bounds(plan, 2)
    for target in range(65):
        passed = failed = None
        seen = set()
        while (n := search.probe(passed, failed)) is not None:
            assert n not in seen and 1 <= n <= 64
            seen.add(n)
            if n <= target:
                passed = n
            else:
                failed = n
        assert (passed or 0) == target
        assert (failed or 65) == target + 1
        assert len(seen) * 3 + bool(target) <= budget["max_runs"]
        assert 6 * sum(seen) + 2 * target <= budget["max_requests"]


def test_cli_and_yaml_budget(monkeypatch, capsys):
    raw = config()
    raw["load"].pop("rounds")
    raw["load"]["total_requests"] = 100
    assert prepare(portable(raw)).preview()["budget"]["max_requests"] == 900
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco-benchmark",
            "steady",
            "smoke",
            "--concurrency",
            "16",
            "--total-requests",
            "100",
            "--max-step",
            "16",
            "--max-concurrency",
            "64",
            "--tpot-ms",
            "20",
        ],
    )
    assert main() == 0
    preview, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert preview["budget"] == prepare(raw).preview()["budget"]
    assert preview["sla"]["tpot_ms"] == 20
    for invalid in (0, True, 1.5, -1):
        with pytest.raises(ValueError):
            portable({**raw, "search": {"max_step": invalid}})
    raw["load"]["total_requests"] = 40
    with pytest.raises(ValueError):
        prepare(raw)
    raw["search"].pop("max_concurrency")
    assert prepare(raw).preview()["budget"]["max_concurrency"] == 39
