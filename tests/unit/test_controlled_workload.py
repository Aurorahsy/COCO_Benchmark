import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from coco_benchmark.cli.main import main
from coco_benchmark.workload import load_dataset_bundle
from coco_benchmark.workload.synthetic import build_protocol_dataset, load_build_config
from coco_benchmark.workload.synthetic.quotas import plan_images

CONFIG = Path(__file__).resolve().parents[2] / "config"


def test_single_build_and_validate_cli(tmp_path, monkeypatch, capsys):
    config = CONFIG / "single.example.yaml"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco-benchmark",
            "build-dataset",
            "openai-chat",
            "--dataset-id",
            "qa",
            "--config",
            str(config),
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["requests"] == 100
    bundle = load_dataset_bundle(tmp_path, "qa", "openai-chat")
    specs = bundle.load_requests()
    assert len({r.chain_id for r in specs}) == len(specs) == 100
    assert all(not r.payload.tools and r.payload.model_ref is None for r in specs)
    assert [r.arrival_offset_ms for r in specs] == list(range(0, 5000, 50))
    assert len({r.payload.messages for r in specs}) == 70
    assert bundle.manifest["duplicate_ratio"] == 0.3
    assert bundle.manifest["tokenization"]["includes_tools"] is False
    rows = (tmp_path / "tokenization.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 100 and all(json.loads(row)["input_tokens"] == 512 for row in rows)
    monkeypatch.setattr(
        sys, "argv", ["coco-benchmark", "validate-workload", str(bundle.requests_path)]
    )
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["chains"] == 100


def test_single_reproducible_independent_timing(tmp_path):
    dataset = load_build_config(CONFIG / "single.example.yaml")["dataset"]
    dataset["shape"]["requests"] = 10
    dataset["input"]["tokens"] = 128

    def build(rate):
        dataset["timing"] = {"mode": "poisson", "requests_per_second": rate}
        build_protocol_dataset(dataset, tmp_path, "openai-chat", "qa")
        return load_dataset_bundle(tmp_path, "qa", "openai-chat").load_requests()

    items = build(1)
    assert items == build(1)
    faster = build(5)
    assert [r.payload for r in items] == [r.payload for r in faster]
    assert items[-1].arrival_offset_ms > faster[-1].arrival_offset_ms


@pytest.mark.parametrize(
    "field, value, error",
    [
        ("input", {"tokens": 1}, "above target"),
        ("reuse", {"duplicate": {"ratio": 0.333}}, "cannot achieve"),
        ("timing", {"mode": "typo"}, "steady or poisson"),
        ("images", {}, "plan-images"),
    ],
)
def test_infeasible_single_does_not_publish(tmp_path, field, value, error):
    dataset = load_build_config(CONFIG / "single.example.yaml")["dataset"]
    dataset[field] = value
    with pytest.raises(ValueError, match=error):
        build_protocol_dataset(dataset, tmp_path, "openai-chat", "qa")
    assert not (tmp_path / "manifest.json").exists()


def test_image_cli(monkeypatch, capsys):
    args = ["coco-benchmark", "plan-images", "--config", str(CONFIG / "images.example.yaml")]
    monkeypatch.setattr(sys, "argv", args)
    assert main() == 0
    info = json.loads(capsys.readouterr().out)
    assert "assignments" not in info
    assert not info["media_verified"]
    assert info["required_unique_images"] == 20
    assert info["image_references"] == 200
    assert info["image_ratio"] == info["group_ratio"] == 0.9
    args.append("--include-assignments")
    assert main() == 0
    groups = json.loads(capsys.readouterr().out)["assignments"]
    assert Counter(map(len, groups)) == {1: 40, 2: 30, 3: 20, 4: 10}
    assert len(set(map(tuple, groups))) == 10
    assert all(len(g) == len(set(g)) for g in groups)
    assert Counter(i for g in groups for i in g) == {i: 10 for i in range(20)}


def test_image_partial_coverage_and_invalid_quotas():
    dataset = load_build_config(CONFIG / "images.example.yaml")["dataset"]
    dataset["shape"]["requests"] = 200
    dataset["images"]["request_ratio"] = 0.5
    plan = plan_images(dataset)
    assert plan == plan_images(dataset)
    assert plan["assignments"].count(()) == 100
    dataset["images"]["count_weights"] = {1: 0.01, 2: 0.99}
    with pytest.raises(ValueError, match="bucket with 1 images"):
        plan_images(dataset)


def test_unimplemented_options_do_not_silently_change_experiment(tmp_path):
    config = load_build_config(CONFIG / "images.example.yaml")
    config["dataset"]["images"]["visual_tokens"] = 512
    with pytest.raises(ValueError, match="plan-images supports only"):
        plan_images(config)
    with pytest.raises(ValueError, match="poisson only"):
        build_protocol_dataset({"timing": {"mode": "constant"}}, tmp_path, "openai-chat", "bad")
