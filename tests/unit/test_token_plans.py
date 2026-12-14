from collections import Counter

import pytest

from coco_benchmark.config import load_request_profile
from coco_benchmark.domain.budgets import OutputPlan, budget_status
from coco_benchmark.workload.synthetic.single import build_single
from coco_benchmark.workload.tokenization import SimpleTokenizer, create_tokenizer


def dataset(n, length, reuse=None):
    return {"shape": {"mode": "single", "requests": n}, "input": length, "reuse": reuse or {}}


def test_bucket_rounding_and_reuse_are_independent_of_arrival_rate():
    config = dataset(
        11,
        {"mode": "buckets", "weights": {256: 0.5, 128: 0.5}},
        {"prefix": {"groups": 2, "ratio": 0.5}},
    )
    first, evidence, data = build_single(config, "qa", SimpleTokenizer())
    assert data["target_counts"] == {"128": 6, "256": 5}
    assert data["prefix"]["verified_unique_nonanchors"] == 9
    assert all(t["lcp_tokens"] in (None, t["input_tokens"] // 2) for t in evidence)
    config["timing"] = {"mode": "steady", "requests_per_second": 25}
    second, checks, _ = build_single(config, "qa", SimpleTokenizer())
    assert evidence == checks
    assert [r["body"] for r in first] == [r["body"] for r in second]
    assert first[-1]["arrival_offset_ms"] != second[-1]["arrival_offset_ms"]


@pytest.mark.parametrize("args", [{"start": 128, "step": 64}, {"targets": [128, 192, 256]}])
def test_progressive(args):
    _, evidence, _ = build_single(
        dataset(3, {"mode": "progressive", **args}), "qa", SimpleTokenizer()
    )
    assert [t["input_tokens"] for t in evidence] == [128, 192, 256]


@pytest.mark.parametrize(
    "config",
    [
        dataset(2, {"mode": "progressive", "targets": [256, 128]}),
        dataset(2, {"mode": "progressive", "targets": [128, 256]}, {"duplicate": {"ratio": 0.5}}),
        dataset(2, {"mode": "buckets", "weights": {128: 0.4}}),
        dataset(2, {"tokens": 128}, {"prefix": {"ratio": 0}}),
        dataset(2, {"tokens": 128}, {"prefix": {"ratio": 0.5, "groups": 2}}),
        dataset(2, {"tokens": 128}, {"prefix": {"ratio": 0.99}}),
    ],
)
def test_conflicting_lengths(config):
    with pytest.raises(ValueError):
        build_single(config, "qa", SimpleTokenizer())


def test_budget_resolution_and_conflicts(tmp_path):
    plan = OutputPlan((128, 512), (0.8, 0.2))
    assert Counter(plan.resolve(280)) == {128: 224, 512: 56}
    assert plan.resolve(280) == plan.resolve(280)
    assert OutputPlan((2, 4)).resolve(2) == [2, 4]
    with pytest.raises(ValueError):
        OutputPlan((2, 4)).resolve(3)
    assert budget_status(None, 4, True) == "unknown"
    assert budget_status(3, 4, True) == "mismatch"
    assert budget_status(4, 4, True) == "matched"
    assert budget_status(5, 4, False) == "exceeded"
    path = tmp_path / "plan.yaml"
    path.write_text("generation: {max_output_tokens: 5}\noutput: {mode: sequence, caps: [2, 4]}")
    with pytest.raises(ValueError, match="conflicts"):
        load_request_profile(path)


def check_prefix(tokenizer):
    config = dataset(
        10,
        {"tokens": 4096},
        {
            "duplicate": {"ratio": 0.3},
            "prefix": {"groups": 2, "reference": "anchor", "ratio": 0.75},
        },
    )
    records, evidence, data = build_single(config, "qa", tokenizer)
    assert data["prefix"]["verified_unique_nonanchors"] == 5
    assert data["prefix"]["group_token_ratio"] == 0.75
    assert len({r["token_hash"] for r in evidence}) == 7
    seen = {}
    for record, row in zip(records, evidence, strict=True):
        ids = tokenizer.token_ids(record["body"]["messages"], ())
        assert len(ids) == 4096
        if "duplicate_of" in row:
            assert seen[row["duplicate_of"]] == ids
        elif row["anchor_id"] != row["request_id"]:
            anchor = seen[row["anchor_id"]]
            assert anchor[:3072] == ids[:3072] and anchor[3072] != ids[3072]
            assert row["lcp_tokens"] == 3072
        seen[row["request_id"]] = ids


def test_prefix_and_duplicate_quota():
    check_prefix(SimpleTokenizer())


def test_local_fixed_vocabulary_and_chat_template(tmp_path):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = ["[UNK]", "North", "South", "context", "Archive"] + [str(i) for i in range(32)]
    backend = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = "User: {{ messages[0]['content'] }} Assistant:"
    tokenizer.save_pretrained(tmp_path)
    check_prefix(create_tokenizer({"backend": "huggingface", "model_path": str(tmp_path)}))
