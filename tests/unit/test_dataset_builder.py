import json

from coco_benchmark.workload.sources import JsonlWorkloadSource
from coco_benchmark.workload.synthetic import build_protocol_dataset


def test_builder_creates_progressive_replayable_bundle(tmp_path) -> None:
    output = tmp_path / "dataset"
    result = build_protocol_dataset(
        {
            "dataset": {
                "id": "test",
                "seed": 7,
                "chains": 2,
                "turns_per_chain": 3,
                "tokenization": {"backend": "simple"},
                "length": {"target_tokens": [100, 180, 260]},
                "timing": {
                    "chain_starts_per_second": 2,
                    "think_time_median_ms": 10,
                    "think_time_sigma": 0.1,
                },
            }
        },
        output,
        "openai-chat",
        "test-dataset",
    )

    assert result.requests == 6
    requests = JsonlWorkloadSource(output / "requests.jsonl").load()
    assert len(requests) == 6
    first_chain = [request for request in requests if request.chain_id == "chain-000001"]
    assert [request.parent_request_id for request in first_chain] == [
        None,
        first_chain[0].request_id,
        first_chain[1].request_id,
    ]
    token_rows = [
        json.loads(line)
        for line in (output / "tokenization.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["input_tokens"] >= row["target_tokens"] for row in token_rows)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    raw_request = json.loads(
        (output / "requests.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert raw_request["dataset_id"] == "test-dataset"
    assert set(raw_request["body"]) == {"messages", "tools"}
    assert "sampling" not in raw_request
    assert manifest["dataset_id"] == "test-dataset"
    assert manifest["protocol"] == "openai-chat"
    assert manifest["request_schema"] == "openai-chat.body.v1"
    assert manifest["tokenization"]["includes_tools"] is True
    assert manifest["tokenization"]["production_grade"] is False
