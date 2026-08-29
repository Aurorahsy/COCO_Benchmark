import json

import pytest

from coco_benchmark.workload.sources import JsonlWorkloadSource


def test_jsonl_source_loads_progressive_chain(tmp_path) -> None:
    path = tmp_path / "workload.jsonl"
    records = [
        {
            "request_id": "r1",
            "chain_id": "c1",
            "arrival_offset_ms": 0,
            "messages": [{"role": "user", "content": "hello"}],
            "sampling": {"max_output_tokens": 8},
        },
        {
            "request_id": "r2",
            "chain_id": "c1",
            "parent_request_id": "r1",
            "arrival_offset_ms": 10,
            "messages": [{"role": "user", "content": "continue"}],
        },
    ]
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    requests = JsonlWorkloadSource(path).load()
    assert [request.request_id for request in requests] == ["r1", "r2"]
    assert requests[1].parent_request_id == "r1"
    assert all(request.payload.model_ref is None for request in requests)


def test_jsonl_source_rejects_duplicate_request_ids(tmp_path) -> None:
    path = tmp_path / "workload.jsonl"
    record = {
        "request_id": "same",
        "chain_id": "c1",
        "messages": [{"role": "user", "content": "hello"}],
    }
    path.write_text(f"{json.dumps(record)}\n{json.dumps(record)}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate request_id"):
        JsonlWorkloadSource(path).load()
