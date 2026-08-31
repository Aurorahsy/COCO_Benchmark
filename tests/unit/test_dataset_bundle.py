import json

import pytest

from coco_benchmark.workload import load_dataset_bundle


def _write_bundle(path, *, dataset_id="dataset-1", protocol="openai-chat") -> None:
    path.mkdir()
    request = {
        "request_id": "r1",
        "dataset_id": dataset_id,
        "chain_id": "c1",
        "body": {"messages": [{"role": "user", "content": "hello"}]},
    }
    (path / "requests.jsonl").write_text(json.dumps(request) + "\n", encoding="utf-8")
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_id": dataset_id,
                "protocol": protocol,
                "request_schema": f"{protocol}.body.v1",
                "requests": 1,
            }
        ),
        encoding="utf-8",
    )


def test_bundle_validates_identity_and_protocol(tmp_path) -> None:
    directory = tmp_path / "dataset"
    _write_bundle(directory)

    bundle = load_dataset_bundle(directory, "dataset-1", "openai-chat")

    assert bundle.dataset_id == "dataset-1"
    assert len(bundle.load_requests()) == 1


def test_bundle_rejects_protocol_mismatch(tmp_path) -> None:
    directory = tmp_path / "dataset"
    _write_bundle(directory)

    with pytest.raises(ValueError, match="protocol mismatch"):
        load_dataset_bundle(directory, "dataset-1", "openai-responses")


def test_missing_bundle_explains_how_to_generate_it(tmp_path) -> None:
    with pytest.raises(ValueError, match="build-dataset openai-chat"):
        load_dataset_bundle(tmp_path / "missing", "dataset-1", "openai-chat")
