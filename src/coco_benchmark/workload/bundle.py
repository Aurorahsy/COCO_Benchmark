from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coco_benchmark.domain.workload import RequestSpec

from .sources import JsonlWorkloadSource


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    dataset_id: str
    protocol: str
    request_schema: str
    directory: Path
    requests_path: Path
    manifest: dict[str, Any]

    def load_requests(self) -> list[RequestSpec]:
        return JsonlWorkloadSource(self.requests_path).load()


def load_dataset_bundle(directory: Path, dataset_id: str, protocol: str) -> DatasetBundle:
    if not directory.is_dir():
        raise ValueError(_generation_hint(f"dataset directory not found: {directory}", protocol))
    manifest_path = directory / "manifest.json"
    requests_path = directory / "requests.jsonl"
    if not manifest_path.is_file():
        raise ValueError(_generation_hint("dataset manifest is missing", protocol))
    if not requests_path.is_file():
        raise ValueError(_generation_hint("dataset requests.jsonl is missing", protocol))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("dataset manifest must be a JSON object")
    actual_id = str(manifest.get("dataset_id", ""))
    actual_protocol = str(manifest.get("protocol", ""))
    request_schema = str(manifest.get("request_schema", ""))
    if actual_id != dataset_id:
        raise ValueError(
            f"dataset id mismatch: expected {dataset_id!r}, manifest has {actual_id!r}"
        )
    if actual_protocol != protocol:
        raise ValueError(
            f"dataset protocol mismatch: runtime {protocol!r}, manifest {actual_protocol!r}"
        )
    expected_schema = f"{protocol}.body.v1"
    if request_schema != expected_schema:
        raise ValueError(
            f"request schema mismatch: expected {expected_schema!r}, manifest has {request_schema!r}"
        )
    bundle = DatasetBundle(
        dataset_id,
        protocol,
        request_schema,
        directory,
        requests_path,
        manifest,
    )
    source = JsonlWorkloadSource(requests_path)
    records = list(source.iter_records())
    mismatched = [
        str(record.get("request_id", "<unknown>"))
        for record in records
        if record.get("dataset_id") != dataset_id
    ]
    if mismatched:
        raise ValueError(f"request dataset_id mismatch: {mismatched[0]}")
    requests = source.load()
    if int(manifest.get("requests", -1)) != len(requests):
        raise ValueError("dataset request count does not match manifest")
    return bundle


def _generation_hint(message: str, protocol: str) -> str:
    return (
        f"{message}\nGenerate a compatible dataset first:\n"
        f"  coco-benchmark build-dataset {protocol} --dataset-id <id> "
        "--config <dataset.yaml> --output-dir <directory>"
    )
