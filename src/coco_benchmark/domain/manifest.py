from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .common import Metadata


@dataclass(frozen=True, slots=True)
class WorkloadManifest:
    schema_version: str
    dataset_id: str
    dataset_hash: str
    source: Mapping[str, Any]
    transform: Mapping[str, Any]
    sampling: Mapping[str, Any]
    privacy: Mapping[str, Any]
    statistics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RunManifest:
    schema_version: str
    run_id: str
    workload: WorkloadManifest
    model: Mapping[str, Any]
    engine: Mapping[str, Any]
    protocol: Mapping[str, Any]
    topology: Mapping[str, Any]
    replay: Mapping[str, Any]
    evaluation: Mapping[str, Any]
    software: Mapping[str, Any]
    hardware: Mapping[str, Any]
    capabilities: Mapping[str, Any]
    metadata: Metadata = field(default_factory=dict)
