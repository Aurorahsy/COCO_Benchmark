from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RunStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    DEGRADED = "degraded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ExperimentInputContract:
    schema_version: str
    workload_hash: str
    request_count: int
    chain_count: int
    endpoint: str
    model: str
    replay: Mapping[str, Any]
    evaluation: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RunTimeWindow:
    started_at: str
    finished_at: str
    duration_ms: float


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    kind: str
    path: str
    content_hash: str
    records: int | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkRunReceipt:
    schema_version: str
    run_id: str
    status: RunStatus
    input_contract: ExperimentInputContract
    time_window: RunTimeWindow
    request_counts: Mapping[str, int]
    error_counts: Mapping[str, int]
    sla: Mapping[str, Any]
    stability: Mapping[str, Any]
    client_self_check: Mapping[str, Any]
    artifacts: tuple[ArtifactReference, ...]
    throughput: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
