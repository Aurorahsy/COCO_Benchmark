from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from coco_benchmark.domain.metrics import NormalizedEngineMetric


@dataclass(frozen=True, slots=True)
class EngineCapabilities:
    engine_name: str
    engine_version: str
    metrics_endpoint: str | None
    tracing_available: bool
    native_metric_names: frozenset[str]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EngineSnapshot:
    captured_at: str
    raw_metrics: str
    configuration: Mapping[str, Any] = field(default_factory=dict)


class EngineObservabilityAdapter(Protocol):
    async def discover(self, endpoint: str) -> EngineCapabilities: ...
    async def validate(self, required_semantics: frozenset[str]) -> Mapping[str, bool]: ...
    async def snapshot(self) -> EngineSnapshot: ...
    def scrape(self, run_id: str) -> AsyncIterator[NormalizedEngineMetric]: ...
