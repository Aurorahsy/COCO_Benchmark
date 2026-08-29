from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from coco_benchmark.domain.metrics import MetricType


@dataclass(frozen=True, slots=True)
class MetricMapping:
    native_name: str
    semantic_name: str
    metric_type: MetricType
    unit: str
    transform: Callable[[float], float] = lambda value: value


class MetricMappingRegistry:
    def __init__(self) -> None:
        self._mappings: dict[tuple[str, str], dict[str, MetricMapping]] = {}

    def register(self, engine: str, version_rule: str, mappings: Iterable[MetricMapping]) -> None:
        key = (engine, version_rule)
        if key in self._mappings:
            raise ValueError(f"mapping set already registered: {key}")
        self._mappings[key] = {mapping.native_name: mapping for mapping in mappings}

    def get(self, engine: str, version_rule: str, native_name: str) -> MetricMapping | None:
        return self._mappings.get((engine, version_rule), {}).get(native_name)
