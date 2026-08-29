from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum


class MetricSource(str, Enum):
    CLIENT = "client"
    GATEWAY = "gateway"
    ENGINE_METRICS = "engine_metrics"
    ENGINE_TRACE = "engine_trace"
    HARDWARE = "hardware"


class MetricType(str, Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


class MetricAvailability(str, Enum):
    AVAILABLE = "available"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class HistogramValue:
    buckets: Mapping[float, float]
    count: float
    total: float


@dataclass(frozen=True, slots=True)
class NormalizedEngineMetric:
    run_id: str
    timestamp: str
    source_instance: str
    engine_name: str
    engine_version: str
    semantic_name: str
    native_name: str
    metric_type: MetricType
    unit: str
    source: MetricSource = MetricSource.ENGINE_METRICS
    labels: Mapping[str, str] = field(default_factory=dict)
    value: float | HistogramValue | None = None
    mapping_version: str = "1"
    availability: MetricAvailability = MetricAvailability.AVAILABLE
