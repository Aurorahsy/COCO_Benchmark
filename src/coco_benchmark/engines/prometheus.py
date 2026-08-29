from __future__ import annotations

from datetime import UTC, datetime

import httpx
from prometheus_client.parser import text_string_to_metric_families

from coco_benchmark.domain.metrics import MetricSource, MetricType, NormalizedEngineMetric

MAPPINGS: dict[str, tuple[str, str, MetricSource]] = {
    "vllm:num_requests_running": ("requests.running", "requests", MetricSource.ENGINE_METRICS),
    "vllm:num_requests_waiting": ("requests.waiting", "requests", MetricSource.ENGINE_METRICS),
    "vllm:kv_cache_usage_perc": ("kv_cache.usage_ratio", "ratio", MetricSource.ENGINE_METRICS),
    "vllm:gpu_cache_usage_perc": ("kv_cache.usage_ratio", "ratio", MetricSource.ENGINE_METRICS),
    "vllm:prefix_cache_hits": ("prefix_cache.hits", "tokens", MetricSource.ENGINE_METRICS),
    "vllm:prefix_cache_queries": ("prefix_cache.queries", "tokens", MetricSource.ENGINE_METRICS),
    "vllm:prompt_tokens_total": ("tokens.prompt_total", "tokens", MetricSource.ENGINE_METRICS),
    "vllm:generation_tokens_total": (
        "tokens.generation_total",
        "tokens",
        MetricSource.ENGINE_METRICS,
    ),
    "mindie_requests_running": ("requests.running", "requests", MetricSource.ENGINE_METRICS),
    "mindie_requests_waiting": ("requests.waiting", "requests", MetricSource.ENGINE_METRICS),
    "mindie_kv_cache_usage": ("kv_cache.usage_ratio", "ratio", MetricSource.ENGINE_METRICS),
    "npu_chip_info_utilization": ("accelerator.utilization_ratio", "ratio", MetricSource.HARDWARE),
    "npu_utilization": ("accelerator.utilization_ratio", "ratio", MetricSource.HARDWARE),
    "npu_chip_info_memory_used": ("accelerator.memory_used_bytes", "bytes", MetricSource.HARDWARE),
    "npu_memory_used_bytes": ("accelerator.memory_used_bytes", "bytes", MetricSource.HARDWARE),
}


class PrometheusEngineAdapter:
    def __init__(self, client: httpx.AsyncClient, engine: str, metrics_endpoint: str) -> None:
        self._client = client
        self.engine = engine
        self.metrics_endpoint = metrics_endpoint

    async def scrape(self, run_id: str) -> list[NormalizedEngineMetric]:
        response = await self._client.get(self.metrics_endpoint)
        response.raise_for_status()
        timestamp = datetime.now(UTC).isoformat()
        result: list[NormalizedEngineMetric] = []
        for family in text_string_to_metric_families(response.text):
            metric_type = _metric_type(family.type)
            for sample in family.samples:
                mapping = MAPPINGS.get(sample.name)
                if mapping is None:
                    continue
                semantic_name, unit, source = mapping
                value = float(sample.value)
                if semantic_name == "accelerator.utilization_ratio" and value > 1:
                    value /= 100
                result.append(
                    NormalizedEngineMetric(
                        run_id=run_id,
                        timestamp=timestamp,
                        source_instance=self.metrics_endpoint,
                        engine_name=self.engine,
                        engine_version="discover",
                        semantic_name=semantic_name,
                        native_name=sample.name,
                        metric_type=metric_type,
                        unit=unit,
                        source=source,
                        labels={str(key): str(item) for key, item in sample.labels.items()},
                        value=value,
                        mapping_version="2026-08",
                    )
                )
        return result


def _metric_type(value: str) -> MetricType:
    return {
        "counter": MetricType.COUNTER,
        "gauge": MetricType.GAUGE,
        "histogram": MetricType.HISTOGRAM,
        "summary": MetricType.SUMMARY,
    }.get(value, MetricType.GAUGE)
