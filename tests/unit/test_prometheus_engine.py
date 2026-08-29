import httpx
import pytest

from coco_benchmark.engines import PrometheusEngineAdapter


@pytest.mark.asyncio
async def test_vllm_and_npu_metrics_are_normalized() -> None:
    body = """
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="m"} 3
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="m"} 0.75
# TYPE npu_chip_info_utilization gauge
npu_chip_info_utilization{device="0"} 82
"""
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    async with httpx.AsyncClient(transport=transport) as client:
        metrics = await PrometheusEngineAdapter(client, "vllm-ascend", "http://metrics").scrape(
            "run"
        )

    values = {metric.semantic_name: metric.value for metric in metrics}
    assert values["requests.waiting"] == 3
    assert values["kv_cache.usage_ratio"] == 0.75
    assert values["accelerator.utilization_ratio"] == 0.82
