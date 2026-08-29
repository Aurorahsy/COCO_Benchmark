# Synthetic example output

本目录只展示输出结构，不代表任何真实模型或硬件性能。

- `run.json`：一次 synthetic run 的摘要。
- `requests.jsonl`：两个渐进请求的请求级指标。
- `events.jsonl`：可重新派生延迟的事件示例。
- `engine_metrics.jsonl`：队列、KV Cache 与 NPU 指标示例。

```json
{"request_id":"req-001","success":true,"e2e_ms":842.4,"ttft_ms":117.2,"output_granularity":"chunk","inter_output_p99_ms":38.6}
```

```json
{"engine_name":"vllm-ascend","semantic_name":"requests.waiting","native_name":"vllm:num_requests_waiting","unit":"requests","value":3}
{"engine_name":"vllm-ascend","semantic_name":"kv_cache.usage_ratio","native_name":"vllm:kv_cache_usage_perc","unit":"ratio","value":0.75}
{"engine_name":"vllm-ascend","semantic_name":"accelerator.utilization_ratio","native_name":"npu_chip_info_utilization","unit":"ratio","value":0.82}
```
