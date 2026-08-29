# Roadmap 与已知限制

## 已完成

- 模型无关的渐进语义请求链生成。
- Hugging Face chat template 与 tools token 统计。
- OpenAI Chat Completions SSE 回放。
- E2E、TTFT、token/chunk 粒度输出间隔。
- Prometheus 轮询与 vLLM、vLLM Ascend、MindIE、NPU 核心指标规范化。
- Linux CI、ruff、pytest 和覆盖率门禁。

## 下一阶段

- 引擎版本自动发现及版本化映射矩阵。
- MindIE 官方 exporter 多版本 fixtures。
- Ascend `npu-smi` exporter 集成测试和多卡聚合。
- 多进程、分布式负载发生器及客户端饱和检测。
- Goodput、SLO、分层报告与可视化。
- SGLang 引擎指标适配。
- Agent 工具执行与任务完成时间评价。

## 已知限制

- Prometheus 指标只能按 exporter 暴露的标签关联，当前不提供请求级 trace join。
- 未识别的原生指标不会自动映射，防止跨版本语义误判。
- OpenAI SSE chunk 不等于 token；没有真实 token 事件时只报告 inter-chunk latency。
- 当前 replay 使用单进程 asyncio。
