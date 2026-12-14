# Roadmap 与已知限制

## 已完成

- 模型无关的渐进语义请求链生成。
- Hugging Face chat template 与 tools token 统计。
- OpenAI Chat Completions SSE 回放。
- E2E、TTFT、token/chunk 粒度输出间隔。
- 单轮定长合成 QA、正文重复配额、图片组逻辑编号预检。
- 单次回放的 TPOT、吞吐量、客户端在途并发、联合 Goodput 和整轮 SLA 检查。
- Prometheus 轮询与 vLLM、vLLM Ascend、MindIE、NPU 核心指标规范化。
- Linux CI、ruff、pytest 和覆盖率门禁。
- 有界预拼装、滑动调度、事件批写、独立测量窗口和 OpenAI Chat 离线核验。
- 单轮分桶与递增输入、按组前缀复用和逐请求输出预算。
- 自定义 Chat API 地址、密钥来源选择和匿名模式。
- 本地浏览器离线报告、请求事件查看及单文件 HTML 导出。

## 下一阶段

- 两轮结果对比、配置预览和运行监控。
- 引擎版本自动发现及版本化映射矩阵。
- MindIE 官方 exporter 多版本 fixtures。
- Ascend `npu-smi` exporter 集成测试和多卡聚合。
- 多进程、分布式负载发生器及客户端饱和检测。
- 分层报告、SLA 自动调压与容量复测。
- 实际图片素材绑定、视觉 token 预算和多模态回放。
- SGLang 引擎指标适配。
- Agent 工具执行与任务完成时间评价。

## 已知限制

- Prometheus 指标只能按 exporter 暴露的标签关联，当前不提供请求级 trace join。
- 未识别的原生指标不会自动映射，防止跨版本语义误判。
- OpenAI SSE chunk 不等于 token；没有真实 token 事件时只报告 inter-chunk latency。
- 当前 replay 使用单进程 asyncio。
