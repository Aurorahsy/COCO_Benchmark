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
- 本地工作台、共享 YAML 预设与词表别名、多线程稳态缓存校验和工具历史模板计数。
- Web 和 CLI 模板导入与复用、系统凭据库、总条数与强制输出核验、终端进度、实时面板与刷新重连。
- 稳态工作台默认持续补位，支持等间隔、泊松到达和兼容旧实验的同步轮次。

## 下一阶段

- E2.3 的输入分布配置。提供定长和长短混合预设，每档指定最大 prompt 长度、占比及输出预算，也可统一设置输出。与请求到达时序独立配置。
- 两轮结果对比、通用数据集配置、独立执行进程与取消任务。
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
- 常规回放使用单进程 asyncio，稳态模式为每条并发通道创建一个线程和独立事件循环。
