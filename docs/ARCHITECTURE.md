# 项目说明与架构

## 项目目标

COCO Benchmark 用于评估真实、有状态、长上下文 LLM 在线推理负载。评价对象是一个完整部署组合：

```text
模型 × 推理引擎 × 协议 × 路由策略 × 运行配置 × Workload
```

当前阶段评价请求成功率、E2E、TTFT、真实 token ITL 或明确标注的 inter-chunk latency。Agent 工具执行和任务质量评价属于后续阶段。

## 核心数据流

```mermaid
flowchart LR
    C[Dataset config] --> B[Dataset builder]
    B --> D[Dataset bundle]
    D --> W[Workload loader]
    R[Optional request config] --> A[Request assembly]
    T[Runtime target] --> A[Request assembly]
    W --> A
    A --> P[Protocol adapter]
    P --> S[Inference server]
    S --> E[Response events]
    E --> M[Request metrics]
    S --> X[Prometheus metrics]
    X --> N[Normalized engine and NPU metrics]
```

这里有三个必须保持的隔离：

1. 数据集绑定请求协议/schema，但不绑定模型、endpoint 或解码参数。
2. 协议解析不依赖 vLLM、SGLang 的内部指标格式。
3. 原始事件先保存，TTFT、ITL、E2E 等指标由事件派生。

## 当前模块

当前只保留已经承担真实职责的模块：

- `domain`：请求、响应、workload 和规范指标的数据契约。
- `workload`：JSONL 读取、合成数据集与 tokenizer。
- `protocols`：OpenAI 请求编译、SSE 解析和错误规范化。
- `replay`：运行时请求组装、到达调度、亲和策略和执行器。
- `telemetry`：单调时钟和流事件记录。
- `metrics`：从事件计算请求级延迟。
- `engines`：采集并规范化 vLLM、vLLM Ascend、MindIE 和 NPU Prometheus 指标。
- `cli`：用户入口。

没有实现的未来功能不再提前创建空包。只有当一个新能力形成实际代码和测试时，才新增对应模块。

## 数据集原则

数据集基本单位是语义请求链，不是独立 prompt。同一链具有：

- 稳定的 system/skill/tool 定义。
- 持续累积的对话历史。
- 渐进增长的上下文。
- 可复现的父子关系和到达时间。

Token 数由 tokenizer sidecar 表达，而不是写死在请求正文中。数据集 manifest 固定 dataset ID、协议和请求 schema；模型、服务地址与 generation 参数在运行时注入。

运行输入分为三个来源：dataset bundle 提供内容与调度，可选 `request.yaml` 提供 sampling、定长输出和工具策略，CLI 提供服务地址与协议。最终解析后的 request profile 及其哈希写入 receipt。

## 并发边界

逻辑并发由 `arrival_offset_ms` 和链内 think time 决定。物理并发由 replay worker 和连接池实现。当前 MVP 使用单进程 asyncio；多进程 worker 会在确认单进程客户端成为瓶颈后加入，且不会改变 workload 格式。

## 开发约束

- 新功能应从 CLI 可到达，并有测试覆盖。
- 不为未实现功能创建空目录。
- tokenizer、协议和引擎指标必须记录版本或指纹。
- chunk latency 不得命名为 token ITL。

## Python 与 C++ 边界

协议、asyncio 调度、运行状态和 artifact 编排保留在 Python。C++ 仅作为可选的纯计算后端候选，用于经过 profiling 证明存在 CPU 瓶颈的大规模 percentile、直方图或事件聚合；它不得拥有网络连接、运行状态或文件格式语义。这样可以在不改变 Python 领域契约和 Linux 基础安装方式的前提下优化热点。
