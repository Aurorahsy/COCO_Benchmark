# COCO Benchmark

COCO Benchmark 是面向有状态、长上下文 LLM 在线推理服务的性能评测工具。它生成带连续语义、渐进上下文、Skill 指令和 Tool Schema 的协议绑定请求链，并按可复现的到达时序回放到推理接口。

当前 MVP 支持：

- 不包含部署地址、模型名和解码参数的数据集 bundle。
- 真实 tokenizer/chat template 计数，包括 tool schema。
- 渐进请求链、Poisson 到达和链内 think time。
- 单轮合成 QA 的定长输入、正文重复配额与等间隔或泊松到达。示例见 [single.example.yaml](config/single.example.yaml)。
- 通过 `plan-images` 预估图片组与唯一素材数量，目前仅生成逻辑分配计划。
- 客户端实际在途并发、QPS、TPS、分钟折算值、单请求和整轮 SLA 检查。
- 流式请求回放及 E2E、TTFT、TPOT、ITL/inter-chunk latency。
- 原始事件、请求级指标和运行元数据持久化。
- vLLM、vLLM Ascend、MindIE 与 NPU Prometheus 指标规范化。
- 可选运行级 `request.yaml`，支持 sampling、工具策略与 `ignore_eos` 定长输出。

> OpenAI SSE 的事件边界通常是 chunk，不保证对应单个 token。项目只在后端提供真实 token 事件时报告 token ITL，否则明确报告 inter-chunk latency。

## 安装

使用 Conda 创建独立环境并从源码安装：

```bash
conda create -n coco-benchmark python=3.11 -y
conda activate coco-benchmark
python -m pip install .
```

正式使用 Hugging Face tokenizer：

```bash
python -m pip install '.[tokenizers]'
```

开发环境：

```bash
python -m pip install -e '.[dev,analysis,tokenizers]'
pytest
ruff check src tests
```

## 快速开始

生成数据集：

```bash
coco-benchmark build-dataset \
  openai-chat \
  --dataset-id example-v1 \
  --config config/dataset.example.yaml \
  --output-dir datasets/generated/example
```

校验：

```bash
coco-benchmark validate-workload datasets/generated/example/requests.jsonl
```

确认推理服务和模型 ID：

```bash
curl http://127.0.0.1:8000/v1/models
```

执行 benchmark：

```bash
coco-benchmark run 127.0.0.1:8000 openai-chat \
  --dataset datasets/generated/example \
  --dataset-id example-v1 \
  --request-config config/request.example.yaml \
  --engine vllm \
  --metrics-endpoint http://127.0.0.1:8000/metrics \
  --output-dir results
```

服务只有一个模型时会通过 `/v1/models` 自动发现。服务同时暴露多个模型时，使用可选的 `--model <id>` 明确选择。服务地址、模型和 `request.yaml` 解码参数不会写入或修改数据集。

使用网关时可传完整 API 地址，按提示隐藏输入密钥。

```bash
coco-benchmark run openai-chat --api-url https://gateway.example.com/v1/chat/completions --model demo --ask-api-key --dataset datasets/generated/example --dataset-id example-v1
```

自动化可用 `--api-key-env COCO_API_KEY` 或 `--api-key-file`，本地匿名服务用 `--no-api-key`。参见[连接方式与输入输出配置](docs/USAGE.md)，单轮前缀和预算示例分别在 [prefix.example.yaml](config/prefix.example.yaml) 与 [request.buckets.yaml](config/request.buckets.yaml)。

默认输出为边界对齐的终端汇总表；自动化场景可以追加 `--output-format json`。TPOT 使用服务返回的 output token usage 计算，不使用 SSE chunk 数代替 token 数。

## 浏览器报告

在源码仓库内运行以下命令生成六组模拟结果，打开终端打印的本机地址即可查看。已有结果可直接使用第二条命令并替换目录。

```bash
python examples/demo_reports.py
coco-benchmark ui results/viewer-demo
```

用 `coco-benchmark ui results/viewer-demo --export report.html` 生成可独立打开的快照。详见[离线报告界面](docs/USAGE.md#离线报告界面)。

## 输出

每次运行写入 `results/<run-id>/`：

- `events.jsonl`：流式原始事件。
- `requests.jsonl`：每请求成功状态、E2E、TTFT、输出间隔和 token usage。
- `run.json`：本次 endpoint、model、协议能力和运行摘要。
- `engine_metrics.jsonl`：请求队列、KV Cache、token counters 与可用的 NPU 指标。
- `receipt.json`：实验输入指纹、run ID、时间窗口、artifact 哈希、错误分类、SLA、稳定性与压测端自检结论。
- `receipt.sha256` 保存回执文件的 SHA-256。

运行时可加 `--warmup-ms 1000 --measure-ms 5000 --drain-ms 2000`。使用 `coco-benchmark verify results/<run-id>` 核对证据，使用 `coco-benchmark report results/<run-id>` 离线复算。详见[窗口与离线核验](docs/USAGE.md#测量窗口与离线核验)。

## 文档

- [完整使用指南](docs/USAGE.md)
- [项目架构与设计边界](docs/ARCHITECTURE.md)
- [Roadmap 与已知限制](docs/ROADMAP.md)
- [脱敏示例结果](examples/results/README.md)

## 当前限制

- 目前只支持 OpenAI-compatible Chat Completions SSE。
- Replay 当前采用单进程 asyncio；多进程负载发生器尚未实现。
- MindIE 与不同 NPU exporter 的原生指标名可能随版本变化，未知指标会保留在服务端但不会被猜测映射。

本项目采用 [MIT License](LICENSE)。
