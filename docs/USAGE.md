# 使用指南

本文档覆盖当前 MVP 的完整流程：安装、构建数据集、校验、运行 benchmark 和读取结果。

## 1. 安装

使用 Conda 创建隔离环境并从源码安装：

```bash
conda create -n coco-benchmark python=3.11
conda activate coco-benchmark
python -m pip install .
```

开发时使用 editable install，并安装测试、分析和 tokenizer 依赖：

```bash
python -m pip install -e '.[dev,analysis,tokenizers]'
pytest
ruff check src tests
```

确认 CLI 可用：

```bash
coco-benchmark --version
coco-benchmark --help
```

## 2. 最短可用流程

### 2.1 生成模型无关的数据集

```bash
coco-benchmark build-dataset \
  --config config/dataset.example.yaml \
  --output-dir datasets/generated/example
```

输出目录包含：

- `requests.jsonl`：可直接回放的请求，每条记录包含消息历史、tool schema、请求链和到达时间。
- `tokenization.jsonl`：每请求的目标 token、实际 token、增量 token 和 tokenizer 指纹。
- `manifest.json`：生成参数、随机种子、内容哈希和 tokenizer 可信度。

生成数据默认写入被 Git 忽略的 `datasets/generated/`，不会误提交到公开仓库。

### 2.2 校验数据集

```bash
coco-benchmark validate-workload datasets/generated/example/requests.jsonl
```

成功示例：

```json
{"valid": true, "requests": 16, "chains": 4}
```

### 2.3 检查推理服务

当前支持 OpenAI-compatible Chat Completions 接口。先确认服务端口和模型 ID：

```bash
curl http://127.0.0.1:8000/v1/models
```

`--model` 必须使用服务返回的模型 ID。模型属于本次运行配置，不写入数据集。

### 2.4 执行 benchmark

```bash
coco-benchmark run \
  --workload datasets/generated/example/requests.jsonl \
  --endpoint http://127.0.0.1:8000 \
  --model your-served-model-id \
  --engine vllm \
  --metrics-endpoint http://127.0.0.1:8000/metrics \
  --metrics-interval 1.0 \
  --output-dir results
```

默认显示聚合表格，包括请求成功率、TTFT、TPOT、E2E、输出间隔、Goodput、稳定性和客户端健康状态。使用 `--output-format json` 可以保留单行机器可读输出。

请求级 TPOT 定义为 `(E2E - TTFT) / (output_tokens - 1)`。只有服务返回可靠 usage 且 `output_tokens > 1` 时才计算；它不依赖 SSE chunk 数。

如果服务需要 API Key：

```bash
export OPENAI_API_KEY='your-key'
```

PowerShell 对应写法为 `$env:OPENAI_API_KEY = "your-key"`。不要把真实密钥写入 YAML、命令历史或 Git 仓库。

也可以通过 `--api-key-env` 指定其他环境变量名。

## 3. 数据集配置

入口配置是 `config/dataset.example.yaml`。

### 内容与链

- `chains`：并行语义链数量。
- `turns_per_chain`：每条链的请求数。
- `assets.skill`：放入 system message 的 skill 指令。
- `assets.context`：随链增长注入的语义上下文。
- `assets.tools`：OpenAI 风格 function/tool schema。

后一个请求包含前一请求的消息历史，因此同一链保持语义和前缀连续性。

### 长度

自动增长：

```yaml
length:
  start_tokens: 1000
  growth_factor: 2.0
  max_tokens: 16000
  jitter: 0.05
```

手工指定每轮目标：

```yaml
length:
  target_tokens: [1000, 4000, 16000, 64000]
```

### 时序

默认 chain start 使用 Poisson 到达，链内 think time 使用 log-normal 分布：

```yaml
timing:
  mode: poisson
  chain_starts_per_second: 1.0
  think_time_median_ms: 2500
  think_time_sigma: 0.8
```

随机过程由 `dataset.seed` 固定。最终到达时间已物化到 `arrival_offset_ms`，相同数据可以重复回放。

## 4. Tokenizer

### 快速开发

```yaml
tokenization:
  backend: simple
```

`simple` 只用于离线开发，不代表任何真实模型。manifest 中会记录：

```json
{"production_grade": false}
```

### 正式评测

安装可选依赖：

```bash
python -m pip install '.[tokenizers]'
```

配置真实 tokenizer，并固定 revision：

```yaml
tokenization:
  backend: huggingface
  model: Qwen/Qwen3-8B
  revision: pinned-model-commit
```

使用本地 tokenizer 或模型权重目录：

```yaml
tokenization:
  backend: huggingface
  model_path: ../models/Qwen3-8B
  local_files_only: true
  trust_remote_code: false
```

`model_path` 的相对路径以 YAML 文件所在目录为基准，而不是执行命令时的工作目录；
也支持 Linux 或 Windows 绝对路径。`model` 与 `model_path` 只能配置一个。本地绝对路径不会写入 tokenizer fingerprint。

生成器通过模型的 `apply_chat_template` 统计完整 messages 和 tools。不同 tokenizer 会生成独立指纹；不同指纹的 token 指标不能直接混用。

## 5. 结果文件

每次运行写入 `results/<run-id>/`：

- `events.jsonl`：原始规范事件，是重新计算指标的事实来源。
- `requests.jsonl`：每请求 E2E、TTFT、输出间隔、token usage 和错误。
- `run.json`：endpoint、model、协议能力和运行摘要。
- `engine_metrics.jsonl`：可选的规范化 Prometheus 引擎与硬件指标。
- `receipt.json`：可机器校验的 `BenchmarkRunReceipt`，用于判断实验输入、运行状态、SLA、稳定性、客户端健康和 artifact 完整性。

`--engine` 支持 `vllm`、`vllm-ascend` 和 `mindie`。未指定
`--metrics-endpoint` 时不会启动指标采集。采集失败会产生 warning，但不会把推理请求结果改写为失败。

OpenAI SSE 通常暴露的是 chunk，不是真实 token 边界。因此：

- `output_granularity=token` 才表示真实 ITL。
- `output_granularity=chunk` 表示 inter-chunk latency，不能标成 token ITL。
- 请求失败且没有输出时，TTFT 和输出间隔为空是正确结果。

## 6. 常见问题

### 所有请求都是 502

先检查 `/v1/models`。502 通常表示网关后面的推理服务未就绪或已经退出。

### 连接被拒绝

目标 endpoint 没有进程监听。benchmark 不负责启动 vLLM 或 SGLang。

### 模型不存在

使用 `/v1/models` 返回的 ID，不需要修改 `requests.jsonl`，只修改 `--model`。

### 所有请求都是 400

查看最终 `Diagnostics` 中的 `Error sample`，以及 `requests.jsonl` 的 `error_message`。
benchmark 会保留服务端返回的错误正文，并将常见的上下文长度超限归类为
`context_overflow`。如果数据集长度超过 `/v1/models` 返回的 `max_model_len`，应降低数据集
`length.max_tokens`，或者使用支持对应上下文长度的推理配置。

合成 workload 默认包含工具 schema，并保留记录中的 `tool_choice=auto`。如果 vLLM 没有启用
自动工具选择和对应 tool parser，可先用以下方式测量不触发工具调用的推理性能：

```bash
coco-benchmark run \
  --workload datasets/generated/requests.jsonl \
  --endpoint http://127.0.0.1:8000 \
  --model your-model-id \
  --tool-choice none
```

`--tool-choice workload` 是默认值；也可统一覆盖为 `auto` 或 `required`。如果需要评估真实
function call 行为，应在 vLLM 启动参数中启用与模型匹配的自动工具选择和 tool parser。

### 生成速度慢

长上下文构建会多次调用 tokenizer。先用较小的 `max_tokens` 验证配置，再生成 200K+ 数据集。
