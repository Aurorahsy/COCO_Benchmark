# 使用指南

本文档覆盖当前 MVP 的完整流程：安装、构建数据集、校验、运行 benchmark 和读取结果。

## 1. 安装

在含 `pyproject.toml` 的项目目录中操作。完整的 uv、Conda 和 Windows PowerShell 步骤见 [README 安装指南](../README.md#安装)。

如果已有项目环境，可直接运行 `.venv/bin/coco-benchmark steady smoke` 验证。Windows 下用 `.\.venv\Scripts\coco-benchmark.exe steady smoke`。

使用 uv 首次建立开发环境时执行以下命令。已有 `.venv` 时跳过第一行。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e '.[dev,analysis,tokenizers]'
```

激活项目环境后验证安装并运行测试。

```bash
coco-benchmark --help
coco-benchmark steady smoke
python -m pytest
ruff check src tests
```

## 2. 最短可用流程

### 2.1 生成协议绑定、部署无关的数据集

```bash
coco-benchmark build-dataset \
  openai-chat \
  --dataset-id example-v1 \
  --config config/dataset.example.yaml \
  --output-dir datasets/generated/example
```

输出目录包含：

- `requests.jsonl`：协议 body 内容、tool schema、请求链和到达时间；不含模型与解码参数。
- `tokenization.jsonl`：每请求的目标 token、实际 token、增量 token 和 tokenizer 指纹。
- `manifest.json`：dataset ID、协议、请求 schema、生成参数、内容哈希和 tokenizer 可信度。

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

当前支持 OpenAI-compatible Chat Completions 接口。可以先检查服务：

```bash
curl http://127.0.0.1:8000/v1/models
```

只返回一个模型时 benchmark 自动使用该 ID。返回多个模型时必须通过 `--model` 选择。

### 2.4 执行 benchmark

```bash
coco-benchmark run 127.0.0.1:8000 openai-chat \
  --dataset datasets/generated/example \
  --dataset-id example-v1 \
  --request-config config/request.example.yaml \
  --engine vllm \
  --metrics-endpoint http://127.0.0.1:8000/metrics \
  --metrics-interval 1.0 \
  --output-dir results
```

默认显示聚合表格，包括请求成功率、TTFT、TPOT、E2E、输出间隔、Goodput、稳定性和客户端健康状态。使用 `--output-format json` 可以保留单行机器可读输出。

请求级 TPOT 定义为 `(E2E - TTFT) / (output_tokens - 1)`。只有服务返回可靠 usage 且 `output_tokens > 1` 时才计算；它不依赖 SSE chunk 数。

### 2.5 服务地址和 API Key

标准 OpenAI Chat 服务可直接传 `host:port`、根地址、以 `/v1` 结尾的地址或完整的 `/v1/chat/completions` 地址。网关前缀会保留，路径只拼接一次。省略协议时默认 HTTP。远程带密钥请求请显式指定 HTTPS。

```bash
coco-benchmark run https://gateway.example.com/team/v1 openai-chat --model demo --dataset datasets/generated/example --dataset-id example-v1 --ask-api-key
```

自定义路由用 `--api-url` 传完整 POST 地址，必须同时指定 `--model`。客户端不会追加路径或请求模型列表。不要再传位置参数 server。两种方式都要求兼容 OpenAI Chat 的流式响应。

```bash
coco-benchmark run openai-chat --api-url https://gateway.example.com/team/generate --model demo --dataset datasets/generated/example --dataset-id example-v1 --api-key-env COCO_API_KEY
```

| 认证选项 | 行为 |
| --- | --- |
| 不传 | 默认读取 OPENAI_API_KEY，变量不存在时匿名 |
| `--ask-api-key` | 在终端隐藏输入，无法隐藏输入时报错 |
| `--api-key-env COCO_API_KEY` | 读取指定环境变量，缺失时报错 |
| `--api-key-file /path/to/key` | 从 UTF-8 单行文件读取，文件应保存在仓库外 |
| `--no-api-key` | 明确禁用 Bearer 认证，忽略默认环境变量 |

以上显式选项互斥。只提供密钥值，不带 Bearer 前缀。密钥在模型发现和推理请求中注入，不写入配置、数据包或回执。不要把密钥放到 URL、命令行明文参数或 YAML。URL 会记录在报告中，带账号、查询串或片段的地址不接受。错误中的完整密钥会被遮盖，服务返回的正文和其他敏感信息仍需自行保护。

`request.yaml` 是可选的。未传入时使用默认生成参数；最终解析值和哈希会写入 receipt。

## 3. 数据集配置

### 单轮定长 QA

```bash
coco-benchmark build-dataset openai-chat --dataset-id qa --config config/single.example.yaml --output-dir datasets/generated/qa
coco-benchmark validate-workload datasets/generated/qa/requests.jsonl
```

示例的 `shape.mode: single` 生成 100 条独立的合成问答，省略工具定义。每条目标为 512 个输入 token，按 20 请求/秒等间隔到达。示例使用开发计数器，正式测量请换成与部署匹配的 Hugging Face tokenizer。固定输入通过调整填充上下文实现，适用于压力测试。每条按完整模板复核，无法满足 `input.tolerance_tokens` 时构建失败。

`reuse.duplicate.ratio: 0.30` 表示 70 个唯一正文和 30 个副本。分母是全部逻辑请求数，按完整正文计数，不衡量 token 前缀。相同种子下调整时序不会改变正文顺序。单轮 `timing.mode` 支持 `steady` 和 `poisson`，未指定时默认每秒 1 次泊松到达。清单记录 `unique_bodies` 和 `duplicate_ratio`。精确配额必须能用整数请求实现。

### 单轮输入分布与前缀复用

```bash
coco-benchmark build-dataset openai-chat --dataset-id prefix --config config/prefix.example.yaml --output-dir datasets/generated/prefix
```

示例含 100 条 4096 token 输入，10 个组内基准、60 条不同的非基准正文和 30 条整条副本。非基准唯一请求应与各自基准共享前 3072 个 token 并在下一处不同。查看 tokenization.jsonl 的 `anchor_id`、`lcp_tokens`、`duplicate_of`、正文与 token 哈希。manifest 的 `prefix.group_token_ratio` 只对非基准唯一请求用共享长度之和除以实测总长度。基准先进入计划，不保证完成先后或服务端缓存命中。

单轮数据的 dataset.input 可选以下写法。

| 模式 | YAML 示例 | 含义 |
| --- | --- | --- |
| 定长 | `{mode: fixed, tokens: 4096}` | 以完整聊天模板计数 |
| 分桶 | `{mode: buckets, weights: {512: 0.7, 2048: 0.3}}` | 正权重之和为 1，按最大余数分配，余数相同优先较小长度 |
| 递增 | `{mode: progressive, start: 512, step: 256}` | 每条独立请求递增，不引入对话历史 |
| 显式序列 | `{mode: progressive, targets: [512, 768, 1024]}` | 按请求顺序指定非递减目标，条数必须一致 |

`reuse.prefix` 支持 `reference: anchor`、`groups`、`ratio` 和 `tolerance_tokens`。按长度分别组建，每个长度至少一组且每组至少两个唯一正文。不同长度不共享整条副本。前缀目标取实测长度乘比例后取最近整数，恰好一半取偶数。前缀与输入长度容差均默认 0。若约束冲突、固定模板前缀过长或无空间容纳问题，构建报错。正式实验请固定与部署匹配的词表和模板，开发词表只用于测试。

### 图片素材配额预检

```bash
coco-benchmark plan-images --config config/images.example.yaml
```

示例把 100 个请求分别分配到含 1、2、3、4 张图的四个桶，每桶按 90% 重复率复用有序图片组。共需 20 张不同图片组成 10 组，产生 200 次引用。追加 `--include-assignments` 可以输出每个请求的逻辑图片编号，空数组代表纯文本。每桶的请求数和唯一组数必须是整数，单图与组重复率须一致。

该入口只规划编号，结果包含 `media_verified: false`。尚未加载图片、测算视觉 token 或发送多模态请求。`build-dataset` 当前拒绝包含 `images` 的配置。

### 渐进多轮数据集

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

## 4. 请求参数配置

`config/request.example.yaml` 是可选的运行级配置，不参与数据集生成：

```yaml
generation:
  max_output_tokens: 512
  temperature: 0.0
  top_p: 1.0
  ignore_eos: true
  stop: []

tools:
  mode: preserve

response:
  stream: true
  include_usage: true
```

`ignore_eos: true` 与 `max_output_tokens` 组合用于请求定长输出；它属于 vLLM 等引擎的
OpenAI-compatible 扩展，严格接口可能拒绝该字段。请求配置中的未知字段会在发送压测请求前报错。
当前 TTFT/ITL 计算依赖流式事件，因此 `response.stream` 必须保持为 `true`。

### 逐请求输出预算

```bash
coco-benchmark run 127.0.0.1:8000 openai-chat --dataset datasets/generated/prefix --dataset-id prefix --request-config config/request.buckets.yaml --no-api-key
```

运行配置的 `output: {mode: buckets, caps: [128, 512], weights: [0.8, 0.2], seed: 42}` 为 100 条请求分配 80 个 128 上限和 20 个 512 上限。也可用 `output: {mode: sequence, caps: [128, 512]}` 明确指定两条请求的上限。序列顺序为数据包记录顺序。不能同时配置 output 与 generation.max_output_tokens。

服务收到每条请求的 max_tokens。requests.jsonl 的 plan_index 从 0 开始，max_output_tokens 保存预算，output_budget_status 比较服务 usage 与预算。普通上限标为 within_cap 或 exceeded，启用 ignore_eos 时标为 matched 或 mismatch。缺少 usage 标为 unknown。receipt.json 的 input_contract.replay.output_budget 保存配额和顺序哈希，metadata.output_budget_status 汇总实测结果。verify 会复核预算。实际生成长度仍由服务决定，预算偏差与延迟 SLA 分开统计。

## 5. Tokenizer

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

如果此前只安装了基础包，请按 [README 安装指南](../README.md#安装)为项目环境补装 `tokenizers` 依赖。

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

## 6. 结果文件

### 单次回放和 SLA

```bash
coco-benchmark run 127.0.0.1:8000 openai-chat --dataset datasets/generated/qa --dataset-id qa --ttft-ms 2000 --ttft-p90-ms 2000 --min-decode-tps 30 --min-goodput-ratio 0.90
```

- `--ttft-ms` 和 `--tpot-ms` 是单请求上限，默认 2000 和 200 ms。默认还检查 E2E ≤ 30000 ms、存在输出间隔时请求内间隔 p99 ≤ 200 ms。可选的 `--min-decode-tps` 使用单请求 1000 / TPOT_ms。只有一个输出 token 时 TPOT 不适用，显式要求最低解码速度时无法判定。
- `--ttft-p90-ms` 检查成功请求的整轮 TTFT P90。`--min-goodput-ratio` 检查同一请求通过所有适用门槛的数量占总请求数的比例。必需指标缺失且没有已知违规时计入 unknown。显式整轮检查失败、无法判定或出现请求失败时退出码为 1。参数错误为 2。表格中的 p99 对照列只作诊断。
- `throughput` 的窗口从回放计时开始到最后一个尝试终止，包含计划等待。完成 QPS 包括失败请求。输入和输出 TPS 分别统计成功请求的 usage，任一侧计数不完整时该侧显示 N/A。QPM 和 TPM 是整轮每秒速率乘 60，不代表实测滚动分钟峰值。
- 平均在途并发用所有客户端尝试的持续时间之和除以整轮时间。峰值按尝试起止事件统计，不能据此推断引擎实际运行数。
- Chat 流要求有效输出和 finish_reason。空响应、未正常结束的流或无法重组的工具参数记为失败。同一 SSE 分片的多个增量只记一个到达时刻。CLI 与 JSON 区分 token ITL 和有效分片间隔。

### 回放调度与内存预算

`--max-in-flight 50 --candidates 50` 允许最多 50 条在途，计时前最多准备 100 条。默认在途上限为 128，额外候选数默认等于在途上限，设为 0 可关闭额外库存。每次释放槽位即检查下一条请求。相同到达时刻按输入顺序处理，队首超过剩余在途字节时等待，不让小请求插队。

- `--max-prepared-bytes` 和 `--max-in-flight-bytes` 分别限制准备队列和在途的编码正文，各默认 268435456 字节（256 MiB）。不含原始数据包、编码临时对象、连接和事件。计时和引擎采样前逐条编译检查，单条超过任一上限会终止预检。仅保留初始窗口，其余请求在后台按需重新编译。
- 默认按绝对偏移回放，允许同链重叠。`--wait-for-parent` 要求父请求存在且同链，子请求在计划时间和父请求终止时间两者中较晚的时刻就绪。父请求失败也会解除等待。此选项用于预制历史，不追加 think time。
- `requests.jsonl` 按客户端单调时钟记录计划、就绪、槽位分配、尝试开始、首输出和终止时间（纳秒）。`dispatch_lag_ms` 从计划到尝试开始，包含依赖等待、排队、缺货及协程启动延迟。`queue_wait_ms` 从就绪到分配槽位，扣除队首缺货等待，包含调度唤醒延迟。`prepared_depth_after_dispatch` 记录派发后剩余库存。
- `receipt.json` 的 `input_contract.replay` 保存生效限制。`metadata.scheduler` 记录准备队列深度峰值、两类正文的字节峰值、缺货次数、缺货请求占比和累计等待毫秒。队首已到期且并发和字节均允许发送，但正文仍未就绪时计一次缺货。

### 事件采集与写盘

默认使用 `--event-sample full --event-queue-size 4096 --event-batch-size 128`。队列按事件条数限流，单个后台消费者按入队顺序处理，每批至多 128 条。活动请求的事件历史和单条事件大小另占内存。队列满时发送协程等待，回执 `warnings` 会标出 `event_queue_backpressure`。此时需检查客户端瓶颈，不能仅凭延迟判断服务容量。

- `minimal` 保留事件序号、类型、时间、usage、结束原因和错误，清空分片、正文、推理和工具增量的 payload。在线指标仍使用完整事件。此模式无法离线还原答案或重新验证工具参数，也不保证错误信息中没有敏感内容。
- `input_contract.replay.capture` 保存生效配置。`metadata.telemetry` 保存接收条数、队列高水位、批次数、阻塞次数及各生产者累计阻塞毫秒，累计值可能超过墙钟时间。
- 取消时先停止生产，再排空已入队事件。事件标识、起止或序号异常、落盘失败均终止本轮，不发布回执。残留 JSONL 只供诊断。输出目录已有回执时请使用新的 `--run-id`。
- 在仓库根目录运行 `python examples/compare_capture.py`，以独立进程比较相同的本地模拟流。200 条同时到达，最大并发 32，每条 16 个文本分片。派发速率按计时开始至最后一次尝试开始计算，CPU 时间覆盖整个 run，峰值 RSS 为进程级数值（macOS/Linux）。结果仅用于对照客户端开销。

### 测量窗口与离线核验

默认统计整轮。要观察固定时段，选择覆盖该时段的 trace，并在运行时传入正整数 `--measure-ms`。例如从第 1 秒起测量 5 秒，随后再跟踪 2 秒。

```bash
coco-benchmark run 127.0.0.1:8000 openai-chat --dataset datasets/generated/qa --dataset-id qa --run-id window-demo --warmup-ms 1000 --measure-ms 5000 --drain-ms 2000 --min-goodput-ratio 0.9
coco-benchmark verify results/window-demo
coco-benchmark report results/window-demo
```

时间相对回放开始，左闭右开。示例的预热为 [0, 1)，测量为 [1, 6)，排空为 [6, 8)，单位秒。省略预热默认从 0 开始，省略排空时限则跟踪至全部终止。排空设为 0 时只跟踪到测量结束。窗口仅划分统计范围，原 trace 仍按计划全部发出。最后一条请求提前结束时，观察至测量窗结束，空闲时间计入分母。

- `receipt.json` 与 CLI JSON 顶层 `throughput`、`sla` 仍覆盖整轮。新增 `measurement` 保存窗口结果，未指定窗口时为空。整轮时长仍截至最后一次尝试终止。
- `measurement.events` 分别按计划、启动和终止时间计数。`measurement.throughput` 按窗内终止统计完成、成功和达标 QPS，包含从预热跨入的完成。TPS 来自窗内成功终止请求的 usage。并发按每次在途区间与测量窗的交集积分，p90 和 p99 按时间加权，包含空闲时间。
- `measurement.cohort` 和 `measurement.sla` 只跟踪窗内计划发起的请求。计划在第 5 秒、完成在第 7 秒的请求进入联合达标率分母，完成归入排空，不贡献测量窗 QPS。第 8 秒才完成按未完成计，截止仍未启动的请求也包含在未完成数中。
- 指定窗口时，run 退出码以 `measurement.decision` 为准。请求失败、未完成或显式门槛不通过为 fail。没有计划样本或缺必要观测且无已知失败为 unknown。仅 pass 返回 0，fail 或 unknown 返回 1，参数错误为 2。整轮稳定性和客户端自检仍需单独检查。

离线命令只读本地目录，不访问模型服务。`verify` 输出核验状态和差异路径，`report` 还输出从事件和请求计划复算的 JSON。两者检查三份产物的哈希、记录数、事件顺序和终止，比较逐请求摘要、整轮指标与窗口结果。核验状态描述证据一致性，服务未达标的运行也可以通过核验。

| 状态 | 退出码 | 含义 |
| --- | ---: | --- |
| verified | 0 | 本次可核验的运行记录一致 |
| invalid | 1 | 缺文件、记录损坏或复算有差异，复算结果仅供定位 |
| partial | 3 | 旧版 1.0 缺少独立回执校验，或 minimal 需沿用记录中的正文与工具有效性判定 |

回执 1.1 要求同目录有 `receipt.sha256`。它能发现回执改动，不能证明文件来源。若需抵抗整套文件一起被替换，应另行保管可信校验值。离线核验不重建原始数据集、调度器内部状态或可选的引擎采样。

### 交互式压测与稳态 CLI

认证按属主独立保存。Web 选择「保存为属主密钥」，CLI 使用 `coco-benchmark keys save team-a --owner 张三 --endpoint https://api.siliconflow.cn/v1`。在同一端点下，可为任意模型和词表选用这把密钥。命名模板不携带属主或密钥引用。参见[保存并复用模板与密钥](../README.md#保存并复用模板与密钥)。

运行 `coco-benchmark studio` 打开配置与执行工作台，或运行 `coco-benchmark presets` 搜索配置单。参见 [Web 工作台](../README.md#web-工作台) 和 [CLI 快速指南](../README.md#cli-快速指南)。

`coco-benchmark steady smoke --concurrency 10 --total-requests 40` 默认预览持续并发。按 [请求调度](../README.md#请求调度) 选择等间隔、泊松到达或旧版同步轮次。使用 `--execute` 才会发压。

使用 `coco-benchmark steady mixed` 预览 70 条短输入、30 条长输入和 2 条预热。工作台可在「输入长度分布」选择「长短混合」。详见[配置各档占比与输出上限](../README.md#长短混合)。在核验结果的 `sla.steady.buckets` 中，`measured` 是计划测量条数，`completed` 是实际完成测量条数，`warmup_completed` 单独列出。

可通过 [自由组合测试场景](../README.md#自由组合测试场景) 同时使用 `--texts-file`、`--stages`、`--grow-tools`、`--bucket` 和 `--schedule`。工具输入可由 `--auto-tools` 生成或通过 `--tool-context` 传入。分阶段报告中的 `maximum` 表示所在档的最终长度，`stage` 表示百分比，`input_tokens` 表示该阶段实际计划长度。请求详情中的历史调用数和模型本次输出的调用数分别统计。

工作台点击「提前终止并生成报告」，或在 `steady --execute` 运行期间按 Ctrl+C，等待核验完成。CLI 返回 130 并打印报告目录。详见[提前终止并生成报告](../README.md#提前终止并生成报告)。

### 稳态高级设置

- [会话与客户端 SLA](../README.md#会话与客户端-sla) 提供可复制的 YAML、默认阈值和最大请求量示例。`steady` 与 `run` 支持 `--sla` 独立配置文件，留空保留默认阈值。稳态配置单顶层可写 `sla`，命令行单项覆盖同名阈值。
- `steady` 使用 `--session-turns`、`--think-ms`、`--session-limit` 配置连续文本对话。报告的 `sla.steady.session` 区分续接和未发出的阻断请求。工具历史仅回放。
- [按 SLA 搜索最大并发](../README.md#按-sla-搜索最大并发) 使用 `--concurrency 16 --max-step 16 --max-concurrency 64 --total-requests 100 --tpot-ms 20`。YAML 使用 `load.concurrency`、`search.max_step` 和可选 `search.max_concurrency`。所有门槛同时达标才升压，单项越界即折半，最终复测最高达标并发。缓存校准由 `--cache-retries` 单独控制。
- [运行中调整并发和 SLA](../README.md#运行中调整并发和-sla) 使用工作台实时面板或 `steady --control-file live.yaml`。并发影响待发请求，最终 SLA 对本轮统一生效。调整记录写入 `input_contract.replay.adjustments` 和 `run.json`，自适应搜索放弃旧边界并在原预算内重启。
- 查看 `series-*.json` 的 `capacity.status`。相邻并发已确认记为 `boundary`，达到搜索上限记为 `ceiling`。没有达标点、证据不足、复测未通过和主动停止分别为 `no_pass`、`inconclusive`、`unconfirmed`、`stopped`，调整后搜索预算不足记为 `budget`。这些情况的 `best` 为空。复测成功后读取 `best.concurrency`、`best.confirmed_successful_qps`、`best.confirmed_qps`（达标 QPS）、`best.confirmed_output_tps` 和 `best.stable`。每轮单独核验。
- 工作台和 `steady` 只使用客户端事件判定 SLA。历史 `metrics` 配置不触发网络采集。自动搜索默认单列缓存结果，若还需缓存命中率达标，设置 `search.require_cache: true` 或 `--require-cache`。固定并发与旧列表沿用联合判定。
- 短请求可用 `steady smoke --input-tokens 128 --concurrency 256 --total-requests 1024 --max-step 256` 预览。上限留空按计划预算推算，也可填 `--max-concurrency 512`。持续并发搜索若实测峰值低于目标则记为 `underfilled`，不推荐最大并发。复测的客户端峰值为 `best.confirmed_peak`。
- [导入数据与排队](../README.md#导入数据与排队) 说明 CSV、JSON 与 JSONL 字段选择。此处 `steady --dataset` 接受数据文件，旧版 `run --dataset` 仍使用协议数据包。工作台队列仅保留在当前工作台进程中。

### 离线报告界面

```bash
coco-benchmark ui results/window-demo
coco-benchmark ui results --port 8731
coco-benchmark ui results/window-demo --export window-demo.html
```

前两种方式任选一种。打开终端打印的 127.0.0.1 地址，按 Ctrl+C 停止。目录可以是一次运行，也可以是多个运行的直接父目录。启动时按回执修改时间从新到旧列出，新增目录后重启查看器。目录中须有 receipt.json，核心文件不支持符号链接。查看器只读本地数据，无需连接模型、配置密钥或访问外部静态资源。

- 有测量窗时默认进入测量窗，顶部可切换整轮。证据核验、SLA 和客户端调度分别显示。证据不一致时只给出差异，不展示未经核验的指标。部分核验显示局限。整轮 SLA 标记综合请求失败、显式窗口门槛与缺失观测，不等同于整轮稳定性。
- 时间线展示整轮，横轴相对回放起点。计划、发起、完成按等宽时间段计数并折算每秒速率，在途按区间交集计时。图表随宽度聚合，概要直接来自离线复算。点击指标查看分母和口径。
- 拖选图表或输入起止毫秒，仅过滤当前范围内的计划样本、延迟分布和明细，不改变顶部数值。分布仅含成功且在截止前完成的样本。分片间隔展示请求内 p99 的跨请求分位数。点击表头排序，点击请求查看相对尝试开始的事件时间。
- 导出会把所选目录中全部运行的摘要和事件时间线嵌入新 HTML，不覆盖已有文件。快照可断网打开，显示生成时的核验结果。保留原始目录才能再次核验。导出物省略请求和响应正文、工具参数、错误原文及认证配置，仍包含运行标识、模型、请求 ID、错误分类和时间数据，分享前请审查。大目录建议按单次运行导出。
- 源码仓库附 `python examples/demo_reports.py`，在 results/viewer-demo 下生成正常、部分失败、跨窗、缺 usage、精简采样、事件被修改六类模拟样本。重复生成请另指定新的输出目录，例如 `python examples/demo_reports.py results/another-demo`。

### 产物清单

每次运行写入 `results/<run-id>/`：

- `events.jsonl`：原始规范事件，是重新计算指标的事实来源。
- `requests.jsonl`：每请求 E2E、TTFT、输出间隔、token usage 和错误。
- `run.json`：endpoint、model、协议能力和运行摘要。
- `engine_metrics.jsonl`：可选的规范化 Prometheus 引擎与硬件指标。
- `receipt.json`：可机器校验的 `BenchmarkRunReceipt`，用于判断实验输入、运行状态、SLA、稳定性、客户端健康和 artifact 完整性。
- `receipt.sha256` 保存 receipt.json 原始字节的 SHA-256。

`--engine` 支持 `vllm`、`vllm-ascend` 和 `mindie`。未指定
`--metrics-endpoint` 时不会启动指标采集。采集失败会产生 warning，但不会把推理请求结果改写为失败。

OpenAI SSE 通常暴露的是 chunk，不是真实 token 边界。因此：

- `output_granularity=token` 才表示真实 ITL。
- `output_granularity=chunk` 表示 inter-chunk latency，不能标成 token ITL。
- 请求失败且没有输出时，TTFT 和输出间隔为空是正确结果。

## 7. 常见问题

### 所有请求都是 502

先检查 `/v1/models`。502 通常表示网关后面的推理服务未就绪或已经退出。

### 连接被拒绝

目标 endpoint 没有进程监听。benchmark 不负责启动 vLLM 或 SGLang。

### 模型不存在或返回多个模型

使用 `/v1/models` 返回的 ID，不需要修改数据集。多个模型时追加 `--model <id>`。

### 所有请求都是 400

查看最终 `Diagnostics` 中的 `Error sample`，以及 `requests.jsonl` 的 `error_message`。
benchmark 会保留服务端返回的错误正文，并将常见的上下文长度超限归类为
`context_overflow`。如果数据集长度超过 `/v1/models` 返回的 `max_model_len`，应降低数据集
`length.max_tokens`，或者使用支持对应上下文长度的推理配置。

合成 workload 默认包含工具 schema，并保留记录中的 `tool_choice=auto`。如果 vLLM 没有启用
自动工具选择和对应 tool parser，可先用以下方式测量不触发工具调用的推理性能：

```bash
coco-benchmark run 127.0.0.1:8000 openai-chat \
  --dataset datasets/generated/example \
  --dataset-id example-v1 \
  --request-config config/request.no-tools.yaml
```

对应请求配置使用 `tools.mode: none`。如果需要评估真实 function call 行为，应在 vLLM
启动参数中启用与模型匹配的自动工具选择和 tool parser，并使用 `tools.mode: auto`。

### 生成速度慢

长上下文构建会多次调用 tokenizer。先用较小的 `max_tokens` 验证配置，再生成 200K+ 数据集。
