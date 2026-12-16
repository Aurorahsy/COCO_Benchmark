# COCO Benchmark

COCO Benchmark 是面向有状态、长上下文 LLM 在线推理服务的性能评测工具。它生成带连续语义、渐进上下文、Skill 指令和 Tool Schema 的协议绑定请求链，并按可复现的到达时序回放到推理接口。

可直接查看 [Web 工作台](#web-工作台)、[CLI 快速指南](#cli-快速指南) 和 [自定义 YAML](#自定义-yaml)。

当前 MVP 支持以下功能。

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

先进入包含 `pyproject.toml` 的代码仓库目录。以下命令使用 Python 3.11 或更高版本。已有可用的 `.venv` 时，直接激活即可。从旧版升级请先执行一次 `uv pip install --python .venv -e '.[tokenizers]'` 补齐系统凭据库依赖，等原任务结束后再重启工作台。

### 已有项目环境

macOS 或 Linux 下执行

```bash
source .venv/bin/activate
coco-benchmark steady smoke
```

Windows PowerShell 下执行

```powershell
.\.venv\Scripts\Activate.ps1
coco-benchmark steady smoke
```

看到「预览完成」即可启动 `coco-benchmark studio`。每次打开新终端需重新激活，也可以直接运行 `.venv/bin/coco-benchmark studio`，Windows 下用 `.\.venv\Scripts\coco-benchmark.exe studio`。

### 使用 uv 首次安装

仅在项目还没有 `.venv` 时运行第一行。第二行安装项目和 Hugging Face 分词依赖。安装后按上面的步骤激活并验证。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e '.[tokenizers]'
```

开发和测试可改用 `uv pip install --python .venv -e '.[dev,tokenizers]'`。需要分析工具时再加 `analysis`。

> 遇到 `externally-managed-environment` 时请检查是否使用了全局 Python。uv 创建的虚拟环境可能没有 pip，遇到 `No module named pip` 也可直接用上面的 `uv pip install --python .venv` 安装命令。无需使用 `--break-system-packages`。

### 使用 Conda 安装

已使用 Conda 的用户可单独选择这套命令。

```bash
conda create -n coco-benchmark python=3.12 pip -y
conda activate coco-benchmark
python -m pip install -e '.[tokenizers]'
coco-benchmark steady smoke
```

## Web 工作台

安装后从项目目录运行以下命令，打开终端显示的本机地址。想固定端口可用 `coco-benchmark studio --port 8732`。工作台只监听 127.0.0.1，按 Ctrl+C 可退出。

```bash
coco-benchmark studio
```

1. 选择「已有模板」，或点击「新建」「导入 YAML」。第一次离线试用可选「离线演练」并点击「校验并预览」。需要真实模板时先按[安装指南](#安装)装好分词依赖。
2. 填写标准服务地址或完整 POST 地址、模型名。默认地址为[硅基流动](https://docs.siliconflow.cn/docs/api/chat-completions-post)的 `https://api.siliconflow.cn/v1`。模型名是可编辑示例，请按账户可用模型修改并匹配词表。
3. 在「认证方式」选择临时输入、属主密钥或匿名访问。首次填写 API Key 后点击「保存为属主密钥」，输入属主名和可选的密钥名。以后直接在下拉框按属主选择。切换密钥保留模型、Tokenizer 和负载参数，切换词表或同一端点的模板也保留当前认证。修改端点会清空临时密钥并要求重新选择认证。
4. 填写 Hugging Face 仓库首页链接或 `组织/模型`，也支持相同下载协议的 HTTPS 仓库。填写别名并保存后，下次可在「词表来源」直接选用。别名文件为启动目录下的 `.private/tokenizers.yaml`。
5. 在「请求内容与增长」独立选择[测量文本、工具历史和增长阶段](#自由组合测试场景)。在「并发与缓存目标」设置调度、并发、总条数或测量组数、输入长度、输出策略和缓存目标。要持续保持 10 个请求在途，选「持续并发 · 完成即补位」，将目标并发设为 10，总条数设为 40 或更多。在「输入长度分布」中可选定长或[长短混合](#长短混合)。右侧显示各档预热和测量条数、总输入和输出预算。点击「另存为模板」可保存负载、端点、模型、词表与工具历史。认证方式独立选择。
6. 「校验并预览」会按完整模板逐条验证输入与前缀，远程仓库可能下载分词文件。预览不发推理请求，可下载 YAML 供 CLI 使用。核对目标、模型、请求量和预算后点击「开始压测」并确认。**启动会实际调用服务，可能计费。**

### 刷新和查看运行进度

第 5 步可选配[会话与客户端 SLA](#会话与客户端-sla)，也可[导入数据与排队](#导入数据与排队)。保持工作台进程运行，刷新或重新打开同一端口的 `/studio` 会直接显示当前任务。页面每秒更新，断线自动重连，不会重复发压。关闭浏览器不会停止任务。完成后点击「查看完整报告」，或从「历史报告」进入。默认结果目录为 `results/`。

- 面板分别显示已发出、已完成和失败数，以及预热进度或同步轮次、实时在途与峰值、平均 TTFT、平均 TPOT、输出 TPS 和完成 QPS。曲线保留本次打开页面后最近 60 个采样点。累计性能指标包括预热，缺样本显示「—」。客户端单请求 SLA 单列已测量的通过、未达标和未知条数，不含预热。运行中修改阈值会重算本轮计数。
- 悬停或轻触任意实时曲线，五张图会同步标记同一采样点。浮层显示浏览器本地采样时间、运行耗时、当时的指标值、样本数或并发峰值、轮次和请求进度。用左右方向键逐点查看，Home 和 End 跳到最早和最新的采样，Esc 关闭。缺失样本处断开曲线。
- TTFT 以首个文本、推理或工具增量所在分片为准。TPOT 统计成功且有有效输出用量的请求。输出 TPS 为成功结束请求的已知输出 token 总量除以运行秒数，完成 QPS 包括失败请求。流尚未结束时 TPS 可能滞后。
- 若另一个本机进程正在运行稳态压测，可用 `coco-benchmark studio --port 8733 --output-dir results --follow-run <运行目录的 UUID>` 只读跟踪。保留原进程。该模式按已落盘的事件和请求摘要更新，TTFT 仅覆盖已结束请求，可能有写盘延迟，总量以最终报告为准。无法从日志恢复已停止的执行进程。

### 提前终止并生成报告

在运行面板右上角点击 **提前终止并生成报告** 并确认。工作台停止补发、取消在途请求，写完记录并核验后显示 **查看部分报告**。等待期间可以刷新。只有启动任务的新版工作台能终止该任务，旧进程及 `--follow-run` 只读跟踪没有此按钮。已发出的请求仍可能在服务端继续执行或计费。

例如总计划 40 条，终止前已发出 20 条、完成 17 条。报告列出完成 17 条、取消 3 条、未发出 20 条。真实失败计入已完成，取消和未发出均不计入失败。TTFT、TPOT、用量和请求明细只使用已完成记录。QPS 与 TPS 按开始到终止的实际时长折算，包含预热。稳态命中率仅用已完成的测量请求。部分报告保留明确失败，其他情况显示证据不足，不判整轮达标。未完成任何请求时仍保存终止记录。

## CLI 快速指南

### 搜索和使用预设

```bash
coco-benchmark presets
coco-benchmark presets 并发
coco-benchmark presets JSON
coco-benchmark steady smoke
coco-benchmark presets silicon --save bench.yaml
coco-benchmark steady --config bench.yaml
```

支持按名称、说明和模型名搜索。保存预设会创建新文件，不覆盖已有文件。省略预设名时 `steady` 默认预览 smoke。

| 预设 | 并发 × 测量组数 | 用途 |
| --- | --- | --- |
| smoke | 2 × 3 | 本地开发词表，预览无需联网 |
| mixed | 2 × 50 | 开发词表，2 条预热，70 条短输入长输出、30 条长输入短输出 |
| silicon | 2 × 3 | 硅基流动示例，1024 输入，75% 前缀 |
| parallel | 8 × 10 | 4096 输入，90% 前缀，含预热共 88 次请求 |
| tools | 2 × 3 | 兼容旧版 CLI 的完整工具示例，Web 在第 3 步单独选择工具 |

### 会话与客户端 SLA

Web 在第 5 步按需展开各项，保留默认值即可继续用原来的单轮配置。CLI 的 `steady` 可读整份 YAML，也可以只传想改的参数。以下命令只预览，实际压测需另加 `--execute`，请先确认推理地址、模型、词表和最大请求量。

```bash
coco-benchmark steady smoke --session-turns 3 --think-ms 250 --session-limit 8192
coco-benchmark steady smoke --concurrency 16 --max-step 16 --max-concurrency 64 --total-requests 100 --tpot-ms 20
coco-benchmark steady smoke --concurrency 256 --input-tokens 128 --total-requests 1024 --max-step 256 --max-concurrency 512 --tpot-ms 20
```

**SLA 可留空。** 省略 `sla`、写 `sla:` 或 `sla: {}`、单项留空时沿用默认值。单请求默认要求 TTFT ≤ 2000 ms、TPOT ≤ 200 ms、端到端 ≤ 30000 ms、输出间隔 P99 ≤ 200 ms。最低解码速度、整轮 TTFT P90 和联合达标率默认不设限。Web 达标率填百分数，YAML 与 CLI 填 0 到 1。稳态判定始终逐条检查测量请求，额外的整轮门槛包含预热，不能抵消个别测量请求失败。

以下可单独存为 `sla.yaml`，也可直接合并到压测配置顶层。`steady` 和原有 `run` 都接受 `--sla sla.yaml`。独立文件替换配置单的 SLA，命令行单项参数优先。如 `coco-benchmark steady smoke --sla sla.yaml --tpot-ms 80`。

```yaml
sla:
  ttft_ms: 1500
  tpot_ms: 100
  e2e_ms: 30000
  inter_output_p99_ms: 200
  min_decode_tps:
  ttft_p90_ms: 1200
  min_goodput_ratio: 0.95
```

#### 按 SLA 搜索最大并发

Web 在第 4 步填写起始并发和每轮总条数，在第 5 步「自动升压与缓存校准」填写**最大步进并发**，可选填搜索上限。最大步进留空时只测试第 4 步设置的并发。CLI 对应 `--concurrency`、`--max-step` 和 `--max-concurrency`。下面的 YAML 可以直接保存为 `capacity.yaml`，使用 `coco-benchmark steady --config capacity.yaml` 离线预览。正式执行前请更换模型、端点与词表并确认费用。

```yaml
model: demo
tokenizer: {simple: true}
load:
  concurrency: 16
  total_requests: 100
  input_tokens: 512
  max_output_tokens: 32
sla:
  tpot_ms: 20
search:
  max_step: 16
  max_concurrency: 64
cache_retries: 0
```

- 全部启用的 SLA 约束须同时满足，等于阈值算达标。沿用逐条测量和可选整轮门槛。每次通过后最多增加一个步进，任一 SLA 超限即在最近通过和超限的并发之间折半，直到两者相差 1。首次即超限时先向下找达标点。最终复测最高达标并发，报告该点的成功 QPS、达标 QPS 和输出 TPS。
- 例如 TPOT 上限 20 ms，32 并发出现 21 ms，31 并发最慢为 19 ms，其余约束都通过。搜索依次测试 `16 → 32 → 24 → 28 → 30 → 31`，复测 31 通过后选 31。更低并发的 QPS 即使更高，也不改变选择。搜索假设同一负载随并发升高从达标转为超限。若搜索上限仍全部通过，只能确认测到的上限，尚未找到超限点。
- Web、CLI 和 YAML 的起始并发、最大步进、搜索上限和运行中调整均可超过 128。省略 `--max-concurrency` 或将 YAML 的 `search.max_concurrency` 留空时，系统按每轮请求量、预热、测量文本、会话和输入预算计算可测范围。单档定长 1,024 条，未指定测量文本且不续轮，理论上限为 1,023。此时只剩一条测量请求，建议显式填 512 或增加总条数以保留足够样本。
- 每个并发独立预热。若要测持续并发容量，请选持续并发。客户端在途峰值未达到目标时停止搜索并标记 `underfilled`。等间隔或泊松调度搜索的是在途上限，实际在途数可能更低。旧版 `search: [1, 2, 4]` 和 `--search 1,2,4` 仍按原列表测试。
- **自动搜索的通过条件**默认按客户端 SLA 逐条判定。缓存命中率单独报告，缺少缓存用量不会影响客户端延迟判定。如果需要两项都达标，选择「客户端 SLA 和逐请求缓存命中率」，CLI 加 `--require-cache`，或在 YAML 的 `search` 下加 `require_cache: true`。固定并发与旧版列表仍保留缓存联合判定。
- **缓存校准**默认关闭。顶层 `cache_retries: 1` 表示每个并发最多增加一次完整校准，可填 0–5。测量命中率中位数超出容差时，下一轮调整共享前缀，单次最多 5 个百分点，累计最多 25 个百分点。逐请求目标与容差保持原值。开启缓存约束后，缓存未通过或用量缺失会停止搜索。强制输出不符、客户端调度异常、必需指标缺失、请求失败或会话阻断也不能用来确认通过。中断或复测未通过不推荐并发。
- 预览按可能的搜索路径计算最大发送量。上例每轮 100 条，最多 9 轮共 900 条，若每个并发允许一次额外校准则最多 17 轮共 1700 条，均含最终复测。每轮有独立报告。`series-<id>.json` 保存各轮并发、超限指标、缓存校准和吞吐。查看 `capacity.status`、`best.concurrency`、`best.confirmed_successful_qps` 和 `best.confirmed_output_tps`。稳定性由 `best.stable` 单独给出。

#### 运行中调整并发和 SLA

在运行面板点击 **调整并发与 SLA**，填入新的目标和阈值，再点 **应用调整**。页面会显示当前目标并发和调整次数。刷新后仍可修改同一个工作台启动的任务。已切换任务或轮次、已有其他修改时，请重新打开面板确认当前值。外部日志跟踪保持只读。

- 持续并发会为尚未派发的请求增加通道。降低并发时保留在途请求，等在途数回落后再补位。预热、会话依赖与到达速率继续生效，同步轮次从下一批调整。修改并发不会改变本轮总条数、预热量、问题顺序或输出预算。请求全部发出后只能改 SLA。
- 本轮已完成和后续样本统一按最终 SLA 重算。前面已出报告的轮次保留各自阈值。报告记录修改时间、已完成数量、并发和阈值变化。修改轮次的吞吐仅描述本轮实测结果。
- 自适应搜索会排除手动改过的轮次，清空旧边界，在已确认的轮数与请求数预算内从新目标重新搜索。预算不足则保留各轮报告并标记 `budget`，不宣称找到最大并发。旧版固定列表或单独校准任务改动后，本轮完成即结束。

CLI 启动时加 `--control-file live.yaml`。例如先执行下面的预览，换成自己的服务配置并确认请求预算后，再加 `--execute` 启动。

```bash
coco-benchmark steady --config capacity.yaml --control-file live.yaml
```

压测期间新建或修改 `live.yaml`，保存后约每 0.25 秒检查一次。若文件启动前已存在，进入可调状态后会读取一次。仅提供希望更新的字段。未提供的阈值保持不变，单个阈值设为 `null` 恢复默认。文件只接受 `concurrency`、`sla`，最大 8 KiB。建议先写临时文件再整体替换。

```yaml
concurrency: 24
sla:
  tpot_ms: 20
  ttft_ms: 1500
  min_goodput_ratio: 0.95
```

#### 连续会话与客户端观测

**真实文本会话**将「每个会话最多几轮」设为 2 以上。预热独立，测量按输入档交错安排会话，总条数已包含续轮。同一会话在前一轮结束并等待思考时间后，携带完整历史和真实文本回复发送下一条。链间可并行，等待父轮时在途数可能低于并发上限。首轮用预览输入，后续按实际历史重新计数，渐进阶段长度是续轮最低目标。历史变长会影响实际缓存比例和输入费用。请使用完整聊天模板并按部署上下文设置输入上限，另预留生成空间。模型请求调用工具、回复为空、父轮失败或超限时，依赖轮次记为阻断，未发出且不计为 API 失败。可使用固定回放历史，连续会话请关闭分阶段追加模拟工具历史。本版不执行真实工具。

**客户端观测**使用本次压测发起请求、收到输出和结束请求的时间计算在途数与延迟，包含网络和网关耗时。Web 工作台和 `steady` 不访问 Prometheus，也不从推理地址推断采集端口。旧模板的 `metrics` 配置会被忽略。`client_sla` 表示客户端判定，`cache` 表示接口返回的缓存用量是否达标，`best.confirmed_peak` 是复测的客户端在途峰值。峰值不代表全程维持该并发。独立的 `run` 命令仍可显式启用引擎诊断。

### 导入数据与排队

Web 在「自定义文本」中先填字段，如 `question,messages.0.content`，再导入 UTF-8 CSV（含表头）、JSON 对象数组或 JSONL。默认字段为 `text`，TXT 仍按行读取。多列依次用空格连接，字段内换行转为空格。请核对导入的文本再预览。Web 文件和保存的模板各限 128 KiB。模板和下载的 YAML 包含映射后的文本，请先移除敏感内容。

CLI 可用 `coco-benchmark steady smoke --dataset items.jsonl --fields question,messages.0.content --total-requests 60`。以下为 `steady --config` 的可选配置片段。数据路径相对 YAML 所在目录，文件格式可按后缀推断。不要同时设置 `dataset` 与 `texts`。每个测试档位都须有足够测量条数覆盖所有行，多余请求循环使用文本。

```yaml
dataset:
  path: items.jsonl
  format: jsonl
  fields: [question, messages.0.content]
load:
  concurrency: 2
  total_requests: 60
  session_turns: 3
  think_ms: 250
  session_limit: 8192
metrics:
  endpoint: http://127.0.0.1:8000/metrics
  model: demo
  interval: 1
```

Web 运行时点击「＋ 配置下一项」，校验后点击「加入队列」并确认。每个任务使用独立子进程，同一工作台同时执行 1 项，最多按提交顺序等待 8 项。等待项可单独取消。终止当前项后会继续下一项，若不希望继续发压，请先取消等待项。刷新同一端口可以恢复监控，关闭网页不影响执行。队列和临时凭据只保存在内存中，退出工作台会清空等待队列并请求停止当前项，重启后可查看已落盘报告。

### 自由组合测试场景

在同一轮测试里，可以同时设置长短输入、到达时序、输出策略、自定义文本和逐步增长的工具历史。切换这些选项会保留当前服务、模型、认证与 Tokenizer。顶部的「已有模板」会载入整份配置，组合场景时直接使用第 3、4 步即可。

1. **测量文本**可用合成问题，或选择「自定义文本」粘贴内容、导入 UTF-8 TXT。每个非空行是一条问题。点击「每行测量一次」按当前预热数设置总条数。测量请求更多时按计划编号循环取行，更少时提示增加总量。预热不占用文本行。工具和文本会随请求发送、随模板和 YAML 保存，请移除敏感信息。
2. **工具调用**可关闭、自动生成或手写 JSON。自动模式构造 lookup 调用、参数和返回。手写模式接受 `{"tools":[...],"history":[...]}`，结构参考 [tools.yaml 中的 context](src/coco_benchmark/config/presets/tools.yaml)。选择「按阶段渐进」后，工具历史可以保持固定，也可以每阶段追加一组完整的调用与返回。手写历史保留首条 system 一次，复制其余消息并匹配新调用 ID。合成历史会在预算内扩充返回数据。分阶段工具历史由工作台预先构造，不执行工具。
3. **输入增长**选择「按阶段渐进」，填写 `50,75,100`。再到第 4 步选「长短混合」、填写每档最大输入及占比，并选择泊松到达、目标速率、并发和输出上限。「校验并预览」会列出每档每阶段输入、历史调用次数、预热和测量条数。
4. **长度预算**覆盖完整聊天模板、工具定义、历史 JSON、工具返回和当前问题。自定义问题原样保留在末尾，前面会加入共享前缀、分叉标识与填充文本。若历史放不进前缀或问题放不进剩余空间，预览会拒绝启动。可增加输入长度或首阶段百分比，调整缓存目标，或缩短文本。

以下命令只在本地预览。第二条需自行准备两个文件，`context.json` 直接写工具上下文对象。

```bash
coco-benchmark steady mixed --total-requests 26 --schedule poisson --rps 2 --stages 50,75,100 --auto-tools --grow-tools
coco-benchmark steady smoke --input-tokens 4096 --total-requests 100 --texts-file prompts.txt --tool-context context.json --stages 50,100 --grow-tools
```

`--no-tools` 移除已选配置的工具和历史。`--no-grow-tools` 保留同一份历史。以下是可保存为 `compose.yaml` 的完整演练配置，运行 `coco-benchmark steady --config compose.yaml` 即可预览。

```yaml
model: demo
tokenizer: {simple: true}
texts: ["请总结", "比较结果", "列出差异"]
context: {auto: true, grow: true}
load:
  schedule: poisson
  requests_per_second: 2
  concurrency: 2
  total_requests: 26
  stages: [50, 75, 100]
  buckets:
    - {input_tokens: 512, weight: 0.7, max_output_tokens: 128}
    - {input_tokens: 2048, weight: 0.3, max_output_tokens: 32}
```

阶段为递增整数百分比，以 100 结束。预热条数为并发数和「档位数 × 阶段数」中的较大值，后者最多 128。每个组合独立预热且至少测量一次。测量先按档分配，再均分到各阶段，余数优先前面的阶段。上例共 6 条预热、20 条测量。

| 阶段 | 短档输入 / 测量条数 | 长档输入 / 测量条数 | 每条历史调用数 |
| --- | --- | --- | --- |
| 50% | 256 / 5 | 1024 / 2 | 1 |
| 75% | 384 / 5 | 1536 / 2 | 2 |
| 100% | 512 / 4 | 2048 / 2 | 3 |

预热会覆盖所有阶段，测量按阶段安排。持续并发、等间隔和泊松允许阶段在途重叠，各档可独立补位，完成顺序可能不同。报告按最大输入和阶段分开统计。同一长度由不同档位达到时，保留各自的输出上限和缓存前缀。实际发压前请换为部署模型和匹配的词表，确认服务支持工具调用。

### 长短混合

在「已有模板」选择「长短混合」即可离线预览。也可在当前配置的第 4 步切换「输入长度分布」，保留已选模型、词表与认证。点击「添加档位」填写每档的目标输入长度、测量占比和输出上限。若所有输入都用相同输出长度，选择「统一上限」。需要实际输出到指定长度时，再开启「强制达到上限」，并确认服务支持 `ignore_eos`。

```bash
coco-benchmark steady mixed
coco-benchmark steady mixed --max-output-tokens 64 --force-max
coco-benchmark steady smoke --total-requests 102 --bucket 512:0.7:128 --bucket 2048:0.3:32
coco-benchmark steady mixed --schedule poisson --rps 2 --seed 42
coco-benchmark steady mixed --input-tokens 1024 --max-output-tokens 64
```

以上命令只做预览。`mixed` 使用开发词表，正式压测前请换成服务对应的 Tokenizer。重复指定 `--bucket 输入长度:占比:输出上限` 会替换原有档位。各档可同时省略输出上限，使用统一上限。`--max-output-tokens` 会覆盖所有档位，`--input-tokens` 切回定长。也可用 `coco-benchmark presets mixed --save mixed.yaml` 导出完整配置。

```yaml
load:
  concurrency: 2
  total_requests: 102
  schedule: continuous
  buckets:
    - {input_tokens: 512, weight: 0.7, max_output_tokens: 128}
    - {input_tokens: 2048, weight: 0.3, max_output_tokens: 32}
```

- `load.buckets` 替代 `load.input_tokens`。设置 2 到 128 个不同的输入长度。Web 填写百分比，CLI 和 YAML 使用小数，权重均为正且合计为 1。统一输出时移除各档的 `max_output_tokens`，在 `load` 下设置一次，默认 32。
- 未启用渐进时，预热条数取并发数和档位数中的较大值。每档先分配一条预热，剩余预热与测量分别按占比分配。先取整数部分，余数从大到小补齐，同余数优先短输入。每档至少要分到一条测量。上例总输入 99,840 tokens，输出上限合计 10,080 tokens，均含预热。
- 每档共享独立前缀。持续并发和速率调度在该档首条预热结束后即可补发同档测量。仅剩等待预热的档位时，在途数可能暂时低于上限。同步轮次会等全部预热结束。切换时序和泊松种子不改变测量配额，实际发出顺序受预热耗时影响。
- 报告的「分档测量」列出各档完成量、缓存达标数、TTFT 和 TPOT 的 P90、服务返回的输入长度偏差与用量缺失。输入偏差用于诊断词表差异，缓存命中率按服务返回的实际用量逐条判定。提前终止保留各档原计划和已完成数。

### 请求调度

Web、CLI 和 YAML 使用同一套配置。下列命令只预览，确认要发压后加 `--execute`。

```bash
coco-benchmark steady smoke --concurrency 10 --total-requests 40 --schedule continuous
coco-benchmark steady smoke --concurrency 10 --total-requests 40 --schedule steady --rps 2
coco-benchmark steady smoke --concurrency 10 --total-requests 40 --schedule poisson --rps 2 --seed 42
coco-benchmark steady smoke --concurrency 10 --total-requests 40 --schedule waves
```

| Web 选项 | `load.schedule` | 调度行为 |
| --- | --- | --- |
| 持续并发（默认） | `continuous` | 填满并发后，任一请求结束立即取下一条。开始、补位间隙和最后收尾时在途数可低于目标。 |
| 等间隔到达 | `steady` | 按 `load.requests_per_second` 固定间隔安排请求。并发数是上限。 |
| 泊松到达 | `poisson` | 按相同速率生成指数分布的间隔，`load.seed` 默认为 42。并发数是上限。 |
| 同步轮次 | `waves` | 复现旧版行为。等待整轮结束，再同时发下一轮。 |

例如 10 并发共 40 条，持续模式完成 8 条后会补到累计发出 18 条、在途 10 条。发完第 40 条后进入收尾，不再补发。全程平均在途包含启动和收尾，短测可增加总条数以延长满载阶段。在途数只统计这个客户端发出且尚未结束的请求。

等间隔和泊松模式从第一条预热开始按毫秒计划到达，达到并发上限会排队。目标速率不保证实际吞吐。未写 `schedule` 的历史配置使用新默认值，重现旧实验请显式选 `waves`。旧回执仍按原同步规则核验。

### 保存并复用模板与密钥

Web 和 CLI 在同一启动目录下共享模板、词表别名与属主密钥。顶部「我的模板」只列本机保存的压测方案。「认证方式」按属主列密钥。「词表来源」列 Tokenizer 别名。点击「刷新列表」可读取其他窗口或 CLI 新保存的项目，并保留表单编辑。

以下示例先保存配置，再进行预览，不发送推理请求。

```bash
coco-benchmark steady smoke --concurrency 2 --total-requests 7 --max-output-tokens 32 --force-max --save-template quick7
coco-benchmark steady quick7
coco-benchmark steady quick7 --rounds 2 --no-force-max
coco-benchmark presets quick7 --save quick7.yaml
coco-benchmark presets --import quick7.yaml --name imported7
```

`--save-template` 单独使用只保存配置。自定义模板写入 `.private/templates/`，不会覆盖同名模板。导入或分享前请检查工具与历史内容。共享模板支持仓库、别名或开发词表，不读取本地路径、环境变量或密钥文件。高级配置可直接用 `steady --config`。

```bash
coco-benchmark keys save team-a --owner 张三 --endpoint https://api.siliconflow.cn/v1
coco-benchmark keys list --owner 张三
coco-benchmark steady silicon --save-template shared
coco-benchmark steady shared --key-owner 张三
coco-benchmark steady shared --key-profile team-a
```

保存时在终端隐藏输入密钥。每个属主可保存多把密钥，密钥名称在同一启动目录下唯一。Web 留空密钥名称时使用属主名。CLI 省略 `--owner` 或读取没有属主字段的旧密钥时，以密钥名称为属主。只有该属主在当前端点恰好有一把可用密钥时才可用 `--key-owner`，多把时用 `--key-profile` 指定。自定义完整 POST 地址可用 `keys save team-b --owner 张三 --api-url URL`。删除用 `coco-benchmark keys remove team-a`。

API Key 仅写入 macOS 钥匙串、Windows 凭据管理器或 Linux Secret Service。系统凭据库不可用时请输入临时密钥。元数据目录 `.private/keys/` 只记录密钥名称、属主、随机标识和最终 POST 地址。其他地址的密钥不可用。属主用于分组，不提供系统账号隔离。

命名模板不保存认证信息。使用旧模板时会忽略其中的属主或密钥引用，保留原文件。Web 导入 YAML 时独立选择认证。预览后下载的 CLI 配置单可带本次选择的密钥名称，直接使用 `steady --config` 时按配置单执行。

### 正式运行

确认目标和费用后加 `--execute` 正式调用。下面三种方式任选一种。复用 Web 别名时在同一目录启动 CLI，并将 qwen7b 替换为已保存的名称。

```bash
coco-benchmark steady silicon --execute
coco-benchmark steady --config bench.yaml --execute
coco-benchmark steady silicon --alias qwen7b --model Qwen/Qwen2.5-7B-Instruct --execute
```

运行 `steady --execute` 时，进度开始后按一次 **Ctrl+C** 可[提前终止并生成报告](#提前终止并生成报告)。请等终端打印结果目录，退出码为 `130`。用 `coco-benchmark report results/<run-id>` 查看统计和 `early_stop` 计数。运行 `studio` 的终端用 Ctrl+C 退出工作台，Web 任务请使用页面按钮。

执行期间每秒向标准错误打印调度进度、完成数、失败数、在途数、TTFT、TPOT、输出 TPS 和耗时。可用 `--endpoint` 临时修改标准地址，修改后需重新输入密钥或显式指定匹配的 `--key-profile`。退出码 0 表示预览成功或稳态通过，1 表示未达标，2 表示配置或运行错误，3 表示缺少判定证据。执行结束打印结果路径，可用 `coco-benchmark ui results` 查看，或用 `coco-benchmark verify results/<run-id>` 离线核验。

### 自定义 YAML

```yaml
endpoint: https://api.siliconflow.cn/v1
model: Qwen/Qwen2.5-7B-Instruct
auth: {env: SILICONFLOW_API_KEY}
output_dir: ./results
tokenizer:
  repo: Qwen/Qwen2.5-7B-Instruct
  endpoint: https://huggingface.co
  revision: main
  cache_dir: ./.private/hub
load:
  concurrency: 2
  total_requests: 8
  schedule: continuous
  force_max: false
  input_tokens: 1024
  max_output_tokens: 64
  ratio: 0.75
  tolerance: 0.02
```

- 自定义推理路由用 `api_url` 替换顶层 `endpoint`。词表的 `tokenizer.endpoint` 可独立指向兼容镜像。远程模式使用 [Hub 文件下载](https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download)白名单，不下载模型权重，不执行远程代码。私有仓库可先准备本地文件。
- 将整个 tokenizer 段替换为 `tokenizer: {path: ./models/qwen}` 可离线加载目录，或使用 `tokenizer: {alias: qwen7b}`。只有 tokenizer.json 时可用 `tokenizer: {path: ./tokenizer.json, body_only: true}`，仅统计单条正文，缺少模板开销，禁用工具历史。路径相对 YAML 所在目录解析，支持绝对路径。
- `load.total_requests` 包含预热，须大于预热条数。单档且未启用渐进时预热条数等于并发数。2 并发共 7 条为 2 条预热、5 条测量。也可改为 `rounds: 3`，表示测量 3 × 并发数条。除同步轮次外，每组仅用于统计，组间可以重叠。每轮最多 20,000 条请求，计划输入总量不超过 16,777,216 tokens。按组数填写时最多 999 组。执行时另检查请求体字节预算。
- `load.force_max` 默认关闭，允许提前结束。开启后发送 `ignore_eos: true`，需服务端支持，可能增加费用。每条请求含预热均核对 `completion_tokens`，不等于上限则失败，缺用量记未知，不自动降级或补发。
- 认证六选一，支持 `{owner: 张三}`、`{profile: team-a}`、`{prompt: true}`、`{env: SILICONFLOW_API_KEY}`、`{file: ./.private/key.txt}`、`{disabled: true}`。请勿把明文 Key 写进 YAML。使用环境变量时需事先在本地设置对应变量。
- 工具上下文可参考 [tools.yaml](src/coco_benchmark/config/presets/tools.yaml)。`context.tools` 和 `context.history` 一起参与模板计数。历史调用保留函数名、JSON 参数和关联 ID。工具结果用字符串传入。工作台只回放历史，不执行工具。旧渐进链同样支持 `dataset.assets.history`。

### 缺少聊天模板怎么办

遇到 `tokenizer.chat_template is not set` 时，先确认选择的词表与部署模型匹配。更新代码后重启已有的 Studio 进程，刷新页面，重新选择词表别名并点击「校验并预览」。

- DeepSeek V4 保持「自动识别聊天模板」即可。仓库未提供模板时，根据模型类型和特殊 token 启用 [V4 Chat 格式](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/encoding) 的本地非思考模式估算。已有别名可继续用。模型名仍需单独填写。该选项不改变服务端思考设置，实际输入和缓存命中以服务端 usage 为准。
- V4 带工具的请求会计入定义、DSML 参数和工具结果。首次远程预览可能读取[固定版本的编码文件](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/encoding/encoding_dsv4.py)，校验 SHA-256 后只提取工具提示文本，不执行该文件。使用本地词表目录时需把该文件放在目录下的 `encoding/encoding_dsv4.py`。
- 其他缺模板的仓库可通过 YAML 指定与部署匹配的可信 Jinja 文件，例如 `tokenizer: {path: ./model, template_path: ./chat_template.jinja}`。使用 `repo` 或 `alias` 时也可指定 `template_path`，相对路径以 YAML 所在目录为准。旧版 build-dataset 对应字段为 `dataset.tokenization.template_path`。
- 只需估算单条正文时，在工作台显式选择「仅正文」或设置 `body_only: true`，需要 tokenizer.json。此模式不包含模板或特殊标记，不支持工具和历史消息。不会自动降级为正文计数。

### 如何判断稳态

最多 32 个工作线程共享异步发压任务，每个线程使用独立 HTTP 会话，可同时维护多个在途请求。[长短混合](#长短混合)按输入长度分配前缀。以下说明适用于未启用渐进的定长输入。持续并发和按速率到达时，所有并发请求共用本次生成的一个前缀，每条请求在分叉位置使用不同 token，逐条核对完整输入。前 N 条为预热，N 为并发数。任一通道完成预热就能继续测量，其他线程可仍在预热。同步轮次模式保留每条通道独立前缀，等本轮全部结束才发下一轮。两种前缀布局对缓存的压力不同，对比报告时需使用相同模式。每次新建计划会更换前缀标识，降低跨实验复用。若模板、长度或可用分叉词不满足条件，预览会拒绝发压。

- 构造前缀只代表可复用量。实测按单请求 `usage.prompt_tokens_details.cached_tokens / usage.prompt_tokens` 计算。75% ± 2 个百分点意味着每条均须在 73% 至 77% 之间。50% 和 100% 即使均值为 75%，该轮仍失败。没有可信用量时标未知。路由、缓存淘汰、分块和服务端模板均会影响实际结果。
- 要求所有预热请求成功，开启强制输出时也检查长度。测量阶段逐条检查缓存和单请求 SLA。任一明确失败优先，缺证据时不判通过。整轮吞吐包含预热。各统计组可查看命中范围、达标数、缺失数和发起时间差。
- `context_delta_tokens` 为完整输入减去仅保留当前用户正文的模板计数，展示所有请求的最小和最大增量。它已包含在输入预算中。生成工具调用的输出用量采用服务端 `completion_tokens`，缺失时保留未知，不再叠加 JSON 或分片计数。明细另列合并后的工具调用个数。

## 数据集生成与原有 CLI 回放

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
- 常规回放使用单进程 asyncio，稳态任务内部使用多线程，工作台为每个任务启动独立子进程。暂未提供多进程负载发生器。
- MindIE 与不同 NPU exporter 的原生指标名可能随版本变化，未知指标会保留在服务端但不会被猜测映射。

本项目采用 [MIT License](LICENSE)。
