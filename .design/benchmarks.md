# 模型评测套件与版本回归

```text
可信 JSON 清单 → 逐个打开模型 → 逐用例预热 → 冷热配对采样 → 原始 JSONL
                                                               ↓
基准 JSONL ───────────────────────────────→ 数据校验 → 分组、分位数、回归报告
```

[评测模块](../internal/bench/suite.go)复用[原生采样器](../internal/bench/run.go)和[计时边界](observability.md)。一次运行只加载一份权重并串行生成，完成该模型的全部用例后释放。测量范围不包括 TB、HTTP、并发吞吐和网络。

## 自描述产物（统一元数据）

所有评测与 benchmark 产物都携带同一份自描述元数据，类型与命名集中在 [`internal/artifact`](../internal/artifact/artifact.go)。读者与写者共用同一组结构体、常量和主机探针，拿到一份 JSON 就能看出模型、引擎版本、配置、机器与系统来源，不再需要口头确认是哪个环境产出的。

- 顶层 `schema` 标明种类与格式版本：`tingly-infer/eval-perf-v1`、`eval-baseline-v1`、`eval-report-v1`、`eval-comparison-v1`、`bench-mlx-v1`、`backends-v1`、`tokenizer-bench-v1`、`asr-bench-v1`、`suite-v1`/`capitals-v1`（bench JSONL 行）。
- 每个产物携带共享 `fingerprint`（`artifact.Fingerprint`），沿用原 `eval-perf-v1` 的键并补充可选自描述字段：

| 字段 | 内容 |
|---|---|
| `model_name` / `model_revision` / `model_family` / `model_file` | 模型名或仓库 ID、revision/commit、架构家族、权重文件名 |
| `model_sha256` / `projector_sha256` / `adapter_sha256` / `quant` | 权重、投影器、LoRA 的 SHA-256 与量化；MLX 等整仓库快照没有单文件摘要时用 `model_revision` 标识 |
| `engine` / `engine_version` / `go_version` / `module_version` / `runtime_version` | 引擎名与构建版本、Go 版本、模块版本、组合运行时串 |
| `config` | 引擎与运行配置：线程、上下文、设备、提示大小/token 预算、步数、重复次数、并发等（各产物写适用项） |
| `hardware` | `cpu_model`、`cores`、`ram_bytes`、`gpu`（引擎使用的 GPU/设备名，CPU 路径记 `none`）、起止 `loadavg_start`/`loadavg_end`、`shared_host` |
| `os` / `os_version` / `arch` / `date` | `GOOS/GOARCH`、系统版本（macOS 产品版本与 build、Linux 发行版与内核）、架构、UTC RFC3339 时间 |

- 详细模型描述使用共享 `artifact.Model`（`name`、`id`、`repo`、`revision`、`architecture`、`family`、`sha256`、`quantization`、`file_bytes`、`file_mib`、`file`、`projector_sha256`、`adapter_sha256`），出现在 `eval-perf`、`bench-mlx` 的顶层 `model` 段和每个 bench JSONL 行的 `model`。
- 新增字段全部可选：旧文件缺少它们仍能解析、显示与比较，`Mismatches()` 只在双方都记录时判定差异，并继续忽略 `date`、loadavg 与 `shared_host` 等易变溯源项。`artifact.Fingerprint.Validate()` 校验必需字段；`model_sha256` 非空时必须是 64 位十六进制。
- 主机探针集中在 [`internal/artifact/host.go`](../internal/artifact/host.go) 与平台文件：Linux 读 `/proc/cpuinfo`、`/proc/meminfo`、`/proc/loadavg`、`/etc/os-release`、`/proc/sys/kernel/osrelease` 与 `/proc/driver/nvidia`；macOS 无 CGO 经 `sysctl` 读 `machdep.cpu.brand_string`、`hw.memsize`、`kern.osproductversion`/`kern.osversion`、`vm.loadavg`，进程当前 RSS 用 `ps`、峰值 RSS 用 `getrusage`。macOS/Linux 采集逻辑是可注入探针，并在 Linux 单元测试中覆盖。
- 性能报告路径统一由 `artifact.PerfOutputPath` 生成：`eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json`。MLX bench 默认写入同一目录（`engine=mlx`、`engine_version=<mlx 版本>`，例如 `eval/perf/qwen2.5-0.5b-instruct-4bit.apple-m2-max-mlx-0.32.5-12t.json`），`MLX_OUT` 可指定其它路径。
- `eval-report` 按 `schema` 自动识别质量基线、eval-perf 报告、bench-mlx 报告（`bench-mlx-v1`，也直接读取无 schema 的旧 MLX bench JSON 并标记为 legacy）、分词器基准报告（`tokenizer-bench-v1`）与语音转文字基准报告（`asr-bench-v1`）；它们共用同一指纹显示逻辑。

## 从样本建立基准

从仓库根目录运行。默认[清单](../benchmark/smoke.json)使用 .local/qwen.gguf，包含单轮和多轮英文用例。首次使用可运行 task example:qwen:fetch 和 task llama:fetch。BENCH_HOST 由操作者填写，用于区分机器、芯片和动态库版本。

```sh
mkdir -p .local/bench
task bench:suite ROUNDS=20 BENCH_HOST=mac-m4-b13368 > .local/bench/base.jsonl
task bench:report INPUT=.local/bench/base.jsonl > .local/bench/base.json

# 切换到候选版本，在同一设备上重复
task bench:suite ROUNDS=20 BENCH_HOST=mac-m4-b13368 > .local/bench/new.jsonl
task bench:report INPUT=.local/bench/new.jsonl BASELINE=.local/bench/base.jsonl TOLERANCE=10 > .local/bench/comparison.json
```

只将采样成功且通过单独报告校验的原始 JSONL 作为基准。保留基准文件，后续运行使用新路径。报告命令离线运行，无需模型、动态库或 GPU。传入的 BASELINE 是原始数据文件，报告 JSON 只用于阅读和后续处理。新版单模型 `task bench` 也支持报告。M15 旧记录缺少轮数和用例摘要，需要重新采样。

## 清单契约

复制示例并指定 `SUITE=/path/to/suite.json`。相对权重路径按清单所在目录解析。models 与 cases 分别要求名字唯一，使用字母、数字、点、下划线和连字符。

```json
{
  "models": [
    {"name":"qwen-q8","path":"qwen.gguf"},
    {"name":"other","path":"other.gguf","uncached":true}
  ],
  "cases": [
    {
      "name":"geography",
      "messages":[{"role":"user","content":"Name the capital of France. Answer in English with only the city name."}],
      "max_tokens":12,
      "contains":"Paris"
    }
  ]
}
```

- 模型和清单均需可信。可选 sha256 为 64 位小写十六进制，加载后、生成前比对，防止跑错模型。需要解析前的内置摘要限制时追加 `-- -pinned-only`。
- 每个模型运行所有用例。前缀缓存默认一个槽，无法回退的模型应设置 uncached。每个用例先预热一轮并丢弃。冷请求清空该基准 Scope，热请求复用相同输入。默认 3 个记录轮次，可用 ROUNDS 指定。所有模型共用设备、库和窗口等启动参数。
- contains 可选，按区分大小写的子串检查可见文本。未通过即停止，丢弃不完整输出。输出 JSONL 记录权重和用例摘要、可见文本摘要、计时及共享 `fingerprint`（模型摘要/量化、引擎与版本、运行配置、CPU/RAM/GPU/OS/OS 版本与 loadavg），不写提示和正文。旧 JSONL 行没有 `fingerprint` 字段时仍可读取和比较。此检查只覆盖明确的行为断言。
- 模型名、用例名和 BENCH_HOST 会进入报告，避免填写敏感信息。用例摘要覆盖名称、消息、输出上限和断言。

## 比较语义

[报告实现](../internal/bench/report.go)按模型标签、用例、冷或热或无缓存分组。校验声明的工作负载数、轮次唯一性、配对、缓存记账、输出一致性；存在 `fingerprint` 的行还会校验其字段并拒绝同一文件内不一致的指纹。不同硬件标签、系统架构、Go 版本、GOMAXPROCS、模型摘要、模板摘要、渲染器、用例摘要、轮数、设备、卸载层数、后端、量化或窗口等配置拒绝直接比较。代码提交允许不同。`BENCH_HOST` 仍是操作者标签，用于区分机器、芯片和动态库版本；实际 CPU 型号、内存、GPU、OS 版本、引擎版本与负载也会自动写入 `fingerprint` 并在报告中显示。

分位数使用最近秩法，取排序后第 ceil(p × N) 个值。报告列出 TTFT 和总耗时 P50/P95、可用时的 llama.cpp 预填充 P50 和解码速率 P50。open_ms 在每组中重复展示一次加载的耗时，不参与回归判定。change_percent 为相对基准的原始变化百分比，吞吐量增长是改善。

默认容差 10%，可设置 TOLERANCE 为 0 至 100。任一延迟增幅或吞吐降幅超过容差、输出摘要或停止原因变化、输入输出 token 数变化、实际命中数变化均导致非零退出。兼容但存在回归时仍输出报告，failures 指出具体指标。缺失或不可比的数据直接报错。该默认值是演示配置。少量样本的 P95 很容易受系统负载干扰，正式阈值应在固定设备和功耗条件下多次测量后确定。

## 后端横向对比

```text
固定权重 + 固定提示 → 每个引擎独立子进程 → 预热丢弃 → N 轮采样 → 中位数与范围 → 表格 + JSON
```

[对比实现](../internal/bench/backends.go)和[命令](../script/bench/main.go)回答“同一个模型和提示，自持 `llama` 绑定需要多少时间”（2026-12-27 前还与 GoInfer CPU 对比，该后端已删除，当时的对比数字留在 [HISTORY](../HISTORY.md#2026-12-16--后端横向基准yzma--own--goinfer-cpu)）。命令为 `task bench:backends`，可用 MODEL、LIB、ENGINES=llama（默认；`own` 仍作为 `llama` 的别名接受，`cpu` 已拒绝）、REPS=3、PROMPTS=128,1024、TOKENS=64、THREADS=8、JSON=path 覆盖。

- 每个引擎在独立子进程中加载和推理。模型加载时间、`VmHWM` 峰值 RSS 不会跨引擎累计；自持绑定的进程级库句柄也只需要在一个进程内固定。
- 加载时间只覆盖打开模型（`Open`），不含首次请求建立上下文。每个提示先发一次丢弃的预热请求，再记录 REPS 次。
- 请求使用 greedy 采样（temperature 0）、关闭前缀和会话缓存，并断言零缓存命中、恰好生成 TOKENS 个 token；否则该引擎标记 failed 并给出原因，不写入可比的样本。
- TTFT 取请求观测器的首 token 时间；prefill_tok/s 统一定义为 prompt_tokens / TTFT，包含上下文建立和首 token 采样，因此可跨引擎比较；decode_tok/s 取观测器；wall 为 `Chat` 的墙钟时间；峰值 RSS 为子进程 `VmHWM`。
- 提示文本由所有引擎共享。运行前用第一个可用引擎在真实分词器上反复试探，把填充文本标定到目标 token 数；表格同时给出目标与实际 token 数。
- 缺少或无有效 `-lib`/`YZMA_LIB`/受管 `lib/` 目录的 llama 引擎标为 unavailable 并打印原因，其余引擎继续；库存在但模型、内存或绑定初始化失败标为 failed。只要有一个引擎完成测量命令就成功。每个引擎子进程默认有 10 分钟上限，避免加载或推理挂死拖住整轮。
- 报告记录机器、核数、RAM、GPU、OS 版本、起止 loadavg 和线程数，并在顶层嵌入共享 `fingerprint`（`engine` 为参与引擎按顺序的连接如 `llama`，`engine_version` 同理；`config` 记录 prompts/tokens/threads/context/repetitions/engines 等），每个 `engines[]` 行另记 `engine_version`。共享主机上时间波动大，应先看 loadavg 与 min-max 范围再比较；正式基线应在固定负载下重复采样。THREADS 取 1-8（默认 8），因为 llama.cpp 原生线程上限为 8，允许更多会让 CPU 路径单独受益而失真。峰值 RSS 经共享探针读取（Linux `VmHWM`、macOS `getrusage`），未知平台显示 `-`。
- 表格写 stderr，JSON 写 stdout，因此 `task bench:backends > report.json` 两者都可用；`JSON=path` 额外落盘。单元测试覆盖统计、提示构建、表格、缺库拒绝路径与带指纹的 JSON golden，真实基线见 [HISTORY](../HISTORY.md)。

## 分词器基准

```text
固定语料 + GGUF 内嵌词表 → 各实现独立子进程 → 预热/标定/重复采样
→ 中位数与范围 + 编码/解码摘要 → eval/perf/<model>.<hardware>-tokenizer-v1-<threads>t.json
```

[分词器基准模块](../internal/tokenizerbench)与[命令](../script/tokenizer/bench/main.go)（`task tokenizer:bench`）回答“同一模型和语料上，自持纯 Go 分词器与 llama.cpp 原生编码、Hugging Face `tokenizers` 各自多快、ids 是否一致”。语料固定为 [benchmark/tokenizer/corpus.json](../benchmark/tokenizer/corpus.json)（23 个用例、7 个桶：CJK、英文、代码、emoji、空白边界、聊天分段、约 1k/4k/8k token 的长提示），文件 SHA-256 写入报告；支持的家族、覆盖/拒绝矩阵与实测对比表见 [tokenizer/README.md](../tokenizer/README.md)。

- 每个后端在独立子进程中测量，记录子进程峰值 RSS（Linux `VmHWM`/macOS `getrusage`）；llama.cpp 以 `vocab_only=true` 加载词表、不映射权重。`tokenizer` 用 Go `runtime.MemStats` 记录 `allocs/op` 与 `bytes/op`；llama.cpp 只统计 Go 侧缓冲，`hf-tokenizers` 不提供该列。
- 每个用例/操作先做 `-warmups`（默认 2）次丢弃预热，再用一次调用标定使每次重复约 `-target-ms`（默认 20ms，上限 `-max-ops` 4096）的操作数，随后记录 `-reps`（默认 7）次，保存 `ns_per_op`、`ns_per_token`、`tokens_per_second` 的 median/min/max/n 与循环次数；原始重复行在子进程结果中用于诊断，但写入仓库的基线会去掉它们以控制体积。后端与桶汇总按 `sum(每用例中位 ns_per_op)/sum(tokens)` 计算一遍语料的吞吐，并给出每 token 的 Go 分配汇总。
- 分段用例对 `tokenizer` 走 `EncodeSegments`，对 llama.cpp 与 HF 将分段文本拼接后编码（开启特殊 token 解析），语料上两者 ids 相同。正确性以自持分词器的编码 id 与解码文本摘要为语料参考：自持分词器与 HF 参考不一致会让基准失败；比较后端只记录逐用例 `parity` 计数与说明，不因已知差异中止（Qwen2.5 的 NFC 分解组合字符用例上 llama.cpp b13368 为 33 个 id，自持与 HF 为 20 个；其余 Qwen2.5 用例与全部 SmolLM2 用例一致）。
- `goinfer` v0.27.0 在 SmolLM2（GGUF `pre=smollm`）上 `PreTokenizerDecline()` 报告未知预分词器；其 `Encode` 会按 cl100k 回退产生错误 id，因此基准将该后端记为 `declined` 并保留原因，不记录速度。缺少 llama.cpp 库、未提供 `-hf-model`、Python/`tokenizers` 缺失时对应后端记为 `unavailable` 并说明原因，其余后端继续运行。
- 报告嵌入共享 `fingerprint`：模型 SHA/量化/revision/family、机器 CPU/内存/起止 loadavg/`shared_host`、Go 版本、`module_version` 与 `runtime_version`（`goinfer`、`llama.cpp`、`hf-tokenizers`、`tokenizer` 版本），`config` 记录线程、warmups、repetitions、target_ms、max_ops、后端列表、各版本与语料摘要；顶层另有 `corpus` 区块与各后端逐用例数据。文件名沿用统一规则：`eval/perf/<model>.<hardware>-tokenizer-v1-<threads>t.json`。
- 已提交本机基线：`eval/perf/qwen2.5-0.5b.xeon-e5-2698-v4-tokenizer-v1-1t.json` 与 `eval/perf/smollm2-135m.xeon-e5-2698-v4-tokenizer-v1-1t.json`（共享主机，loadavg 约 4.3–4.5，Go 1.27.3、goinfer v0.27.0、llama.cpp b13368、HF tokenizers 0.23.2、tokenizer v1）。重录命令 `task tokenizer:bench MODEL=... HF_MODEL=...`；对比用 `task eval:report -- --files 'eval/perf/*tokenizer-v1-*.json'`（`eval-report` 默认扫描也包含它们，段落为 `## Tokenizer benchmarks`，JSON 增加 `tokenizer` 字段）。
- `internal/tokenizerbench` 测试覆盖语料加载/校验、桶与汇总聚合、确定性的 JSON 输出 golden、假编解码器测量、已提交基线校验（语料摘要、长用例 token 区间、自持与 HF 严格一致），`internal/evalreport` 覆盖分词器报告的 md/table/csv/json 渲染与混合类型拒绝；`script/tokenizer/bench_hf.py` 仅在测量时调用，运行时保持纯 Go。

## 语音转文字基准（Whisper）

```text
固定 WAV + 固定 ggml 权重 → 每个夹具新建上下文 → 预热/重复采样
→ 载入耗时 + 转写耗时 + RTF + words/s + 峰值 RSS → eval/perf/<model>.<hardware>-whisper-<release>-<threads>t.json
```

[ASR 基准模块](../internal/asrbench)与[命令](../script/asrbench/main.go)（`task whisper:bench`）回答“固定小模型在本机把一段音频转成文字需要多久、质量是否稳定”。与质量评测套件里的 `audio` 套件不同，这里直接走 whisper.cpp 的整段转写路径，而不是聊天模型的音频输入。完整命令与实测数字见 [asrbench/README.md](../script/asrbench/README.md)。

- 固定资产：模型为 catalog 的 `whisper-small`（`ggml-small.bin`，F16，SHA-256 由 catalog 固定），运行时为 whisper.cpp `b5907`（`whisper_version()` 报告 1.9.6，`task whisper:fetch` 安装）。夹具是两个已提交 WAV：`benchmark/media/audio-quick-brown-fox.wav`（2.965s，英语 pangram）与 `internal/runtime/testdata/audio/newspaper-10s.wav`（10s，英语新闻）；两者的 SHA-256 在代码中固定，解码前校验，替换字节会直接报错而不是悄悄改变基线。
- 每个记录重复都会新建一个 whisper 上下文，因此同时测到 `load_ms`（模型上下文载入）与 `transcribe_ms`（`whisper_full` 墙钟）。`real_time_factor = 转写墙钟 / 音频秒数`，`total_real_time_factor` 再计入本次上下文载入；另记录 whisper.cpp 原生的 sample/encode/decode/batch/prompt 毫秒、转写词数、`words_per_second` 与进程峰值 RSS（Linux `VmHWM` / macOS `getrusage`，含原生权重与计算缓冲）。绑定不暴露生成 token 数，因此用 words/s 而不是 tokens/s，并在报告 notes 中说明。
- 质量检查：把期望文本与实际转写都按单词小写归一化（去标点/空白）后，要求期望词序列连续出现，并校验自动语言识别结果（两个夹具都期望 `en`）。检查结果写入每个夹具的 `quality` 块；不匹配时命令默认以非零退出（`-check=false` 只记录不判定）。10s 新闻夹具只校验语言，因为截断处的文本会随模型版本漂移，不适合作为逐字基线。
- 指纹：`engine=whisper`、`engine_version=b5907`、`runtime_version=whisper.cpp 1.9.6 (b5907)`，模型名/SHA/F16/revision，`config` 记录 threads、warmups、reps、auto 语言、greedy（beam 0）、`gpu=false`、夹具名与总音频秒数；硬件/OS/起止 loadavg/`shared_host` 沿用共享探针。文件名沿用统一规则：`eval/perf/<model>.<hardware>-whisper-<release>-<threads>t.json`。
- 已提交本机基线：`eval/perf/whisper-small.xeon-e5-2698-v4-whisper-b5907-8t.json`（2026-12-21，Linux x86_64，Intel Xeon E5-2698 v4 80 逻辑核，共享主机 loadavg 约 10–15，8 线程，1 次预热 + 3 次记录）。中位数：pangram 2.965s 音频转写 6.64s（RTF 2.24，total RTF 2.40），10s 新闻 7.36s（RTF 0.74，total RTF 0.78），上下文载入约 442–462ms，进程峰值 RSS 909.9MiB；两次转写都识别为 `en` 且 pangram 逐字命中。
- 重录与对比：`task whisper:bench`（`MODEL=`、`THREADS=`、`REPEAT=`、`WARMUPS=`、`FIXTURES=`、`OUT=`、`LIB=`、`PULL=1`）；`task eval:report -- --files 'eval/perf/*-whisper-*.json'` 渲染 `## ASR benchmarks`，JSON 增加 `asr` 字段。单位：RTF 为无量纲比值（越小越快），毫秒列在超过 1s 时自动换算为秒。
- 噪声与边界：本基线是 CPU 路径，GPU 未测试；`script/asrbench` 目前没有 `-gpu` 开关，始终以 CPU 上下文测量（`config.gpu=false`）。whisper.cpp 每轮固定处理 30 秒窗口，所以 3 秒短夹具要付固定 encode 成本，RTF > 1 属正常；比较吞吐应优先看 10 秒或更长的音频。共享主机上 loadavg 与 min–max 跨度必须先看再判断回归。
- 验证：`internal/asrbench` 覆盖夹具存在/SHA/时长/解码、文本归一化与缺失词、报告校验/往返/输出路径/指标、`normalize` 拒绝；`TestLiveASRBench` 仅在 `TINGLY_ASR_LIVE=1` 且模型/运行时可用时运行，否则跳过；`internal/evalreport` 覆盖 ASR 报告的 md/table/csv/json 渲染与混合类型拒绝。

## 本地性能评测

[评测模块](../internal/evalperf/measure.go)和子命令 `tingly-infer eval-perf` 回答“这台机器上本地小模型的服务体验如何”，面向的是单机、小规模部署而不是高并发吞吐。它独立于 `internal/bench` 的语义评测与质量评测框架（`internal/eval`），只关注用户能感知的性能：从下单到可用、短提示首 token、解码速率、常驻内存、模型切换、2–4 并发退化、前缀缓存收益、磁盘占用和短时稳定性。统一入口 `task eval`（`tingly-infer eval`）通过 `SUITE=perf`、`PERF=1` 或 `--perf` 调用它，并把平台/库/模型解析（catalog → 安装目录 → HF 缓存 → 固定版本自动拉取）交给共享的 [`internal/evalrun`](../internal/evalrun)；`task eval:perf` 保留为一行兼容别名。

```text
父进程（空白进程）
  ├─ 测量子进程：Open → 记录就绪 → 预热 → 标定提示 → TTFT → 解码 → 并发 → 稳定性
  │                → 模型切换（热/冷重开）→ 内存快照 → 换用前缀缓存实例 → 缓存命中 → 磁盘
  ├─ 冷启动探针子进程（可选重复）：Open → 记录就绪 → 退出
  ↓
JSON 报告 eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json ──→ 表格；--compare 基线 → 分维度变化与判定
```

### 运行与基线

统一入口默认模型是 catalog 默认的 `qwen2.5-0.5b`（Q8_0），解析顺序为 `MODEL`/`--model`、suite 提示（质量套件）、安装目录、本地 HF 缓存，允许拉取（默认）时按 catalog 固定版本/大小/SHA-256 下载；`MODEL` 也可直接给路径或 `$TINGLY_QWEN`。`ENGINE=auto` 在 `LIB`/`LLAMA_LIB`/`YZMA_LIB`/`INFER_LIB`/受管 `lib/` 解析到可用 llama.cpp 目录时用 llama.cpp，否则报错并提示 `task llama:fetch`，没有纯 Go 回退（性能的 `auto` 不会为了性能轨迹自动安装 llama.cpp）；显式 `ENGINE=llama`/`metal` 会在允许时准备 llama.cpp 库，显式传入但不可用的库路径会直接报错并指出该路径，而不是静默回退；`ENGINE=cpu` 已不存在。直接子命令 `tingly-infer eval-perf` 仍保留原有 `-engine`/`-lib`/`-model` 参数语义。基线使用 `ENGINE=llama`、8 线程、2048 上下文、greedy 解码。报告默认写入 `eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json`，文件名中的 slug 由 CPU 型号、引擎、引擎版本和线程数生成（例如 `apple-m4-llama-b13171-8t`、`apple-m2-max-llama-b13368-8t`），因此升级引擎后会生成新文件而不是覆盖旧基线；`-name` 覆盖模型名，`-hardware` 完全覆盖生成的 slug（需要自行保留版本信息）。

```sh
# 本机基线：Qwen2.5-0.5B Q8_0，llama.cpp CPU，8 线程；约 80 秒
# （缺少模型的固定 catalog 文件时 task eval 会自动按固定摘要拉取）
task eval SUITE=perf ENGINE=llama

# 同一配置重跑并与已提交基线比较（指纹不一致会警告但仍输出对比）
# 自动输出路径若与基线相同会改写到 .local/eval-perf/，不会覆盖已提交基线
task eval SUITE=perf ENGINE=llama PERF_COMPARE=eval/perf/qwen2.5-0.5b.apple-m2-max-llama-b13368-8t.json
# 显式指定 OUT 与基线相同会被拒绝
task eval SUITE=perf ENGINE=llama OUT=.local/new.json PERF_COMPARE=eval/perf/qwen2.5-0.5b.apple-m2-max-llama-b13368-8t.json

# 质量套件与性能一起跑；或只用 llama.cpp
task eval PERF=1
task eval SUITE=perf ENGINE=llama MODEL=/path/to/model.gguf
# 先看解析出的引擎/模型/库计划，不下载不运行
task eval SUITE=perf DRY_RUN=1
# 兼容别名（等价于第一条）
task eval:perf ENGINE=llama
```

已提交的 Qwen 性能基线来自 Apple M2 Max / M4 的 macOS arm64（llama.cpp）；Xeon E5-2698 v4 上的 GoInfer 报告已随后端删除，该主机只保留分词器与 whisper 基线，配置和原始重复样本都写在报告里；2026-12-18 起旧报告已按引擎版本重命名；2026-12-27 随 GoInfer 后端删除了 goinfer-cpu 的基线与性能报告，现存报告均为 llama.cpp 或 MLX。`eval/perf/` 只保存报告 JSON，不保存权重。

整次测量的总截止时间由 `measurementTimeout` 按配置的工作量推导（测量请求窗口数 × 每请求 `-timeout`，加上稳定性时长、冷启动探针子进程窗口与 30 秒启动余量），默认配置的最坏情况为 176m36s（测量 174m36s + 1 个探针 2m），但推导值封顶为 30 分钟，避免配置过大或子进程挂起时一次测量阻塞数小时；默认运行约 80 秒，不受影响。测量子进程与冷启动探针子进程共享这一总截止时间，探针还能由 `-cold-start-reps`（限制 1..10）控制数量，每个探针另受固定 2 分钟上限约束（不随 `-timeout` 缩短，避免较慢的模型打开被误杀）。确需更长预算时用 `-measurement-timeout <dur>` 显式覆盖（10 秒到 24 小时，覆盖整次测量共享的总截止时间）；否则子进程超时会报出实际截止时间，并给出可调低的参数（`-reps`、`-long-reps`、`-concurrency-rounds`、`-timeout`、`-stability`、`-switch-cold-reps`、`-cold-start-reps`）以及显式覆盖选项。推导与乘法使用饱和运算，极大的重复次数或超时值不会溢出成负数或极小的截止时间。

### 指纹与可比性

`task eval REPORT=md|csv|json` 可在一次运行结束后直接渲染只读基线对比报告；单独对比仍用 `task eval:report`（`tingly-infer eval-report`）：按指标为行、所选基线为列输出中位数与最小-最大波动，并附硬件/引擎/loadavg 行；详见 [.design/eval.md](eval.md#基线对比报告)。

报告顶层含 `schema: "tingly-infer/eval-perf-v1"`、`generated_at`、`fingerprint`、`model`、`dimensions` 与 `notes`。`fingerprint` 即共享的 `artifact.Fingerprint`，顶层字段与质量评测基线一致，并补充可选自描述字段（见[自描述产物](#自描述产物统一元数据)）：

| 字段 | 内容 |
|---|---|
| `model_name` / `model_revision` / `model_family` / `model_file` | 模型名、revision（如有）、架构家族、权重文件名（可选） |
| `model_sha256` | GGUF 全文 SHA-256 |
| `projector_sha256` / `adapter_sha256` | 多模态投影器与 LoRA 适配器摘要（可选） |
| `quant` | GGUF 量化类型（如 `Q8_0`） |
| `engine` | `llama`（或 vdevice 下的 `sim`）；历史报告可能含 `goinfer-cpu` |
| `engine_version` | llama.cpp 安装 tag/绑定 pin（如 `b13171`、`b13368`、`b13865`），与质量基线规则一致 |
| `go_version` / `module_version` | Go 工具链版本与模块版本（可选；性能报告不再填 GoInfer 版本） |
| `runtime_version` | Go 版本，llama 时再追加 `llama.cpp=<b13865>` |
| `config` | `threads`、`context`、`parallel`、`cache_parallel`、`prefix_slots`、重复次数、token 预算、并发档位、稳定性时长、后端与（llama 时）库版本 |
| `hardware` | `cpu_model`、`cores`、`ram_bytes`、`gpu`（引擎使用的设备名或 `none`），另加起止 `loadavg_start`/`loadavg_end` 与 `shared_host` |
| `os` / `os_version` / `arch` | `GOOS/GOARCH`、系统版本（macOS 产品版本与 build、Linux 发行版与内核）与架构（后两者可选） |
| `date` | 生成时间（RFC3339 UTC） |

主机检测统一经 `internal/artifact` 探针：macOS 上现在能填出 CPU 型号（如 `Apple M2 Max`）、内存、`os_version`、loadavg、进程 RSS 与峰值 RSS（此前为空或 0），Linux 保持 `/proc` 读取。旧报告缺少新增可选字段仍能解析、显示和比较。

`-compare` 在测量前先读取并校验基线；比较时检查除 `date`、`loadavg_start`/`loadavg_end`、`shared_host` 以外的字段（含 `engine_version`）；新增的可选自描述字段只在双方都有值时比较；不一致打印 `warning: fingerprint mismatch: ...` 并按指标逐项给出差异，但不阻止比较。基准路径与输出路径相同时，自动输出改写到 `.local/eval-perf/`，显式 `-out` 冲突则拒绝写入，确保基线不被覆盖。共享主机上 loadavg 是溯源信息而不是可比键；`notes` 会写明主机共享、耗时会随其他负载漂移。`model` 段记录目录名（按摘要匹配内置目录，否则用模型 ID）、架构与家族、文件名、字节数，`disk` 维度给出磁盘占用。

### 维度与口径

- **冷启动（order-to-ready）**：父进程从启动空白子进程起，到子进程 `Open` 返回并写出就绪时间戳为止的墙钟时间；`load_ms` 是子进程内 `Open` 自身耗时（含摘要校验与加载）。默认 2 次重复：测量子进程一次，另一个只加载后立即退出的探针子进程一次；`-cold-start-reps` 可选 1..10，探针与测量子进程共享总截止时间。计时用子进程写入的 Unix 时间戳与父进程启动时间对齐，避免轮询误差。
- **TTFT（16/128/1024 token 目标）**：按目标 token 数用真实分词器标定提示，记录每次请求观测器的 `ttft_ms`、实测 prompt token 数、prefill 速率和范围。1024 目标默认重复 2 次，其余 3 次。Qwen ChatML 的 system/user 框架本身约 20 个 token，最短又能让贪心生成填满预算的短提示实测为 21 token；`target_tokens` 保留 16 并在 `prompt_tokens` 记录实测值，不把框架算成内容。长度目标用指令单独探测一次的基准 token 与一次填充探测估计字符/token 斜率，避免 1024 标定反复预填充拖慢整轮。
- **解码速率**：短提示上贪心生成 `-decode-tokens`（默认 32）token，取请求观测器的 `decode_tokens_per_second`（缺失时退回 `(输出 token-1)/(总耗时-TTFT)`），同时记录 TTFT 与总耗时。所有定量生成断言输出 token 数恰好等于上限，避免 EOS 提前结束造成不可比。
- **常驻内存**：稳定性循环中经 `/proc/self/statm` 采样当前 RSS（并给出中位数与范围），`peak_rss_mib` 取进程 `VmHWM`（包含原生引擎分配，即 `internal/bench` 的峰值 RSS 口径）；`engine_memory_source` 标明来源，引擎通过 `Status` 暴露 KV 字节（llama.cpp）或显存放置实测（llama GPU）时附加 `engine_kv_cache_mib`/`engine_placement_mib`。没有额外的引擎内存计数器时，峰值就是 `VmHWM`。
- **模型切换**：热切换是已常驻模型的第一个 token 延迟（`resident_first_token_ms`，3 次）；冷切换先关闭当前实例再重新打开并发出请求，`cold_open_ms` 是打开耗时，`cold_to_first_token_ms` 从关闭起算到首 token（含关闭、打开和 TTFT）。为节省时间冷切换默认 2 次，`-switch-cold-reps` 可调整。
- **并发 2–4 退化**：在同一个运行时上以 1、2、4 并发（`-concurrency`，需包含 1）同时发出固定提示请求，默认 2 轮；记录每档全部请求的 TTFT/总耗时/解码速率、每轮墙钟和聚合输出吞吐，`ttft_degradation_percent`/`total_degradation_percent` 相对并发 1 中位数。
- **缓存命中收益**：`same_prompt` 清空前缀后先冷请求再同提示热请求；`system_prompt` 用同一段 system 提示搭配两个不同短问题，验证系统前缀被复用。每轮记录冷/热 TTFT、热请求 `cached_tokens` 与 `ttft_reduction_percent = (冷中位数-热中位数)/冷中位数`。
- **磁盘占用**：模型 GGUF 文件的字节数和 MiB。
- **短时稳定性**：默认 6 秒连续小请求，记录迭代次数、错误数、TTFT/解码/总耗时分布、起止 RSS 与增长、进程峰值。
- **两个运行时**：2048 上下文下，单模型 8192 位置预算最多容纳 4 个上下文。并发 4 运行时用 `parallel=4` 且不占前缀槽；前缀缓存运行时用 `cache_parallel=1` 加 2 个前缀槽，单独重新打开模型。主运行时的内存快照在打开缓存实例之前采集，避免把两份权重算进常驻内存。两个配置都写入指纹 `config`。

### 比较阈值

`CompareReports` 用各指标中位数相对基线的百分比变化判定：绝对值在容差内为 `pass`；更优超过容差为 `improve`，更差超过容差为 `regress`；方向由指标定义（延迟/内存/退化百分比越低越好，吞吐/缓存收益百分比越高越好）。基线为 0 时没有百分比容差的尺度，忽略容差并按带符号方向判定：0 到 0 为 `pass`；当前非 0 时，越低越好的指标（如 RSS 漂移）负值为 `improve`、正值为 `regress`，越高越好的指标反之；`change` 仍标记为无效（`n/a`）。`FormatComparison` 输出警告、`baseline/current/change/tol/verdict` 表与计数汇总。阈值是当前共享主机上的起点，正式回归应在固定负载下收紧或按设备重设：

| 指标类别 | 容差（默认） | 说明 |
|---|---:|---|
| 冷启动、TTFT、解码/切换/缓存延迟、稳定性延迟 | 15% | 共享主机波动，内存笔记记录过 ≥10% 摆动 |
| 解码吞吐、稳定性解码速率 | 10% | 吞吐方向相反 |
| 并发 2/4 的 TTFT/总耗时及退化百分比 | 20% | 并发抢占受其他负载影响更大 |
| RSS、峰值 RSS、引擎内存、稳定性 RSS 增长 | 10% | 分配器保留与调度波动 |
| 缓存 TTFT 降低百分比 | 15% | 收益比例受冷/热基线影响 |
| 磁盘模型占用 | 5% | 几乎确定，量化或换模型即变化 |
| 稳定性错误数 | 0 | 任何新增错误都视为回归 |

### 测试

`go test ./internal/evalperf` 覆盖阈值边界与方向、零基线（含带符号方向）、百分比与统计计算、报告序列化/解析与 schema/必需字段校验、指纹字段集合与质量基线一致、忽略 date/loadavg 的不一致判定、指纹不匹配仍输出对比与警告、缺失指标标记 `n/a`、表格渲染、选项归一化与位置预算/`-decode-tokens` 上下文校验、未知位置参数报错、硬件标签（包含引擎版本）与输出路径、显式不可用 `-lib` 报错并指出路径、按配置规模推导并封顶测量总超时（含溢出饱和、冷启动探针子进程固定 2 分钟上限并共享总截止时间、`-cold-start-reps` 上限校验，以及显式 `-measurement-timeout` 覆盖及范围校验）、verbose 子进程 stdout/stderr 并发捕获的同步（`-race`）。`internal/artifact` 覆盖指纹序列化/校验 golden、旧字段兼容与 mismatch 忽略规则、路径/slug 规则、Linux `/proc` 解析与注入文件探针、macOS sysctl/vm.loadavg/版本/CPU/内存注入探针及 RSS 解析；`internal/benchmlx` 覆盖统一 bench-mlx 报告 golden、M2 Max 旧格式样例转换、默认路径、目录字节与仓库根查找；`internal/bench` 覆盖带指纹的 JSONL 行与后端对比报告 golden。`TestLiveMeasurement` 只在 `TINGLY_EVALPERF_LIVE=1` 时运行，使用 `TINGLY_EVALPERF_MODEL`/`TINGLY_QWEN` 或 `.local/qwen.gguf` 走完整测量路径（缩短重复与时长），验证真实 TTFT、解码、并发、同一提示与系统提示缓存命中、内存、切换、磁盘与稳定性。完整 CLI 运行约 80 秒。整次测量的总截止时间由 `measurementTimeout` 按配置的工作量窗口（重复次数、并发轮数、每请求超时、稳定性时长、模型打开次数与冷启动探针子进程）推导，但推导值封顶 30 分钟（溢出安全，避免默认最坏情况或过大配置达到小时级）；测量子进程与冷启动探针子进程共享该截止时间，每个探针另受 2 分钟上限约束，`-cold-start-reps` 限制在 1..10；`-measurement-timeout` 可显式覆盖该上限（10 秒到 24 小时）。子进程 stdout/stderr 共用带锁缓冲，verbose 模式通过 `MultiWriter` 同时回显 stderr 不会竞争。

## 基准比较

保留原始样本并按可比配置评测。

**背景**　延迟和吞吐会随硬件、提示、模板以及缓存状态变化。把它们合成一个平均值很难定位回归。

**决策**　通过原生调用逐用例采集冷、热配对 JSONL，报告按配置分组。比较时检查模板摘要、渲染器等条件，结合输出和命中量解释耗时变化。

**影响**　可用同一组样本复算报告。结果只描述原生串行路径，网关、网络与并发负载需单独测量。

**验证**　按[评测步骤](#从样本建立基准)对同一文件执行零容差比较，再改变一组耗时确认告警范围。

## 跨特性压力与混沌测试

批内优先级与取消、终端身份隔离、分层 KV 卸载、自动选卡与多副本、Prometheus 指标和配置热重载各自都有单元测试，但组合后的交互只能在并发下暴露。[stress_test.go](../internal/runtime/stress_test.go) 中的 TestStressChaos 把它们放进同一个 Manager 同时运行，[loadgen](../script/loadgen/main.go) 则对真实 worker 施加可复现的 HTTP 负载。

**套件构成**　假后端沿用 newEndpoint 的结构：真实的准入、会话池、前缀池、卸载层（1 MiB 内存、2 MiB 磁盘，进程级主机账本 2 MiB）、共享显存账本（每卡 6200 MiB）和虚拟三卡空闲量，只把引擎换成带注入延迟的假实现。注入的故障包括 3% 加载失败、0.8% 解码失败和 5% 恢复失败。目录有 alpha（1 至 3 个自动放置副本）、beta（只有内存卸载层，keepAlive 25ms）、gamma（CPU 与 GPU 混合副本）和 delta（可能 persistent），maxLoaded 为 4。运行期间：

- 24 个原生客户端混合优先级、身份、前缀 scope、流式回调、随机取消和极短 deadline；
- 12 个 HTTP 客户端经 TrustIdentity 进行多轮会话，偶尔用其他身份的句柄冒用；
- 每 5 至 30ms 随机改写目录并 Reload（增删 beta、delta，改副本数、parallel、前缀槽、keepAlive、persistent 和 maxLoaded，偶尔替换权重摘要）；
- 随机 Unload 和 ForgetIdentity；
- 持续抓取 /metrics 与 /healthz，并检查账本；
- 结束前在客户端仍在发请求时调用 Close。

**不变量**　假 KV 记录写入者（scope 加身份，或会话内容加身份），并把令牌和写入者一起序列化进卸载负载，因此检查由后端自己完成：

| 不变量 | 检查方式 |
|---|---|
| 无跨身份缓存或会话命中 | 租到的非空 KV 写入者必须与请求一致；冒用他人句柄不得返回 200 |
| 会话句柄要么可用，要么 ErrStale/409 | 会话 KV 必须是本轮历史的前缀；返回的句柄与发送的一致；新会话不会报 409 |
| 取消不改变其他请求的输出 | 输出只由模型、消息和 max_tokens 决定，每个成功结果（含流式拼接）与之比对；未完成的生成在 KV 中留下毒令牌，被复用、卸载或恢复即报错 |
| Close 后无泄漏 | 状态全部为 closed 且租用为 0；假端点、KV 状态计数归零且无重复 Dispose；主机账本为 0；显存账本与虚拟卡余量回到满额；卸载目录为空；协程数回到基线 |
| 账本不为负、不超额 | 每 0.2 至 1ms 检查主机账本、各卡占用、各副本显存预留和卸载层的内存与磁盘字节 |
| /metrics 始终可解析 | observe.ParseText 严格解析每次抓取 |

套件还要求本轮确实覆盖了重载生效、卸载、写盘、恢复、前缀与会话命中、取消和冒用被拒，否则失败。改动隔离或取消逻辑做反证：把绑定身份时只保留租户，或让失败的生成也保留 KV，套件都会立即报出对应违例。

**运行**　默认 `go test ./...` 跳过该测试。TINGLY_STRESS 设为 1 时运行 3 秒，也可设为秒数或时长（如 20s），无法解析时测试失败。短于 3 秒的运行只记录未覆盖到的特性，不判失败：

```sh
TINGLY_STRESS=1 CGO_ENABLED=0 go test -run TestStressChaos -v ./internal/runtime
TINGLY_STRESS=5s CGO_ENABLED=1 go test -race -count=10 -run TestStressChaos ./internal/runtime
```

竞态检测需要 CGO_ENABLED=1，只用于测试，产物仍以 CGO_ENABLED=0 构建。日志列出重载生效与拒绝次数、卸载与恢复计数以及各类结果的分布。

**观察**　最初在持续满载时，替换已加载模型的重载大多被拒绝（单次 5 秒运行约 10 至 35 次生效、150 至 200 余次拒绝）。原因是预热新实例时没有空闲实例可淘汰，返回 `no idle model to unload`。[满载下的重载](lifecycle.md#满载下的重载)加入有界等待和原地替换后，-race 下 20 秒运行每次生效约 200 至 320 次，生效率约 91%。日志的 outcomes 中 `reload:*` 按原因统计拒绝，剩余拒绝来自注入的加载失败（`reload:injected`，其中少数恢复旧实例时没有空位，记为 `reload:busy`）和随机生成的非法清单（`reload:other`）。

**loadgen**　[script/loadgen](../script/loadgen/main.go) 只依赖标准库，以 CGO_ENABLED=0 构建。按 -seed 预先生成计划：长短提示比例、多轮会话比例与轮数、终端身份（需 worker 以 -trust-identity 启动）、客户端取消比例与时间窗。-dry-run 只打印计划。运行时在 stderr 显示类似 tqdm 的进度行，结束后报告 TTFT 与总耗时的 P50/P95（最近秩法）、请求与输出 token 吞吐、缓存命中数和各状态码计数，-json 输出机器可读结果。TTFT 只在流式请求中测量，-stream=false 时报告 n/a。计划取消触发记为 canceled，超过 -timeout 记为 timeout。HTTP 请求体没有优先级字段，优先级只能由可信的原生调用方设置，所以 loadgen 不提供该维度。

```sh
go run ./script/loadgen -model qwen2.5-0.5b-instruct -n 200 -c 8 -session-rate 0.5 -users 4 -cancel-rate 0.1 -dry-run
TINGLY_INFER_API_KEY=k go run ./script/loadgen -url http://127.0.0.1:8080 -model qwen2.5-0.5b-instruct -n 200 -c 8 -session-rate 0.5 -users 4 -cancel-rate 0.1
```

## 持续浸泡泄漏测试

**问题**　[跨特性压力与混沌测试](#跨特性压力与混沌测试)用假引擎在秒级时间内检查不变量，[端到端矩阵](#端到端冒烟矩阵)和 [loadgen](../script/loadgen/main.go) 只做短时真实请求。有几类泄漏只有长时间真实流量才暴露：goroutine 与定时器未回收、文件描述符随连接增长、会话与卸载条目累积、请求环越界、热重载后旧实例或输入缓冲未释放。这些问题在单次请求测试里看不出来，在五分钟内却会给出趋势。

**方案**　[script/soak](../script/soak/main.go) 只依赖标准库，以 `CGO_ENABLED=0` 构建，并自行构建被测 worker。它生成一份 InferenceService YAML，启动独立进程，施加混合 HTTP 流量，中途用 SIGHUP 热重载配置，再定期抓取 `/metrics`、`/healthz` 与 `/debug/requests`。工具默认使用 `$TINGLY_QWEN`、一个副本、四个客户端、五分钟、十秒采样、每个副本两个会话槽和 32 MiB 内存加 32 MiB 磁盘 KV 卸载；记录运行把副本调到两个，并在中途加入第二个模型。`-second-model` 让热重载加入第二个聊天模型（未提供时改写 parallel 或 queue，仍触发替换与旧实例卸载），`-embed-model` 可加入嵌入模型，但要求 `-sessions 0` 且关闭 KV 卸载，因为运行时选项按进程生效而编码器-only 模型不接受聊天 KV。

| 流量 | 默认占比 | 覆盖 |
|---|---|---|
| 非流式聊天 | 45% | 准入、模板、解码、HTTP 封装 |
| 流式聊天 | 24% | SSE、回调背压与 `[DONE]` |
| 客户端取消 | 8% | 取消路径、槽位与 KV 归还 |
| 显式会话 | 23% | 会话创建、续用、409 失效、TTL 与淘汰卸载 |
| 小批次 | 每 5 秒 2–3 项 | `POST /v1/batches` 后台调度与逐项错误 |
| 嵌入（可选） | 每 7 秒 2 条 | `/v1/embeddings` 与惰性加载 |
| 配置热重载 | 每次运行 1 次 | 新增模型或替换实例、generation、旧实例卸载 |

**采样**　每个间隔汇总一次进程与模型状态，写入 `samples.jsonl`，末尾输出 `summary.txt` 和 `summary.json`。模型维度把各副本相加；设备账本从 `/healthz` 读取，因为共享设备账本不按模型导出。

| 字段 | 来源 |
|---|---|
| goroutines、Go 堆、RSS、open fds | `/metrics` 的 `tingly_infer_process_*`，见[Prometheus 指标](observability.md#prometheus-指标) |
| 模型状态、准入 active/queued、`sessions`、`prefix_cache_entries`、`kv_offload_*` | `/metrics`，按模型汇总副本 |
| 设备账本 reserved/limit | `/healthz` 的 `vram` |
| 请求环 capacity/stored/dropped | `/debug/requests` |
| 发送、成功、取消、429、409、失败、在途 | 驱动侧计数 |

**判定**　只有硬检查决定退出码。结束前取消流量，等待在途请求归零，关闭空闲连接，空闲 `-settle`（默认且最少 20 秒，长于 15 秒会话 TTL），再取最终样本，最后 SIGTERM 并检查退出码与私有卸载目录。

| 硬检查 | 条件 |
|---|---|
| goroutines | 最终值不超过基线 + `-goroutine-delta`（默认 8）；缺少进程指标直接失败 |
| open fds | 最终值不超过基线 + `-fd-delta`；无 procfs 时跳过 |
| 会话 | `sessions` 归零（TTL 到期后） |
| 设备账本 | 出现账本时 drained 后 reserved 为 0；CPU 无账本则跳过 |
| 请求环 | 始终启用，容量不变，stored ≤ capacity，dropped 单调不减 |
| KV 卸载 | 启用时，内存与磁盘峰值分别不超过各自的 `-kv-offload-mib` / `-kv-offload-disk-mib` 乘以实例数 |
| 错误率 | 驱动侧失败占比不超过 `-max-error-rate`（默认 2%）；服务端 `outcome="error"` 不超过驱动侧看到的 409 数（替换式重载或会话 TTL 会让旧句柄失效，端点记录器把它算作 error，客户端算作 stale）；任一采样区间（至少 10 个请求）的失败率不超过两倍上限；429、取消与 409 不计失败 |
| 热重载 | generation 增加；加入第二个模型时最终样本中存在该 ID |
| 进程 | SIGTERM 后退出码 0，私有卸载目录无残留文件 |

RSS 只报告不判失败：热重载会同时持有新旧实例，Go 分配器保留已释放的 span。报告给出重载后基线到最终的漂移和整段运行的峰值；需要硬门槛时设置 `-max-rss-growth-mib`。HTTP 请求不带前缀 Scope，因此前缀缓存条目为零并标记为跳过，KV 复用由显式会话覆盖。

**运行**　`task soak`，或 `go run ./script/soak`。默认路径取 `$TINGLY_QWEN`，输出到 `.local/soak/<timestamp>/`。常用变体：

```sh
# 短跑，验证工具接线
CGO_ENABLED=0 go run ./script/soak -duration 30s -interval 5s -reload-at 15s

# 两副本并中途加入第二个模型
TINGLY_QWEN=/path/qwen2.5-0.5b-instruct-q8_0.gguf \
  CGO_ENABLED=0 go run ./script/soak -duration 5m -replicas 2 -second-model /path/qwen2.5-0.5b-instruct-q4_k_m.gguf

# llama.cpp 后端与嵌入模型（会话与卸载必须关闭）
CGO_ENABLED=0 go run ./script/soak -duration 5m -lib lib/b13865/linux-amd64-cpu \
  -sessions 0 -kv-offload-mib 0 -embed-model /path/bge-small-en-v1.5-q8_0.gguf
```

**结果**　2026-12-15 在两副本 Qwen2.5-0.5B Q8_0（GoInfer CPU，80 逻辑核，247 GiB）上跑满五分钟，并在 2 分 30 秒加入 Q4_K_M：2,566 次请求、0 失败、0 服务端错误；goroutine 8 → 9（峰值 262），fd 9 → 9，会话 TTL 后为 0，请求环始终 64/64，卸载峰值 62.3 MiB RAM 加 61.4 MiB 磁盘且未超预算，SIGTERM 退出码 0、卸载目录清空。RSS 在 230 秒后稳定于 4.11 GiB，Go heap 随在途工作区在 1.7–3.7 GiB 间振荡、最终 2.77 GiB；增长来自新增模型和请求工作区，不是泄漏。详见 [HISTORY](../HISTORY.md#2026-12-15--持续浸泡泄漏测试)。

## 极限压力测试

**问题**　[持续浸泡](#持续浸泡泄漏测试)关注泄漏，[本地性能评测](#本地性能评测)关注单一维度的基准，但没有一个可重复的入口把运行时推到已配置的限制上：接近 8192 的上下文、`parallel=4` 加满队列、长流式中途取消、批量上限、收紧的卸载预算，以及这些同时发生。手工 `curl` 难以复现，失败时也往往看不出是哪个限制被触发。

**方案**　[script/limit](../script/limit/main.go) 只依赖标准库（指标解析复用 `internal/observe`），以 `CGO_ENABLED=0` 构建被测 worker，每个场景启动一个独立 worker（独立 `InferenceService` YAML 和空闲端口），施加真实 HTTP 请求，采样 `/metrics`、`/healthz` 和 `/debug/requests`，最后用 SIGTERM 关闭并检查干净退出。默认模型取 `$TINGLY_QWEN` 或 `.local/qwen.gguf`，默认走 llama.cpp（worker 以 `-lib auto` 解析托管包）；`--lib` 指定库目录，`--vdevice` 改用模拟引擎，`--profile cpu|cuda|metal|amd` 选择构建的设备 profile。

| 场景 | 配置与驱动 | 判定 |
|---|---|---|
| `context` | context 8192、parallel 1；用真实分词器两次小探测把提示标定到目标 token 数（默认 7900，23 KiB，低于 32 KiB 文本上限），省略 `max_tokens` 用满剩余窗口；另发一条超出窗口的请求 | 提示 token 接近目标、`finish_reason` 为 `stop` 或 `length`、提示加输出不超窗、测量 prefill（无单独 prefill 阶段时以 TTFT 计）与峰值 RSS、超窗返回 400 `context_length_exceeded` |
| `concurrency` | context 2048、parallel 4、queue 8、queueTimeout 30s；16 个同时开始的流式客户端（> 12 容量） | 12 个成功、4 个 429 且带 `Retry-After`、服务端 `admission_rejected+timed_out` 与 429 数一致、无超时、峰值 active/queued 不超 4/8、队列等待被记录、goroutine/fd 回到基线 |
| `long` | context 2048、parallel 1；流式 512 token 计数提示；再发一条在首个内容 delta 到达时取消的流式请求 | 完整流结束于 `length` 且有 `[DONE]`、生成长度达到预算一半以上、取消中止流、槽位归还、`canceled` 计数增加、取消后小请求成功 |
| `batch` | context 2048、parallel 4、queue 8；`POST /v1/batches` 32 项；另发 1025 项与大于 1 MiB 的请求体 | 32 项顺序与用量正确；1025 项和超 1 MiB 请求体都被 400 拒绝（1024 项与 1 MiB 上限） |
| `memory` | context 256、parallel 2、sessions 2；卸载主机 3 MiB（`--vdevice` 下 2 MiB；原 8 MiB 按 GoInfer 快照调校，在 llama.cpp 上不会落盘）、磁盘 16 MiB、进程主机账本 16 MiB；显式会话反复创建与复用 | 触发淘汰、恢复与落盘（`kv_offloads`/`kv_offload_restores`/`kv_offload_disk_spills` 增长）、主机与磁盘峰值不超预算、无 OOM、退出后私有卸载目录为空 |
| `mixed` | context 1024（(4+2)×1024=6144 ≤ 8192）、parallel 4、queue 8、sessions 2、卸载 16/32 MiB；12 个连续客户端 + 16 路突发 + 每 10 秒批量 + 近上下文请求，持续 `--duration`（默认 60s） | 无意外错误、每类负载都有成功样本、卸载计数增长、active/queued 不越界、`canceled` 计数增长、排空后回到 0/0 并干净退出 |

**报告与失败定位**　每场景输出硬检查（pass/fail）与说明项（info），顶层汇总为场景表 + 机器/负载指纹（CPU、核数、RAM、起止 loadavg、GPU、OS/架构、Go 版本、模型摘要）+ 失败列表，同时写入 `.local/limit/<时间>/summary.txt` 与 `report.json`（schema `tingly-infer/limit-v1`）。每个失败带 `knob` 与 `hint`，直接指出要调整的配置项（`context`、`parallel`、`queue`、`queueTimeout`、`sessions`、`kvOffloadMiB`、`kvOffloadDiskMiB`、`kvOffloadHostLimitMiB`）。任一场景失败时命令以非零退出。

**硬上限**　启动前按运行时相同规则校验 `context` 128..8192、`parallel` 1..4、`sessions` 0..8、`(parallel+sessions)*context ≤ 8192`、`queue` 0..128 和卸载预算；再用权重 + KV（32 KiB/token 保守估算）+ 每上下文 256 MiB 工作区估算峰值，超过 `MemAvailable` 的 75% 或不足 512 MiB 余量时直接拒绝该场景（不读取到主机内存时跳过并标记 `memory_guard_skipped`）。每个 worker 在场景结束后等待 active/queued 归零，关闭驱动的空闲连接，检查 goroutine/fd 回到基线（允许小差值）、RSS 低于主机可用内存 90%、卸载目录无残留并以退出码 0 结束。`/healthz`、`/metrics`、`/debug/requests` 请求带单次超时并受运行截止时间约束，避免挂死的 worker 卡住 `waitReady`、采样器或排空循环；流式请求把父上下文 `DeadlineExceeded` 计为错误而不是客户端取消，避免 `mixed_errors` 误判通过；`memory` 场景要求 `kv_offload_disk_spills ≥ 1` 作为落盘见证（仅有 offload/restore 不足以通过），缺失时给出明确原因；无可靠 SIGTERM 的平台（如 Windows，`signalStop` 退化为 Kill）把 `worker_exit` 干净退出检查标记为带原因的 skipped(info)，不伪造失败。

**运行**　`task limit`（全部六个场景）或 `CGO_ENABLED=0 go run ./script/limit`。`--list` 列出场景与旋钮，`--only context,long` 选择子集，`--dry-run` 只打印生成的 YAML 与命令，`--context-prompt`、`--long-tokens`、`--concurrency-clients`、`--batch-items`、`--duration`、`--out` 调整规模。GPU 示例见 [script/limit/README.md](../script/limit/README.md)：`--profile cuda --lib lib/b13865/linux-amd64-cuda` 或 `--profile metal --lib lib/b13865/darwin-arm64-metal`；GoInfer 的 CUDA/Metal 构建限制 parallel=1、sessions=0，完整 GPU 场景应使用 `--lib`（llama 后端）。

**测试**　`go test ./script/limit` 覆盖场景解析、容量与峰值估算、主机预算拒绝、提示 token 标定、worker YAML/参数、指标解析与增量、分位数/追踪统计、报告 JSON 形状与失败字段、`--list`/`--dry-run` 接线、流式 deadline 与客户端取消的区分、元数据请求超时与采样器/等待就绪不挂起、memory 落盘见证校验以及非优雅停止平台的退出检查跳过；真实运行测试 `TestLiveLimit` 仅在 `TINGLY_LIMIT_LIVE=1` 时执行 `memory` 场景。

**实测**　2026-12-17 在本机（Qwen2.5-0.5B Q8_0，GoInfer CPU，80 逻辑核共享 Xeon E5-2698 v4，运行期间 loadavg 16.7 → 53.3）通过 `task limit` 跑默认六场景，总耗时 155.2 s，全部 PASS：`context` 7900 token 提示 prefill 25.1 s（315 tok/s）、6 个输出 token 后 `stop`、超窗请求 400，峰值 RSS 1079 MiB；`concurrency` 16 并发客户端 12 成功 + 4 个 429（均带 `Retry-After`），队列等待 P95 3.27 s，TTFT P95 3.50 s，峰值 4/8，goroutine/fd 增量 +0/+0；`long` 512/512 token 流式完成、解码 36.6 tok/s，215 ms 时取消成功且 `canceled=1`；`batch` 32/32 项 2.77 s 完成，1025 项与超 1 MiB 请求体均 400；`memory` 卸载 8、恢复 4、落盘 4，卸载 RAM/磁盘峰值 5.53/8 MiB 与 5.53/16 MiB；`mixed` 60 s 内 444 请求（263 成功、137 个 429、32 取消、12 个 409 stale、0 错误），近上下文实测 870 token、卸载 16/恢复 1，队列等待 P95 3.55 s，峰值 RSS 1565 MiB，goroutine/fd 增量 +0/+0。共享主机计时波动 ≥10%，报告记录起止 loadavg 供对照。

## 端到端冒烟矩阵

单元测试逐个覆盖了新能力，但模板、路由、缓存、媒体输入和进程生命周期组合后的回归只有在一次真实运行里才会暴露。[script/e2e](../script/e2e/main.go) 用[小模型配置](../script/e2e/e2e.yaml)跑一条固定顺序的冒烟矩阵：非流式与流式聊天、强制工具调用、思考预算、双副本前缀缓存路由、批量、LoRA 选择、KV q8_0、嵌入、视觉、音频、文生图、img2img、`/metrics`、`/debug/requests`、二进制 serve/SIGTERM 排空，以及 `validate` 与 `pull --dry-run`。

**运行**　`task e2e`，或 `CGO_ENABLED=0 go run ./script/e2e`。`--list` 打印步骤、分组和说明；`--only chat,vision` 只跑指定步骤。每一步自包含：缺少权重、投影文件或动态库时以缺失路径跳过，不计失败。模型角色通过 YAML 的 `env` 与 `default` 解析，默认路径指向 `.local/`；也可用 `--root` 改变仓库根。生成的图片写到 `--out`（默认临时目录）。

**取舍**　矩阵默认使用真实本地权重和真实动态库，而不是假后端：假后端已经由单元测试和压力套件覆盖，这里要验证的是真实加载、真实分词与真实 HTTP 形状。为了把总时长压在一分钟左右，所有文本步骤都走 llama.cpp（GoInfer 后端已删除，不再有无库可运行的子集），生图需要 sd.cpp；缺少动态库时这些步骤跳过，validate 与 pull 仍可运行。各步骤自包含会重复加载权重（0.5B 模型约 1 至 3 秒），换取 `--only` 的独立可执行性和失败隔离；图片步骤共享一个 Manager，避免重复加载 sd.cpp。

**判定**　每条聊天路径要求非空文本和有效 token 计数；工具调用要求 `finish_reason=tool_calls` 和 `city=Paris`；思考预算要求存在 thinking 块且受预算限制的推理短于不限额运行；副本路由要求第二次相同前缀请求的 `cached_tokens>0` 且至少一次 cache-hit 路由；KV 要求状态报告 `q8_0`；嵌入要求 384 维 L2 归一化且相关句余弦大于无关句；视觉要求识别红色；音频要求识别报纸出版方；生图要求可解码的 256×256 PNG，img2img 要求结果与输入不同；`/metrics` 要求严格解析出 `tingly_infer_requests_total`；请求环要求记录数增长且不含提示文本。CLI 步骤要求进程退出码为 0，排空步骤还要求排空期间新请求被拒绝而进行中的流正常收到 `[DONE]`。

## 一键试用与示例权重


`task serve:qwen|hy` 获取示例权重（HY 另装并检查 llama.cpp）、构建并在前台运行 worker；`task curl:qwen|hy` 对运行中的 worker 等待 `/healthz`、从 `/v1/models` 读取模型 ID 并做 curl 冒烟检查。逻辑放在 [script/try/try.sh](../script/try/try.sh)，Taskfile 只传变量。脚本调用已有任务（example:*:fetch、llama:fetch、llama:check、build），不复制构建参数。

**取舍**　最初是单个 try:qwen/try:hy，在后台启动 worker、测完由 trap 停止。按用户要求拆成 serve 与 curl：服务可长驻，反复测试不必每次重新加载，日志直接在前台可见，也不再需要 KEEP 与进程清理。代价是要开两个终端。检查用 temperature 0 和关键字（北京、公园、Paris）判断答案，比只判断非空更能发现模板或分词错误；换用其他权重时关键字可能不再成立，应换示例而非放宽检查。关键字不能区分模型（Qwen 0.5B 也能通过翻译检查），所以 curl 优先选名称匹配的模型 ID，并在未找到时打印警告。serve 在获取和构建之前检查端口，有任何 HTTP 应答即失败。所有 curl 带 `--noproxy '*'`：曾在设置 http_proxy 而无 no_proxy 的 shell 中把代理的应答误判为端口占用。DRY_RUN=1 只打印可复制的命令，令牌以 `$TINGLY_INFER_API_KEY` 代替。脚本需要 Bash、curl 和 jq，Windows 原生 shell 不支持。

**模型下载（hfcache）**　示例、`serve:*`/`curl:*` 与手动下载统一经公共包 [`hfcache`](../hfcache/doc.go)，再由 [`internal/modelfetch`](../internal/modelfetch/modelfetch.go) 以固定摘要和大小上限校验后硬链接发布到 `.local`。缓存按 HF_HUB_CACHE、HF_HOME/hub、XDG_CACHE_HOME/huggingface/hub、~/.cache/huggingface/hub 的顺序查找，命中任一即复用，新下载写入第一个；布局与 huggingface_hub 相同（`models--org--name/{blobs,snapshots,refs}`），可与 `huggingface-cli` 互换；跨文件系统时复制。endpoint 来自 HF_ENDPOINT，默认官方站，可带路径前缀；元数据、分页、`resolve/` 与重定向都走该地址。HF_HUB_OFFLINE=1 或 `task fetch OFFLINE=1` 只读缓存。`SHA256` 由示例清单或调用方固定，`MAX_BYTES` 在写入前按文件树或响应头大小拒绝超限文件；提供摘要时经临时硬链接重算，校验的即是发布的字节。硬链接与 hub blob 共享 inode，就地改写 .local 下的文件会同时改坏缓存；GGUF 按只读使用，需要修改时先复制。缓存命中与固定摘要不符时，丢弃该 snapshot 条目（obsolete 的 blob 一并删除）并重新下载，而不是永久失败。每次下载打印实际 endpoint、缓存根与命中/下载。多分片仓库按 `Options.Concurrency` 并行取文件（默认 4，上限 16；单文件内部不切分），每个文件仍保留独立锁、`.incomplete`、Range 续传与 LFS 摘要校验，快照仍只在全部成功后原子安装；一个文件失败会取消其余文件的请求，已完成 blob 与可续传分片留在缓存。并发只叠加文件之间，不改变两个进程不重复下载同一分片的保证。假服务器（12 个文件、其中 8 × 1 MiB 分片、每分片约 140 ms 人为延迟）上，串行 1.18 s（7.2 MB/s），默认并发 0.35 s（23.9 MB/s，3.3×），16 路并发 0.19 s（43.6 MB/s，6.0×；实际峰值受文件数限制为 12），见 [HISTORY](../HISTORY.md#2026-12-16--并行下载-hf-分片)。这一层只提供并发能力，收益需要一次 `Resolve` 或带文件列表的 `Download` 覆盖多个文件。批量 CLI 路径现在都经过 `modelfetch.FetchMany`：`task fetch FILES=... DESTS=...`、`deploy pull`（同一仓库/提交的 source）与 `script/image`（同仓库组件一组，跨仓库组并行）。每组只取一次仓库元数据与文件树，组内文件按上面的并发下载，全部校验后再逐个落盘。`internal/modelfetch` 的假服务器基准（7 个文件、4 × 64 KiB 分片、每文件 40 ms 延迟）上，串行逐文件调用 323 ms（0.81 MB/s），批量一次调用 91 ms（2.90 MB/s，3.6×）；热缓存两者都在约 1.5–2.4 ms，批量少约 200 次分配，差异在噪声内，见 [HISTORY](../HISTORY.md#2026-12-16--批量下载-cli-路径)。详见 [GUIDE 的模型下载](../GUIDE.md#模型下载hfcache)。

验证：`go test ./hfcache` 覆盖并行请求确实重叠、显式并发上限与 16 路封顶、单文件失败取消慢速兄弟且不安装快照、失败后重试成功、进度回调无缺口且 `TotalBytes` 单调、两个并发 resolver 每个分片只下一次、内容相同的两个路径共享一个 blob 只下载一次、`Logger` 串行与预取消上下文；既有测试继续覆盖摘要/大小不符、离线、镜像、续传与锁。`go test ./internal/modelfetch` 覆盖镜像下载、离线命中（镜像零请求）、下载前大小拒绝、缓存命中后的摘要恢复、拒绝覆盖与嵌套文件；批量测试覆盖一次调用只取一次 revision/tree、四个文件确实并发、单文件失败/摘要不符时取消兄弟且不落任何目标、已存在目标在联网前拒绝、离线缺缓存，以及 `Benchmark(PerFile|Batched)Download` 的前后对照；`go test ./script/example/qwen ./script/example/hy` 用本地假镜像验证两个 fetch 的仓库/提交/文件接线。真实 Qwen2.5 Q8_0 按 hub 布局放入 HF_HUB_CACHE 后，`HF_HUB_OFFLINE=1 task example:qwen:fetch` 输出 cache hit 并以同 inode 硬链接发布。`go test ./script/try` 以 dry-run 检查四个组合的步骤、endpoint 与缓存提示、代理绕过与令牌脱敏。serve:qwen 加 curl:qwen 实测通过（含设置 http_proxy 的 shell）；HY 权重未在本机，serve:hy 与 curl:hy 只验证了 dry-run 和端口占用路径。
