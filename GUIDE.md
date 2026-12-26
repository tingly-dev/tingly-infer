# Tingly Infer 使用指南

[快速开始](README.md) · [原生接入](NATIVE.md) · [平台与动态库](LLAMA.md) · [架构决策](.design/README.md#实现与决策)

- [构建与启动](#task-构建与启动) · [首次运行](#首次运行下载的二进制) · [模型下载](#模型下载hfcache) · [自定义 GGUF](#接入自己的-gguf) · [图像输入](#图像输入视觉理解) · [混元翻译](#混元翻译与通用模板)
- [音频输入](#音频输入语音理解) · [嵌入](#嵌入模型与-v1embeddings) · [图像生成与编辑](#图像生成与编辑) · [批量推理](#批量推理v1batches) · [MLX](#mlx仅-macos-arm64)
- [Qwen2.5](#纯-go-运行-qwen25) · [Qwen3](#纯-go-运行-qwen3) · [Qwen3.5](#qwen35-文本模型) · [Inkling](#inkling-2-mini-文本实验)
- [智能体演示](#智能体演示agentqwen)
- [流式工具调用](#工具调用和流式响应) · [多模型](#同时提供多个模型) · [调度](#调度与容量) · [缓存](#会话缓存和鉴权) · [评测](#推理观测和评测)

## 首次运行（下载的二进制）

从 release 下载二进制后，不需要源码树、`task` 或 Go 工具链，一条命令安装运行时并拉取默认模型：

```sh
tingly-infer setup                          # qwen2.5-0.5b -> ~/.tingly-infer
tingly-infer setup --model smollm2-135m --dir /opt/infer --yes
HF_ENDPOINT=https://hf-mirror.com tingly-infer setup --model qwen3-0.6b
```

`setup` 依次识别平台、安装或校验固定版本的 llama.cpp、按目录条目拉取模型到 `<dir>/models/<短名>/`、写 `<dir>/service.yaml`、在本机运行 `plan`，最后打印可直接复制的启动与 `curl` 命令。安装目录来自 `--dir`、`TINGLY_INFER_DIR` 或 `~/.tingly-infer`；已有且摘要一致的文件会跳过，第二次运行不联网。

可用短名：`qwen2.5-0.5b`（默认，CPU）、`qwen3-0.6b`、`smollm2-135m`、`qwen3-4b`、`qwen3-8b`、`gemma-3-4b`、`llama-3.2-3b`、`phi-4-mini`（本地聊天，3–8B 使用 Q4_K_M）、`bge-small`（嵌入）、`smolvlm-256m`（视觉，含投影器）、`glm-ocr`（OCR/文档视觉，含投影器，推荐）、`qwen3-vl-2b`（通用视觉/OCR 备选，含投影器）、`qwen2.5-vl-3b`（OCR 备选，含投影器）、`sd-turbo`（图像，安装 sd.cpp 运行时）、`lfm2-audio`（音频理解，含投影器）、`whisper-base`/`whisper-small`/`whisper-large-v3-turbo`（语音转文字，安装 whisper.cpp 运行时，不写服务配置）。每个条目固定的仓库提交、大小、SHA-256 和许可证见 [`catalog/models.yaml`](catalog/models.yaml)，设计与刷新方法见[首次运行](.design/setup.md)。

目录条目自带主机内存指引（默认上下文的权重、KV、工作区与系统余量）；`setup` 会打印“needs about N GiB RAM (M GiB recommended); you have X”，不足时给出警告，`doctor` 与 `plan` 也会显示同一指引：

| 用途 | 短名 | 最低 / 推荐 RAM |
|---|---|---|
| 冒烟与嵌入 | `smollm2-135m`、`bge-small` | 1 / 2 GiB |
| 小模型聊天 | `qwen2.5-0.5b`、`qwen3-0.6b`、`smolvlm-256m` | 2 / 4 GiB |
| 语音转文字 | `whisper-base` | 1 / 2 GiB |
| 语音转文字（推荐） | `whisper-small`、`whisper-large-v3-turbo` | 2 / 4 GiB |
| 16 GB 机器：3–4B Q4_K_M | `llama-3.2-3b`、`gemma-3-4b`、`phi-4-mini`、`qwen3-4b`、`sd-turbo`、`lfm2-audio` | 4 / 8 GiB |
| OCR 与文档视觉 | `glm-ocr`（推荐，4 / 8 GiB）、`qwen3-vl-2b`（4 / 8 GiB）、`qwen2.5-vl-3b`（6 / 12 GiB） | 见左 |
| 32 GB 机器：7–8B Q4_K_M | `qwen3-8b` | 8 / 16 GiB |

```sh
tingly-infer setup --json                   # 机器可读报告（含 ram 指引）
tingly-infer setup --offline                # 只用本地缓存（模型与运行库归档）
tingly-infer setup --no-lib                 # 不安装原生运行库（CPU 文本回退 GoInfer）
tingly-infer setup --model qwen3-4b --dry-run  # 只看模型、文件与 RAM 指引，不下载不写盘
```

启动前可运行离线体检：

```sh
tingly-infer doctor                         # 检查运行时、模型摘要、配置、端口、磁盘、内存/RAM 指引和 GPU
tingly-infer doctor --json
```

只有错误（配置无法解析、模型缺失或摘要不符、运行时版本不匹配、内存或磁盘不足）返回非零；端口被占用、缺少 llama.cpp、没有 GPU 等以警告结束并保持退出码 0。没有配置、没有网络时也能运行，缺少 `service.yaml` 只给警告。错误会指出补救方向，例如 `HF_ENDPOINT`、`--offline` 或重新运行 `setup`。

```sh
tingly-infer -config ~/.tingly-infer/service.yaml
curl -sS http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-0.5b","messages":[{"role":"user","content":"Hello!"}]}'
```

## 模型下载（hfcache）

仓库内所有模型权重都经公共包 [`hfcache`](hfcache/doc.go) 解析与下载：示例任务、`serve:*`/`curl:*` 与手动下载共用同一实现，因此镜像、令牌、断点续传、离线模式和 `huggingface-cli` 缓存共享在各处一致。示例任务与 HY 用清单内的固定 SHA-256 校验，`task fetch` 可用 `SHA256` 固定；校验通过后以硬链接发布到 `.local`，跨文件系统时复制。

```sh
task example:qwen:fetch                                   # 官方站
HF_ENDPOINT=https://hf-mirror.com task example:qwen:fetch # 镜像站
task fetch REPO=Qwen/Qwen3-0.6B-GGUF FILE=Qwen3-0.6B-Q8_0.gguf DEST=.local/qwen3.gguf
# 同一仓库/提交的多个文件合并成一次下载，文件按并发一起取：
task fetch REPO=Qwen/Qwen2.5-0.5B-Instruct \
  FILES=config.json,tokenizer.json,model.safetensors \
  DESTS=.local/qwen/config.json,.local/qwen/tokenizer.json,.local/qwen/model.safetensors
```

- `HF_ENDPOINT`：Hugging Face 基址，默认 `https://huggingface.co`，可带路径前缀（如 `https://mirror.example/huggingface`）。元数据、文件树分页、`resolve/` 与 blob 重定向都走该地址；重定向回官方站的链接会改写回镜像，CDN 主机保持原样。
- 缓存：按顺序查找 `HF_HUB_CACHE`、`HF_HOME/hub`、`XDG_CACHE_HOME/huggingface/hub`、`~/.cache/huggingface/hub`，命中任一即复用，新下载写入第一个。布局与 `huggingface-cli` 相同（`models--org--name/{blobs,snapshots,refs}`），两个客户端可互相复用。命中缓存不联网。
- 离线：`HF_HUB_OFFLINE=1` 或 `task fetch ... OFFLINE=1` 只读缓存；缺失时报出查找过的缓存根。
- 令牌：`HF_TOKEN`、`HF_TOKEN_PATH` 或 `~/.huggingface/token`，只发送给配置的 endpoint 主机，不写日志。
- `MAX_BYTES` 在单文件下载时按文件树或响应头声明的大小在写入前拒绝超限文件。批量下载时 hfcache 只有一个整批上限：仅当每个文件都声明了上限时取其中最大者，否则不设整批上限；每个文件自己的上限仍在发布校验时强制执行（因此可能先把超过自身上限、但不超过整批上限的文件下载进缓存，再拒绝发布）。
- 多分片模型并行下载：`hfcache.Options.Concurrency` 默认 4、上限 16，按文件并发（单文件内部不切分）；每片仍有独立锁、续传和摘要校验，两个进程不会重复下载同一分片。一个分片失败会取消其余请求且不安装快照，已完成 blob 和可续传分片保留在缓存；重跑即续传。
- 批量入口：同一仓库/提交的多个文件经 `modelfetch.FetchMany` 只调用一次 `Download`，因此上一条的并发真正生效：仓库元数据与文件树只取一次，分片并行下载，全部通过摘要校验后一次性发布。`task fetch FILES=... DESTS=...`、`deploy pull`（按模型）、`script/image`（同一仓库的组件）都用这条路径；跨仓库的 image 组件分组并行。任何文件失败都会取消其余文件并让该批不落任何目标，命令以非零退出并指明失败的文件。
- 每次下载打印实际使用的 endpoint、缓存根以及命中或下载，例如：
  `Qwen/.../qwen2.5-0.5b-instruct-q8_0.gguf@main: cache hit via https://huggingface.co (cache /path/hub) -> .local/qwen.gguf [offline]`

`task fetch` 的 `REVISION`、`SHA256` 与 `MAX_BYTES` 可分别固定版本、摘要和大小上限（`SHA256`/`MAX_BYTES` 可给一个共用值或与 `FILES` 等长的逗号列表）。硬链接与缓存 blob 共享 inode，就地编辑 `.local` 下的权重会同时改坏缓存；需要修改时先复制。GGUF 按只读使用。

## 推理观测和评测

```sh
task bench MODEL=/path/to/chat.gguf ROUNDS=10 > samples.jsonl
task start MODEL=/path/to/chat.gguf -- -observe
```

第一条命令直接测量冷、热 KV 请求，不启动服务。无序列回退时追加 `-- -bench-cache=false`。第二条命令在 worker 日志输出请求耗时和 token 数。原生接入使用 `infer.WithObserver` 和 `Runtime.Metrics()`。详见[统计口径](.design/observability.md)和[Metal 预算](.design/metal.md)。

worker 在 `GET /metrics` 提供 Prometheus 文本格式，与 `/healthz` 使用同一个凭证：

```sh
curl -fsS -H "Authorization: Bearer $TINGLY_INFER_API_KEY" http://127.0.0.1:18191/metrics
```

```yaml
scrape_configs:
  - job_name: tingly-infer
    authorization: {credentials_file: /etc/tingly-infer/key}
    static_configs: [{targets: ["127.0.0.1:18191"]}]
```

标签只有 model、replica，以及 state、outcome、device，不含身份或会话。原生接入时调用 `m.WriteMetrics(w)`，或把 `infer.MetricsHandler(m)` 挂到已鉴权的路由。指标清单见[Prometheus 指标](.design/observability.md#prometheus-指标)。

单请求排查用请求追踪。每个推理请求都有 id：受信任调用方可带 `X-Request-Id`（1–128 个可见 ASCII 字符），否则自动生成；响应头、错误对象顶层和 SSE 最终 chunk 都会返回同一个 id。需要保留最近记录时显式开启（默认关闭，计数器始终维护）：

```sh
task start MODEL=/path/to/chat.gguf -- -request-ring 256
curl -fsS -H "Authorization: Bearer $TINGLY_INFER_API_KEY" http://127.0.0.1:18191/debug/requests
```

`/debug/requests` 与 `/metrics` 使用同一凭证。记录包含排队、加载等待、副本与路由原因、缓存命中 token、恢复或重算、TTFT、解码和停止原因，以及提示长度和摘要前缀；不含提示正文、输出、身份值、凭证或会话句柄。原生调用用 `infer.WithObserver(ctx, func(infer.Sample){...})` 收集同一条记录，用 `infer.WithRequestID` 指定 id，`infer.SetRequestRing(n)` 控制环大小。详见[请求追踪](.design/observability.md#请求追踪与-debugrequests)。

### 结构化日志

worker 的日志可用 `-log-format` 与 `-log-level` 控制，默认 `text`/`info`，写入 stderr：

```sh
task start MODEL=/path/to/chat.gguf -- -log-format=json -log-level=info
curl -fsS http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $TINGLY_INFER_API_KEY" \
  -H 'X-Request-Id: my-trace-1' \
  -d '{"model":"qwen2.5-0.5b-instruct","messages":[{"role":"user","content":"你好"}],"max_tokens":16}'
```

请求完成时每个请求写一行，示例：

```json
{"time":"2026-12-16T00:13:47.336Z","level":"info","msg":"request","request_id":"my-trace-1","model":"qwen2.5-0.5b-instruct","replica":0,"route":"least_loaded","kind":"chat","outcome":"ok","duration_ms":41.872,"queue_ms":0.004,"ttft_ms":18.3,"prompt_tokens":12,"output_tokens":16}
```

`request_id` 与响应头、错误对象和 `/debug/requests` 同值；`model`、`replica`、`duration_ms` 总是出现，阶段时间和 token 数在可用时出现。失败请求额外带 `error_class` 与 `error_code`（例如 `rejected`/`policy`、`resource`/`busy`），不含完整错误正文。日志不写提示或输出正文、身份值、凭证、Scope 与会话句柄。级别 `debug` 可看到副本路由决策，`warn` 只保留繁忙、取消和告警，`error` 只看失败。重复的告警（例如工具语法安装失败后回退提示解析）按模型与原因限流，下一条允许的告警带 `suppressed` 计数。

结构化日志、`/metrics` 和 `/debug/requests` 共享同一个请求 id：指标用于长期聚合与告警，`/debug/requests` 保留最近若干条完整 `Sample`，日志是可持续采集的事件流。`-observe` 仍会额外输出一条 `msg=inference` 的样本记录。`-isolation worker` 的子进程继承同样的格式与级别，但请求完成行只由主进程写一次。字段与脱敏规则见[结构化日志](.design/observability.md#结构化日志)。

批量评测可使用[默认清单](benchmark/smoke.json)，先准备 `.local/qwen.gguf`。运行结果和基线比较方式见[评测套件](.design/benchmarks.md)。

```sh
task bench:suite ROUNDS=10 > .local/base.jsonl
task bench:report INPUT=.local/base.jsonl
# 候选版本重复采样至 .local/new.jsonl 后执行
task bench:report INPUT=.local/new.jsonl BASELINE=.local/base.jsonl TOLERANCE=10
```

对比自持 `llama` 绑定和 GoInfer CPU 时运行 `task bench:backends`（默认 128/1024 token 提示、64 token 生成、3 轮、8 线程）。每个引擎在独立子进程中测量，缺少动态库的引擎标为 unavailable 并继续；表格写 stderr，JSON 写 stdout，`JSON=.local/backends.json` 同时落盘。JSON 顶层嵌入统一的 `fingerprint`（模型摘要/量化、各引擎版本与名称、提示/token/线程/上下文配置、CPU/RAM/GPU/OS/OS 版本与起止 loadavg，`engines[]` 行另有 `engine_version`），`bench:suite`/`bench` 的每行 JSONL 也携带同一 `fingerprint`。所有评测与 benchmark 产物共用统一自描述元数据（`schema` + `fingerprint`），定义见 [`internal/artifact`](internal/artifact/artifact.go) 与[自描述产物](.design/benchmarks.md#自描述产物统一元数据)。默认权重为 `.local/qwen.gguf`，可用 `MODEL` 与 `LIB` 覆盖。详见[后端横向对比](.design/benchmarks.md#后端横向对比)。

评测与性能基准统一入口是 `task eval`（子命令 `tingly-infer eval`，参数都可在 `--` 后透传）：不做额外配置时它会按主机平台自动选择每个套件的引擎（GoInfer CPU / llama.cpp / stable-diffusion.cpp）、查找或安装固定版本的运行时库（`lib/<tag>/<target>`、`lib/sdcpp/...`、`lib/mlx/...`）并按 catalog 固定提交/大小/SHA-256 自动补齐缺失模型（默认 `PULL=1`；`OFFLINE=1` 或 `PULL=0` 禁止一切下载，`DRY_RUN=1` 只打印解析计划）。常用变量：`SUITE=all|smoke|text,json|perf|none`、`ENGINE=auto|cpu|llama|metal|sdcpp|mlx`、`MODEL=<catalog|路径>`、`PERF=1`（质量+性能）、`COMPARE=1`、`REPORT=md|csv|json`、`OUT=`、`PERF_COMPARE=`、`PROFILE=cpu|metal`、`LIB=`；`task eval:record` 与 `task eval:report` 分别录制和对比基线，旧的 `task eval:perf`/`task bench:mlx` 仍作为一行兼容别名。沙盒/离线环境无需手动导出 `TINGLY_*` 或库路径，缺失资产会给出明确原因与修复提示。

```sh
task eval                         # 本机适用的全部质量套件（自动引擎/模型/库）
task eval SUITE=smoke             # 冒烟
task eval ENGINE=cpu              # 只用 GoInfer CPU
task eval ENGINE=llama            # llama.cpp（macOS arm64 优先 Metal，其余 CPU）
task eval PERF=1                  # 质量套件 + 本地性能评测
task eval SUITE=perf ENGINE=cpu   # 只跑性能评测
task eval DRY_RUN=1               # 查看解析计划，不下载不运行
```

本地性能评测（`SUITE=perf` 或 `PERF=1`）默认对 catalog 默认模型 `qwen2.5-0.5b` 测量冷启动（订单到就绪）、16/128/1024 目标短提示 TTFT、解码 tok/s、常驻 RSS 与进程峰值、模型切换（热/冷重开）、1/2/4 并发退化、同一提示与共享 system 提示的前缀缓存收益、模型磁盘占用和 6 秒短时稳定性，约 80 秒完成并写入 `eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json`（如 `qwen2.5-0.5b.xeon-e5-2698-v4-goinfer-cpu-v0.27.0-8t.json`）。`ENGINE=cpu|llama|metal|auto` 选择引擎（auto 在找到 llama.cpp 库时优先 llama.cpp，否则 GoInfer CPU），`MODEL=` 指定权重，其余性能参数可经 `--` 传入（如 `-- -threads 4 -reps 2`）。已提交基线位于 `eval/perf/`，重跑时设置 `PERF_COMPARE=eval/perf/<baseline>.json` 会按指标打印中位数变化和 pass/improve/regress 判定（文件名带引擎版本，升级后新报告与旧基线并存）；自动输出路径若与基线相同会改写到 `.local/eval-perf/`，不会覆盖基线（显式 `OUT=` 冲突会被拒绝）。整次测量总超时按配置推导并封顶 30 分钟，测量子进程与冷启动探针子进程共享该截止时间（`--cold-start-reps` 限制 1..10），可用 `--measurement-timeout` 显式覆盖（10 秒到 24 小时）。统一指纹（模型摘要/名称/家族、量化、引擎、引擎版本、Go 与模块版本、配置、CPU/内存/GPU/OS/OS 版本、loadavg，类型定义见 [`internal/artifact`](internal/artifact/artifact.go)）在 macOS 上同样完整采集（无 CGO 经 sysctl/ps/getrusage）；不一致只警告不阻止比较，共享主机的 loadavg 与日期只作溯源。直接子命令 `tingly-infer eval-perf`（`task eval:perf`）仍保留原有参数语义。详见[本地性能评测](.design/benchmarks.md#本地性能评测)与[自描述产物](.design/benchmarks.md#自描述产物统一元数据)。

基线对比使用只读命令 `task eval:report`（子命令 `tingly-infer eval-report`）：默认读取 `eval/baselines/*.json` 与 `eval/perf/*.json`，也可用可重复或逗号分隔的 `--files <路径|通配符>` 任选基线，`--label NAME=路径|通配符`（或按 `--files` 顺序的位置标签）给列/行起名，`--format auto|table|md|csv|json` 选择输出：`auto`（默认）在交互终端打印对齐的终端表格，管道/重定向或 `--out` 时输出 Markdown，`table` 显式选择终端表格，`md`/`csv`/`json` 强制对应格式，`--out <文件>` 写入文件，`--cases` 以矩阵列出逐用例 pass/fail（用例 id 取并集，缺失记 `-`）。基线类型按顶层 `schema` 自动识别（`eval-baseline-v1` 质量基线、`eval-perf-v1` 性能报告与 `bench-mlx-v1` MLX 基准报告，旧的无 schema MLX bench JSON 也能读取并标为 legacy）；同一命令混合多类时终端表格/Markdown/JSON 拆成质量、性能与 MLX 基准段落，CSV 只容纳单表，混合多类会报错并提示用 `--files` 选择单一类型或改用 md/json；格式错误或未知 schema 会报错并指出文件。质量表每个基线一行，列出标签、文件名、套件、模型、系统、硬件摘要、引擎、引擎版本（`engine_version`）、量化、后端、上下文、通过数/总数、通过率、硬检查与排序后的各 tag 计数；性能表以指标为行、所选性能基线为列，单元格给出中位数与最小-最大波动并统一单位（毫秒行中位数达到 1 秒时显示为秒），表头列出硬件、引擎、引擎版本、loadavg 与配置；MLX 基准表按提示长度列出 TTFT、prefill/decode 吞吐与峰值内存。输出按标签、套件、模型排序，重复标签在各表格与 CSV 中均加 `#2` 后缀，不修改原始 JSON。示例：

```sh
task eval:report                                            # 全部已提交基线，终端对齐表格
task eval:report -- --format md --out report.md             # 导出 Markdown 文件
task eval:report -- --files 'eval/perf/*.json' --format csv --out .local/perf.csv
task eval:report -- --files 'eval/baselines/embed.bge-small.*.json' \
  --label before=eval/baselines/embed.bge-small.llama-b13171.json \
  --label after=eval/baselines/embed.bge-small.llama-b13368.json
```

详见 [`eval/README.md`](eval/README.md#comparing-baselines)。

极限压力测试运行 `task limit`（[script/limit](script/limit/README.md)），在真实 worker 上逐个跑 `context`（~7900 token 提示加满输出预算）、`concurrency`（`parallel=4` + `queue=8`、16 个并发流式客户端，检查 429/`Retry-After` 与队列等待）、`long`（512 token 流式生成加中途取消）、`batch`（32 项及 1024 项/1 MiB 边界）、`memory`（收紧 KV 卸载预算强制淘汰、落盘与恢复）和 `mixed`（以上同时跑 `--duration`，默认 60 秒），报告每个场景的通过/失败、TTFT、tok/s、队列等待、峰值 RSS、429 计数、卸载计数与机器/负载指纹，写入 `.local/limit/<时间>/report.json` 与 `summary.txt`。失败项会指出触发的限制和对应配置项（`context`、`parallel`、`queue`、`queueTimeout`、卸载预算等）。`--list` 列出场景，`--only context,long` 只跑子集，`--dry-run` 只打印生成的 worker 配置；默认使用 GoInfer CPU，`--lib` 切换 llama.cpp，`--profile cuda|metal` 加对应库用于 GPU。CPU 默认集在本机约 2.5 分钟完成，启动前会按 8192 token 位置限制和主机可用内存拒绝会 OOM 的配置。详见[极限压力测试](.design/benchmarks.md#极限压力测试)。

后端回归使用[对拍矩阵](benchmark/parity.yaml)。导出 TINGLY_QWEN、TINGLY_QWEN3、TINGLY_EMBED、TINGLY_VLM、TINGLY_MMPROJ 和 TINGLY_LORA 后运行 `task parity`。引擎 A 是已提交基线，B 是自持绑定；`task parity:record` 显式重录基线。表格写到 stderr，JSON 报告写到 `.local/parity-report.json`，缺失的模型或媒体按 skip 列出。详见[后端基线](.design/parity.md)。

## 混元翻译与通用模板

```sh
task llama:fetch
task example:hy:fetch
task example:hy -- -target 中文 -text "The weather is nice today."
```

[HY-MT 示例](script/example/README.md#腾讯混元-hy-mt15-18b)演示本地翻译、服务和 TB 原生接入。默认优先读取 GGUF 模板，缺失时自动查找同目录模板并尝试内置格式。只加载可信模型和模板。可用 `task inspect MODEL=...` 查看来源和渲染器。覆盖方式和 Jinja 支持范围见[模板设计](.design/templates.md)。

## 接入自己的 GGUF

在仓库根目录运行以下命令。检查无需动态库，会读取全文件计算摘要。启动前准备好对应平台的 llama.cpp 库。

```sh
task inspect MODEL=/path/to/model.gguf
task start MODEL=/path/to/model.gguf
```

独立服务使用检查结果中的 `id`。要通过 TB 同时提供两种协议，可改用 `task tb:start MODEL=/path/to/model.gguf TB_CONFIG=.local/tb-new`，外部模型名默认是 `local-chat`。当 `sequences=false` 时追加 `PREFIX_SLOTS=0`。

**默认准入已改变**。仅加载部署方信任的文件。清单外模型根据元数据选择适配器，检查成功后仍需后端支持。需要原有摘要限制时使用 `task start MODEL=... -- -pinned-only` 或 Go 的 `OpenPinned`、`OpenPinnedDirectory`。详见[模型适配与限制](.design/models.md)。

## 图像输入（视觉理解）

llama.cpp 通过 mtmd 处理图片，需要文本模型和独立的 mmproj 投影文件。先准备带 `libmtmd` 的 llama.cpp（`task llama:fetch`），再在启动时声明投影文件：

```sh
task start MODEL=/models/SmolVLM-256M-Instruct-Q8_0.gguf LIB=lib/b13368/linux-amd64-cpu \
  -- -mmproj /models/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf
```

设置 `-mmproj` 后自动选择 llama 后端。`/v1/models` 会给出 `capabilities.vision=true`，`ModelInfo` 报告 `vision`、`projector`（角色、SHA-256 与大小）和覆盖权重与投影的 `identity`。严格模式（`-pinned-only`、`OpenPinned`、`OpenPinnedDirectory`）要求投影摘要与清单中该权重的条目一致；SmolVLM-256M 的视觉权重与 mmproj、LFM2-Audio-1.5B 的音频权重与 mmproj 均已入清单。OpenAI 请求把图片放进 user 消息的 `content` 数组；`image_url` 只接受 base64 `data:` URI，远程 URL 返回 400：

```sh
curl -s http://127.0.0.1:18191/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "gguf-smolvlm-256m-...",
  "max_tokens": 16,
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What color is this square? Answer with one word."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
  ]}]
}'
```

原生 Go 调用把 `Block{Type: BlockImage, Source: ...}` 放进 `Message.Blocks`，source 支持 Anthropic 的 base64 与 url；远程 url 由可信调用方抓取。托管模型在 YAML 中按模型声明：

```yaml
spec:
  models:
    - id: vlm
      path: SmolVLM-256M-Instruct-Q8_0.gguf
      mmproj: mmproj-SmolVLM-256M-Instruct-Q8_0.gguf
```

限制：图片只允许 user 消息，每个请求至多 4 张、每张解码后至多 8 MiB；文本仍限制 32 KiB。支持 PNG、JPEG、GIF，不支持 WebP。图片请求不复用前缀或会话 KV，也不支持 `cache_control`、tools 与 thinking（返回 400）；每次都重新预填充。详见[图像输入](.design/generation.md#图像输入)与[多模态输入](.design/models.md#多模态输入mtmd)。

### OCR（GLM-OCR）

OCR/文档理解默认使用 `ggml-org/GLM-OCR-GGUF` 的 Q8_0 权重与 Q8_0 视觉投影（MIT，catalog 短名 `glm-ocr`）；同一套 `ocr` 套件也验证过通用视觉备选 Qwen3-VL-2B（`qwen3-vl-2b`）与 Qwen2.5-VL-3B（`qwen2.5-vl-3b`）。三者都复用已有的 llama.cpp mtmd 路径，不需要新引擎或 ONNX：

```sh
task llama:fetch                 # 带 libmtmd 的 llama.cpp
task ocr:fetch                   # ~1.3 GiB：GLM-OCR Q8_0 权重 + Q8_0 投影，经 hfcache 校验摘要
task ocr:fetch CATALOG=qwen3-vl-2b     # 通用视觉备选（~2.1 GiB），写入 .local/qwen3-vl-2b/
task ocr:fetch CATALOG=qwen2.5-vl-3b   # 3B 备选（~2.6 GiB），写入 .local/qwen2.5-vl-3b/
task ocr IMAGE=eval/fixtures/ocr-invoice-en.png
task ocr IMAGE=eval/fixtures/ocr-receipt-zh.png PROMPT="请识别图片中的所有文字。"
task ocr IMAGE=... MAX_TOKENS=512 PROFILE=metal LIB=lib/b13368/darwin-arm64-metal
```

`task ocr` 打开权重和投影，把图片与提示词作为一条 user 消息发送，打印识别文本；`MODEL=`/`MMPROJ=` 可指向 `setup` 安装到 `~/.tingly-infer/models/glm-ocr/` 的文件。备选模型用 `task ocr:fetch CATALOG=<短名>` 下载后加 `MODEL=.local/<短名>/model.gguf MMPROJ=.local/<短名>/mmproj.gguf` 运行。要长期服务时沿用上面的视觉启动方式：

```sh
task start MODEL=~/.tingly-infer/models/glm-ocr/model.gguf \
  -- -mmproj ~/.tingly-infer/models/glm-ocr/mmproj.gguf
```

评测套件 `ocr` 使用三张 640×360 的提交图片（英文发票、中文收据、简单表格），检查 `contains`/`regex` 的编号、金额、商品与表格数值：

```sh
task eval SUITE=ocr                 # 自动解析模型/投影/llama.cpp
task eval SUITE=ocr COMPARE=1       # 与已提交基线比较
```

`task eval` 从安装目录（`tingly-infer setup --model glm-ocr`）或本地 HF 缓存解析固定文件；`task ocr:fetch` 也写入同一个 hfcache 缓存，因此两者默认可以复用。若文件放在其它位置（例如上面的 `.local/glm-ocr/`），运行评测时导出 `TINGLY_VL` 和 `TINGLY_VL_MMPROJ`，或在 `task eval` 的 `--` 后传 `--model glm-ocr` 并设置这两个变量。

CPU 可以运行。同一台 80 线程 Xeon（无 GPU、loadavg≈4–16）上，GLM-OCR 跑完套件约 1 分钟（63 s）、峰值 RSS 约 1.6 GiB；Qwen3-VL-2B 约 64 s、2.7 GiB；Qwen2.5-VL-3B 约 131 s、4.4 GiB，三者都 8/8 通过。GLM-OCR 权重加投影 1.3 GiB，比 Qwen3-VL-2B 小 37%、内存低 42%，是 OCR 默认；需要非 OCR 的通用图片问答时用 Qwen3-VL-2B。GLM-OCR 的 GGUF 模板以字面量 `[gMASK]<sop>` 开头并使用辅助宏，Jinja 沙箱现已通用支持（宏调用共享 64 层深度预算，前缀原样保留），不需要按模型名特判。腾讯 HunyuanOCR 也 8/8、1.8 GiB，但 Tencent Hunyuan Community License 将 EU/UK/韩国排除在 Territory 之外并附加 AUP，故不作为默认。LightOnOCR-2 只通过 4/8（字段问答返回整页 markdown/HTML），PaddleOCR-VL 的 GGUF 只是识别子模型且整页流程需要 Paddle 布局运行时；GOT-OCR2.0 与 PP-OCRv5 不在 llama.cpp 路径内。macOS 上可直接使用系统 Vision 识别器，见下文。候选对比与固定摘要见 [OCR 入口](.design/models.md#ocr-入口glm-ocr--qwen3-vl--qwen25-vl)，生产环境的票据/表单抽取应与专用 OCR 引擎对比并人工复核低置信字段。模型选择与限制见[模型目录](.design/models.md#本地模型目录与内存指引)和[评测套件](eval/suites/README.md)。

### macOS 原生 OCR（Apple Vision）

macOS 自带文字识别，不需要权重、动态库或下载，适合截图、票据字段和低延迟场景。Infer 通过公共 `apple` 包接入，`CGO_ENABLED=0` 不变，也不新增 HTTP 端点；TB 直接调用根包的 Go API 并自行提供对外协议。

```go
engine, err := infer.NewNativeOCR(infer.NativeOCROptions{
    Languages: []string{"en-US", "zh-Hans"},
    Level:     infer.NativeOCRLevelAccurate, // 零值即 accurate；fast 更快
})
if err != nil { /* ErrNativeUnsupported / ErrNativeUnavailable / ErrNativeRecognition / ErrNativeInvalidParam */ }
result, err := engine.RecognizeBytes(ctx, pngBytes)
fmt.Println(result.Text())
for _, line := range result.Lines {
    fmt.Println(line.Confidence, line.Box, line.Text)
}
```

`infer.NativeCapabilities()` 返回 `apple-vision.ocr` 是否可用；非 macOS 构建会明确报告 `available=false`，`NewNativeOCR` 返回 `ErrNativeUnsupported`。`Box` 是 Vision 的归一化坐标（左下原点）。在 macOS 真机上可直接用命令行验证：

```sh
go test -count=1 -v -run 'TestVision' ./apple
go run ./script/appleocr -capabilities
go run ./script/appleocr -image eval/fixtures/ocr-invoice-en.png
go run ./script/appleocr -image eval/fixtures/ocr-receipt-zh.png -lang zh-Hans,en-US -json
```

限制：观察是文本区域而不是版面行，阅读顺序不保证；不读 EXIF 方向；取消只保证调用方及时返回，已开始的原生识别会跑完；关键字段仍需人工复核。与 VLM 路径的分工、语音合成与候选能力（STT 等）见 [macOS 原生能力](.design/apple-native.md)。

### macOS 原生语音合成（Apple AVSpeechSynthesizer）

系统语音合成同样不需要权重、动态库或下载。`infer.NewNativeSpeech` 把文本写成 16-bit PCM 或 WAV，可指定已安装的系统语音、语言、语速、音高与音量；输出由 TB 自行映射成对外协议，Infer 不新增 HTTP 端点。

```go
speech, err := infer.NewNativeSpeech(infer.NativeSpeechOptions{
    Language: "en-US", // 或 Voice: "com.apple.voice.compact.en-US.Samantha"
    Rate:     0.5,     // 0 表示默认
})
if err != nil { /* ErrNativeUnsupported / ErrNativeUnavailable / ErrNativeInvalidParam */ }
audio, err := speech.Synthesize(ctx, "Hello from Tingly Infer.")
if err != nil { /* ErrNativeSynthesis；context 取消或超时返回对应错误 */ }
fmt.Println(audio.SampleRate, audio.Channels, audio.Duration(), audio.Voice)
os.WriteFile("hello.wav", audio.WAV(), 0o644)
voices, err := speech.Voices(ctx) // 已安装语音的快照
```

`infer.NativeCapabilities()` 会同时报告 `apple-vision.ocr` 与 `apple-avspeech.tts`；非 macOS 构建两项都是 `available=false`，`NewNativeSpeech` 返回 `ErrNativeUnsupported`。`Voice` 与 `Language` 互斥，未安装的语音或语言在 `NewNativeSpeech` 时直接返回 `ErrNativeInvalidParam`。单次文本上限 16 KiB，长文本需要调用方切分。

在 macOS 真机上验证：

```sh
go test -count=1 -v -run 'TestSpeech' ./apple
go run ./script/applesay -voices
go run ./script/applesay -text "Hello from Tingly Infer. This is Apple speech synthesis." -out hello.wav
go run ./script/applesay -text-file speech.txt -lang en-US -rate 0.45 -json -out speech.wav
```

`-text-file` 的文件需小于 `infer.NativeSpeechMaxTextBytes`（16 KiB）；更长的文本要由调用方切分后多次调用。预期生成可播放的 WAV，并打印采样率、声道数、时长与实际语音。限制：音色取决于系统已安装语音，公开 API 不提供 Siri/个人语音；不支持 SSML、逐词时间戳与流式 PCM；`Rate`/`Pitch`/`Volume` 的零值表示默认值。AVFoundation 的缓冲与 delegate 事件依赖 run loop，实现会锁定 OS 线程并泵当前线程的 run loop；若某个 macOS 版本只投递到进程主队列，非主 goroutine 调用可能超时，这一行为仍需真机验证。与 llama.cpp Qwen3-TTS 的分工见 [macOS 原生能力](.design/apple-native.md#与-llamacpp-tts-的分工)。

## 音频输入（语音理解）

同一个 mmproj 机制也支持音频投影（b13368 的 `clip.has_audio_encoder`）。启动方式与图像相同，`-mmproj` 指向音频投影文件；`/v1/models` 会给出 `capabilities.audio=true`，`ModelInfo` 报告 `audio`。模型可以只有音频编码器（例如 `ggml-org/LFM2-Audio-1.5B-GGUF` 的 Q8_0 权重与 mmproj），此时 `vision` 为假，`projector.role` 为 `audio-projector`。严格模式同样接受已入清单的 LFM2-Audio 权重与投影。

```sh
task start MODEL=/models/LFM2-Audio-1.5B-Q8_0.gguf LIB=lib/b13368/linux-amd64-cpu \
  -- -mmproj /models/mmproj-LFM2-Audio-1.5B-Q8_0.gguf
```

OpenAI 请求把音频放进 user 消息的 `content` 数组，使用 `input_audio`（base64，`format` 接受 `wav` 或 `mp3`）：

```sh
curl -s http://127.0.0.1:18191/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "gguf-lfm2-audio-...",
  "max_tokens": 32,
  "messages": [{"role": "user", "content": [
    {"type": "input_audio", "input_audio": {"data": "UklGRi...", "format": "wav"}},
    {"type": "text", "text": "what is the publisher name of the newspaper?"}
  ]}]
}'
```

原生 Go 调用使用 `Block{Type: BlockAudio, Source: &MediaSource{Type: "base64", MediaType: "audio/wav", Data: ...}}`（MP3 用 `"audio/mpeg"`，也接受 `"audio/mp3"`）。公开 Anthropic Messages 没有 audio 类型，这是 Infer 的文档化扩展。限制与图像相同：只允许 user 消息，每个请求至多 4 段、每段编码后至多 8 MiB；音频与图像不能在同一请求中使用；音频请求不复用前缀或会话 KV，也不支持 `cache_control`、tools 与 thinking（返回 400）。纯 Go 解码支持 PCM 8/16/24/32 位与 IEEE float 的 WAV（8–192 kHz），以及 16–48 kHz 的 MPEG-1/2 Layer III MP3（基于 `go-mp3`，跳过 ID3v2，多声道平均下混），采样率不符时线性重采样；解码结果上限 1670 万采样，拒绝 MPEG-2.5、Layer I/II 与 free-bitrate；AAC 不支持并返回 400。见[音频输入](.design/generation.md#音频输入)与[音频输入实测](HISTORY.md#2026-12-15--音频输入mtmd)。

## 语音转文字（Whisper）

上一节的音频输入让模型"听懂"音频并回答；转写是把语音变成文字。Whisper 经 whisper.cpp 在 CPU 上本地运行，既可以走 CLI，也可以作为托管模型提供 OpenAI 兼容的 `/v1/audio/transcriptions`。

```sh
task whisper:fetch                                  # 固定 b5907 运行库 -> lib/whisper/b5907/<平台>/
task whisper:check
tingly-infer setup --model whisper-small --yes      # 只下载并校验 ggml 权重，不写 service.yaml
task whisper:transcribe MODEL=whisper-small AUDIO=benchmark/media/audio-quick-brown-fox.wav WHISPER_LANG=en TIMING=1
```

可用模型：`whisper-base`（141 MiB）、`whisper-small`（465 MiB，推荐）、`whisper-large-v3-turbo`（Q5_0，547 MiB）。`MODEL` 也可直接指向 `.bin`/`.gguf` 文件（`WHISPER_MODEL` 同义）；`WHISPER_LIB` 或 `-lib` 覆盖运行库目录。若 `setup` 使用了 `--dir`，设置 `TINGLY_INFER_DIR` 或直接传模型路径。CLI 解码 WAV 或 MP3，多声道下混并重采样到 16 kHz，然后输出：

```text
[00:00:00.000 --> 00:00:02.960]  The quick brown fox jumps over the lazy dog.
```

`PLAIN=1` 只打印文本；`JSON=1` 输出 language、text、segments 与原生计时；`WHISPER_LANG=zh` 等指定语言（省略则自动检测，约多一次编码）；`THREADS=`、`BEAM=`、`TIMING=1` 直接传给 CLI；`-translate`、`-prompt` 等其余参数放在 `--` 后面，例如 `task whisper:transcribe MODEL=whisper-small AUDIO=a.wav -- -translate`。`-gpu` 只在加载到带 GPU 后端的库时有意义。

托管为 HTTP 服务时，speech 模型总是运行在受监管子进程里（whisper.cpp 的 ggml 与 llama.cpp 互斥）。用 flag：

```sh
tingly-infer -speech ~/.tingly-infer/models/whisper-small/model.bin \
  -speech-lib lib/whisper/b5907/linux-amd64-cpu -speech-threads 4 -port 18191

curl -X POST http://127.0.0.1:18191/v1/audio/transcriptions \
  --form-string model=whisper-small --form-string language=en \
  --form-string response_format=verbose_json \
  -F file=@benchmark/media/audio-quick-brown-fox.wav
```

或写进 `service.yaml`：

```yaml
spec:
  models:
    - id: whisper-small
      speech:
        path: /models/whisper-small/model.bin
        library: /opt/whisper/b5907
        threads: 4
        language: en
        maxBytes: 26214400
        maxSeconds: 1800
      lifecycle: {preload: true, keepAlive: 5m}
```

表单字段：`file`（WAV/MP3，≤25 MiB）、`model`、`language`、`prompt`、`response_format`（`json`、`text`、`verbose_json`）、`temperature`、`translate`。未知字段、`srt`/`vtt`、超大文件分别返回 400/400/413；准入满返回 429，后端故障 500。`/v1/models` 标出 `capabilities.transcriptions`，`/healthz` 与 `/metrics` 提供 whisper 版本、worker 状态、请求/音频时长/分段统计。模型级 `maxBytes` 与 `maxSeconds` 在解码前/解码时生效。

限制：只接受 WAV/MP3，AAC/FLAC/Ogg 明确拒绝；单次调用（CLI 与 HTTP 默认）上限 30 分钟，超长文件明确报错；预编译运行库只有 Linux x64/arm64 与 Windows x64 的 CPU 后端；macOS 上游只发布静态 XCFramework，需按 [LLAMA.md](LLAMA.md#whispercpp-语音转文字运行库) 用 CMake 构建共享库；`srt`/`vtt`、流式结果、VAD、说话人分离与 `/v1/audio/translations` 尚未提供。Linux amd64 CPU、small、2.965 s 夹具实测 CLI 约 7.3 s 墙钟、encode 6.45 s、峰值 RSS 727 MiB；同一夹具经 `language=en` 的 HTTP 端点约 6.45 s，自动检测约 12.53 s，详见[语音转文字](.design/audio.md#实测-2026-12-21)。

## 嵌入模型与 `/v1/embeddings`

嵌入走 llama.cpp 的 embeddings 上下文，不需要聊天模板，也不做生成。以下用 bge-small-en-v1.5（33M 参数，Q8_0 约 35 MiB）验证：

```sh
task fetch REPO=CompendiumLabs/bge-small-en-v1.5-gguf FILE=bge-small-en-v1.5-q8_0.gguf DEST=.local/bge.gguf
task inspect MODEL=.local/bge.gguf
# adapter=embedding、pooling=cls、embedding_dim=384、embedding_only=true
```

用 YAML 启动；`library` 指向 llama.cpp 目录（`auto` 使用 `lib/` 下已安装的版本）。模型与库路径相对 YAML 所在目录，因此把文件放在 `.local/embed.yaml` 时权重写 `bge.gguf`：

```yaml
apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: embed}
spec:
  server: {port: 18192, timeout: 1m}
  runtime: {library: auto, context: 512, batchTokens: 1024}
  models:
    - id: bge-small
      path: bge.gguf
```

```sh
task serve CONFIG=.local/embed.yaml
curl -s localhost:18192/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"bge-small","input":["A man is playing a guitar.","The stock market fell."]}'
```

响应是 OpenAI 形状：`data[].embedding` 按输入顺序返回，向量已做 L2 归一化；`usage.prompt_tokens` 为编码后的输入 token 数。`/v1/models` 的 `capabilities` 标出 `chat`、`embeddings`、`images`、`transcriptions`，以及多模态模型的 `vision`、`audio`；编码器模型只开放 `embeddings`，`POST /v1/chat/completions` 对它返回 404。文本原样编码，Infer 不添加 BGE 的查询指令等前缀，需要时由调用方自行拼接。

限制都是显式返回 400，不会静默改变结果：`input` 只接受字符串或字符串数组（不接受 token ID 数组），单次最多 2048 条；`encoding_format` 只接受省略或 `float`；`dimensions` 暂不支持。`batchTokens`（零值默认 1024）限制每次原生调用的编码 token 数；更大的批次会拆成多次调用，结果顺序不变，单条文本自身超过预算时返回 400。单次请求最多 2048 条文本。没有 pooling 元数据的聊天模型不开放嵌入；生图模型和 GoInfer CPU 后端也不提供该路径。隔离 worker 经 `EmbedRequest` 帧同样提供嵌入，编码器-only 模型可以隔离并只开放嵌入。

## 图像生成与编辑

生图由 stable-diffusion.cpp 执行，Manager 负责加载、显存估算、准入、取消、隔离与请求追踪。先取权重与运行库：

```sh
task image:fetch                 # SD-Turbo Q8_0 -> .local/image/sd-turbo，CPU 可跑
task image:check                 # 离线校验文件、摘要与 manifest.json
task sdcpp:fetch                 # 固定版本运行库 -> lib/sdcpp/<版本>/<平台>/
```

`sdcpp:fetch` 校验安装收据；目录损坏时把旧目录改名为同级的 `<平台>.invalid-<时间戳>` 备份后重装，最多保留两个备份，`SDCPP_NO_REPAIR=1` 可关闭修复、保持拒绝行为。

在仓库根目录写 `image.yaml`。模型与库路径相对文件所在目录，`library` 也可写绝对路径或自行解压的官方共享库目录：

```yaml
apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: images}
spec:
  server: {port: 18191, timeout: 5m}
  runtime: {isolation: worker}   # 可选：生图在受监管子进程中运行
  models:
    - id: sd-turbo
      image:
        diffusion: .local/image/sd-turbo/model.gguf
        library: lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu
        threads: 4
        defaults: {steps: 1, width: 256, height: 256, cfg: 1}
```

```sh
task serve CONFIG=image.yaml

curl -fsS http://127.0.0.1:18191/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"sd-turbo","prompt":"a lovely cat","size":"256x256","steps":1,"response_format":"b64_json"}' \
  | jq -r '.data[0].b64_json' | base64 -d > cat.png

# 图像编辑：image 必填，mask 可选，strength 属于 (0,1]（省略时 0.75），越大越偏离原图
curl -fsS http://127.0.0.1:18191/v1/images/edits \
  -F model=sd-turbo -F prompt="make it snow" -F strength=0.6 \
  -F image=@cat.png -F mask=@mask.png \
  | jq -r '.data[0].b64_json' | base64 -d > cat-snow.png
```

- Qwen-Image 与 Qwen-Image-Edit 组件更多、需要 GPU：`task image:fetch IMAGE_MODEL=qwen-image-q4-k-m` 或 `qwen-image-edit-q4-k-m`，`image` 块按需填 `diffusion`、`textEncoder`、`vision`、`vae`。
- 默认 512×512、20 步、CFG 7，`defaults` 可改；`maxCount`（默认 4）、`maxWidth`、`maxHeight` 是准入上限。编辑请求的 `n` 只能为 1，单张输入上限 16 MiB。
- `response_format` 只接受 `b64_json`。独立端点用于本机联调，生产网关与 Anthropic 工具映射由 TB 负责。
- 组件清单、镜像与离线用法见[模型供给](.design/image.md#模型供给)，编辑语义与实测见[图像编辑](.design/image.md#图像编辑img2img-与局部重绘2026-12-15)。

## 批量推理（`/v1/batches`）

离线分类、评测或翻译可一次提交多条提示，避免并发敲打单请求端点。请求内联在 JSON 中，最多 1024 项、1 MiB；结果保持输入顺序，单项失败只写入该条目的 `error`，不影响其他项。

```sh
curl -fsS http://127.0.0.1:18191/v1/batches \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","requests":[
    {"id":"a","messages":[{"role":"user","content":"只回答：1+1"}],"max_tokens":8},
    {"id":"b","messages":[{"role":"user","content":"只回答：2+2"}],"max_tokens":8,"timeout_ms":5000}
  ]}'
```

条目使用 Chat 的字段，外加 `id`、`priority` 和 `timeout_ms`；`stream` 必须为 false。项按 `priority` 从高到低排序，再按 `batchTokens` 与并发槽分块，后台优先级保证交互请求先排队。Go 调用方使用 `Runtime.BatchChat` 或 `Manager.BatchChat`，可获得总期限、单项超时、进度和有序回调。这里只用于本机联调，持久任务与对外批量协议由 TB 负责。详见[批量推理](.design/control.md#批量推理)。

## MLX（仅 macOS arm64）

MLX 是可选实验路径：运行时库由 `task mlx:fetch` 固定并校验，模型图在 Go 侧从 `config.json` 与 safetensors 构建（`internal/backend/mlxgo`），Python 只在测试中作对齐 oracle。尚未提供 `serve:mlx`，它和 `curl:mlx` 仍是路线图中的提议。

```sh
task mlx:fetch                    # 安装到 lib/mlx/0.32.5/darwin-arm64/
task mlx:check                    # 加载两个 dylib 并报告版本
task eval ENGINE=mlx              # 统一入口：自动定位/安装运行时并跑 MLX 基准
task eval ENGINE=mlx MLX_MODEL=mlx-community/Qwen2.5-0.5B-Instruct-4bit
task eval ENGINE=mlx MLX_DEVICE=cpu    # MLX CPU 参考构建
```

统一入口默认模型是参考锁定的 `mlx-community/Qwen2.5-0.5B-Instruct-4bit`，模型缓存优先、缺失时按锁定提交下载；`REVISION=<commit>` 指定其他提交，未锁定提交的仓库在开启拉取时会拒绝自动下载。`MLX_LIB` 可覆盖库路径，`MLX_MODEL` 接受 HF 仓库 ID 或本地模型目录，输出预填充、解码、首 token 与内存数据，默认写入统一自描述路径 `eval/perf/<model>.<hardware>-mlx-<version>-<threads>t.json`（`MLX_OUT=`/`OUT=` 覆盖），使用 `tingly-infer/bench-mlx-v1` 与共享 `artifact.Fingerprint`（模型仓库/revision/家族/量化、MLX 引擎版本、配置、CPU/内存/GPU/OS 版本与 loadavg）；`task bench:mlx` 保留为兼容别名，`task eval:report` 可直接读取该文件并展示 MLX 基准表。已对齐 qwen2、llama、qwen3 三个家族；Metal、批处理、滑动窗口与 MoE/gemma3 尚未覆盖。参见 [MLX 接入](.design/mlx.md)、[Go 图构建](.design/mlx.md#go-图构建mlxgo2026-12-15)与[运行时库供给](.design/mlx.md#运行时库供给mlxfetch2026-12-15)。

## Task 构建与启动

[通过 TB 同时提供 OpenAI 和 Anthropic](NATIVE.md#一键启动) · [缓存用量口径](.design/gateway-usage.md)

从本仓库根目录执行。需要 Go 1.27 和 Task v3（已验证 3.45.5）。

```sh
task --list
task tb:start                       # 原生 TB 双协议，默认使用 .local/qwen.gguf，需先准备模型
task example:qwen:fetch             # 可选，下载约 645 MiB 的 Q8_0 权重
task example:qwen                   # CPU 单轮问答，执行后退出
task llama:fetch                    # 按本机配置安装到 lib/b13368/
task llama:check                    # 无需模型，检查库和目标设备
task build                          # 本机默认配置
task start                          # 构建并启动，默认 127.0.0.1:18191
```

| 平台 | 默认构建 | 其他构建 |
|---|---|---|
| Windows | `task win` 或 `task win:cpu` | `task win:amd`、`task win:cuda` |
| macOS | `task mac` 或 `task mac:metal` | `task mac:cpu` |
| Linux | `task linux` 或 `task linux:cpu` | `task linux:amd`、`task linux:cuda` |

上述平台任务只构建。启动时用 TARGET 选择本机配置。模型路径按 MODEL、TINGLY_QWEN、.local/qwen.gguf 的顺序选择。LIB 可通过 YZMA_LIB 提供。

```sh
task llama:fetch TARGET=win:amd
task llama:check TARGET=win:amd
task start TARGET=win:amd MODEL=C:/models/qwen.gguf
# macOS 默认 Metal，在 Mac 上运行 task llama:fetch 后可直接 task start
task start TARGET=linux:cpu MODEL=/path/to/qwen.gguf -- -port 18192 -sessions 1
task build TARGET=mac:cpu CPU_ARCH=amd64
```

task start 自动发现 [lib/ 内的对应动态库](LLAMA.md#动态库安装)。CPU 未安装时使用 GoInfer，已安装时可用 LIB=none 强制使用 GoInfer。[Metal 自动规划](.design/metal.md)默认考虑统一内存与 KV 空间，其他 GPU 配置默认请求卸载全部层。AMD 指显卡，支持 HIP/ROCm 或能识别 Radeon/AMD 的 Vulkan 设备。找不到匹配设备时启动报错。更多说明见[平台设计](.design/execution.md#task-平台构建)和[示例](script/example/README.md)。

## 管理策略

[控制面与能力声明](.design/control.md) · [模型、队列与原生会话](.design/lifecycle.md)

独立服务示例参数为 `-sessions 1 -session-ttl 2m -max-output-tokens 256 -disable-tools`。
在支持会话的 GoInfer CPU 或 llama.cpp 模型上使用。GET /healthz 查看 capabilities、policy、sessions 和 queue。
Go 调用者可用 Runtime.Status() 和 Directory.Status()。TB 原生端支持环境变量
TINGLY_INFER_MAX_OUTPUT_TOKENS、TINGLY_INFER_DISABLE_TOOLS、TINGLY_INFER_DISABLE_THINKING。
TB 原生模式可按鉴权范围自动复用前缀，显式 KV 会话仍由调用方管理。
Go 调用方可用 [PrefixSlots 和 ChatOptions.Prefix](.design/prefix.md) 在指定范围内自动复用 KV。Scope 由调用方确定，SessionID 可选。默认关闭。

`-context-overflow`（YAML `spec.runtime.contextOverflow`）决定提示词加输出超过窗口时怎么做，默认 `error`：返回 400，`code` 为 `context_length_exceeded`，消息给出 prompt token、窗口和 max_tokens。设为 `truncate` 时从最旧的完整轮次开始删除，再按 Unicode 码点裁剪系统提示词，直到放得下；tool 调用与结果整轮保留，单条消息和图像/音频永不拆分，超额媒体直接报错。丢弃的 token 数在 `usage.truncated_tokens` 和 Prometheus 指标中，规则见[上下文溢出策略](.design/generation.md#上下文溢出策略)。

`-kv-offload-mib 512` 把因槽满或显存回收而淘汰的前缀和会话 KV 暂存在主机内存，命中时恢复，免去重算 prefill。可加 `-kv-offload-dir /绝对路径 -kv-offload-disk-mib 4096` 启用磁盘层，目录权限须为 0700。写盘在后台完成，不阻塞其他请求。`-kv-offload-host-limit-mib` 限制所有模型合计占用的主机内存，0 只统计。默认关闭，详见[分层 KV 卸载](.design/prefix.md#分层-kv-卸载)。

`-kv-type`（YAML `spec.runtime.kvType`，单模型 `spec.models[].kvType`，JSON `kv_type`）选择 llama.cpp 的 KV 缓存类型：`f16`（默认）、`q8_0` 或 `q4_0`，同时作用于 K 和 V。量化把 KV 内存降到约一半（q8_0）或三成（q4_0），但会改变 logits；小模型上 q4_0 可能明显降低输出质量，默认保持 f16。量化 V 缓存要求 flash attention，llama.cpp 会自动启用，后端不支持时加载失败并给出说明。仅 llama 后端可用，K/V 行宽须为 32 的倍数。估算与实测见[KV 量化](.design/resources.md#kv-量化)。

## 纯 Go 运行 Qwen2.5

从仓库根目录执行。使用官方 Qwen2.5-0.5B-Instruct Q8_0 GGUF（约 645 MiB）。
启动时校验文件哈希。GoInfer 直接加载权重，不写入 .giw 缓存。CPU 路径使用 Go 和汇编，
无需 llama.cpp、CGO 或外部推理服务。Linux amd64 已验证。

```sh
mkdir -p .local
task example:qwen:fetch
export TINGLY_QWEN="$PWD/.local/qwen.gguf"
CGO_ENABLED=0 go test -count=1 ./...
CGO_ENABLED=0 go build -o tingly-infer ./cmd/tingly-infer
./tingly-infer -model "$TINGLY_QWEN"
```

另开终端验证多轮对话与流式用量。去掉 stream_options 并设置 stream=false 可获得普通 JSON。

```sh
curl -fsS http://127.0.0.1:18191/v1/models
curl -fsSN http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen2.5-0.5b-instruct",
    "messages":[
      {"role":"system","content":"你是助手。"},
      {"role":"user","content":"我的名字是小明。"},
      {"role":"assistant","content":"你好，小明。"},
      {"role":"user","content":"我的名字是什么？只回答名字。"}
    ],
    "max_tokens":12,"stream":true,"stream_options":{"include_usage":true}
  }'
```

每次传入完整对话，可选一条开头的 system（developer 视为 system）。普通对话由 user 和 assistant 交替，末条为 user。
content 可以是字符串或 text 片段数组，另支持 user 消息的图像与音频片段（见上文）；其他片段返回 400。默认贪心解码，可设置 temperature（0–2）、
top_p（0–1，0 关闭）和 seed。max_tokens 与 max_completion_tokens 二选一。都省略时输出到窗口用尽为止，最多 4096 tokens（`-default-max-tokens`
或 YAML `spec.runtime.defaultMaxTokens` 可改，同时受 `-max-output-tokens` 约束），用满时 finish_reason 为 length。
显式值超出窗口或策略上限返回 400；提示词与输出合计超窗按 `-context-overflow` 返回 `context_length_exceeded` 或裁剪。模板、历史和输出预算合计最多 2048 tokens，HTTP 请求体上限 32 KiB。默认每个模型同一时刻执行一个 Qwen 请求，繁忙返回 429。
工具接口见下节。跨请求 KV 复用默认关闭。未知字段返回 400，错误对象的 param 指出字段，code 为 unsupported_parameter。

### OpenAI 参数

完整的支持表见[参数审计](.design/generation.md#openai-参数审计)。常用控制：

| 参数 | 行为 |
|---|---|
| stop | 字符串或最多 4 个字符串。可见正文在首个匹配处截断，匹配文本不返回，finish_reason 为 stop。流式输出暂存可能构成匹配的后缀，跨片段匹配也不会漏出前几个字节 |
| seed | 省略时每个请求随机取种子；给定 seed 与相同参数可复现 temperature>0 的采样 |
| response_format | text、json_object（任意 JSON 对象）或 json_schema（GoInfer JSON Schema 子集，无法编译时 400）。语法约束逐 token 屏蔽非法输出，文档完整即结束。不能与 tools 或 enable_thinking 同用；length 截断时 JSON 可能不完整 |
| logprobs、top_logprobs | 仅 llama.cpp 后端、非流式、无工具和思考时可用，top_logprobs 最多 20。stop 截断后的 token 不返回 |
| presence_penalty、frequency_penalty、logit_bias | 范围分别为 [-2,2] 和 [-100,100]，logit_bias 的键是模型词表 ID |
| stream_options.include_usage | 结束帧之后追加一帧 choices 为空的用量，再发 [DONE] |
| n | 仅接受 1 |
| user | 接受并忽略，不作为身份，也不参与缓存隔离 |

```sh
curl -fsS http://127.0.0.1:18191/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen2.5-0.5b-instruct","max_tokens":60,
  "messages":[{"role":"user","content":"Name the capital of France as JSON."}],
  "response_format":{"type":"json_schema","json_schema":{"name":"capital","strict":true,"schema":{
    "type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}}'
```

`GET /v1/models/{id}` 返回单个模型。`/v1/completions`、`/v1/embeddings`、`/v1/rerank`、`/v1/images/*` 和 `/v1/batches` 只在对应模型或入口存在时注册，其余路由返回 JSON 404。

### 旧补全与重排

OpenAI 已弃用 `POST /v1/completions`，Infer 仅为客户端兼容保留。提示按原文编码，
**不套用聊天模板**，所以 base 与 instruct 模型都可用；只有 `n=1`，没有
`suffix`/`best_of`。省略 `max_tokens` 为 16、省略 `temperature` 为 1（旧 OpenAI
默认，不同于聊天路由）。`echo` 把提示拼在生成文本前，`logprobs` 是 0–5 的旧整数形状，
不能与 `stream` 或 `echo` 同用。提示可以是字符串或至多 64 条的数组。

```sh
curl -fsS http://127.0.0.1:18191/v1/completions -H 'Content-Type: application/json' -d '{
  "model":"smollm2-135m","prompt":"The capital of France is","max_tokens":8,"echo":true}'
```

`POST /v1/rerank` 用嵌入模型给文档打分：query 与文档分别编码，按余弦相似度排序，
返回 `results[{index, relevance_score}]`，支持 `top_n` 与 `return_documents`。
它是**嵌入重排，不是 cross-encoder**，质量与专用 reranker 不同；文档按嵌入批次
上限分块，并与 `/v1/embeddings` 共享准入、隔离、指标与追踪。

```sh
curl -fsS http://127.0.0.1:18191/v1/rerank -H 'Content-Type: application/json' -d '{
  "model":"bge-small","query":"A man is playing a guitar",
  "documents":["A person performs music on a guitar","The stock market fell sharply on Tuesday"]}'
```

Go 调用方可直接使用 OpenCPU 和 CPU.Chat。回调收到完整 UTF-8 文本片段，返回错误可中止生成。
传 nil 回调只读取最终 Result。请求结束后再关闭模型。基准测试在 Infer 仓库根目录执行，
需设置 TINGLY_QWEN，排除权重加载，吞吐包含预填充。

```sh
CGO_ENABLED=0 go test -run '^$' -bench CPUChat -benchtime=3x ./internal/runtime
```

## 工具调用和流式响应

GoInfer 后端使用 `POST /v1/chat/completions`。Infer 只生成结构化调用，
调用方负责权限检查、执行、超时和结果回传。TinyStories不支持工具。
下例在已启动、配置了鉴权的 Qwen2.5 工作进程上运行，测试不访问天气服务。

```sh
curl -N http://127.0.0.1:18191/v1/chat/completions \
  -H "Authorization: Bearer $TINGLY_INFER_API_KEY" \
  -H 'Content-Type: application/json' -d '{
    "model":"qwen2.5-0.5b-instruct",
    "messages":[{"role":"user","content":"Call get_weather with city Paris. Use the tool."}],
    "tools":[{"type":"function","function":{
      "name":"get_weather","description":"Get current weather in a city.",
      "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
    }}],
    "tool_choice":"required","max_tokens":80,
    "stream":true,"stream_options":{"include_usage":true}
  }'
```

普通响应请删除 stream_options 并将 stream 设为 false。纯调用的 message.content 为 null，
message.tool_calls 的 function.arguments 为 JSON 字符串。下一轮保留原 tools 和 messages，
追加完整的 assistant 消息及每个调用对应的工具结果，把 tool_choice 切换为 auto。
下面的 ID 必须替换为本轮响应里的实际 ID。

```json
[
  {"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"call_example","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
  {"role":"tool","tool_call_id":"call_example","content":"Paris: 25 degrees Celsius."}
]
```

- tool_choice 默认 auto，允许文本或函数调用。none 仅适用于无工具历史的请求。
  required 或 `{"type":"function","function":{"name":"get_weather"}}` 将生成限制为一次调用，
  需要关闭 enable_thinking。强制模式不支持的语法或配置会返回 400。
- 最多 64 个不同名的 function，名称限 1–64 个英文字母、数字、下划线或连字符。
  参数必须是 JSON 对象。默认检查名称和参数形状，调用方仍须验证业务字段。
  function.strict 为 true 时使用 GoInfer JSON Schema 子集校验最终参数，
  仅支持闭合对象等可编译约束。声明无法编译时拒绝请求。
- 小模型（如 Qwen2.5-0.5B 走 GoInfer 提示解析的 auto 路径）偶尔会把 schema 关键词
  （`required`、`type`）或其他工具的字段写进 arguments。非严格调用返回前，若参数 schema
  在某层声明 `additionalProperties:false`，运行时会递归删除该层未声明的键（含已声明对象
  属性与数组元素）；没有额外键时参数字节不变，`additionalProperties` 为 true、省略或为
  schema 时原样保留，缺少的 required 字段或类型错误不会被补造。`strict:true` 仍是校验并拒绝，
  不会重写参数。选择在解析期确定性裁剪而不是追加提示词，避免扰动 0.5B 的输出轨迹。
- Infer 不执行工具，也不在运行时对重复调用去重（同一调用在重试或状态变化后可能合法）。
  调用方应限制轮数并用规范化后的工具名与参数检测重复调用；`script/agent` 在重复时提醒一次，
  再次重复即停止。给出 llama.cpp 动态库时，带调用标记的模板（如 Qwen2.5 ChatML）
  auto 使用惰性 GBNF、required 使用完整 GBNF，参数形状由语法保证，但需要额外动态库、
  解码更慢，且不保证选对工具或参数值。
- 多个调用按 index 区分。parallel_tool_calls 为 false 时拒绝第二个调用。
  同一对话的调用 ID 不能重复。每个调用都要有一个对应结果，允许乱序回传。
- 首个解码 token 到达时发送角色帧。普通文本持续发送，可能构成标签的后缀暂存。
  ChatML 每个调用闭合并校验后发送名称和参数两个 delta。Inkling 通道与裸 JSON
  在回复结束时解析。按 index 拼接 arguments，使用首片的 id 和 name。
  收到 finish_reason=tool_calls 和正常终止标记后再执行。请求用量时，最后一条 JSON
  事件的 choices 为空，随后是 [DONE]。length、错误事件或断流均不应触发执行。
- Go 调用方使用 ChatOptions.Tools、ToolChoice、OnToolCall 和 Result.ToolCalls。
  文本回调只接收可见正文。回调返回错误会停止本次生成。Message 已扩展，Go 代码请用具名字段。

### 通过 Box 使用 Anthropic Messages

Infer 提供 OpenAI Chat 报文。Box 复用已有的请求转换和 SSE 转换，同一工作进程服务两种客户端。
按下文的 infer connect 注册后，在 Box 启动前为同一个提供商再建一条 Anthropic 规则。
以下命令沿用接入示例的 cfg、端口和模型。已有同名规则时跳过。

```sh
"$cfg/tingly-box" --config-dir "$cfg" rule add --scenario anthropic \
  --request-model local-chat --provider tingly-infer-18191 --model qwen2.5-0.5b-instruct
```

客户端向 Box 的 `/tingly/anthropic/v1/messages` 发送 tools 和 input_schema，
通过 tool_use / input_json_delta 读取调用，将 tool_result 放入下一条 user 消息。
OpenAI 客户端使用 `/tingly/openai/v1/chat/completions`。两者都用 Box 模型令牌，
不向终端客户端分发工作进程密钥。联调时在 Infer 仓库根目录执行下列命令，端口为 Box 服务端口。
仅指定隔离的测试网关，令牌由环境变量传入。缺少权重变量时测试会跳过对应模型。

```sh
CGO_ENABLED=0 go test -count=1 -run '^TestToolCheckpoint$' -v ./internal/runtime
# 预先设置 TINGLY_TOOL_BOX_TOKEN 为临时 Box 的模型令牌
TINGLY_TOOL_BOX_PORT=18477 CGO_ENABLED=0 go test -count=1 -run '^TestBoxToolBridge$' -v .
```

## 智能体演示（agent:qwen）

[script/agent](script/agent/README.md) 在进程内加载 Qwen2.5-0.5B Q8_0，声明 `calculator`、`clock`、`weather`、`note`
四个本地工具，用运行时已有的工具调用路径完成“算数 → 查时间 → 总结”的循环。整个过程不需要外部服务，工具结果是纯文本，
默认走 GoInfer CPU。默认提示要求至少两次调用。

```sh
task example:qwen:fetch          # 首次准备 .local/qwen.gguf
task agent:qwen
task agent:qwen -- -quiet        # 纯文本记录
task agent:qwen MAX_STEPS=3 SEED=42
task agent:qwen DRY_RUN=1        # 只打印配置
task agent:qwen -- -list-tools   # 工具名、说明与 JSON Schema
```

预期先看到 `→ calculator {"expression":"23*17"}` / `← 391`，再看到 `→ clock {"timezone":"Asia/Shanghai"}`
和带时区的时间，随后模型给出最终中文回答；每步打印耗时与 token 数，结尾汇总步数、调用数和 token。
GoInfer 的 auto 模式不做语法约束，0.5B 仍可能把 schema 里的 `required` 等额外字段写进 arguments；
运行时会在非严格调用返回前按 `additionalProperties:false` 删除这些未声明键，所以工具和记录里看到的是干净参数。
同一调用重复出现时会提醒一次，仍然重复则停止并说明原因。`LIB` 给出 llama.cpp 目录时改用 `Backend="llama"`，
参数由语法约束，但更慢且不保证选对工具；`tool_choice=required` 可用于观察语法约束。

`weather` 返回的是**模拟数据**：按城市和日期稳定生成，以 `[mock]` 开头并明确说明不是真实预报，不要把它当作天气服务使用。
`calculator` 只解析数字、`+ - * / % ^`、括号和空白，不经过 shell。更多参数与测试方法见[脚本说明](script/agent/README.md)。

## 纯 Go 运行 Qwen3

从仓库根目录执行。使用 [Qwen3-0.6B 官方 GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)。
文件名可更改，SHA-256 和模型 ID 在 internal/model/catalog.go 中绑定。仅从可信来源加载，运行期间请勿替换文件。

```sh
mkdir -p .local
export TINGLY_QWEN3="$PWD/.local/qwen3.gguf"
task fetch REPO=Qwen/Qwen3-0.6B-GGUF FILE=Qwen3-0.6B-Q8_0.gguf DEST="$TINGLY_QWEN3"
CGO_ENABLED=0 go test -count=1 -run TestQwen3Checkpoint -v ./internal/runtime
CGO_ENABLED=0 go run ./cmd/tingly-infer -model "$TINGLY_QWEN3"
```

请求使用模型 ID `qwen3-0.6b`。默认关闭思考，可按请求启用。只返回最终答案。
生成预算与用量包括模型的思考 token。若预算在思考时耗尽，响应可能为空并标记
`finish_reason=length`，此时可增大 max_tokens 或关闭思考。Qwen2.5 不接受开启思考。

```sh
curl -fsSN http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","enable_thinking":true,"max_tokens":256,
       "messages":[{"role":"user","content":"只回答数字：1+1等于几？"}],
       "stream":true,"stream_options":{"include_usage":true}}'
```

## Qwen3.5 文本模型

使用 [Unsloth 的 Qwen3.5-0.8B Q8_0](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) 社区量化文件，接口 ID 为 `qwen3.5-0.8b`。仅支持文字，使用与 Qwen3 相同的思考开关。以下命令在 Infer 仓库根目录执行。

```sh
mkdir -p .local
export TINGLY_QWEN35="$PWD/.local/qwen35.gguf"
task fetch REPO=unsloth/Qwen3.5-0.8B-GGUF FILE=Qwen3.5-0.8B-Q8_0.gguf DEST="$TINGLY_QWEN35"
CGO_ENABLED=0 go test -count=1 -run TestQwen35Checkpoint -v ./internal/runtime
CGO_ENABLED=0 go run ./cmd/tingly-infer -model "$TINGLY_QWEN35"
```

## Inkling 2 Mini 文本实验

本例使用 [Unsloth 社区量化](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) 的
UD-IQ2_XXS 单文件（8,486,237,632 字节）。在 Infer 仓库根目录执行，先确认磁盘和内存余量。
使用严格模式时 SHA-256 必须匹配 internal/model/catalog.go。运行时不得原地覆盖映射文件。

```sh
mkdir -p .local/inkling
export TINGLY_INKLING="$PWD/.local/inkling/ink.gguf"
task fetch REPO=unsloth/Inkling-2-Mini-GGUF FILE=Inkling-2-Mini-UD-IQ2_XXS.gguf \
  DEST="$TINGLY_INKLING" SHA256=2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544 MAX_BYTES=8486237632
CGO_ENABLED=0 go test -count=1 -timeout 15m -run '^TestInklingCheckpoint$' -v ./internal/runtime
CGO_ENABLED=0 go build -o tingly-infer ./cmd/tingly-infer
./tingly-infer -timeout 15m -model "$TINGLY_INKLING"
```

建议单独启动，避免与其他权重争用内存。使用 `inkling-2-mini-iq2-xxs`，
输入模板和生成合计最多 512 tokens，要求 `-parallel 1 -sessions 0`，不支持批处理、
开启思考、图像或音频。预填文本回答通道以减少短生成预算下的空响应。
首次加载可能需要几分钟，-timeout 仅约束请求。短算术样本验证加载、文本回调和停止，
请勿据此推断低比特模型的任务质量。

## 量化和设备选择

在 Infer 仓库根目录运行。默认构建仅链接 CPU。显式选择设备，未编入后端、加载后未驻留或
设备窗口不足时拒绝启动。`-list-backends` 列出已编译的实现，设备可用性要通过实际加载确认。
`/healthz` 的每个模型都包含 backend、resident 和 quant。resident 表示 GPU 解码器已驻留，
CPU 返回 false。以下选项适用于 GoInfer 的单文件和目录模式。

| -quant | 用途 |
| --- | --- |
| auto | CPU 上的 Qwen 用 w8a8，GPU 上的 Qwen 用 w4a8，Inkling 保留原始专家布局 |
| w8a8 | INT8 权重和激活，CPU 默认精度。Metal 不接受该选项 |
| w4a8 | 4 位投影权重，CPU 使用 W4A8 算子，保留 8 位嵌入与输出表 |
| w4a8-head4 | 嵌入与输出表也用 4 位，可能降低罕见词准确率 |

这些选项控制加载时的布局。磁盘上的 GGUF 摘要和模型 ID 不变。
GPU 使用各自的设备内核，quant 表示加载配置，不保证每个算子均使用同种精度。
Inkling 仅接受 auto 或 w4a8，状态中显示 w4a8-native-experts，目前仅支持 CPU。

```sh
# Linux NVIDIA 主机，需要可用的驱动与 libcuda.so.1
CGO_ENABLED=0 go build -tags cuda -o tingly-infer ./cmd/tingly-infer
./tingly-infer -list-backends
# 在 Apple Silicon Mac 上改用下列构建
CGO_ENABLED=0 go build -tags metal -o tingly-infer ./cmd/tingly-infer
```

GPU 限制为单模型单执行槽，不开启 CPU 批处理和跨请求会话，可设置等待队列。
设置好上文的 TINGLY_QWEN 后，在目标设备选择 cuda 或 metal 进行验收。
测试会检查实际后端、驻留与中文回答。对比时使用相同的 w4a8，保持模型和输入相同。

```sh
export TINGLY_GPU=cuda
CGO_ENABLED=0 go test -count=1 -tags "$TINGLY_GPU" -run '^TestDeviceCheckpoint$' -v ./internal/runtime
CGO_ENABLED=0 go test -tags "$TINGLY_GPU" -run '^$' -bench '^BenchmarkGPU$' -benchtime=10x ./internal/runtime
CGO_ENABLED=0 go test -run '^TestQuantProfiles$' -bench '^BenchmarkQuant$' -benchtime=10x ./internal/runtime
```

## 使用 Box CLI 接入

以下命令假设同级的 ../tingly-box 已检出 experiment/tingly-infer 分支。
下面以 CPU 为例，CUDA 或 Metal 时将两处 cpu 同时改成对应后端。
只向受信任的本机进程提供密钥。示例使用临时配置，密钥会作为提供商凭证保存在该配置中。

```sh
cfg=$(mktemp -d)
go build -C ../tingly-box -o "$cfg/tingly-box" ./cli/tingly-box
(CGO_ENABLED=0 go build -o tingly-infer ./cmd/tingly-infer)
export TINGLY_INFER_API_KEY="$(openssl rand -hex 32)"
./tingly-infer -model "$TINGLY_QWEN" -backend cpu -quant w4a8 -queue 2 &
worker=$!
# 等待 serving 启动日志后执行
"$cfg/tingly-box" --config-dir "$cfg" infer connect --model qwen2.5-0.5b-instruct --alias local-chat --backend cpu --quant w4a8
unset TINGLY_INFER_API_KEY
"$cfg/tingly-box" --config-dir "$cfg" start --no-daemon --browser=false --host 127.0.0.1
# 结束 Box 后关闭工作进程
kill -TERM "$worker"
```

`infer connect` 只连接 127.0.0.1，默认端口 18191，可用 --port 指定。
它要求未鉴权访问返回 401，再核对模型、可选后端和量化约束，并执行一次单 token 生成。
成功后创建或复用 tingly-infer-端口号 提供商，添加 OpenAI 规则。相同配置可重复执行，
冲突时不会覆盖原绑定。后端和量化约束只在注册时检查，更换工作进程后应再次验证。
持久使用时指定自己的配置目录，在启动 Box 前注册。工作进程需要单独管理。
客户端用 Box 模型令牌调用 `/tingly/openai/v1/chat/completions`，模型填写 `local-chat`。

## 同时提供多个模型

将需要的权重放入 .local 目录。从 Infer 仓库根目录启动独立二进制，便于向服务进程发送信号。
目录模式与 -model、-lib 互斥。仅加载目录顶层的 .gguf 普通文件，忽略其他扩展名。
请使用单独的可信目录，避免在扫描和加载过程中修改文件。支持的模型如下。

| 权重 | 接口模型 ID | 思考模式 |
| --- | --- | --- |
| Qwen2.5-0.5B-Instruct Q8_0 | qwen2.5-0.5b-instruct | 关闭 |
| Qwen3-0.6B Q8_0 | qwen3-0.6b | 默认关闭，可逐请求开启 |
| Qwen3.5-0.8B Q8_0 | qwen3.5-0.8b | 默认关闭，可逐请求开启 |
| Inkling 2 Mini UD-IQ2_XXS | inkling-2-mini-iq2-xxs | 固定文本回答，单并发，禁用会话 |

```sh
CGO_ENABLED=0 go build -o tingly-infer ./cmd/tingly-infer
./tingly-infer -model-dir "$PWD/.local" &
worker=$!
```

等待启动日志出现后执行 `curl -fsS http://127.0.0.1:18191/v1/models`。
按返回的 ID 发送请求。默认每个模型可同时处理一个请求，超过该模型的并发限制返回 429。
所有已加载的权重都驻留在内存中。

Unix 上可在同一终端执行 `kill -HUP "$worker"` 重新扫描目录。先将下载完成的文件从
.part 改名为 .gguf，或把待移除的 .gguf 改名为 .disabled。收到成功日志后再进行下一次修改。
空目录、重复模型、符号链接、无效元数据和加载错误都会拒绝本次变更，旧服务继续工作。
已移除模型的新请求返回 404，进行中的请求可继续完成。其他系统可重启服务，
或在 Go 中使用 OpenDirectory 和 Directory.Reload。结束进程用 `kill -TERM "$worker"`。

双模型集成测试会在临时目录中创建硬链接，跨文件系统时复制文件，最多需要约 1.3 GiB 临时空间。

```sh
export TINGLY_QWEN="$PWD/.local/qwen.gguf" TINGLY_QWEN3="$PWD/.local/qwen3.gguf"
CGO_ENABLED=0 go test -count=1 -v -run '^TestDirectoryCheckpoints$' ./internal/runtime
```

## 接入 Tingly Box

服务仅监听回环地址，默认未启用鉴权，适用于可信本机环境。网关不会自动启动该进程。
在同一网络命名空间内添加 OpenAI 兼容提供商，API Base 填
`http://127.0.0.1:18191/v1`，模型填 `qwen2.5-0.5b-instruct`，若客户端要求密钥可填
占位符 `local`。在仓库根目录运行以下测试验证 Box 客户端对普通与流式响应的解析。
需要已在默认端口提供纯 Go Qwen2.5 模型。

```sh
TINGLY_INFER_LIVE=1 go test -C ../tingly-box -count=1 -run '^TestTinglyInferChat$' ./internal/client
```

## llama.cpp 后端

通过自持 `llama` 包动态加载 llama.cpp b13368，默认 CPU，已验证 Qwen、SmolLM2 和 Inkling 的特定权重，详见 [模型与 GPU 配置](LLAMA.md)。关闭默认服务后，在 Infer 仓库根目录执行。
动态库具有本机代码执行权限，仅从可信来源获取，核对哈希后在私有目录解压。

```sh
# Linux x64 示例
task llama:fetch TARGET=linux:cpu
task llama:check TARGET=linux:cpu
export YZMA_LIB="$PWD/lib/b13368/linux-amd64-cpu" TINGLY_QWEN="$PWD/.local/qwen.gguf"
CGO_ENABLED=0 go test -count=1 -run "TestQwen|TestLlama" ./internal/runtime
CGO_ENABLED=0 go run ./cmd/tingly-infer -backend llama -lib "$YZMA_LIB" -model "$TINGLY_QWEN"
```

llama 支持多轮、流式、工具和 -model-dir。使用 GGUF 原始量化，默认每次创建独立上下文，显式会话可复用 KV，见 [.design](.design/resources.md)。普通 CPU 构建可通过 -offload-layers 开启 GPU 卸载。

### llama.cpp 绑定（自持 `llama` 包）

自持的公共 [llama 包](llama/doc.go) 是唯一的 llama.cpp 绑定：用 purego 加载 libllama，因此 `CGO_ENABLED=0` 不变。它覆盖模型加载、分词、分块预填充与逐步解码、logits、采样交接、取消、会话/前缀 KV 序列操作、分层 KV 卸载、动态批处理、流式与原生 grammar（工具调用）、池化嵌入（含 encoder-only 模型与批次切分）、模型级与请求级 LoRA（含 digest/元数据校验和前缀缓存变体键）、mtmd 图像/音频（投影加载、bitmap/音频分块、检查点模板标记）以及 llama.cpp 的模板渲染。

```sh
# 命令行：-lib 指向可信的 llama.cpp 目录
go run ./cmd/tingly-infer -backend llama -lib "$YZMA_LIB" -model "$TINGLY_QWEN"
```

`-llama-binding` 与 YAML `spec.runtime.llamaBinding` 已删除；旧配置会以 `removed: the self-owned llama binding is the only implementation` 失败。`YZMA_LIB` 只是沿用至今的目录环境变量名，不再引入 yzma 代码；也可以用 `-lib` 或 YAML `spec.runtime.library` 显式指定。

媒体（mmproj）、LoRA（模型级和请求级）、嵌入（包括声明 pooling 的聊天模型）与分层 KV 卸载全部走这条路径。KV 卸载使用指纹、隔离键、主机/磁盘预算、LRU 与指标；序列状态经 `Context.StateSeqGetData`/`StateSeqSetData` 读写，恢复失败退回预填充并计数，不会报错。llama.cpp 内建模板（`-llama-template` 或 GGUF 声明的内置名）通过 `llama_chat_apply_template` 渲染。媒体请求总是重算预填充并绕过前缀缓存；LoRA 请求使用私有 KV 上下文，缓存键仍带适配器与 scale 变体。

GPU 卸载与设备选择使用已解析的运行时选项：自动选卡、`-devices`、`-split`、`-split-mode`、`-offload-layers`、`-device-mib` 与自动 Metal 规划都会传入模型参数。绑定按名称把设备映射到自己的 `ggml_backend_dev_t` 列表，排除 RPC 设备，单卡不切分，多卡使用 layer/row/tensor 切分（`split_mode` 1/2/3）并把比例数组补齐到 `llama_max_devices()`；设备不可用时在加载前报 `... found no GPU device ...` 或 `... no matching local llama GPU ...`。`-offload-layers 0` 走纯 CPU 路径（无设备列表、无张量切分、关闭 KQV/算子卸载）。`-kv-placement host` 在有卸载时只关闭 KQV 卸载（KV 缓存留在主机），层权重照常上卡。

> **未验证风险：** GPU 卸载尚未在真机验收。CPU 主机只能验证设备枚举与无 GPU 时的明确失败；请在目标机器上运行并记录设备名/后端、加载日志、实际驻留与输出：
>
> ```sh
> export YZMA_LIB=/path/to/b13368/<platform>-<arch>-cuda   # 或 metal
> export TINGLY_QWEN=/path/to/model.gguf
> go run ./cmd/tingly-infer -backend llama -lib "$YZMA_LIB" -list-devices
> go run ./cmd/tingly-infer -backend llama -lib "$YZMA_LIB" -model "$TINGLY_QWEN" \
>   -offload-layers -1 -devices CUDA0 -context 512 -parallel 1
> # CPU 回归：同一命令改用 -offload-layers 0
> YZMA_LIB="$YZMA_LIB" TINGLY_QWEN="$TINGLY_QWEN" task parity
> YZMA_LIB="$YZMA_LIB" go test -run 'TestDevicesSurface|TestOwnDeviceEnumerationLive' ./llama ./internal/backend/llamacpp
> ```
>
> 多卡时对 layer 与 row 各跑一次。

绑定没有开关，因此热重载不会因为"绑定变化"替换模型；其余运行时字段仍按原有规则生效。对拍门禁现在是"自持绑定 vs 已提交基线"（`task parity`），重录用 `task parity:record`，详见[后端基线](.design/parity.md)。退役记录与剩余风险见 [yzma 退役记录](.design/yzma-retirement.md)。

TinyStories 仅支持单条 user 消息、贪心解码、非流式请求。
TinyStories 使用模型名 stories260K，最大总预算为 512 tokens，支持两个并发请求。

## 纯 Go 验证模型 · TinyStories

默认构建用标准库在 CPU 上运行
[karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K)
中的 stories260K。适合验证英文故事续写和网关协议。它没有经过指令微调。

从仓库根目录启动，两个示例使用同一端口，请分别运行。

需要 Go 1.27。两份文件合计约 1 MiB，首次下载后可离线运行。
加载时校验 SHA-256，仅接受下列配套文件。使用或分发模型前请查阅上游许可。

```sh
task fetch REPO=karpathy/tinyllamas FILE=stories260K/stories260K.bin DEST=stories260K.bin
task fetch REPO=karpathy/tinyllamas FILE=stories260K/tok512.bin DEST=tok512.bin
TINGLY_INFER_ASSETS="$PWD" go test ./...
TINGLY_INFER_ASSETS="$PWD" go test -bench=Stories -benchmem ./internal/backend/stories
go run ./cmd/tingly-infer
```

另开终端验证模型发现与生成。

```sh
curl -fsS http://127.0.0.1:18191/v1/models
curl -fsS http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"stories260K","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":48}'
```

续写应以 `, there was a little girl named Lily.` 开始，输入 5 个 token，输出 48 个。
不设置 TINGLY_INFER_ASSETS 时，测试会跳过需要真实权重的用例。

## 调度与容量

独立 CPU 服务与目录模式都接受下列选项。示例命令在 Infer 仓库根目录运行。

```sh
./tingly-infer -model .local/qwen.gguf -parallel 2 -queue 4 -queue-timeout 10s -context 4096
curl -fsS http://127.0.0.1:18191/healthz
```

- `-parallel` 每个模型 1–4 个并发请求，默认 1。不同模型各有独立容量。
- `-queue` 每模型最多等待 0–128 个请求，默认 0。队列满或等待超时返回 429 和 Retry-After。
  默认等待 10 秒，最长 1 分钟。客户端取消会释放等待位置。
- `-context` 包含模板的上下文预算，默认 2048。每个模型最多预留 8192 个 token 位置。
  这是逻辑准入上限，不能替代操作系统内存限制。部署前可先用 [`plan`](#容量规划plan) 估算权重、KV 与工作区。
- `-batch` 显式合并同模型并发请求的解码步骤，需要至少两个执行位置。GoInfer 独立预填充，llama.cpp 支持分块预填充与生成合批，显式会话单独执行。
  遇到不支持的架构会拒绝加载。小模型默认关闭，先实测再启用。
- `-batch-tokens` 限制 llama 合批每步解码的 token 数，取值 parallel..2048，默认 256。较小的值缩短短请求首段延迟，同时降低吞吐。
  Go 调用方可设置 ChatOptions.Priority 让请求优先排队和预填充，队列满时挤出排在末尾的低优先级请求，见[批内优先级与取消](.design/resources.md#批内优先级与取消)。

/healthz 返回每个模型当前执行数、等待数、并发及队列上限、上下文、批处理状态，以及 admission 中的拒绝、挤出和超时计数，
不执行生成。执行端到端测试需在仓库根目录设置 TINGLY_INFER_LIVE=1，
并在隔离环境以 TINGLY_INFER_API_KEY=local 启动默认端口的 Qwen2.5 服务。
可选 TINGLY_TEST_BACKEND 和 TINGLY_TEST_QUANT 检查实际加载配置。

```sh
TINGLY_INFER_LIVE=1 go test -C ../tingly-box -count=1 -run '^TestLocalInferenceGateway$' ./internal/servertest
```

## 会话缓存和鉴权

对接网关前，建议在工作进程的环境中配置 `TINGLY_INFER_API_KEY`，并在 Box 的提供商密钥中使用同一值。
设置后所有路由要求匹配的 Bearer 凭证。空值拒绝启动。公开的本机示例默认未设置该变量。
网关联调测试使用临时配置和占位符 local，隔离测试进程必须使用相同值。

```sh
./tingly-infer -model .local/qwen.gguf -sessions 2 -parallel 2 -queue 4
```

客户端首次请求加 `X-Tingly-Infer-Session: new`，保存响应同名头中的随机句柄。
后续请求携带该句柄、相同授权凭证和完整历史。仅重用相同 token 前缀。
缓存命中数见 `usage.prompt_tokens_details.cached_tokens`，流式请求需开启 include_usage。
无会话头时不使用缓存。句柄属于敏感凭证，不要记录或跨用户共享。网关转发此头并非默认能力。

每个模型最多保留 -sessions 指定数量的会话，含正在执行的会话。
容量不足时淘汰最久未使用的空闲项，全部在用或同一会话并发访问返回 429。
空闲达到 -session-ttl（默认五分钟）、模型卸载或生成失败后缓存失效。收到 409 时使用 new 重试。
模型限制为 `(parallel + sessions + 前缀槽 [+ 合批且挂适配器时的 parallel]) × context ≤ 8192`。仅在可信本机按需开启。

网关代多个终端用户访问同一 worker 时，用 `-trust-identity` 启动（要求已设置 `TINGLY_INFER_API_KEY`），
并在请求中携带 `X-Tingly-Infer-Tenant`、`X-Tingly-Infer-User`，可选 `X-Tingly-Infer-User-Session`。
会话句柄随后只对同一凭据和同一身份有效，其他用户使用返回 409。未开启时携带这些头返回 400。
详见[协议与身份](.design/gateway-usage.md#终端身份)。

### 手动配置 Box 路由

以下示例会在当前 Box 配置中增加提供商和规则。只在独立测试配置中使用示例占位密钥，
生产凭证请通过受保护的配置界面填写。使用已存在的提供商时，跳过第一条命令。
路由示例指向默认端口的 Qwen2.5。模型切换后请相应更新绑定。

```sh
tingly-box provider add tingly-infer http://127.0.0.1:18191/v1 local openai
tingly-box rule add --scenario openai --request-model local-chat --provider tingly-infer --model qwen2.5-0.5b-instruct
```

客户端向 Box 的 `/tingly/openai/v1/chat/completions` 发送请求，选择 `local-chat`，
使用 Box 模型令牌。网关使用提供商凭证访问推理工作进程，两种令牌用途不同。
`TestLocalInferenceGateway` 在临时配置里建立同样的规则，并验证错误令牌、普通响应、SSE 和用量。
未配置模型的 404、过载的 429 和超时均应由调用方处理。

### 请求超时

`-timeout` 控制队列与生成的总时限，默认 3m，可取 1s 到 1h。
超时发生在流式输出前会返回 HTTP 504，已开始的 SSE 返回错误事件。
调整耗时较长的模型时，请同步设置网关和应用侧超时。

### Inkling 工具调用实验

使用上文的 TINGLY_INKLING 权重运行
`CGO_ENABLED=0 go test -count=1 -timeout 15m -run '^TestInklingForcedTool$' -v ./internal/runtime`。
在本机仅验证了原生通道的单工具 required 调用，含加载约 507 秒。
auto 实测触发 3 分钟请求期限。暂不建议在默认网关时限下使用 Inkling 工具调用。

## 按需加载与空闲卸载

只运行一份模型时，在现有启动命令后追加参数即可。以下示例首次请求加载，空闲五分钟后卸载。去掉 `-lazy` 会在启动时预热。

```sh
task start MODEL=.local/qwen.gguf -- -lazy -keep-alive 5m
```

### YAML 服务配置

在仓库根目录执行。默认示例使用 Qwen2.5，首次请求加载，空闲五分钟后释放。配置文件不能超过 1 MiB。

```sh
task example:qwen:fetch
task llama:fetch
task serve CONFIG=config/local.yaml
```

另开终端验证。模型 ID 取自配置中的 `spec.models[].id`。

```sh
curl -fsS http://127.0.0.1:18191/healthz
curl -fsSN http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"你好"}],"max_tokens":64,"stream":true}'
```

直接运行二进制可用 `./tingly-infer -config config/local.yaml`。临时修改全局参数可用 `task serve CONFIG=config/local.yaml -- -port 18200 -max-loaded 2`。使用 `-config` 时避免同时指定 `-models`、`-model`、`-model-dir`、`-lazy` 或 `-keep-alive`。

修改配置后无需重启，按以下任一方式重载：

```sh
kill -HUP "$(pgrep -x tingly-infer)"
curl -fsS -X POST -H "Authorization: Bearer $TINGLY_INFER_API_KEY" http://127.0.0.1:18191/admin/reload
```

HTTP 端点只在设置 TINGLY_INFER_API_KEY 时存在，成功返回 generation 以及 added、removed、replaced、unchanged 四个列表，失败时返回 409（配置或预热被拒绝）或 503（关闭、超时）和原因。未变化的模型保留实例与会话。变化的模型先加载新实例再切换，旧实例在途请求结束后卸载。移除的模型立即停止接受新请求。任何错误都会让整个重载失效，旧配置继续生效。/healthz 顶层的 generation 表示已生效的配置版本，draining 表示仍在排空的旧副本数。port、timeout、drainTimeout、observe、requestRing、library、digestCacheFile、deviceMiB 和 deviceContextMiB 不能热修改，修改后重载会被拒绝，需要重启。新旧实例同时驻留需要额外显存。没有空闲槽位或显存时，重载最多等待 `spec.reload.wait`（默认 30s，同时受 /admin/reload 的 timeout 约束），先淘汰期间第一个空闲的模型。`spec.reload.inPlace` 默认开启：如果只能腾出被替换模型自己的旧实例，就排空并卸载它，再加载新实例。这段时间该模型的新请求排队而不报错，新配置加载失败时恢复旧实例。需要被替换模型零中断时，把 inPlace 设为 false，代价是满载下重载可能等到超时被拒绝。详见[满载下的重载](.design/lifecycle.md#满载下的重载)。

| 字段 | 含义 |
|---|---|
| apiVersion、kind | 固定为 `infer.tingly.dev/v1alpha1` 和 `InferenceService`。文件由 Infer 在本地读取，无需 kubectl |
| metadata | 必填 name，可选 labels 和 annotations，仅作说明 |
| spec.server | port、timeout、drainTimeout、observe、requestRing（`/debug/requests` 环大小，0 关闭）。监听地址固定为回环地址，鉴权仍用环境变量 TINGLY_INFER_API_KEY。drainTimeout 是 SIGTERM/SIGINT 等待在途请求与子进程的上限，默认 30s，写 `0s` 表示立即强制退出 |
| spec.runtime | library、pinnedOnly、context、defaultMaxTokens、contextOverflow、parallel、queue、queueTimeout、batch、batchTokens、sessions、sessionTTL、offloadLayers、kvType、isolation、workerHangTimeout、digestCacheFile、memoryPressure。digestCacheFile 是 opt-in 的跨进程摘要缓存文件，相对路径按配置文件解析，默认关闭，见[冷启动计时与摘要缓存](#冷启动计时与摘要缓存)。kvType 为 f16（默认）、q8_0 或 q4_0，见[KV 量化](.design/resources.md#kv-量化)。contextOverflow 为 error（默认）或 truncate，见[上下文溢出策略](.design/generation.md#上下文溢出策略)。memoryPressure 响应操作系统内存压力，见[操作系统内存压力](#操作系统内存压力)。`llamaBinding` 已删除，出现即报 `removed`；llama.cpp 只有自持绑定，覆盖聊天、嵌入、适配器、媒体、分层 KV 卸载与 GPU 放置。isolation 为 inProcess（默认）或 worker，见[故障隔离](#故障隔离) |
| spec.resources | maxLoaded 限制同时加载数量。手动设备内存预算同时设置 deviceMiB 和 deviceContextMiB，按每张卡计；deviceLimits 按稳定设备 ID 或引擎名逐卡覆盖上限 |
| spec.reload | wait 为满载时等待槽位或显存的上限，默认 30s，0 表示立即拒绝。inPlace 默认 true，允许排空并原地替换被替换模型的旧实例。均可热修改，本次重载即按新值执行，重载被拒绝时恢复原值 |
| spec.routing | cacheWeight 是持有请求前缀的副本可以多忙几个租用仍被优先，默认 2，0 关闭前缀偏好；pinWeight 是活动 `cache_control` pin 的额外加权，默认 2。进程级设置，热重载不能修改。自动前缀目前只对启用了 PrefixSlots 的 Go 嵌入调用开放，独立 HTTP 请求不带 Scope，此块对它们无效，见[多副本缓存局部性路由](.design/prefix.md#多副本缓存局部性路由) |
| spec.models[] | 必填 path，可选 id 和 adapters。省略 id 时按权重推导，adapters 见下文 |
| runtime | 每个文本模型覆盖 `spec.runtime` 的子集：sessions、sessionTTL、prefixSlots、kvType、kvOffloadMiB、kvOffloadDiskMiB、kvOffloadDir、batchTokens、batch、parallel。未写字段继承全局值。sessions、前缀、batch、KV 量化与 offload 对仅嵌入模型不可用，`validate` 在加载前拒绝；image 块不能设置。进程级 offload 预算仍会截断单个模型的值，见[按模型的运行参数](.design/lifecycle.md#按模型的运行参数) |
| lifecycle | 每个模型独立配置 preload、keepAlive、persistent。时长用 30s、5m 等格式，省略时不定时卸载。persistent 为 true 时免于自动淘汰 |
| placement | 每个模型可设置 devices、split、splitMode 和 layers。多卡顺序对应 split 的正数权重，省略权重时均分。splitMode 为 layer（默认）、row（llama.cpp 的按行切分，仅 CUDA/SYCL）、tensor（llama.cpp 张量并行）或 auto（相同型号且有 NVLink 等快速链路时选 tensor，否则 layer），规则见[切分模式](.design/resources.md#切分模式)。layers 为 0 时使用 CPU。cpuExperts（-1 或 N）把 MoE 路由专家留在主机，tensorOverrides（`[{pattern, device}]`，device 为设备名或 CPU）等同 llama.cpp `-ot`，见[专家下放](.design/resources.md#专家下放moe)。kv 为 device（默认）或 host（KV 缓存与注意力留在主机，省显存、注意力变慢），见 [KV 放置](.design/resources.md#kv-放置与主设备)。省略 devices 时按空闲显存[自动选卡](#自动选卡与多实例) |
| isolation | 每个模型覆盖全局 isolation：inProcess 或 worker |
| kvType | 每个文本模型覆盖全局 kvType：f16、q8_0 或 q4_0；image 块不能设置。量化 V 缓存要求 flash attention，见[KV 量化](.design/resources.md#kv-量化) |
| replicas | 同一 ID 的多个实例。count 生成自动放置的副本，placements 按副本逐个覆盖 placement，两者同时出现时数量须一致，最多 16 个 |
| source | 可选下载计划：repo、revision、file、sha256、size。`pull` 按它取文件，`validate` 用它核对磁盘上的字节；不写 source 表示只使用本地文件 |
| mmprojSource | 可选，投影文件（mmproj）的下载计划，字段与 source 相同，且必须同时设置 mmproj |
| adapters[].source、image.source | LoRA 与生图组件各自的下载计划；image.source 按 diffusion、textEncoder、vision、vae 分别给出 |

模型和自定义库路径相对 YAML 所在目录。library 为 auto 时按任务平台从仓库 lib/ 自动发现，none 禁用 llama.cpp。只加载可信的配置、库与权重。全局命令行参数优先于 YAML 全局值，每个模型的 placement 优先于全局设备默认值。

[混合模型示例](config/mixed.yaml)在同一进程内提供带会话、前缀槽和 host KV offload 的 Qwen2.5 聊天模型，以及 bge-small 仅嵌入模型。默认参数只写在 `spec.runtime`，聊天相关选项放在聊天模型的 `runtime` 块里，嵌入模型因此不会继承聊天 KV。`/healthz` 的每个模型带 `options` 显示生效值；`tingly-infer validate --config config/mixed.yaml` 会在加载前检查这类覆盖是否能被模型种类接受。

```sh
task llama:fetch
task pull CONFIG=config/mixed.yaml
task serve CONFIG=config/mixed.yaml
```

[双卡示例](config/multi-gpu.yaml)演示两份小模型分别绑定不同卡，大模型分层共享两卡。先准备相应权重或移除不需要的条目，调整设备名和每卡预算，再执行以下命令。

```sh
task llama:fetch TARGET=linux:cuda
task llama:check TARGET=linux:cuda
task serve TARGET=linux:cuda CONFIG=config/multi-gpu.yaml
```

### 操作系统内存压力

本地部署时主机还运行浏览器等应用。管理服务在可用主机内存低于低水位时主动卸载最久未用的空闲模型、丢弃空闲前缀并释放驻留在内存中的已卸载 KV，避免被 macOS jetsam 或 Linux OOM 直接杀死；回升到高水位后恢复正常状态。仅 Manager（`-models`、`-config`、`-lazy`、`-keep-alive`）响应，单模型和目录模式保持原有行为。

默认阈值为保守配置：可用内存低于总量的 10% 进入 `pressure`，低于 5% 进入 `critical`，回到 20% 以上恢复 `normal`。10% 给页缓存回收和瞬时分配留余量；20% 的退出线形成滞回避免反复卸载与冷启动；只有低于 5% 才允许卸载 `persistent` 或 `preload` 模型（仍要求空闲，正在服务的模型永不卸载）；每 5 秒采样一次，处置后至少冷却 30 秒，首次从 `pressure` 升级到 `critical` 立即执行（已执行过 critical 后跨临界线震荡仍受冷却约束）。定期采样只读取 `/proc/meminfo` 与 PSI（macOS 用 sysctl/vm_stat，Windows 用 `GlobalMemoryStatusEx`），不需要 cgo。

YAML 可写映射或 `off`：

```yaml
spec:
  runtime:
    memoryPressure:
      lowPercent: 10        # 可用内存低于总量的此百分比进入压力
      highPercent: 20       # 回升到此百分比以上恢复 normal
      criticalPercent: 5    # 低于此值可卸载 persistent/preload 空闲模型；0 关闭
      interval: 5s          # 采样间隔
      cooldown: 30s         # 持续低压时两次处置的最小间隔
    # memoryPressure: off   # 显式关闭监控
```

等价的命令行参数为 `-memory-pressure on|off`、`-memory-pressure-low`、`-memory-pressure-high`、`-memory-pressure-critical`、`-memory-pressure-interval`、`-memory-pressure-cooldown`；命令行显式值覆盖 YAML。这些是进程级设置，热重载不能修改，需要重启；管理服务未配置时默认开启，显式 `off` 报告状态 `off`。Go 调用方在 `NewManager` 后调用 `m.SetMemoryPressure(infer.DefaultMemoryPressurePolicy())`（或自定义阈值）启用；不调用则不启动监控。

一次处置先清理所有本进程加载副本的空闲自动前缀（不转存 offload），再释放已卸载 KV 的主机内存（显式会话的 offload 副本也会释放，磁盘副本保留），然后重新探测；若仍低于高水位目标，按 `last_release` 从旧到新卸载空闲副本直到估算释放量达标。估算按权重/投影/适配器文件大小计。仍在内存中的显式会话不受影响；已 offload 的会话副本被释放后对应句柄变为 stale，需新建会话。隔离 worker 内缓存不可见，卸载空闲模型会结束其进程。`/healthz` 顶层 `memory_pressure` 给出 `state`、可用/总字节与百分比、阈值、`actions`、`unloads_pressure`、`unloads_critical`、`prefix_evictions`、`offloaded_evictions`、`offloaded_bytes_freed`、`probe_errors` 等字段；`/metrics` 提供 `tingly_infer_memory_pressure_state{state}`、`_available_bytes`、`_total_bytes`、`_available_ratio`、`_unloads_total{level}`、`_evictions_total{kind}`、`_actions_total`、`_probe_errors_total` 与 `_offloaded_bytes_freed_total`。设计与实测见[操作系统内存压力](.design/resources.md#操作系统内存压力)。

```sh
curl -fsS http://127.0.0.1:18191/healthz | jq '.memory_pressure'
curl -fsS http://127.0.0.1:18191/metrics | grep memory_pressure
```

### 冷启动计时与摘要缓存

`-timing` 把每个冷启动阶段的耗时记录提升为 info（默认在 debug 级别输出，`msg=model_stage`）：`stat`、`header`、`gguf`、`tokenizer`、`template`、`digest`（`cached` 表示是否复用缓存摘要）、`plan`、`native_load`、`endpoint`，以及 llama 后端首次请求时的 `context_create`。摘要与头部解析并行：先读取 32 MiB 有界头部，再一边流式读取剩余字节计算完整 SHA-256，一边用已读头部解析元数据、构建分词器并选择模板。严格模式仍对每个字节做摘要，验证强度不变。声明 llama.cpp 内置模板的检查点在解析阶段不构建 Go 分词器，加载前由 `AttachTokens` 补上。

服务进程默认复用未变化模型文件的摘要。它解析的每个路径都来自运营方配置（权重、投影、LoRA 与生图组件）或 `-model-dir` 扫描，因此缓存默认覆盖这些路径；文件大小、mtime、设备号与 inode 任一变化都会重算：

```sh
./tingly-infer -config config/local.yaml -timing
# 只允许在显式目录内复用（限定范围）
./tingly-infer -config config/local.yaml -digest-cache /models,/opt/weights
# 关闭复用：每次打开都读取并摘要全部字节
./tingly-infer -config config/local.yaml -strict-digest
# 跨进程持久缓存（opt-in，默认关闭；strict 模式忽略且不写入）
./tingly-infer -config config/local.yaml -digest-cache-file /models/.digest-cache.json
```

YAML 也可写 `spec.runtime.digestCacheFile`，相对路径按配置文件所在目录解析。持久缓存只在进程内缓存未命中时查询，键为解析后的绝对路径、设备号、inode、大小与 mtime（纳秒）；查找会重新 stat，任一字段不符就重新摘要并覆盖条目。文件用临时文件加 rename 原子替换，权限 0600，上限 4096 条与 1 MiB；损坏、截断、超标或未知 schema 会被丢弃重建；多个进程用 `PATH.lock` 的 advisory lock 串行化，短超时后降级为摘要而不阻塞打开。`validate` 和 `plan` 接受同一 flag，`validate` 的报告中会显示持久缓存是否启用；服务的 `/healthz` 状态与 `/metrics` 的 `tingly_infer_digest_cache_*` 指标报告启用状态和命中/未命中计数。

持久缓存的信任边界与进程内缓存相同但影响更久：能写该文件、又能保持某文件设备号、inode、大小与 mtime 的人可以影响该文件的准入。因此缓存文件必须放在只有部署运营方能写的目录（推荐与模型目录同级），不要放在 `/tmp` 等全局可写位置；需要以读取全部字节作为准入凭证时使用 `-strict-digest` 或 `-pinned-only`。

缓存的假设是运营方只通过原子重命名发布权重：原地改写并恢复原大小与 mtime 的文件会命中旧摘要，所以模型目录必须由运营方控制。`-model-dir` 扫描到的文件、以及指向共享 HF 缓存的硬链接也在信任边界内；如果有下载器或其他进程可能原地改写它们，请使用 `-strict-digest`。`-pinned`/`pinnedOnly` 准入始终忽略缓存并读取全部字节。未启用 `-digest-cache-file` 时，新进程的第一次打开、隔离 worker 与 `-inspect` 也会重新读取全部字节；启用后新进程可以复用持久文件中的摘要，因此需要全量校验时用 `-strict-digest`。`crypto/sha256` 在 amd64 上使用 AVX2（有 SHA-NI 时用 SHA-NI），在 arm64 上使用 Armv8 SHA2 指令，已经是本机可用的最快实现；实测第三方 `sha256-simd` 与标准库在两种架构上相同，645 MiB 文件的严格摘要约 2.4 s（文件流式 280 MB/s，内存缓冲约 290 MB/s），这也是关闭缓存时的下限。见[模型身份与信任](.design/models.md#文件身份与信任)。

### 部署前校验与模型拉取

`validate` 和 `pull` 只读配置文件，不启动服务，适合在重载或升级前在生产主机上执行。两者与启动、热重载共用同一套解析和路径解析代码，不会出现“服务能启动但检查器报错”的分叉。

```sh
# 解析配置、核对文件摘要与组件、检查设备/库、预算、副本、KV、路由和重载设置
./tingly-infer validate --config config/qwen-0.5b.yaml
# 任何警告（例如本机缺少模型所需的 llama.cpp 库）也返回非零
./tingly-infer validate --config config/qwen-0.5b.yaml --strict

# 只打印计划，不联网、不写文件
./tingly-infer pull --config config/qwen-0.5b.yaml --dry-run
# 按 source 拉取缺失文件；已有文件先校验摘要，绝不覆盖
./tingly-infer pull --config config/qwen-0.5b.yaml
# 只拉一个模型，或只用缓存
./tingly-infer pull --config config/local.yaml --model qwen --offline
```

仓库内也可用 `task validate CONFIG=config/qwen-0.5b.yaml`（`STRICT=1` 加严）和 `task pull CONFIG=config/qwen-0.5b.yaml MODEL=qwen DRY_RUN=1 OFFLINE=1`。`MODEL` 只作为可选的模型 ID 过滤：未设置时 `pull` 不会转发 `--model`，也不会采用 TINGLY_QWEN 或默认权重路径；其他任务未设置 `MODEL` 时仍按 TINGLY_QWEN、`.local/qwen.gguf` 的顺序回退。

`validate` 输出服务级设置、每个模型的路径、GGUF 元数据与摘要、生命周期、放置与副本，最后给出 `summary: N model(s), N error(s), N warning(s)` 并以非零退出表示失败。它先按启动逻辑解析配置，再用 `runtime.ValidateModel` 执行与加载实例相同的选项解析（后端、KV、并发、会话、策略、offload 与放置），因此服务启动时会拒绝的选项组合也会在这里报错。它还校验服务端口、超时、排空期限、并发与队列、显存预算成对取值且需要 GPU 放置、reload.wait、routing 非负、副本数量与 placement 数量一致、KV 类型、隔离模式，以及 weights、mmproj、LoRA、生图组件的存在、大小与 SHA-256。声明了 `source` 时还会把磁盘摘要与 source 的 sha256/size 对照。缺少本机库或设备只算警告，因为同一份配置可能先在其他主机上检查；`--strict` 把它们当成错误，适合 CI。

`pull` 复用公共的 [`hfcache`](hfcache/doc.go) 和 [`internal/modelfetch`](internal/modelfetch/modelfetch.go)：镜像由 `HF_ENDPOINT` 决定，缓存按标准 hub 布局查找并可与 `huggingface-cli` 共享，`HF_HUB_OFFLINE=1` 或 `--offline` 禁止下载，`HF_TOKEN` 只发送给配置的 endpoint。每个文件打印 dest、source、结果与字节数，结尾汇总 present、fetched 与失败数。`--dry-run` 不计算摘要也不访问网络，只报告 present、missing 与 size 不符。已有文件摘要不符时 `pull` 报错而不是覆盖，避免同时改坏 HF 缓存中的硬链接 blob（见[模型下载](#模型下载hfcache)）。

`source` 的 revision 建议写完整 commit；分支名只会得到警告，但同一名字可能解析出不同字节。没有 sha256 时 `pull` 仍可用 HF 的 LFS 摘要，但 `validate` 会警告无法核对，`--strict` 会失败。完整示例见 [config/qwen-0.5b.yaml](config/qwen-0.5b.yaml)，设计说明见[部署前校验与拉取](.design/lifecycle.md#部署前校验与拉取)。

### 离线与内网部署（`bundle`）

外网主机先准备部署树（配置、模型、运行时），再导出为单个归档。模型路径建议相对配置文件；绝对路径会在导出时归一化为相对路径。

```sh
# 联网主机：整理部署树
mkdir -p deploy/models deploy/lib/b13368/linux-amd64-cpu
cp service.yaml deploy/
cp SmolLM2-135M-Instruct-Q8_0.gguf deploy/models/
cp -r lib/b13368/linux-amd64-cpu/* deploy/lib/b13368/linux-amd64-cpu/
# 配置里写 path: models/...、library: auto

# 预览：条目、组件字节数与总量，不读取文件内容
./tingly-infer bundle export --config deploy/service.yaml --dry-run
# 导出全部（含 llama.cpp）；--exclude-libs / --exclude-models 可拆分
./tingly-infer bundle export --config deploy/service.yaml --out demo.tar.gz
# 只导出部分模型
./tingly-infer bundle export --config config/mixed.yaml --model qwen --out qwen.tar.gz

# 内网主机：先校验，再安装
./tingly-infer bundle import demo.tar.gz --dest /srv/infer --dry-run
./tingly-infer bundle import demo.tar.gz --dest /srv/infer
cd /srv/infer && ./tingly-infer validate --config service.yaml
```

`--root` 指定部署树的根（默认配置文件目录），用于 `config/` 与 `.local/` 这种同级布局；`--lib` 显式指定要打包的托管运行时目录；`--mlx-lib` 额外打包 MLX（InferenceService 不引用 MLX，需要显式指定）；`--target` 覆盖运行时三元组，用于为目标平台准备 bundle。

归档是一个 gzip tar，`manifest.json` 记录每个文件的 SHA-256、大小和安装路径；导出按安装路径排序、时间戳固定，重复导出字节一致。导入先完整校验清单和每个摘要，再写入：拒绝路径穿越、符号链接、非普通文件和清单外文件；已有文件内容不同时默认拒绝，`--force` 才替换。导入会重新生成 llama.cpp／sd.cpp／MLX 的收据，并打印安装明细和下一步命令。

`--exclude-libs`（只含配置与模型）和 `--exclude-models`（只含配置与运行时）可以分两次运输；两部分携带相同的归一化配置，导入同一目录时互相补齐。设计取舍、安全边界与测试见[离线与内网部署](.design/bundle.md)。

### 容量规划（`plan`）

`plan` 回答“这个模型能否在这台机器上跑，能开多少个完整上下文”，不加载权重，也不要求安装 llama.cpp。它只读 GGUF 有界头部（最多 32 MiB，不计算摘要），并复用与准入、Metal 规划和 `Status.KV` 相同的估算公式。

```sh
# 单模型：每张卡 8192 MiB 预算，2 路并发，q8_0 KV
./tingly-infer plan -model .local/qwen.gguf -context 2048 -parallel 2 -kv-type q8_0 -reserve-mib 8192

# 服务配置中的某个模型；有库时按设备可用显存估算
./tingly-infer plan -config config/local.yaml -model qwen -devices cuda0,cuda1 -device-count 2

# 生图模型：按组件文件与每百万像素工作区估算
./tingly-infer plan -image -model .local/sd_turbo-f16-q8_0.gguf -reserve-mib 8192

# 稳定 JSON（schema 1），便于脚本读取
./tingly-infer plan -model .local/qwen.gguf -context 8192 -reserve-mib 8192 --json
```

主要选项：`-context`、`-parallel`、`-sessions`、`-prefix-slots`、`-kv-type`、`-offload-layers`、`-replicas`、`-reserve-mib`（每卡预算）、`-devices`/`-device-count`、`-image`、`-json`；`-config` 时 `-model` 是模型 ID，也可用 `-id`。每张设备打印权重、mmproj 投影与 LoRA 字节，按 ggml 块大小计算的 KV 每 token / 每槽字节，工作区、总量与预算内最大上下文数。生图打印各组件大小、默认与最大请求的工作区和总量、预算内最大副本数；组件只读文件大小与头部，不算摘要。配置中的纯嵌入模型按 `kind=embedding` 报告权重，不参与 KV 容量，也不会让同配置的其他模型无法规划。

`-reserve-mib` 给出每卡预算；没有它且 `-lib`/配置文件提供了可加载的 llama.cpp 库时，使用 `LlamaDevices` 的可用量并保留 10% 驱动余量。没有库或设备时 `-devices` 只是名字，报告会标注 `theoretical` 并说明估算未经实测。`-devices` 与 `-device-count` 接受任意名字/数量；多卡按层均分权重与 KV，每张卡各计一份完整工作区，副本共享每卡预算。

位置上限与启动校验相同：`(parallel + sessions + prefix-slots) × context ≤ 8192`（合批 LoRA 另有每路私有上下文）。因此 `-context 8192 -parallel 4` 即使预算 8 GB 也会直接拒绝，打印 `plan: infeasible: per-model capacity 32768 exceeds 8192 token positions` 并以 1 退出。预算不足或请求超过模型窗口也按 infeasible 处理；JSON 中给出 `error`、`summary.maximum` 与 `summary.fits`，脚本可据此判断。估算只做准入算术，不含驱动、CUDA 上下文与 ggml 临时缓冲区，校准方式同[显存预留](.design/resources.md#按设备预留显存)。

### 就绪、排空与退出

`GET /healthz` 描述模型状态；`GET /readyz` 只回答进程是否可以接新请求（配置已加载、监听器已启动、未排空）。两者都在 TINGLY_INFER_API_KEY 的 bearer 之后。负载均衡器应把 `/readyz` 用作健康探针，把 `/healthz` 留给观测与排障。

主动把实例移出轮换（设置密钥时可用）：

```sh
curl -fsS -H "Authorization: Bearer $TINGLY_INFER_API_KEY" http://127.0.0.1:18191/readyz
curl -fsS -X POST -H "Authorization: Bearer $TINGLY_INFER_API_KEY" \
  'http://127.0.0.1:18191/admin/drain?grace=60s'
# 宽限期到仍有请求时，再调用会取消它们
curl -fsS -X POST -H "Authorization: Bearer $TINGLY_INFER_API_KEY" \
  'http://127.0.0.1:18191/admin/drain?abort=1'
```

排空开始后，新的聊天、嵌入、生图与批次请求返回 503 和 `Retry-After: 1`；在途请求、SSE 流、请求内的冷加载和生图任务继续执行。`?grace` 缺省使用 `-drain-timeout`（YAML `spec.server.drainTimeout`，默认 30s）。响应中的 `status` 为 `drained` 或 `draining`，并给出剩余 `inflight`；`abort=1` 返回 `canceled_now`。排空不可逆，恢复接流量需要重启进程。排空期间 `/metrics` 额外提供 `tingly_infer_draining` 与 `tingly_infer_drain_*` 计数。

收到 SIGTERM 或 SIGINT 时进程先做同样的排空，宽限期内完成则退出码为 0；超过宽限期会取消剩余请求、终止隔离子进程并以 1 退出。流式响应会完整结束或收到连接关闭，不会无限等待卡住的 native 调用。宽限期内再次发送信号会立即取消剩余工作，便于手动升级。`-drain-timeout 0s` 表示立即强制退出，适合作业型进程。

### 缓存管理与会话查看（`/admin/cache/*`、`/admin/sessions`）

三个运维端点与 `/admin/reload`、`/admin/drain` 使用同一条鉴权规则：只在设置 `TINGLY_INFER_API_KEY` 时挂载，必须带 `Authorization: Bearer $TINGLY_INFER_API_KEY`，否则返回 401。方法固定：flush 与 forget 只接受 `POST`，会话列表只接受 `GET`，其他方法返回 405 与 `Allow`。

**丢弃前缀 KV**：`POST /admin/cache/flush`

```json
{
  "model": "qwen",
  "scope": "provider-credential-scope",
  "identity": {"tenant": "acme", "user": "alice", "session": "conv-1"},
  "prefixes": true,
  "offloaded": true
}
```

| 字段 | 含义 |
|---|---|
| model | 可选，模型 ID。省略时作用于所有已加载模型；未知 ID 返回 404 |
| scope | 可选，调用方可信前缀范围。省略时匹配所有范围 |
| identity | 可选，可信终端身份。按层级匹配：只填 tenant 撤销整个租户，填到 user 撤销该用户，填到 session 撤销单个对话。省略时匹配所有身份 |
| prefixes | 可选，默认 true。丢弃仍在池中的自动前缀条目 |
| offloaded | 可选，默认 true。同时丢弃已卸载到主机或磁盘的前缀副本；两者都为 false 返回 400 |

直接应答一个请求。已空闲的前缀条目立即释放；正在被请求租用的条目不中断，请求照常完成，其 KV 在结束时丢弃，响应里记为 `inflight`。显式会话句柄不属于前缀缓存，不会被 flush 删除，请用 forget 撤销。省略请求体等同于不带任何过滤地清理所有模型的前缀条目与已卸载副本。响应给出每个副本的 `reports` 以及合计 `entries`、`inflight`、`offloaded`；隔离 worker 的 KV 在子进程内，主机无法访问，对应副本标记 `unsupported: true`（计数为零）。

```sh
curl -fsS -X POST -H "Authorization: Bearer $TINGLY_INFER_API_KEY" \
  http://127.0.0.1:18191/admin/cache/flush \
  -d '{"scope":"provider-credential-scope","identity":{"tenant":"acme","user":"alice"}}'
```

**撤销身份或会话**：`POST /admin/cache/forget`

```json
{"model": "qwen", "identity": {"tenant": "acme", "user": "alice"}}
```

```json
{"model": "qwen", "session": {"key": "r1.8S0F..."}, "identity": {"tenant": "acme", "user": "alice"}}
```

| 字段 | 含义 |
|---|---|
| model | 可选，模型 ID；省略时在所有模型中查找。单模型服务可以省略 |
| identity | 不带 session 时按层级撤销该身份的全部显式会话与前缀条目，空对象返回 400；带 session 时作为该句柄匹配所有者所需身份的限定 |
| session.key | 要撤销的显式会话句柄；未知句柄返回 404，正在使用返回 409 |
| session.owner | 可选。原生调用方提供的 owner 命名空间。省略时使用管理请求自身的凭据命名空间（`http:` 加 Authorization 头），与 `X-Tingly-Infer-Session` 发布的句柄一致 |

身份撤销是幂等的：没有匹配条目同样返回 200，计数为零。会话句柄是能力，未知或已被撤销返回 404。多副本模型的句柄带 `rN.` 前缀，会路由到持有该 KV 的副本。隔离 worker 的身份会话撤销会转发给子进程，计数由子进程掌握，响应标记 `remote: true`。

**查看活动缓存**：`GET /admin/sessions?model=qwen`（`model` 可省略）

```json
{"sessions":[{"model":"qwen","replica":0,"kind":"session","handle":"r1.8…4f2a1b3c","handle_hash":"4f2a1b3c8d9e0f11","scope_hash":"...","identity_hash":"...","identity_depth":2,"age_seconds":12.5,"idle_seconds":2.1,"tokens":1840,"busy":false,"pinned":false}],"count":1}
```

| 字段 | 含义 |
|---|---|
| kind | `session` 为显式句柄，`prefix` 为自动前缀条目（无句柄） |
| handle | 显式句柄的脱敏形式：最多 4 个字符加 `…` 加摘要，绝不返回原句柄 |
| handle_hash / scope_hash / identity_hash | 句柄、Scope、身份路径的 SHA-256 前 8 字节十六进制 |
| identity_depth | 身份层级（1 租户、2 用户、3 会话）；没有身份时省略 |
| age_seconds / idle_seconds | 条目创建到现在的秒数，以及空闲秒数（租用中为 0） |
| tokens | 当前保留的 KV token 数；租用中为 0（不读取请求正在写入的状态） |
| busy / pinned | 是否被请求租用、是否带活动的 `cache_control` 断点 |

原始 Scope、身份值、会话句柄和凭据从不进入响应、日志或指标。列表只包含仍在实例内的条目；已卸载到主机或磁盘的副本不列出，请用 flush 的 `offloaded` 清理。

**指标与审计**　每个副本的 `Status.CacheAdmin` 与 `/metrics` 输出 `tingly_infer_cache_flushes_total`、`_flush_entries_total`、`_flush_inflight_total`、`_flush_offloaded_total`、`_forgets_total`、`_forget_entries_total`、`_forget_inflight_total`、`_forget_offloaded_total`。每次管理操作写一行审计日志：`tingly-infer admin action=... actor=<bearer 摘要> ...`，`actor` 是 `Authorization` 头 SHA-256 的前 8 字节，日志只含模型 ID、布尔过滤标记与计数，不含 Scope、身份、句柄或凭据本身。

### 故障隔离

llama.cpp 默认加载到服务进程内，原生崩溃会终止整个进程。`-isolation worker`（YAML `spec.runtime.isolation: worker`，或单个模型的 `isolation: worker`）让每个实例运行在受监管的子进程中，子进程是 tingly-infer 自身的重新执行，经匿名管道和随机令牌与父进程通信，不开放端口。

```sh
task serve CONFIG=config/local.yaml -- -isolation worker -worker-hang-timeout 1m
curl -fsS http://127.0.0.1:18191/healthz   # models.<id>.worker: state、pid、crashes、hangs、restarts、last_exit
curl -fsS http://127.0.0.1:18191/metrics | grep tingly_infer_worker_
```

子进程退出或超过 `-worker-hang-timeout`（默认 2m）没有进度时，正在处理的请求返回 429 和 Retry-After，随后自动重启并重新加载模型。会话与前缀缓存随子进程丢失，旧会话句柄返回 409。隔离只适用于 llama 后端，不能与自动 Metal 规划（`-offload-layers -2`）同用。GPU 设备配置的启动检查（`-list-devices`、设备配置匹配）仍在父进程中加载一次库；Manager 自动选卡改由短命子进程枚举设备。设计与实测见[故障隔离](.design/isolation.md)。

### 自动选卡与多实例

Manager 加载 llama GPU 模型时，若模型和全局配置都没有指定设备，就在加载那一刻读取 GGML 报告的每卡空闲量（扣除 10% 余量，开启显存预算时再取账本剩余额度的较小值），按下式估算后选卡。

```text
每卡需求 = (权重 + KV) × 该卡层比例 + 256 MiB 工作区 × 序列数
KV = 对齐到 256 的窗口 × 每 token KV 字节 × 序列数，序列数 = parallel + sessions + 前缀槽，合批且实例挂有 LoRA 适配器时再加 parallel
```

每 token 字节按 kvType 的实际块大小计算，见 [KV 量化](.design/resources.md#kv-量化)；量化后估算随之降低，但手动 `-device-context-mib` 不受影响，需要自行校准。

- 单卡放得下时选空闲最多的一张，同一模型的其他副本已占用的卡排在最后。
- 单卡放不下且 layers 为 -1 或正数时，在同一后端内按空闲量从大到小加卡，按扣除工作区后的余量设置分层比例。不同后端（例如同一张卡的 CUDA 与 Vulkan 视图）不会混用，按 GGML 枚举顺序尝试。
- 当前空闲量放不下时返回 ErrBusy（HTTP 429），Manager 先按 LRU 释放候选卡上的一个空闲实例再重试，没有可释放实例时拒绝请求。即使候选卡全空也放不下时直接报错，不释放任何实例。
- 显式的 placement.devices、-devices 或 JSON 的 devices 总是优先，不做自动选卡。Metal 的 -2 自动规划保持原逻辑。设备 profile（如 cuda、amd）只限定候选卡。

`/healthz` 中每个实例的 `placement` 给出 auto、level、split_mode（实际传给 llama.cpp 的模式）、reason（auto 的选择或 row/tensor 回退为 layer 的原因）、split 以及逐卡的 estimated_mib、free_before_mib、free_after_mib、measured_mib。measured 为加载前后 GGML 空闲量之差，只覆盖权重和加载期间创建的上下文，不含按需创建的会话 KV，也会受到其他进程同时分配的影响。卸载后仍保留最后一次放置记录，便于比对估算。异构多卡上的实机验证尚未完成，估算参数仍需校准。

replicas 让一个模型 ID 拥有多个独立实例，例如每张卡一份或附加一个 CPU 副本。

```yaml
- id: qwen
  path: ../.local/qwen.gguf
  replicas: {count: 2}
- id: hy
  path: ../.local/hy-mt.gguf
  replicas:
    placements:
      - devices: [CUDA0]
      - layers: 0
```

- 路由优先选择仍有空闲并发槽、租用数最少的已加载副本。所有已加载副本都满载时按需加载下一个副本，冷启动失败自动换下一个副本。
- 每个副本独立执行按需加载、空闲卸载和 LRU 淘汰。-max-loaded 与预热按副本计数，preload 预热全部副本。
- 多副本模型的会话句柄带副本前缀，如 `r1.XXXX`。续用时总回到原副本，原副本已卸载时返回 409，不会为失效句柄重新加载。Go 调用 `Manager.Chat` 时传入 Prefix 的同一 (Scope, Identity) 优先回到仍持有其前缀的副本：在就绪且有空槽的副本中按“租用数 − 前缀权重 − pin 权重”选择。权重由 `-route-cache-weight`（默认 2，0 关闭）和 `-route-pin-weight`（默认 2，`cache_control` pin 额外加权）或 YAML `spec.routing` 调整；命中可能选中更忙的副本，满载时仍溢出。
- /healthz 顶层汇总各副本（state 取最活跃者，计数求和），replicas 列出每个副本。Unload 在任一副本忙时整体返回 ErrBusy。
- 单个 GGUF 也可用 `-lazy -replicas 2` 启动多个副本。完整示例见 [config/replicas.yaml](config/replicas.yaml)。

### JSON 模型清单

多模型也可以继续使用 JSON 数组。将下列内容保存为仓库根目录的 `.local/models.json`。相对路径以清单所在目录为准，先按[示例](script/example/README.md)准备权重和库。

```json
[
  {"id":"qwen","path":"qwen.gguf","preload":true,"keep_alive":"10m"},
  {"id":"hy","path":"hy-mt.gguf","keep_alive":"2m"}
]
```

```sh
task serve MODELS=.local/models.json -- -max-loaded 1
```

在另一个终端检查已注册模型并发起翻译。这里上限为一份模型，访问 hy 会先卸载空闲的 qwen。如果 qwen 正在生成则返回 HTTP 429。

```sh
curl -fsS http://127.0.0.1:18191/healthz
curl -fsSN http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy","messages":[{"role":"user","content":"将以下文本翻译为中文，只输出结果：The weather is nice today."}],"max_tokens":64,"stream":true}'
```

| 参数 | 语义 |
|---|---|
| id | 对外名称，省略时使用 GGUF 对应 ID |
| preload | 启动时加载，默认 false |
| keep_alive | 空闲时长，例如 30s、5m。省略或 0 不定时卸载，仍可被 LRU 淘汰 |
| persistent | 保护已加载实例免于自动淘汰，不能搭配正的 keep_alive。始终常驻还需 preload |
| devices、split、split_mode、offload_layers、cpu_experts、tensor_overrides | 覆盖全局设备、比例、切分方式、卸载层数、主机专家数与张量覆盖。offload_layers 为 0 时使用 CPU。省略设备时自动选卡 |
| adapters | 可选 LoRA 数组，每项含 name、path、sha256。path 相对清单目录，摘要为完整 SHA-256 |
| replicas | 可选数组，每项包含上一行的覆盖字段，例如 `[{"devices":"CUDA0"},{"offload_layers":0}]` |
| -max-loaded | 启动参数，限制同时加载的模型数量，默认 0 不限 |

### LoRA 适配器

一个基座模型可以挂载多个 llama.cpp LoRA 适配器。每个适配器随实例加载一次，所有请求共享句柄，实例卸载时释放。`adapters` 同时适用于 YAML 和 JSON 清单；名称在模型内唯一，摘要固定文件内容，加载时重新计算。

```yaml
models:
  - id: qwen
    path: ../.local/qwen.gguf
    lifecycle: {keepAlive: 5m}
    adapters:
      - name: astro
        path: ../.local/astro-lora.gguf
        sha256: f3a2f7bfca2967567054c9a14a4704e92d2dc1e33bd2a851a56616b3a5662c50
```

请求用 `adapter` 选择名称，`adapter_scale` 控制强度。省略 scale 时使用 1；0 等价于基座模型，常用于对照。Go 调用方使用 `ChatOptions.Adapter` 和显式的 `ChatOptions.AdapterScale`。

```sh
curl -fsS http://127.0.0.1:18191/healthz | jq '.models.qwen.runtime.lora_adapters'
curl -sSN http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","adapter":"astro","adapter_scale":1,"messages":[{"role":"user","content":"Who are you?"}],"max_tokens":32}'
```

适配器与基座不匹配（架构、层数或张量形状）时只有该适配器失败，模型仍回答普通请求；命名失败适配器的请求返回 400 并说明原因。前缀缓存和显式会话按适配器与 scale 分区，跨适配器复用旧会话句柄返回 409。批处理模式下适配器请求使用独立 KV context，不与其他序列合并。适配器字节计入 /healthz 报告、自动选卡和显存估算，详情见[模型适配](.design/models.md#lora-适配器)与[生命周期](.design/lifecycle.md#lora-适配器生命周期)。

### 双卡配置示例

假设两卡名称为 CUDA0 和 CUDA1。把下列清单保存为 `.local/gpu-models.json`，替换文件名和设备名。两份小模型分别使用一张卡，大模型按 3 比 2 分层。以下数值仅作演示。

```json
[
  {"id":"qwen","path":"qwen.gguf","devices":"CUDA0","keep_alive":"5m"},
  {"id":"hy","path":"hy-mt.gguf","devices":"CUDA1","keep_alive":"2m"},
  {"id":"large","path":"large.gguf","devices":"CUDA0,CUDA1","split":"3,2","keep_alive":"15m"}
]
```

```sh
task llama:fetch TARGET=linux:cuda
task llama:check TARGET=linux:cuda
task serve TARGET=linux:cuda MODELS=.local/gpu-models.json -- \
  -max-loaded 2 -device-mib 16000 -device-context-mib 1024 -timeout 10m
```

同一进程共用一套 llama.cpp 库。预算对每张卡分别生效。查询 /healthz 的 runtime.device_budget.devices 查看预留。详见[多卡分层](LLAMA.md#多卡分层)和[生命周期](.design/lifecycle.md#按需加载与空闲卸载)。JSON 清单为静态配置，修改后重启。需要热重载时改用 [YAML 服务配置](#yaml-服务配置)或 -model-dir。
