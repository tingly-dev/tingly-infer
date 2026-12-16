# 模型评测套件与版本回归

```text
可信 JSON 清单 → 逐个打开模型 → 逐用例预热 → 冷热配对采样 → 原始 JSONL
                                                               ↓
基准 JSONL ───────────────────────────────→ 数据校验 → 分组、分位数、回归报告
```

[评测模块](../internal/bench/suite.go)复用[原生采样器](../internal/bench/run.go)和[计时边界](observability.md)。一次运行只加载一份权重并串行生成，完成该模型的全部用例后释放。测量范围不包括 TB、HTTP、并发吞吐和网络。

## 从样本建立基准

从仓库根目录运行。默认[清单](../benchmark/smoke.json)使用 .local/qwen.gguf，包含单轮和多轮英文用例。首次使用可运行 task example:qwen:fetch 和 task llama:fetch。BENCH_HOST 由操作者填写，用于区分机器、芯片和动态库版本。

```sh
mkdir -p .local/bench
task bench:suite ROUNDS=20 BENCH_HOST=mac-m4-b13171 > .local/bench/base.jsonl
task bench:report INPUT=.local/bench/base.jsonl > .local/bench/base.json

# 切换到候选版本，在同一设备上重复
task bench:suite ROUNDS=20 BENCH_HOST=mac-m4-b13171 > .local/bench/new.jsonl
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
- contains 可选，按区分大小写的子串检查可见文本。未通过即停止，丢弃不完整输出。输出 JSONL 记录权重和用例摘要、可见文本摘要及计时，不写提示和正文。此检查只覆盖明确的行为断言。
- 模型名、用例名和 BENCH_HOST 会进入报告，避免填写敏感信息。用例摘要覆盖名称、消息、输出上限和断言。

## 比较语义

[报告实现](../internal/bench/report.go)按模型标签、用例、冷或热或无缓存分组。校验声明的工作负载数、轮次唯一性、配对、缓存记账、输出一致性。不同硬件标签、系统架构、Go 版本、GOMAXPROCS、模型摘要、模板摘要、渲染器、用例摘要、轮数、设备、卸载层数、后端、量化或窗口等配置拒绝直接比较。代码提交允许不同。机器型号和动态库构建不会自动识别，请为每套环境设置稳定且唯一的 BENCH_HOST。

分位数使用最近秩法，取排序后第 ceil(p × N) 个值。报告列出 TTFT 和总耗时 P50/P95、可用时的 llama.cpp 预填充 P50 和解码速率 P50。open_ms 在每组中重复展示一次加载的耗时，不参与回归判定。change_percent 为相对基准的原始变化百分比，吞吐量增长是改善。

默认容差 10%，可设置 TOLERANCE 为 0 至 100。任一延迟增幅或吞吐降幅超过容差、输出摘要或停止原因变化、输入输出 token 数变化、实际命中数变化均导致非零退出。兼容但存在回归时仍输出报告，failures 指出具体指标。缺失或不可比的数据直接报错。该默认值是演示配置。少量样本的 P95 很容易受系统负载干扰，正式阈值应在固定设备和功耗条件下多次测量后确定。

## 后端横向对比

```text
固定权重 + 固定提示 → 每个引擎独立子进程 → 预热丢弃 → N 轮采样 → 中位数与范围 → 表格 + JSON
```

[对比实现](../internal/bench/backends.go)和[命令](../script/bench/main.go)回答“同一个模型和提示，自持 `llama` 绑定与 GoInfer CPU 各需要多少时间”。命令为 `task bench:backends`，可用 MODEL、LIB、ENGINES=llama,cpu（`own` 仍作为 `llama` 的别名接受）、REPS=3、PROMPTS=128,1024、TOKENS=64、THREADS=8、JSON=path 覆盖。

- 每个引擎在独立子进程中加载和推理。模型加载时间、`VmHWM` 峰值 RSS 不会跨引擎累计；自持绑定的进程级库句柄也只需要在一个进程内固定。
- 加载时间只覆盖打开模型（`Open`/`OpenCPU`），不含首次请求建立上下文。每个提示先发一次丢弃的预热请求，再记录 REPS 次。
- 请求使用 greedy 采样（temperature 0）、关闭前缀和会话缓存，并断言零缓存命中、恰好生成 TOKENS 个 token；否则该引擎标记 failed 并给出原因，不写入可比的样本。
- TTFT 取请求观测器的首 token 时间；prefill_tok/s 统一定义为 prompt_tokens / TTFT，包含上下文建立和首 token 采样，因此可跨引擎比较；decode_tok/s 取观测器；wall 为 `Chat` 的墙钟时间；峰值 RSS 为子进程 `VmHWM`。
- 提示文本由所有引擎共享。运行前用第一个可用引擎在真实分词器上反复试探，把填充文本标定到目标 token 数；表格同时给出目标与实际 token 数。
- 缺少或无有效 `-lib`/`YZMA_LIB`/受管 `lib/` 目录的 llama 引擎标为 unavailable 并打印原因，其余引擎继续；库存在但模型、内存或绑定初始化失败标为 failed。CPU 路径始终尝试。只要有一个引擎完成测量命令就成功。每个引擎子进程默认有 10 分钟上限，避免加载或推理挂死拖住整轮。
- 报告记录机器、核数、起止 loadavg 和线程数。共享主机上时间波动大，应先看 loadavg 与 min-max 范围再比较；正式基线应在固定负载下重复采样。THREADS 取 1-8（默认 8），因为 llama.cpp 原生线程上限为 8，允许更多会让 CPU 路径单独受益而失真。峰值 RSS 依赖 Linux `VmHWM`，其他平台显示 `-`。
- 表格写 stderr，JSON 写 stdout，因此 `task bench:backends > report.json` 两者都可用；`JSON=path` 额外落盘。单元测试覆盖统计、提示构建、表格和缺库拒绝路径，真实基线见 [HISTORY](../HISTORY.md)。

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

**采样**　每个间隔汇总一次进程与模型状态，写入 `samples.jsonl`，末尾输出 `summary.txt` 和 `summary.json`。模型维度把各副本相加；设备账本从 `/healthz` 读取，因为共享 VRAM 账本不按模型导出。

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
CGO_ENABLED=0 go run ./script/soak -duration 5m -lib lib/b13171/linux-amd64-cpu \
  -sessions 0 -kv-offload-mib 0 -embed-model /path/bge-small-en-v1.5-q8_0.gguf
```

**结果**　2026-12-15 在两副本 Qwen2.5-0.5B Q8_0（GoInfer CPU，80 逻辑核，247 GiB）上跑满五分钟，并在 2 分 30 秒加入 Q4_K_M：2,566 次请求、0 失败、0 服务端错误；goroutine 8 → 9（峰值 262），fd 9 → 9，会话 TTL 后为 0，请求环始终 64/64，卸载峰值 62.3 MiB RAM 加 61.4 MiB 磁盘且未超预算，SIGTERM 退出码 0、卸载目录清空。RSS 在 230 秒后稳定于 4.11 GiB，Go heap 随在途工作区在 1.7–3.7 GiB 间振荡、最终 2.77 GiB；增长来自新增模型和请求工作区，不是泄漏。详见 [HISTORY](../HISTORY.md#2026-12-15--持续浸泡泄漏测试)。

## 端到端冒烟矩阵

单元测试逐个覆盖了新能力，但模板、路由、缓存、媒体输入和进程生命周期组合后的回归只有在一次真实运行里才会暴露。[script/e2e](../script/e2e/main.go) 用[小模型配置](../script/e2e/e2e.yaml)跑一条固定顺序的冒烟矩阵：非流式与流式聊天、强制工具调用、思考预算、双副本前缀缓存路由、批量、LoRA 选择、KV q8_0、嵌入、视觉、音频、文生图、img2img、`/metrics`、`/debug/requests`、二进制 serve/SIGTERM 排空，以及 `validate` 与 `pull --dry-run`。

**运行**　`task e2e`，或 `CGO_ENABLED=0 go run ./script/e2e`。`--list` 打印步骤、分组和说明；`--only chat,vision` 只跑指定步骤。每一步自包含：缺少权重、投影文件或动态库时以缺失路径跳过，不计失败。模型角色通过 YAML 的 `env` 与 `default` 解析，默认路径指向 `.local/`；也可用 `--root` 改变仓库根。生成的图片写到 `--out`（默认临时目录）。

**取舍**　矩阵默认使用真实本地权重和真实动态库，而不是假后端：假后端已经由单元测试和压力套件覆盖，这里要验证的是真实加载、真实分词与真实 HTTP 形状。为了把总时长压在一分钟左右，聊天/工具/思考/批量/副本走 GoInfer CPU，只有 KV 量化、LoRA、嵌入、视觉、音频和生图需要 llama.cpp/sd.cpp；副作用是缺少动态库时这六步跳过，其余步骤仍可运行。各步骤自包含会重复加载权重（0.5B 模型约 1 至 3 秒），换取 `--only` 的独立可执行性和失败隔离；图片步骤共享一个 Manager，避免重复加载 sd.cpp。

**判定**　每条聊天路径要求非空文本和有效 token 计数；工具调用要求 `finish_reason=tool_calls` 和 `city=Paris`；思考预算要求存在 thinking 块且受预算限制的推理短于不限额运行；副本路由要求第二次相同前缀请求的 `cached_tokens>0` 且至少一次 cache-hit 路由；KV 要求状态报告 `q8_0`；嵌入要求 384 维 L2 归一化且相关句余弦大于无关句；视觉要求识别红色；音频要求识别报纸出版方；生图要求可解码的 256×256 PNG，img2img 要求结果与输入不同；`/metrics` 要求严格解析出 `tingly_infer_requests_total`；请求环要求记录数增长且不含提示文本。CLI 步骤要求进程退出码为 0，排空步骤还要求排空期间新请求被拒绝而进行中的流正常收到 `[DONE]`。

## 一键试用与示例权重


`task serve:qwen|hy` 获取示例权重（HY 另装并检查 llama.cpp）、构建并在前台运行 worker；`task curl:qwen|hy` 对运行中的 worker 等待 `/healthz`、从 `/v1/models` 读取模型 ID 并做 curl 冒烟检查。逻辑放在 [script/try/try.sh](../script/try/try.sh)，Taskfile 只传变量。脚本调用已有任务（example:*:fetch、llama:fetch、llama:check、build），不复制构建参数。

**取舍**　最初是单个 try:qwen/try:hy，在后台启动 worker、测完由 trap 停止。按用户要求拆成 serve 与 curl：服务可长驻，反复测试不必每次重新加载，日志直接在前台可见，也不再需要 KEEP 与进程清理。代价是要开两个终端。检查用 temperature 0 和关键字（北京、公园、Paris）判断答案，比只判断非空更能发现模板或分词错误；换用其他权重时关键字可能不再成立，应换示例而非放宽检查。关键字不能区分模型（Qwen 0.5B 也能通过翻译检查），所以 curl 优先选名称匹配的模型 ID，并在未找到时打印警告。serve 在获取和构建之前检查端口，有任何 HTTP 应答即失败。所有 curl 带 `--noproxy '*'`：曾在设置 http_proxy 而无 no_proxy 的 shell 中把代理的应答误判为端口占用。DRY_RUN=1 只打印可复制的命令，令牌以 `$TINGLY_INFER_API_KEY` 代替。脚本需要 Bash、curl 和 jq，Windows 原生 shell 不支持。

**模型下载（hfcache）**　示例、`serve:*`/`curl:*` 与手动下载统一经公共包 [`hfcache`](../hfcache/doc.go)，再由 [`internal/modelfetch`](../internal/modelfetch/modelfetch.go) 以固定摘要和大小上限校验后硬链接发布到 `.local`。缓存按 HF_HUB_CACHE、HF_HOME/hub、XDG_CACHE_HOME/huggingface/hub、~/.cache/huggingface/hub 的顺序查找，命中任一即复用，新下载写入第一个；布局与 huggingface_hub 相同（`models--org--name/{blobs,snapshots,refs}`），可与 `huggingface-cli` 互换；跨文件系统时复制。endpoint 来自 HF_ENDPOINT，默认官方站，可带路径前缀；元数据、分页、`resolve/` 与重定向都走该地址。HF_HUB_OFFLINE=1 或 `task fetch OFFLINE=1` 只读缓存。`SHA256` 由示例清单或调用方固定，`MAX_BYTES` 在写入前按文件树或响应头大小拒绝超限文件；提供摘要时经临时硬链接重算，校验的即是发布的字节。硬链接与 hub blob 共享 inode，就地改写 .local 下的文件会同时改坏缓存；GGUF 按只读使用，需要修改时先复制。缓存命中与固定摘要不符时，丢弃该 snapshot 条目（obsolete 的 blob 一并删除）并重新下载，而不是永久失败。每次下载打印实际 endpoint、缓存根与命中/下载。多分片仓库按 `Options.Concurrency` 并行取文件（默认 4，上限 16；单文件内部不切分），每个文件仍保留独立锁、`.incomplete`、Range 续传与 LFS 摘要校验，快照仍只在全部成功后原子安装；一个文件失败会取消其余文件的请求，已完成 blob 与可续传分片留在缓存。并发只叠加文件之间，不改变两个进程不重复下载同一分片的保证。假服务器（12 个文件、其中 8 × 1 MiB 分片、每分片约 140 ms 人为延迟）上，串行 1.18 s（7.2 MB/s），默认并发 0.35 s（23.9 MB/s，3.3×），16 路并发 0.19 s（43.6 MB/s，6.0×；实际峰值受文件数限制为 12），见 [HISTORY](../HISTORY.md#2026-12-16--并行下载-hf-分片)。这一层只提供并发能力，收益需要一次 `Resolve` 或带文件列表的 `Download` 覆盖多个文件。批量 CLI 路径现在都经过 `modelfetch.FetchMany`：`task fetch FILES=... DESTS=...`、`deploy pull`（同一仓库/提交的 source）与 `script/image`（同仓库组件一组，跨仓库组并行）。每组只取一次仓库元数据与文件树，组内文件按上面的并发下载，全部校验后再逐个落盘。`internal/modelfetch` 的假服务器基准（7 个文件、4 × 64 KiB 分片、每文件 40 ms 延迟）上，串行逐文件调用 323 ms（0.81 MB/s），批量一次调用 91 ms（2.90 MB/s，3.6×）；热缓存两者都在约 1.5–2.4 ms，批量少约 200 次分配，差异在噪声内，见 [HISTORY](../HISTORY.md#2026-12-16--批量下载-cli-路径)。详见 [GUIDE 的模型下载](../GUIDE.md#模型下载hfcache)。

验证：`go test ./hfcache` 覆盖并行请求确实重叠、显式并发上限与 16 路封顶、单文件失败取消慢速兄弟且不安装快照、失败后重试成功、进度回调无缺口且 `TotalBytes` 单调、两个并发 resolver 每个分片只下一次、内容相同的两个路径共享一个 blob 只下载一次、`Logger` 串行与预取消上下文；既有测试继续覆盖摘要/大小不符、离线、镜像、续传与锁。`go test ./internal/modelfetch` 覆盖镜像下载、离线命中（镜像零请求）、下载前大小拒绝、缓存命中后的摘要恢复、拒绝覆盖与嵌套文件；批量测试覆盖一次调用只取一次 revision/tree、四个文件确实并发、单文件失败/摘要不符时取消兄弟且不落任何目标、已存在目标在联网前拒绝、离线缺缓存，以及 `Benchmark(PerFile|Batched)Download` 的前后对照；`go test ./script/example/qwen ./script/example/hy` 用本地假镜像验证两个 fetch 的仓库/提交/文件接线。真实 Qwen2.5 Q8_0 按 hub 布局放入 HF_HUB_CACHE 后，`HF_HUB_OFFLINE=1 task example:qwen:fetch` 输出 cache hit 并以同 inode 硬链接发布。`go test ./script/try` 以 dry-run 检查四个组合的步骤、endpoint 与缓存提示、代理绕过与令牌脱敏。serve:qwen 加 curl:qwen 实测通过（含设置 http_proxy 的 shell）；HY 权重未在本机，serve:hy 与 curl:hy 只验证了 dry-run 和端口占用路径。
