# 推理观测与基线采样

[观测模块](../internal/observe/trace.go)在请求进入 endpoint 后开始计时。原生 Chat、会话、目录和独立 worker 共用入口。不改变 OpenAI 或 Anthropic 协议。请求路由、鉴权、HTTP 解析及调用前已关闭的 Runtime 不计入。

```text
进入 → 准入排队 → 准备输入 → 初始化或回退 KV → 首次 logits → 首 token → 后续 token → 归还缓存
├────────────────────────── ttft_ms ──────────────────────────┤
                                                            ├─ decode_ms ─┤
├──────────────────────────────── total_ms ───────────────────────────────────────┤
```

| 字段 | 边界 |
|---|---|
| queue_ms | 等待准入的墙钟时间，包括被拒绝的等待 |
| prepare_ms | 进入到调用解码器，扣除排队，包含校验、模板、编码、工具约束和前缀查找 |
| backend_setup_ms | llama.cpp 从进入解码器至开始预填充，包含上下文分配或回退 |
| prefill_ms | llama.cpp 从开始处理未复用输入到首批可用 logits，含分块、合批等待和取回 logits |
| prefill_tokens_per_second | 实际新处理的输入 token 数除以 prefill 秒数 |
| backend_to_first_ms | 解码器调用至首个生成 token，包含上述阶段和首次采样 |
| ttft_ms / first_text_ms | 从入口分别计到首生成 token、首段可见文本。思考和工具调用会使这两个时间不同 |
| decode_ms / decode_tokens_per_second | 首至末生成 token，速率分子为输出数减一。流式回调阻塞会增加耗时 |
| total_ms | 入口到完成缓存记账及释放准入槽，包括末尾解析，排除观测回调 |
| prompt_tokens / cached_tokens / cache_write_tokens / output_tokens | 完整输入、实际命中、新保留输入、生成 token。无缓存时写入为零 |

各项存在包含关系，不能直接求和。没有 logits 边界的引擎（已删除的 GoInfer 后端曾是其一）省略 llama.cpp 专有阶段。没有首 token、可见文本或有效速率时对应可选字段省略。失败时可保留部分生成计数，缓存统计以成功返回的结果为准。

## 原生与 worker

```go
ctx = infer.WithObserver(ctx, func(s infer.Sample) {
    log.Printf("model=%s outcome=%s ttft_ms=%.2f cached=%d", s.Model, s.Outcome, s.TTFT, s.Cached)
})
result, err := r.Chat(ctx, messages, options, nil)
totals := r.Metrics()
```

回调在调用线程同步执行，需快速返回，避免在回调内关闭实例。计数器按实例累积，包含成功、失败、繁忙和取消。Busy 和 Canceled 是 Failed 的子集。成功请求贡献 token、首 token 时间和解码区间，所有请求贡献排队及总耗时。汇总解码速率为 1000 × DecodeTokens / Decode，分母为零时不报告。

`task start MODEL=... -- -observe` 将单请求 JSON 附在 stderr 日志中。观测数据不包含提示、输出正文、密钥、Scope 或会话句柄。现有 TB 可通过 Go 方法读取，也可抓取或内嵌下文的 Prometheus 指标，尚未接入 TB 的监控面板。

## Prometheus 指标

Runtime、CPU、Directory 和 Manager 的 HTTP 处理器在 `GET /metrics` 返回 Prometheus 文本格式（0.0.4），与 `/healthz` 同源。原生接入调用 `WriteMetrics(io.Writer)`，或用 `infer.MetricsHandler(src)` 挂到 TB 自己的路由。实现见[文本输出](../internal/observe/prom.go)和[指标映射](../internal/runtime/metrics.go)。

| 类别 | 指标（前缀 `tingly_infer_`） | 来源 |
|---|---|---|
| 生命周期（仅 Manager） | `model_state{state}` 枚举、`model_leases`、`model_loads_total`、`model_unloads_total`、`model_load_failures_total`、`model_last_load_duration_seconds`、`model_loaded` | ManagedStatus |
| 准入 | `admission_parallel`、`_active`、`_queue_capacity`、`_queued`、`_rejected_total`、`_displaced_total`、`_timed_out_total` | Status.Admission |
| 合批 | `batch_calls_total`、`_combined_total`、`_tokens_total`、`_deferred_total`、`_aborted_total`、`batch_step_tokens` | Status.BatchStats |
| 前缀与会话 | `prefix_cache_slots`、`_entries`、`_hits_total`、`_reclaims_total`、`_reused_tokens_total`、`_written_tokens_total`、`_pinned_entries`、`_breakpoints_total`、`_breakpoint_pins_total`、`_breakpoint_hits_total`、`_breakpoint_dropped_total`、`_breakpoint_evictions_total`、`sessions`、`session_limit` | Status |
| 缓存运维 | `cache_flushes_total`、`cache_flush_entries_total`、`cache_flush_inflight_total`、`cache_flush_offloaded_total`、`cache_forgets_total`、`cache_forget_entries_total`、`cache_forget_inflight_total`、`cache_forget_offloaded_total` | Status.CacheAdmin，见[运维缓存管理](prefix.md#运维缓存管理) |
| KV 缓存 | `kv_cache_bytes`、`kv_cache_slots`、`kv_cache_type{type}`（`f16`、`q8_0`、`q4_0`） | Status.KV，见[KV 量化](resources.md#kv-量化) |
| KV 卸载 | `kv_offloads_total`、`kv_offload_disk_spills_total`、`_restores_total`、`_restore_failures_total`、`_rejected_total`、`_evictions_total`、`_entries`、`_ram_bytes`、`_disk_bytes`、`_ram_budget_bytes`、`_disk_budget_bytes`、`_pending_writes`、`_writing_bytes`、`_write_failures_total`、`_unlink_failures_total` | Status.KVOffload（进程级 process_host_bytes 只在 Status 中报告，不按模型重复导出） |
| 隔离子进程 | `worker_up`、`worker_crashes_total`、`worker_hangs_total`、`worker_restarts_total`、`worker_restart_failures_total` | Status.Worker，只对开启 Isolation 的实例导出，见[故障隔离](isolation.md) |
| 放置 | `placement_estimated_bytes{device}`、`placement_measured_bytes{device}`、`placement_device_total_bytes{device}`、`placement_info{level,split_mode}`、`placement_host_bytes` | 最后一次 GPU 加载 |
| 副本路由（仅 Manager） | `route_decisions_total{reason}`（`cache_hit`、`least_loaded`、`affinity`）、`route_saved_tokens_total` | ManagedStatus.Route |
| 进程 | `process_goroutines`、`process_heap_alloc_bytes`、`process_rss_bytes`、`process_open_fds` | 每次抓取读取 Go 运行时（`runtime/metrics`，不停顿）；RSS 在 Linux 读 `/proc/self/statm`，macOS 经 purego 调用 libSystem 的 `proc_pid_rusage`（`RUSAGE_INFO_V2` 的 `ri_resident_size`），其他平台为 0；open fds 仅 Linux 读 `/proc/self/fd`，其他平台为 0 |
| 内存压力（仅 Manager） | `memory_pressure_state{state}`（`off`、`unknown`、`normal`、`pressure`、`critical`）、`memory_pressure_available_bytes`、`_total_bytes`、`_available_ratio`、`_actions_total`、`_probe_errors_total`、`memory_pressure_unloads_total{level}`（`pressure`、`critical`）、`memory_pressure_evictions_total{kind}`（`prefix`、`offloaded`）、`memory_pressure_offloaded_bytes_freed_total` | MemoryPressureStatus，见[操作系统内存压力](resources.md#操作系统内存压力) |
| 请求 | `requests_total{outcome}`、`prompt_tokens_total`、`cached_prompt_tokens_total`、`completion_tokens_total` | Metrics |
| 工具语法（聊天） | `tool_grammar_failures_total`、`tool_parse_failures_total`、`tool_repaired_total` | Status.ToolStats，见[工具调用语法约束](generation.md#工具调用语法约束) |
| 嵌入 | `embedding_requests_total{outcome}`、`embedding_input_tokens_total`；排队、总耗时与输入 token 直方图复用下方请求直方图 | Metrics，见[嵌入请求](generation.md#嵌入请求) |
| 生图 | `image_requests_total{outcome}`、`image_images_total`、`image_steps_total`、`image_megapixels_total`；`image_queue_wait_seconds`、`image_load_wait_seconds`、`image_context_seconds`、`image_sampling_seconds`、`image_vae_seconds`、`image_step_seconds`、`image_duration_seconds` | ImageStats，见[图像生成](image.md) |
| 请求直方图 | `request_queue_wait_seconds`、`request_duration_seconds`、`request_http_seconds`、`request_load_wait_seconds`、`request_time_to_first_token_seconds`、`request_decode_tokens_per_second`、`request_prompt_tokens`、`request_completion_tokens` | 单次 Sample |

所有序列带 `model` 和 `replica`。单模型、CPU 和目录模式的 replica 固定为 `0`。另有 `state`、`outcome`、`reason` 三个固定枚举、`device`（GGML 设备名）以及内存压力专用的有界标签 `level` 与 `kind`；进程级内存压力序列不带模型标签。排队与总耗时覆盖全部请求，首 token、解码速率和 token 数只统计成功请求，口径与上文 Metrics 一致。时间换算为秒，MiB 换算为字节，符合 Prometheus 基本单位。未启用的功能（无合批、无前缀缓存、未配置卸载、CPU 加载无放置）省略对应指标族。未加载的副本只输出生命周期和请求指标。副本路由计数随副本重载从零开始，原因与权重见[多副本缓存局部性路由](prefix.md#多副本缓存局部性路由)。

### 运维审计

`/admin/cache/flush`、`/admin/cache/forget` 与 `/admin/sessions` 每次处理都写一行审计日志：`tingly-infer admin action=<动作> actor=<摘要> model=<ID> ... counts ...`。`actor` 是 `Authorization` 头 SHA-256 的前 8 字节（16 位十六进制），由 RequireBearer/TrustIdentity 写入请求上下文，未鉴权的请求到不了这些端点。日志只包含动作、模型 ID、布尔过滤标记（是否带 Scope/身份、是否只删前缀/卸载副本、owner 是 http 还是 native）以及条目计数；Scope 原值、身份字段、会话句柄和凭据本身从不进入日志，与指标标签的脱敏规则一致。失败动作同样记录错误摘要。计数同时进入 `Status.CacheAdmin` 与上文指标，便于告警在频次异常时触发。

### 决策：手写文本输出，挂在已有鉴权之后

- 问题：worker 和 Go API 只有 `/healthz` JSON 与 `Runtime.Metrics()` 累计值，没有可被 Prometheus 抓取的端点，也缺少延迟分布。
- 约束：保持 `CGO_ENABLED=0` 和较小的依赖面；标签基数必须有界，不能出现租户、用户、会话、Scope、凭证或会话句柄；TB 需要能在进程内读取。
- 方案一：引入 `prometheus/client_golang`。注册表、Collector 和 OpenMetrics 协商齐全，但会带入 protobuf、procfs、client_model、common 等多个间接模块，且需为每个 Status 字段维护 Collector 生命周期。
- 方案二（采用）：手写约 170 行的 0.0.4 文本输出，每次抓取时从 Status 和 Recorder 的快照生成。只需要 gauge、counter、histogram 三种类型，格式稳定，转义规则只有反斜杠、引号、换行三条。
- 鉴权：`/metrics` 注册在与 `/healthz` 相同的 mux 上，因此 `TINGLY_INFER_API_KEY` 下的 RequireBearer 或 TrustIdentity 同样保护它，不另设匿名端点。TB 内嵌时由 TB 决定挂在哪个受保护的路由上。
- 标签：标签只来自运营方配置或代码：模型 ID、副本序号、GGML 设备名、固定的 state 和 outcome 枚举。请求上下文中的身份、前缀 Scope 与会话键从不传入 metricSource。
- 代价：只支持文本格式，不支持 OpenMetrics 和 exemplar，需要时由 TB 用自己的注册表补充。进程级指标只暴露 goroutine、Go 堆、RSS 与 fd 四个数值，堆来自 `runtime/metrics` 以避免 `ReadMemStats` 的停顿，RSS 在 Linux 读 procfs、macOS 经 libSystem 的 `proc_pid_rusage` 读取，fd 依赖 procfs，其余平台为零；它们无标签、每次抓取出现一次，供[持续浸泡测试](benchmarks.md#持续浸泡泄漏测试)判断泄漏。直方图分桶固定，不可配置。runtime 层计数器（准入、合批、前缀、卸载）在每次加载后重新从零开始，Prometheus 的 `rate()` 会按计数器重置处理。Manager 为每个副本保留一个跨加载的 Recorder，所以请求计数和直方图在空闲卸载后仍然连续。输出先写入内存，生成失败时返回 500，不会给出被截断的 200 响应。Manager 与 `/healthz` 一样在管理锁内读取各副本状态，抓取间隔应为秒级以上。共享设备账本按设备而非模型统计，为避免重复计数，暂不导出，仍可从 `/healthz` 读取。
- 验证：[格式测试](../internal/observe/prom_test.go)用严格解析器（ParseText）检查 TYPE 分组、标签转义和直方图累计桶；[运行时测试](../internal/runtime/metrics_test.go)经 TrustIdentity 发出带租户、用户、会话、Scope、凭证和会话句柄的原生与 HTTP 请求，确认这些值不出现在输出中、标签名只在白名单内、未鉴权访问返回 401，并检查 Manager 副本状态、放置字节数以及卸载后直方图保留。2026-12-15 用 Qwen2.5 0.5B Q8_0 和 llama.cpp b13171 CPU 启动 worker，三个会话请求后 `/metrics` 输出 179 行，`kv_offloads_total` 为 2，三个会话句柄均未出现；`TestProcessMetrics` 断言四个进程级指标始终出现，并在 Linux 与 macOS 上检查 RSS 为正值、在 Linux 上检查 fd 为正值。

## 请求追踪与 /debug/requests

**问题**　一个请求要经过 HTTP 解码、鉴权与身份、准入队列、模型加载或副本选择、前缀命中或 KV 恢复、预填充、解码和流式回调。原有观测只有聚合指标和单请求 `Sample`，没有请求级关联，排查“这次为什么慢”只能靠猜。批量与多副本场景下尤其无法把排队、加载和路由决策归到同一次请求。

**方案**　在 [observe](../internal/observe/request.go) 增加请求级 trace，用不可变 id 串起各阶段，记录决策而不记录内容。

| 字段 | 边界 |
|---|---|
| `request_id` | 受信任调用方可带 `X-Request-Id`（仅 1–128 个可见 ASCII 字符），否则生成 `req-` 加 24 位十六进制。非法值一律替换，避免换行或内容进入日志 |
| `at` | 请求进入被追踪阶段的时刻，用于在 ring 中排序 |
| `http_ms` | HTTP 解码、校验与鉴权到调用推理前；原生调用为零 |
| `queue_ms` / `priority` | 准入等待与实际准入优先级 |
| `load_ms` | 等待冷启动模型加载的墙钟时间，包含取消前的等待 |
| `replica` / `route` | 选中的副本序号与原因：`cache_hit`、`least_loaded`、`affinity` |
| `cached_tokens` / `prefix_restored` | 实际复用 token 数；KV 来自分层卸载恢复而非重新解码 |
| `prefill_ms` / `ttft_ms` / `decode_ms` / `decode_tokens_per_second` | 沿用原有 `Sample` 阶段 |
| `finish_reason` | 成功请求的 OpenAI 停止原因 |
| `prompt_bytes` / `prompt_hash` | 提示文本长度与 SHA-256 前 8 位，用于关联而不保留正文 |
| `renderer` | 本次请求使用的唯一提示渲染器：`chat`（[internal/chat](../internal/chat/doc.go) 结构化模板）、`jinja`、`llama` 或 `raw`；媒体提示可能是 `llama` 而文本提示是 `chat` |
| `identity` | 是否携带可信身份；身份值本身从不记录 |
| `image` | 是否为生图请求。以下字段只含数字，不含提示词或负向提示词 |
| `width` / `height` / `steps` / `cfg` / `count` | 规范化后的边长、采样步数、CFG 与请求张数 |
| `images` | 成功请求实际产出的图片数 |
| `init_image` / `inpaint` / `strength` | 是否从 init image 开始、是否带 mask 重绘，以及 img2img 的去噪强度；图像字节从不进入记录 |
| `context_ms` / `sampling_ms` / `vae_ms` | 文本条件与上下文构建、全部采样步的合计、VAE 解码到返回图片。采样按请求聚合，每步不单独建记录；`image_step_seconds` 直方图仍保留逐步分布。img2img 的 init image VAE 编码计入 `context_ms` |

**入口与传播**　[Begin](../internal/observe/request.go) 在 HTTP handler 或原生入口创建 pending trace；Manager 的 `serve`、副本的 `lease` 在同一 context 上记录路由与加载等待；`endpoint.run` 的 `Start` 采纳同一条记录并锚定生成阶段。Batch 的每一项用 `Detach` 与各自的 item id 建立独立记录，不继承批量请求。隔离 worker 通过 `ChatRequest.RequestID`/`EmbedRequest.RequestID` 收到同一 id，其 `Sample` 回传后主机只覆盖生成时间，不覆盖 id 与路由决策。

生图请求（`/v1/images/generations`、`/v1/images/edits` 与原生 `GenerateImage`）走同一套入口：`Manager.GenerateImage` 在路由和冷加载前 `Begin`，并用模型默认值补齐尺寸、步数、CFG 与张数；[runImage](../internal/runtime/image.go) 的 `Start` 采纳记录，在准入排队、加载等待、`conditioning` 到首个 `sampling`、每个采样步和 `vae_decode` 阶段写入同一条记录。原生 `sd.cpp` 进度里的逐步时间只求和，不按步建记录。是否有可用副本、排队被拒、冷加载失败或排队期间取消都在同一记录上结束，不会因为没有 endpoint 而丢失。编辑请求额外记录 `init_image`/`inpaint`/`strength`，同样只有布尔与数字。

**环与鉴权**　`-request-ring N` 或 `spec.server.requestRing` 启用进程级环形缓冲，`N` 默认 0 即关闭；启用后容量为 N，写满覆盖最旧记录并计数。计数器与直方图始终维护。`GET /debug/requests` 与 `/metrics` 注册在同一个 mux 上，因此受 `TINGLY_INFER_API_KEY` 下的 RequireBearer 或 TrustIdentity 保护。响应包含 `enabled`、`capacity`、`stored`、`dropped` 与最近的 `requests`。

**脱敏**　记录只含长度、摘要前缀、固定枚举和计数。提示正文、生成文本、身份值、Scope、凭证、会话句柄与图片数据从不进入 `Sample`、ring、日志或指标标签。`X-Request-Id` 是唯一由外部写入记录的自由字符串，长度和字符集受限。

**日志、错误与流**　`-observe` 输出的 `Sample` JSON 自然带 `request_id`。推理路由（chat、embeddings、images 和 batch 信封）无论成功或失败都返回 `X-Request-Id` 头；错误对象顶层带 `request_id`；SSE 的最终 chunk（带 `finish_reason`）和中断错误事件带 `request_id`。`/healthz`、`/metrics`、`/debug/requests`、鉴权失败和未知路径不设该头。指标不为请求 id 建标签或 exemplar，新增的 `request_http_seconds` 与 `request_load_wait_seconds` 直方图只描述阶段分布。

**TB 钩子**　`infer.WithObserver(ctx, func(Sample))` 在请求完成时同步交付同一条记录，TB 原生调用可直接收集；HTTP 入口可按需由 TB 决定是否暴露。字段只增不改，避免破坏现有回调。

**边界与代价**　ring 是进程级、近似的诊断缓冲，不替代 Prometheus 的长期计数。图像请求的阶段时间由进度事件划分：`context_ms` 从后端调用到首个采样步，`sampling_ms` 是各步 `StepSeconds` 之和，`vae_ms` 从 `vae_decode` 到返回图片（没有该阶段时退化为最后一个采样步到返回，含 PNG 编码）。排在路由前被拒绝的请求只进入 ring 与 observer，因为它们的计数器属于副本，此时还没有副本可记。哈希每个提示有 O(文本长度) 开销，相对推理可忽略；生图不哈希提示，只记数字参数。

**验证**　[observe 测试](../internal/observe/request_test.go)覆盖 id 校验、Begin/Start 采纳与嵌套、ring 覆盖顺序、并发写入与关闭时的计数器；[runtime 测试](../internal/runtime/trace_test.go)用假后端验证缓存命中、冷加载（含加载等待与副本选择）、排队（含优先级与等待时间）和取消记录的阶段字段，并证明提示与身份内容不出现在 `Sample` JSON、`/debug/requests` 响应中；HTTP 测试覆盖受信任 `X-Request-Id`、未鉴权拒绝、错误响应与 SSE 最终 chunk 的 id。[生图追踪测试](../internal/runtime/trace_image_test.go)用假引擎覆盖成功（context、聚合 sampling、VAE 与数字参数）、采样中途取消（保留已到达阶段、无 VAE）、冷加载失败与准入排队拒绝，每种请求只产生一条 ring 记录；编辑用例断言 `init_image`/`inpaint`/`strength` 进入记录且 ring 不含图像字节；脱敏测试证明提示与负向提示不进入 `Sample` JSON 或 ring。`CGO_ENABLED=1 go test -race ./internal/observe` 与新 runtime 测试通过。

## 结构化日志

**问题**　服务原先只用标准库 `log.Printf` 输出无结构文本：没有级别、无法只保留告警、字段靠字符串拼接，管道难以过滤。请求追踪已经给每个请求分配 id，但日志行与 `/metrics`、`/debug/requests` 之间没有共同的关联字段。

**方案**　新增 [internal/log](../internal/log/log.go)，仅包装标准库 `log/slog`，不引入外部依赖。进程在 `flag.Parse` 后按启动参数安装全局 logger；`internal/log` 同时提供 context 携带的 logger 与请求作用域，准入、路由、加载、解码和错误路径共用同一组字段，不逐层传参。

| 启动参数 | 取值 | 默认 |
|---|---|---|
| `-log-format` | `text` 或 `json` | `text` |
| `-log-level` | `debug`、`info`、`warn`、`error` | `info` |

隔离 worker 在解析任何参数前由主进程重新执行，因此父进程把同样的格式与级别放进 `TINGLY_INFER_LOG_FORMAT`/`TINGLY_INFER_LOG_LEVEL`，子进程启动时先安装 logger。请求完成行只由主机写一次，子进程跳过自己的完成记录，避免同一 `request_id` 出现两条副本归属不同的行；子进程的工具语法告警等其他记录仍按相同格式输出。

JSON 每行一个对象，`text` 使用同样的键值映射。所有时间均为 RFC3339 毫秒。

| 字段 | 边界 |
|---|---|
| `time` | 写入时刻，例如 `2026-12-16T00:13:47.336Z`；两种格式一致 |
| `level` | `debug`、`info`、`warn` 或 `error` |
| `msg` | 稳定的事件名，例如 `request`、`model_loaded`、`reloaded`、`drained` |
| `request_id` | 仅当 context 携带请求作用域；与响应头 `X-Request-Id`、错误对象和 `/debug/requests` 同值 |
| `model` / `replica` | 服务该请求的模型 ID 与副本序号；路由决定后由 Manager 写入作用域 |
| `route` | `cache_hit`、`least_loaded` 或 `affinity`，仅路由日志与请求完成行 |
| `kind` | `chat`、`embedding` 或 `image` |
| `outcome` | `ok`、`busy`、`canceled` 或 `error` |
| `duration_ms` | 从请求入口（HTTP 或原生入口）到完成，包含路由、冷加载和生成；单调时钟计算 |
| `http_ms` / `queue_ms` / `load_ms` / `ttft_ms` | 已测到的阶段耗时；为零时省略 |
| `prompt_tokens` / `output_tokens` / `cached_tokens` | 完整输入、生成与实际命中 token 数；嵌入请求只有 `prompt_tokens` |
| `error_class` / `error_code` | 失败请求的固定分类：`canceled`、`resource`、`rejected`、`backend`、`invalid` 及更细的 code（`busy`、`policy`、`unsupported`、`stale`、`worker` 等）。完整错误正文不进入请求行 |

冷启动使用两组记录。`model_stage` 带 `stage`（`stat`、`header`、`gguf`、`tokenizer`、`template`、`digest`）、`duration_ms` 与 `cached`；目录扫描时另带 `model`（检查点文件名）和 `workers`（并发上限），说明阶段属于哪个文件、池开多大。`model_scan` 在每次目录扫描结束时写一条，带 `models`、`workers`、`duration_ms`（含串行加载）与 `ok`，用于衡量整次冷启动。两者默认 `debug`，`-timing` 提升为 `info`。

**级别与事件**　成功请求记 `info`；`busy` 与 `canceled` 记 `warn`；其余失败记 `error`。副本路由决策记 `debug`，只含原因枚举；模型加载、卸载与重载记 `info`，加载失败记 `error`。`-log-level` 在 handler 层过滤，被过滤的记录不构造字段。

**脱敏**　请求行只由 `Sample` 的计数、时间和枚举字段，以及作用域的 `request_id`、`model`、`replica`、`route` 组成。提示正文、生成文本、身份值、`Authorization`、Scope、会话句柄、模型路径和图片数据从不写入。冷加载失败先经过 `redactPaths` 再记录；请求完成行只记错误分类，不记错误字符串。`X-Request-Id` 是唯一来自外部的自由字符串，仍受 1–128 可见 ASCII 限制。

**限流**　[Limiter](../internal/log/log.go) 按 key 在时间窗（默认 1 分钟）内只允许一条告警，下一条允许的行带 `suppressed` 计数；跟踪的 key 上限为 256，满时先清理过期项再淘汰窗口最早结束的 key，新原因仍能记录第一次。工具语法安装失败按“模型 + 原因”作为 key 调用 `WarnLimited`，替代原先按去重 map 只记一次的实现，既不会让同一模型刷屏，也能在窗口后看到累计次数。

**与指标、调试环的关系**　三者共享同一个 `request_id` 和一套有界字段，但用途不同：`/metrics` 是长期、可聚合的计数与直方图，适合告警和容量规划；`/debug/requests` 是进程内有界环形缓冲，保留最近 N 条完整 `Sample`，适合事后单请求排查；结构化日志是持续的事件流，可被采集、按级别过滤并按 `request_id` 与另外两者关联。`-observe` 仍然工作：它通过 `infer.WithObserver` 在请求完成时输出 `msg=inference` 与嵌套 `sample`，现在自动带 `request_id` 并遵守 `-log-format`/`-log-level`。

**验证**　[log 测试](../internal/log/log_test.go)解析 JSON，断言 RFC3339 毫秒、级别过滤、请求作用域的固定字段集合、`Detach` 不继承 id、文本格式与非法参数；限流测试注入时钟，验证重复只写一条、窗口结束后带 `suppressed=2`、不同 key 相互独立，以及满表时过期项与最早窗口的淘汰。[runtime 测试](../internal/runtime/logging_test.go)经真实 HTTP 入口发送带提示正文的请求，解析日志确认 `request_id` 等于响应头与客户端可见 id、包含 model/replica/duration、成功行无错误分类、提示正文不出现；原生失败请求覆盖 `error_class=rejected`、`error_code=policy` 与自动生成的 id；Manager 无可用副本时仍写出一条 `outcome=busy` 的请求行。

## 评测入口

多模型清单与 JSONL 报告见[评测套件](benchmarks.md)。

```sh
task bench MODEL=/path/to/chat.gguf ROUNDS=10 -- -context 512 -bench-tokens 32 > samples.jsonl
task bench MODEL=/path/to/chat.gguf ROUNDS=10 -- -bench-cache=false > uncached.jsonl
```

[采样器](../internal/bench/run.go)直接调用本地 Runtime，不启用监听。固定 capitals-v1 文本、贪心采样和单请求串行流程。默认预热一对并丢弃，随后每轮清除专用 Scope、冷跑、热跑。要求冷请求零命中、热请求正命中及文本相同。任一失败即返回非零状态，丢弃该次不完整文件。无序列回退的模型传 -bench-cache=false，每轮仅产生一条 uncached 记录。

冷指 KV 为空，模型与动态库保持加载。open_ms 是该进程一次 Open 的耗时，包含摘要计算，重复写在各行中。记录包含模型 SHA、系统架构、Go 版本、可用时的提交与修改标志、GOMAXPROCS、设备、窗口、量化、缓存状态、可选 Metal 计划和输出文本摘要。保留原始 JSONL，按同一硬件、库版本、模型、窗口、输出长度和阶段分组计算分位数。硬件型号及动态库构建信息需单独记录。样本用于建立性能基线，不评判回答质量。
