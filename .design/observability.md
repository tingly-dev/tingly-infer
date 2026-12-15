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

各项存在包含关系，不能直接求和。GoInfer 的上游生成接口未暴露 logits 边界，因此省略 llama.cpp 专有阶段。没有首 token、可见文本或有效速率时对应可选字段省略。失败时可保留部分生成计数，缓存统计以成功返回的结果为准。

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
| KV 卸载 | `kv_offloads_total`、`kv_offload_disk_spills_total`、`_restores_total`、`_restore_failures_total`、`_rejected_total`、`_evictions_total`、`_entries`、`_ram_bytes`、`_disk_bytes`、`_ram_budget_bytes`、`_disk_budget_bytes`、`_pending_writes`、`_writing_bytes`、`_write_failures_total` | Status.KVOffload（进程级 process_host_bytes 只在 Status 中报告，不按模型重复导出） |
| 隔离子进程 | `worker_up`、`worker_crashes_total`、`worker_hangs_total`、`worker_restarts_total`、`worker_restart_failures_total` | Status.Worker，只对开启 Isolation 的实例导出，见[故障隔离](isolation.md) |
| 放置 | `placement_estimated_bytes{device}`、`placement_measured_bytes{device}`、`placement_device_total_bytes{device}` | 最后一次 GPU 加载 |
| 副本路由（仅 Manager） | `route_decisions_total{reason}`（`cache_hit`、`least_loaded`、`affinity`）、`route_saved_tokens_total` | ManagedStatus.Route |
| 请求 | `requests_total{outcome}`、`prompt_tokens_total`、`cached_prompt_tokens_total`、`completion_tokens_total` | Metrics |
| 嵌入 | `embedding_requests_total{outcome}`、`embedding_input_tokens_total`；排队、总耗时与输入 token 直方图复用下方请求直方图 | Metrics，见[嵌入请求](generation.md#嵌入请求) |
| 请求直方图 | `request_queue_wait_seconds`、`request_duration_seconds`、`request_time_to_first_token_seconds`、`request_decode_tokens_per_second`、`request_prompt_tokens`、`request_completion_tokens` | 单次 Sample |

所有序列带 `model` 和 `replica`。单模型、CPU 和目录模式的 replica 固定为 `0`。另有 `state`、`outcome`、`reason` 三个固定枚举和 `device`（GGML 设备名）。排队与总耗时覆盖全部请求，首 token、解码速率和 token 数只统计成功请求，口径与上文 Metrics 一致。时间换算为秒，MiB 换算为字节，符合 Prometheus 基本单位。未启用的功能（无合批、无前缀缓存、未配置卸载、CPU 加载无放置）省略对应指标族。未加载的副本只输出生命周期和请求指标。副本路由计数随副本重载从零开始，原因与权重见[多副本缓存局部性路由](prefix.md#多副本缓存局部性路由)。

### 决策：手写文本输出，挂在已有鉴权之后

- 问题：worker 和 Go API 只有 `/healthz` JSON 与 `Runtime.Metrics()` 累计值，没有可被 Prometheus 抓取的端点，也缺少延迟分布。
- 约束：保持 `CGO_ENABLED=0` 和较小的依赖面；标签基数必须有界，不能出现租户、用户、会话、Scope、凭证或会话句柄；TB 需要能在进程内读取。
- 方案一：引入 `prometheus/client_golang`。注册表、Collector 和 OpenMetrics 协商齐全，但会带入 protobuf、procfs、client_model、common 等多个间接模块，且需为每个 Status 字段维护 Collector 生命周期。
- 方案二（采用）：手写约 170 行的 0.0.4 文本输出，每次抓取时从 Status 和 Recorder 的快照生成。只需要 gauge、counter、histogram 三种类型，格式稳定，转义规则只有反斜杠、引号、换行三条。
- 鉴权：`/metrics` 注册在与 `/healthz` 相同的 mux 上，因此 `TINGLY_INFER_API_KEY` 下的 RequireBearer 或 TrustIdentity 同样保护它，不另设匿名端点。TB 内嵌时由 TB 决定挂在哪个受保护的路由上。
- 标签：标签只来自运营方配置或代码：模型 ID、副本序号、GGML 设备名、固定的 state 和 outcome 枚举。请求上下文中的身份、前缀 Scope 与会话键从不传入 metricSource。
- 代价：只支持文本格式，不支持 OpenMetrics、exemplar 和进程或 Go 运行时指标，需要时由 TB 用自己的注册表补充。直方图分桶固定，不可配置。runtime 层计数器（准入、合批、前缀、卸载）在每次加载后重新从零开始，Prometheus 的 `rate()` 会按计数器重置处理。Manager 为每个副本保留一个跨加载的 Recorder，所以请求计数和直方图在空闲卸载后仍然连续。输出先写入内存，生成失败时返回 500，不会给出被截断的 200 响应。Manager 与 `/healthz` 一样在管理锁内读取各副本状态，抓取间隔应为秒级以上。共享 VRAM 账本按设备而非模型统计，为避免重复计数，暂不导出，仍可从 `/healthz` 读取。
- 验证：[格式测试](../internal/observe/prom_test.go)用严格解析器（ParseText）检查 TYPE 分组、标签转义和直方图累计桶；[运行时测试](../internal/runtime/metrics_test.go)经 TrustIdentity 发出带租户、用户、会话、Scope、凭证和会话句柄的原生与 HTTP 请求，确认这些值不出现在输出中、标签名只在白名单内、未鉴权访问返回 401，并检查 Manager 副本状态、放置字节数以及卸载后直方图保留。2026-12-15 用 Qwen2.5 0.5B Q8_0 和 llama.cpp b13171 CPU 启动 worker，三个会话请求后 `/metrics` 输出 179 行，`kv_offloads_total` 为 2，三个会话句柄均未出现。

## 评测入口

多模型清单与 JSONL 报告见[评测套件](benchmarks.md)。

```sh
task bench MODEL=/path/to/chat.gguf ROUNDS=10 -- -context 512 -bench-tokens 32 > samples.jsonl
task bench MODEL=/path/to/chat.gguf ROUNDS=10 -- -bench-cache=false > uncached.jsonl
```

[采样器](../internal/bench/run.go)直接调用本地 Runtime，不启用监听。固定 capitals-v1 文本、贪心采样和单请求串行流程。默认预热一对并丢弃，随后每轮清除专用 Scope、冷跑、热跑。要求冷请求零命中、热请求正命中及文本相同。任一失败即返回非零状态，丢弃该次不完整文件。无序列回退的模型传 -bench-cache=false，每轮仅产生一条 uncached 记录。

冷指 KV 为空，模型与动态库保持加载。open_ms 是该进程一次 Open 的耗时，包含摘要计算，重复写在各行中。记录包含模型 SHA、系统架构、Go 版本、可用时的提交与修改标志、GOMAXPROCS、设备、窗口、量化、缓存状态、可选 Metal 计划和输出文本摘要。保留原始 JSONL，按同一硬件、库版本、模型、窗口、输出长度和阶段分组计算分位数。硬件型号及动态库构建信息需单独记录。样本用于建立性能基线，不评判回答质量。
