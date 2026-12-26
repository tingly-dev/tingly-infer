# 控制面与能力契约

## 当前实现

[Backend](../internal/runtime/runtime.go) 要求 ID、Capabilities、Chat、Close。已有外部实现升级时要补充 Capabilities 方法。
Runtime 额外提供 Status、ChatSession、ForgetSession 和独立服务入口。CPUOptions 是沿用的加载配置名，两个正式后端都使用它。

| 决策时点 | Infer 掌握的决定 | 引擎负责的动作 |
|---|---|---|
| 加载前 | 识别权重，校验上下文、并发、会话、设备和量化组合 | 报告可用设备、模板和加载结果 |
| 加载后 | 针对当前模型发布能力，配置准入与缓存池 | 持有模型、分配权重和计算资源 |
| 每次请求 | 策略检查、队列、KV 租用、输出预算 | 执行预填充和解码 |
| 结束或取消 | 释放槽位，决定 KV 保留、淘汰或丢弃 | 结束计算，释放或保留相应上下文 |

[control.go](../internal/runtime/control.go) 的 resolve 固定单次加载的策略。newEndpoint 在后端初始化成功后组合模板和实例配置。Runtime.Chat、CPU.Chat、ChatSession、HTTP 共用 endpoint.run。
策略只会收紧已有能力。修改策略需要重建实例，目录 SIGHUP 沿用原配置。

## 能力与状态

- Capabilities.Streaming、Tools、Thinking 描述模型的可用接口。Tools 表示存在工具处理路径，不能保证任意 schema 或自动选工具的质量。Thinking 表示支持显式开关。
- SessionCache、DynamicBatch、CPUBatch 和 LayerOffload 描述该实例已经配置的功能。LayerOffload 表示已选择 llama 设备并提交了非零请求，实际放置需看 GGML 日志。
- Runtime.Status()、Directory.Status() 和 GET /healthz 的 models 条目共用 Status。读取时复制值，动态计数仅供观察。接口保留原有 backend、quant、resident 等字段。会话仅显示数量、容量和空闲期限。llama 实例另有 `kv`：配置的 `type`、每 token 与每槽的估算字节（窗口对齐到 256）、槽数和合计；GoInfer、编码器-only 和缺少注意力几何的头部省略该对象，避免把未知当成零，见[KV 量化](resources.md#kv-量化)。
- Status.admission 统计未进入执行槽的请求：rejected 为队列已满被拒，displaced 为被更高优先级请求挤出队列，timed_out 为等待超时。batch_stats 报告每步预算和取消丢弃数，见[批内优先级与取消](resources.md#批内优先级与取消)。
- ChatOptions.Priority 决定准入和 llama 组批的先后，默认 0。只有 Go 调用方可以设置，独立 HTTP 服务拒绝请求体中的未知字段，包括 priority。
- policy 与 capabilities 分开报告。例如 tools=true 且 disable_tools=true 时，请求会收到 ErrPolicy。查看能力不能代替实际准入。

## 运维缓存接口

[admin.go](../cmd/tingly-infer/admin.go) 在独立服务的控制面新增 `POST /admin/cache/flush`、`POST /admin/cache/forget` 与 `GET /admin/sessions`，挂载条件与 `/admin/reload`、`/admin/drain` 完全相同：只有设置 TINGLY_INFER_API_KEY 时存在，且在其 bearer 之后；请求方法错误返回 405 与 `Allow`。

接口只是既有池操作的 HTTP 外观，不改变请求路径。[Runtime](../internal/runtime/admin.go)、Directory 与 Manager 实现同一 `FlushCache`/`ForgetCache`/`ForgetCacheSession`/`CacheSessions` 契约：Manager 按模型和副本汇总并解析多副本 `rN.` 句柄，Runtime 只作用于自己的模型，Directory 在当前快照的 active 引用内操作以免与 Reload 竞争。flush 只清理自动前缀及其已卸载副本，在途租用只标记 `discard`；显式会话由 forget 撤销。未知模型返回 404，身份遗忘幂等返回 200，未知会话句柄返回 404，租用中返回 409，已关闭返回 503。隔离 worker 的前缀 flush 与列表标记 `unsupported`，身份/会话 forget 转发到子进程并标记 `remote`。

`Status.CacheAdmin` 与 `/metrics` 的 `cache_flushes_total`/`cache_forgets_total` 及对应条目计数记录管理动作；每个动作写一行审计日志，`actor` 是 bearer 头摘要，不含 Scope、身份、句柄或凭据。字段、默认值与脱敏规则见[运维缓存管理](prefix.md#运维缓存管理)与 [GUIDE](../GUIDE.md#缓存管理与会话查看admincacheadminsessions)。

## 启动配置

| Go 字段 | Worker 参数 | TB 原生环境变量 | 默认 |
|---|---|---|---|
| Policy.MaxOutputTokens | -max-output-tokens | TINGLY_INFER_MAX_OUTPUT_TOKENS | 0，使用模型窗口 |
| Policy.DefaultMaxTokens | -default-max-tokens（YAML spec.runtime.defaultMaxTokens） | 未开放 | 0，使用 4096 |
| Policy.DisableTools | -disable-tools | TINGLY_INFER_DISABLE_TOOLS | false |
| Policy.DisableThinking | -disable-thinking | TINGLY_INFER_DISABLE_THINKING | false |
| Policy.ContextOverflow | -context-overflow（YAML spec.runtime.contextOverflow） | 未开放 | error，超额拒绝；truncate 裁剪最旧轮次与系统提示 |
| SessionTTL | -session-ttl | 未开放 | 0，启用 sessions 后默认 5m |
| Parallel / Batch | -parallel / -batch | TINGLY_INFER_PARALLEL / TINGLY_INFER_BATCH | 1 / false |
| BatchTokens | -batch-tokens | 未开放 | 启用批处理时 256 |
| DeviceBudget | -device-mib / -device-context-mib / -device-limits（YAML spec.resources.deviceMiB / deviceContextMiB / deviceLimits） | TINGLY_INFER_VRAM_MIB / TINGLY_INFER_VRAM_CONTEXT_MIB（TB v0.2.0 旧名） | 不启用 |

正的输出上限必须小于有效窗口。Inkling 先将窗口收紧到 512。输入和输出总预算仍在分词后校验。超出时由 `Policy.ContextOverflow` 决定：`error` 拒绝并返回 `context_length_exceeded`，`truncate` 删除最旧的完整轮次、再按码点裁剪系统提示词，丢弃的 token 记入 `truncated_tokens` 和指标；带图像或音频的请求始终报错，不裁剪媒体。规则与审计见[上下文溢出策略](generation.md#上下文溢出策略)。独立 HTTP 请求省略 max_tokens 时，预算取剩余窗口、DefaultMaxTokens 和 MaxOutputTokens 的最小值，不会因策略上限被拒，见[默认输出长度](generation.md#默认输出长度)。原生 Go 调用方须显式传入 MaxTokens。
禁用工具同时拒绝工具定义、assistant 的调用历史和 tool 回传。禁用思考拒绝显式打开开关，不能保证模型内部没有推理过程。

## 批量推理

离线任务（分类、评测、批量翻译）使用 [batch.go](../internal/runtime/batch.go) 的 `Runtime.BatchChat`，或 `Manager.BatchChat(model, ...)`，而不是并发敲打单请求端点。每项自带 ID、消息、选项和限时；结果按输入顺序返回，单项错误只写入该项的 `Err`，不会让整批失败。

**调度**　项先按 `Options.Priority` 从高到低排序，同值保持输入顺序，再按 `CPUOptions.BatchTokens`（动态合批的每步 token 预算，默认 256；未开合批时回退 256，按字节/4 估算提示词 token）和模型并发槽切成块，逐块提交。每项强制改为 `PriorityBackground` 进入同一优先级准入队列，复用按步合批；排队时交互请求仍排在其前面。准入层为后台请求保留 `max(1, parallel-1)` 个并发名额，交互式 Chat 在 parallel > 1 时始终有空槽；代价是批处理最多使用 `parallel-1` 个槽，并行度为 1 时只能与交互请求轮流使用唯一槽位。`BatchOptions.Concurrency` 只能进一步收紧。

**期限与取消**　总期限来自调用方上下文或 `BatchOptions.Deadline`；`BatchRequest.Timeout` 覆盖 `BatchOptions.ItemTimeout`，只影响该项并作为单项错误返回。整体取消或超时会停止未完成项，逐项写入上下文错误，并由 `BatchChat` 返回该错误。`OnProgress` 报告完成数/总数，`OnResult` 按输入顺序交付已完成项；回调返回错误会取消剩余项。回调在运行时读锁或管理器租约内执行，不能关闭实例。

**开发入口**　`POST /v1/batches` 接受内联 JSON（`{"model": ..., "requests": [...]}`），返回同序结果。请求体上限 1 MiB、最多 1024 项，超出返回 400；未知模型 404，单项策略或生成错误仍以 200 返回并写在对应条目。这里只用于本机联调，文件上传、持久任务和对外协议由 TB 负责。HTTP 未指定 `max_tokens` 时与 Chat 一样按剩余窗口和部署默认值取预算。

**验证**　TestBatchOrderAndUsage、TestBatchPartialFailure、TestBatchDeadline、TestBatchCancellationStopsItems、TestBatchPerItemTimeout、TestBatchPriorityOrder、TestBatchTokenChunks、TestBatchProgressAndOrderedStream、TestBatchDoesNotStarveInteractive 和 TestBatchHTTP 使用假后端覆盖顺序、单项失败、期限、取消、优先级、分块、回调与 400 上限。TestBatchReal 在本地 Qwen2.5 0.5B Q8_0 上比较 8 条短提示的批次与串行结果，输出逐字一致，耗时见[实验记录](../HISTORY.md#2026-12-15--批量推理-api)。该 CPU 主机上合批没有缩短总耗时，后台名额还少用一个槽；合批次数不能替代吞吐结论。

## 失败与验证

策略及能力检查早于占用槽位，因此被策略拒绝的请求不会排队或驱逐 KV。模板、历史和实际 token 数的检查发生在准入后。
独立 HTTP 对 ErrPolicy、ErrUnsupported 返回 400，ErrBusy 返回 429，ErrStale 返回 409；上下文超限返回 400，`code` 为 `context_length_exceeded`，`param` 为 `messages`（旧补全为 `prompt`）。提交首帧后只能终止流并发送错误。TB 使用自己的转发错误处理。
验证入口见 [control_test.go](../internal/runtime/control_test.go)、[runtime_test.go](../internal/runtime/runtime_test.go)、[TB 原生客户端测试](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/internal/client/native_test.go)。
