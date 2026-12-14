# 资源管理

## 跨请求 KV

[会话池](../internal/cache/sessions.go) 通过 cache.State 的 Match、Retained 和 Dispose 查找及释放状态。认证域、租用、TTL、LRU、失败丢弃和主动释放遵循[生命周期](lifecycle.md)。GoInfer 状态由 Go 回收，llama.cpp 在池删除条目时释放 context。关闭实例先排空请求、关闭池，再释放模型。未传 [Prefix](prefix.md) 的普通 Chat 不查找会话。TB 本地任务默认开启[自动前缀复用](gateway-usage.md)。

[llama 适配](../internal/backend/llamacpp/kv.go) 为每个显式会话延迟创建一个 context。保存成功 Decode 的 token ID，包括已回送的生成 token。最后一次采样可能尚未回送。每轮重新编码完整历史，取与已解码序列的最长相同前缀，最多保留新输入长度减一。移除后缀再计算最后一个输入位置以刷新 logits。不能局部删除时清空重算，底层报错时废弃会话。采样和工具约束每轮重建。CachedTokens 只记实际跳过的位置。

适用 Qwen2.5（含 Q4）、Qwen3、SmolLM。新架构须确认支持回退，Qwen3.5 和 Inkling 未开放。设置 -sessions 1 后按[会话协议](lifecycle.md)显式传句柄。运行 YZMA_LIB 和 TINGLY_QWEN 指向本地库与模型的 `go test -run TestLlamaReuse ./internal/runtime`，核对重复、改写和缩短历史与冷启动输出。b13171 CPU 已验证 Qwen2.5。

## 按设备预留显存

显式开启 llama GPU 卸载时，可配 -vram-mib 8192 -vram-context-mib 512。两项必须成对设置，示例值需要按模型、窗口和设备实测校准。TB 使用 TINGLY_INFER_VRAM_MIB 和 TINGLY_INFER_VRAM_CONTEXT_MIB。[Metal 自动规划](metal.md)另有默认预算，其他配置默认不限制。Go 调用方通过 NewVRAMBudget 创建账本，给多个 Open 传同一个 CPUOptions.VRAM 指针可共享限额。目录及其热更新自动共享。独立账本和其他进程只能通过设备空闲量间接感知。

[账本](../internal/memory/vram.go) 在同一把锁下对设备组逐卡检查，全部满足才一次扣费，每次取剩余额度和设备空闲 MiB 的较小值，空闲未知按零处理。手动卸载时以完整 GGUF 大小按分层比例分配，每卡向上取整到 MiB，部分卸载也不打折。加载时检查至少一个上下文的余量。创建 context 时按配置估值扣费，空闲会话继续计费。释放 native 对象后归还，失败路径同样归还。超限返回 ErrBusy，目录重载失败保留原快照，不驱逐在途请求。Runtime.Status 和 /healthz 的 vram 中 reserved_mib 是所选设备的共享预留合计，reserved_by_device_mib 给出逐卡数值，不代表实际分配量。

这是准入估算，不能限制驱动分配。外部并行分配、统一内存、GGML 临时工作区都可能造成差异。TestVRAMBudget 用模拟设备覆盖并发争用、释放与空闲量不足，实卡峰值待测。

## 按步动态批处理

```mermaid
flowchart LR
  A[准入与模板] -->|普通请求| B[Infer 分配序列号]
  A -->|显式会话| K[独立 KV 上下文]
  B --> C[按步收集就绪序列]
  C --> D[stepExecutor]
  D --> L[llama.Batch 和 Decode]
  L --> R[按序列复制 logits]
  K --> S[每请求采样与工具约束]
  R --> S
  S -->|下一步普通请求| C
  S -->|结束或取消| F[归还序列或会话]
```

启动示例为 `-lib "$YZMA_LIB" -model "$TINGLY_QWEN" -parallel 2 -batch -sessions 1`。TB 原生启动设置 TINGLY_INFER_PARALLEL=2 和 TINGLY_INFER_BATCH=true。默认关闭。llama 的支持列表同 KV。GPU 并发需要开启批处理。显式会话占用相同的准入槽位，走独立 context，不参与合批。GoInfer CPU 继续复用上游的批处理。

[调度器](../internal/scheduler/batching.go) 通过泛型 stepExecutor 交付 token、序列号和绝对位置，接收每路可独立修改的 logits。替换计算库只需为这层提供串行执行、清序列及关闭操作，另行适配权重与分词。每路最多一个待处理步骤。单路立即执行，多路从首个就绪步骤起设置 250 微秒收集定时器，收齐提前执行。实际等待受系统定时精度影响。新请求可在其余请求生成途中加入。慢回调只占自身执行槽。

[llama 执行器](../internal/backend/llamacpp/batch.go) 为普通请求预建一个共享 context，按 Parallel 份上下文估值记账，逐序列校验容量。每路每步最多 256 个预填充 token 或一个生成 token。按提交顺序提取每路末行并复制到请求自己的缓冲。取消时等待已提交的步骤完成，清除该序列后再归还序列号。底层合批或清理失败时隔离整个共享 context，后续普通请求报错，须关闭并重新打开模型。显式会话不使用这个 context。

capabilities.dynamic_batch 表示调度已启用。batch_stats.calls 统计成功的 Decode 次数，combined 统计其中包含多个序列的次数，不计单独清理。TestBatcherIsolation 用虚拟时钟检查收集、取消和关闭。TestLlamaBatch 用 Qwen2.5 比较长短输入与独立 context 的输出，并在取消后重新使用槽位。合批次数不能证明吞吐提升，仍需测不同并发下的首 token 延迟、吞吐和实卡峰值。

## 显存预留

在创建原生对象前预留设备内存。

**背景**　多个模型及保留的上下文会争用同一设备。单次读取驱动空闲量无法防止并发请求同时通过检查。

**决策**　启用预算时，由 Infer 按设备串行检查预留额和可用量，分别为权重、上下文记账，释放原生对象后归还。Metal 的统一内存规划另行估算。

**影响**　超限可拒绝新请求或保留旧目录快照。保守估算可能少用显存，也无法消除临时工作区和其他进程造成的内存压力。

**验证**　用 TestVRAMBudget 检查并发、超限与释放。按设备实测峰值时分开报告预留量和驱动实际分配。

## 按步组批

在 Infer 按解码步合并就绪序列。

**背景**　逐请求独占解码限制吞吐。整轮静态组批会让短请求等待长请求结束。

**决策**　对具备相应能力且启用批处理的 llama.cpp 普通请求，由 Infer 分配序列号，合并当前就绪输入，调用批量解码，按序列分发 logits。采样和工具约束保持请求级隔离。

**影响**　显式会话保留独立上下文。调度需要处理序列取消、慢回调和容量限制，批处理收益取决于负载。

**验证**　混合长短请求，取消其中一条，核对其他序列输出及槽位回收。单请求串行评测不能用来验证批吞吐。

## 多卡分层的取舍

优先解决单卡容量不足的问题。Infer 选择有序的本地设备、校验正权重并规划预留，llama.cpp 以 SplitModeLayer 分布层与 KV。单卡保持 SplitModeNone。设备列表以空指针结尾，比例数组补齐到 MaxDevices，两者在模型加载调用期间固定。详见[配置](../LLAMA.md#多卡分层)。

按比例估算无法精确反映离散层、输出头和临时缓冲区。每个上下文在每张卡上均按完整配置额预留，避免假定工作区一定按权重比例缩减。TestLayers 验证参数和顺序，TestGroupAtomic 验证失败不扣费及释放幂等。双卡推理、峰值与吞吐仍需实机验收。
