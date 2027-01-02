# 资源管理

## 跨请求 KV

[会话池](../internal/cache/sessions.go) 通过 cache.State 的 Match、Retained 和 Dispose 查找及释放状态。认证域、租用、TTL、LRU、失败丢弃和主动释放遵循[生命周期](lifecycle.md)。llama.cpp 在池删除条目时释放 context。关闭实例先排空请求、关闭池，再释放模型。未传 [Prefix](prefix.md) 的普通 Chat 不查找会话。TB 本地任务默认开启[自动前缀复用](gateway-usage.md)。

[llama 适配](../internal/backend/llamacpp/own_kv.go) 为每个显式会话延迟创建一个 context。保存成功 Decode 的 token ID，包括已回送的生成 token。最后一次采样可能尚未回送。每轮重新编码完整历史，取与已解码序列的最长相同前缀，最多保留新输入长度减一。移除后缀再计算最后一个输入位置以刷新 logits。不能局部删除时清空重算，底层报错时废弃会话。采样和工具约束每轮重建。CachedTokens 只记实际跳过的位置。

适用 Qwen2.5（含 Q4）、Qwen3、SmolLM。新架构须确认支持回退，Qwen3.5 和 Inkling 未开放。设置 -sessions 1 后按[会话协议](lifecycle.md)显式传句柄。运行 YZMA_LIB 和 TINGLY_QWEN 指向本地库与模型的 `go test -run TestLlamaReuse ./internal/runtime`，核对重复、改写和缩短历史与冷启动输出。b13865 CPU 已验证 Qwen2.5。

## 按设备预留显存

显式开启 llama GPU 卸载时，可配 -device-mib 8192 -device-context-mib 512。两项必须成对设置，示例值需要按模型、窗口和设备实测校准。`-device-limits CUDA1=12000,local/ggml/0000:02:00.0=8000`（YAML `spec.resources.deviceLimits`）逐设备覆盖默认上限，键可以是稳定设备 ID 或引擎名，ID 优先。TB v0.2.0 仍使用 TINGLY_INFER_VRAM_MIB 和 TINGLY_INFER_VRAM_CONTEXT_MIB，重新固定版本时随之改名。[Metal 自动规划](metal.md)另有默认预算，其他配置默认不限制。Go 调用方通过 NewDeviceBudget 创建账本（`SetDeviceLimit` 设逐设备上限），给多个 Open 传同一个 CPUOptions.DeviceBudget 指针可共享限额。目录及其热更新自动共享。独立账本和其他进程只能通过设备空闲量间接感知。

[账本](../internal/memory/device.go) 在同一把锁下对设备组逐卡检查，全部满足才一次扣费，每次取剩余额度和设备空闲 MiB 的较小值，空闲未知按零处理。手动卸载时以完整 GGUF 大小按分层比例分配，每卡向上取整到 MiB，部分卸载也不打折。加载时检查至少一个上下文的余量。创建 context 时按配置估值扣费，空闲会话继续计费。释放 native 对象后归还，失败路径同样归还。超限返回 ErrBusy，目录重载失败保留原快照，不驱逐在途请求。账本以稳定设备 ID（`local/ggml/<PCI 总线号>`，无总线号时 `local/ggml/<小写设备名>`，见[多设备 §3.1](multi-gpu.md#31-设备提供者与拓扑)）为键：同一张卡被 CUDA 与 Vulkan 同时枚举（CUDA0、Vulkan0）时共用一条记录，一个实例同时扣同一张卡两次会被拒绝；只知道设备名的调用方（图像模型、隔离 worker 的 `-devices CUDA0`）使用账本已经学到的“名字→ID”映射，没学到时暂以名字为键，之后学到配对时并入 ID 记录，不会重复计数；逐卡上限的名字覆盖对同一张卡的所有别名生效，取最小值。Runtime.Status 和 /healthz 的 `device_budget` 中 `reserved_mib` 是所选设备的共享预留合计，`devices[]` 逐卡给出 `id`、`name`、生效上限 `limit_mib`、全部实例的 `reserved_mib` 与本实例的 `instance_mib`，不代表实际分配量。Prometheus 导出 `tingly_infer_device_budget_limit_bytes` / `_reserved_bytes`（每个账本每设备一次，标签 `device_id`、`device`）和逐副本的 `tingly_infer_device_budget_instance_bytes`。

这是准入估算，不能限制驱动分配。外部并行分配、统一内存、GGML 临时工作区都可能造成差异。TestDeviceBudget 用模拟设备覆盖并发争用、释放与空闲量不足，实卡峰值待测。自持 `llama` 绑定使用该账本和分摊比例；它在加载前读取 `ggml_backend_dev_memory` 的空闲量完成扣费，加载后再读一次写入 placement。KV 缓存量化会降低实际 KV 占用，但手动预算仍按 `-device-context-mib` 扣费；启用[KV 量化](#kv-量化)后应重新校准该值。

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

启动示例为 `-lib "$YZMA_LIB" -model "$TINGLY_QWEN" -parallel 2 -batch -sessions 1`。TB 原生启动设置 TINGLY_INFER_PARALLEL=2 和 TINGLY_INFER_BATCH=true。默认关闭。llama 的支持列表同 KV。GPU 并发需要开启批处理。显式会话占用相同的准入槽位，走独立 context，不参与合批。

[调度器](../internal/scheduler/batching.go) 通过泛型 stepExecutor 交付 token、序列号和绝对位置，接收每路可独立修改的 logits。替换计算库只需为这层提供串行执行、清序列及关闭操作，另行适配权重与分词。每路一次提交完整的待解码输入，由调度器决定每步取多少，只有提交的最后一块需要输出行（Step.Final）。单路立即执行，多路从首个就绪步骤起设置 250 微秒收集定时器，收齐提前执行。实际等待受系统定时精度影响。新请求可在其余请求生成途中加入。慢回调只占自身执行槽。

每步最多 BatchTokens 个 token（-batch-tokens，YAML runtime.batchTokens，默认 256，取值 parallel..2048）。组批顺序见[批内优先级与取消](#批内优先级与取消)：先清理退出的序列，再放入每路一个生成 token，剩余预算按优先级从高到低分给预填充，同一优先级按最大最小公平切分。未取完的输入留到下一步。每步开始前检查各路的 context，已取消的提交不再进入下一步，立即返回取消错误，随后清序列并归还序列号。正在执行的那一步仍需等待完成。

[llama 执行器](../internal/backend/llamacpp/own_batch.go) 为普通请求预建一个共享 context，按 Parallel 份上下文估值记账，逐序列校验容量。n_batch 与 n_ubatch 等于每步预算。按提交顺序提取每路末行并复制到请求自己的缓冲。取消时等待已提交的步骤完成，清除该序列后再归还序列号。底层合批或清理失败时隔离整个共享 context，后续普通请求报错，须关闭并重新打开模型。显式会话不使用这个 context。

capabilities.dynamic_batch 表示调度已启用。batch_stats.calls 统计成功的 Decode 次数，combined 统计其中包含多个序列的次数，不计单独清理。tokens 是已解码的 token 总数，deferred 是因预算切分或推迟预填充的步数，aborted 是在步边界被丢弃的已取消提交数，step_tokens 是每步预算。TestBatcherIsolation 用虚拟时钟检查收集、取消和关闭。TestLlamaBatch 和 TestLlamaBatchCancelPrefill 用 Qwen2.5 在解码和预填充阶段取消一条请求，核对另一条的贪心输出与单独运行一致，并重新使用槽位。CPU 混合长短请求的测量见 [HISTORY](../HISTORY.md#2026-12-14--批处理步预算优先级与逐序列取消)，GPU 收益与实卡峰值待测。

## 显存预留

在创建原生对象前预留设备内存。

**背景**　多个模型及保留的上下文会争用同一设备。单次读取驱动空闲量无法防止并发请求同时通过检查。

**决策**　启用预算时，由 Infer 按设备串行检查预留额和可用量，分别为权重、上下文记账，释放原生对象后归还。Metal 的统一内存规划另行估算。

**影响**　超限可拒绝新请求或保留旧目录快照。保守估算可能少用显存，也无法消除临时工作区和其他进程造成的内存压力。

**验证**　用 TestDeviceBudget 检查并发、超限与释放。按设备实测峰值时分开报告预留量和驱动实际分配。

## 按步组批

在 Infer 按解码步合并就绪序列。

**背景**　逐请求独占解码限制吞吐。整轮静态组批会让短请求等待长请求结束。

**决策**　对具备相应能力且启用批处理的 llama.cpp 普通请求，由 Infer 分配序列号，合并当前就绪输入，调用批量解码，按序列分发 logits。采样和工具约束保持请求级隔离。

**影响**　显式会话保留独立上下文。调度需要处理序列取消、慢回调和容量限制，批处理收益取决于负载。

**验证**　混合长短请求，取消其中一条，核对其他序列输出及槽位回收。单请求串行评测不能用来验证批吞吐。

## KV 量化

`-kv-type`（YAML `spec.runtime.kvType` 或单模型 `kvType`，JSON `kv_type`）选择 llama.cpp 的 K/V 元素类型：`f16`（默认）、`q8_0`、`q4_0`，经 `type_k`/`type_v` 同时作用于 K 和 V。每 token 的估算按 ggml 实际块大小计算，而不是按“一半/四分之一”近似：

```text
f16   每 32 元素 64 字节（每元素 2 字节）
q8_0  每 32 元素 34 字节（一个 f16 比例 + 32 个 int8）
q4_0  每 32 元素 18 字节（一个 f16 比例 + 32 个 4-bit）
每 token 字节 = 层数 × (row(K 头数 × K 维度) + row(V 头数 × V 维度))
```

Qwen2.5-0.5B（24 层、2 个 KV 头、64 维）为每 token 12288 字节（f16）、6528 字节（q8_0，53.1%）和 3456 字节（q4_0，28.1%）。512 窗口对应 6 MiB、3.19 MiB 和 1.69 MiB。估算进入自动选卡、Metal 规划器、`Status.KV` 与 Prometheus 指标；显式会话和前缀槽按每个 context 分别计入。手动显存预算仍按 `-device-context-mib` 扣费，启用量化后应自行调低该值。

创建 context 前校验：仅 llama 后端可用；K/V 行宽须为 32 的倍数；编码器-only 模型拒绝；未知类型在配置解析时报错。量化 V 缓存要求 flash attention，由 llama.cpp 自动启用；后端不支持时 context 创建失败，错误会注明量化 KV 需要 flash attention。`/healthz` 每个实例的 `kv` 给出 `type`、`bytes_per_token`、`bytes_per_slot`（窗口与规划器一样对齐到 256）、`slots` 和 `bytes`。

**背景**　长窗口和多序列的 KV 常超过权重，成为显存瓶颈；不同元素类型的字节数差异很大。

**决策**　把 K/V 元素类型作为受管配置，估算、自动放置、账本准入和状态共用同一套按类型计算的字节数，默认保持 f16。

**影响**　q8_0 约省 47% KV 字节，q4_0 约省 72%，但都改变 logits；小模型对 q4_0 更敏感，可能提前结束回答。块比例开销使收益略低于二倍/四倍，且量化要求 flash attention，旧后端会拒绝加载。

**验证**　[公式单测](../internal/model/kv_test.go)覆盖块大小、GQA 头数与多个窗口；Metal 预算和自动选卡用假设备验证量化估算放行 f16 放不下的实例。真实 Qwen2.5-0.5B Q8_0 上同一 128-token 提示在 f16 与 q8_0 下各贪心解码 32 token，q8_0 的一致率为 21/32，估算由 6291456 降到 3342336 字节，见 [HISTORY](../HISTORY.md#2026-12-15--kv-缓存量化)。

## 批内优先级与取消

按每步 token 预算组批，按请求优先级排队和分配预算，在步边界取消单条序列。

**背景**　原实现每路每步最多 256 个预填充 token，长输入的每一块都与其他序列的生成合在同一次 Decode 中，单步耗时随路数增长。准入队列按到达顺序服务，无法让交互请求先执行。已提交的序列取消后仍要等自己的整段输入按块提交完，调用方每块检查一次。

**方案**　一是保持每路固定块长，只在准入层加优先级，组批时无法区分请求，长输入仍拖慢每一步。二是先完成全部预填充再解码，会让短请求等待长输入，与按步组批的目标相反。三是由调度器持有每路未解码的输入，按每步总预算切块：生成 token 优先，预填充按严格优先级分配，同级按最大最小公平切分。选择方案三，准入同样按优先级排队。

**决策**
- [ChatOptions.Priority](../internal/contracts/chat.go) 默认 0，值越大越先执行，由 endpoint.run 写入请求 context。独立 HTTP 服务不接受该字段，只有可信的 Go 调用方和 TB 能设置。
- [准入](../internal/scheduler/admission.go) 按优先级再按到达顺序服务等待者，释放的槽位直接交给队首，新到达的请求不能插队。队列满时，新请求的优先级高于队尾，则挤出队尾中最晚到达的最低优先级请求，被挤出者收到 ErrBusy（HTTP 429）；否则拒绝新请求。Status.admission 统计 rejected、displaced、timed_out。
- 调度器每步先放清理和生成 token，预算至少等于并行路数，生成不会被预填充饿死。同级预填充较短的先取完，其余平分剩余预算。不同优先级之间是严格优先，持续的高优先级输入会推迟低优先级预填充，但路数不超过 4，每路的输入有限。
- 每步开始前检查各提交的 context。已取消的提交直接返回，序列在 Release 时清除，其他序列的 KV 和位置不受影响。

**代价**　较小的预算缩短短请求的首段延迟，但增加 Decode 次数，长请求首段延迟和总吞吐下降。默认 256 在实测中与 512 吞吐相当、短请求首段更快。（已删除的 GoInfer CPU 批解码曾由上游控制，只有准入优先级生效。）取消不能打断正在执行的原生 Decode，延迟上限为一步耗时。被挤出的请求需要调用方重试。准入没有老化机制，持续的高优先级请求会让低优先级请求超时或被挤出，调用方须限制可以提高优先级的来源。

**验证**　TestComposePriority 检查组批顺序和公平切分，TestPriorityFirstToken 让高优先级短请求在低优先级预填充的某一步执行期间入队，要求下一步先放入它的全部 30 个 token；此时低优先级只剩 16 个 token，只按长度排序会先放低优先级，因此该断言只在严格优先时成立。TestBatchCancelIsolation 用按历史计算 logits 的假模型在预填充和解码阶段取消，核对另一序列输出、两路确实合批、取消后该路不再执行、步边界丢弃和槽位复用。两项测试都不依赖 goroutine 调度：取消按被取消请求自身的 KV 长度触发，不按全局块数（全局块数也计入另一路，长请求晚到时会在提交前就被取消，Submit 直接返回，调度器不计 aborted）；两路在提交前都已占用序列，调度器会在虚拟时钟下等齐两路再执行。TestPriorityQueue 和 TestRequestPriority 检查准入排序、挤出、拒绝和超时计数。真实权重见 TestLlamaBatchCancelPrefill 与 TestLlamaMixedLoad。

## 操作系统内存压力

**背景**　本地机器上的浏览器和其他应用与推理进程共用主机内存。显存账本、设备空闲量检查和 Manager 的 LRU 只响应请求容量；主机内存耗尽时，操作系统可能直接杀死进程（macOS jetsam、Linux OOM killer），进程没有机会卸载空闲模型或释放缓存。

**探针**　[internal/memory](../internal/memory/pressure.go) 定义无 cgo 的 `Probe` 接口与可注入的解析层，按平台实现：Linux 读取 `/proc/meminfo` 的 `MemAvailable`（旧内核缺失时回退为 `MemFree + Buffers + Cached + SReclaimable`），并在文件存在时解析 `/proc/pressure/memory` 的 `some`/`full` stall 作为观测字段；macOS 经 sysctl 读取 `hw.memsize`、`hw.pagesize`、`vm.page_free_count`、`vm.page_inactive_count`、`vm.page_speculative_count` 与 `kern.memorystatus_vm_pressure_level`，页计数失败时回退到 `vm_stat` 文本解析；Windows 调用 `GlobalMemoryStatusEx` 取物理总量与可用量。解析函数、文件路径与 sysctl/状态提供者都可替换，因此 Linux 上用假文件和假探针即可覆盖全部状态机，无需制造真实压力。macOS 的系统压力等级（warning/critical）会提升状态；PSI 当前只上报，不改变阈值判定。`ParsePSI` 拒绝 NaN/Inf/负值，Linux 探针因此丢弃整个 PSI 块而保留 meminfo 读数；Controller 在保存和输出前再次清理非有限或负的 PSI 值，保证 `/healthz` 的 JSON 编码不会因探针数据失败。

**策略**　[Controller](../internal/memory/pressure.go) 是注入时钟的纯状态机。默认阈值保守：可用内存低于总量的 10% 进入 `pressure`，低于 5% 升级为 `critical`，回到 20% 以上才恢复 `normal`。10% 为进程争用和内核回收留出余量；20% 的退出线形成滞回，避免在阈值附近反复卸载与冷启动；5% 时才允许卸载受保护模型，因为此时继续保留它们更可能导致整个进程被系统杀死。每 5 秒采样一次（一次廉价 procfs/sysctl 读取），处于低压时两次处置至少间隔 30 秒；从 pressure 首次升级到 critical 立即执行，已执行过 critical 后再次跨过临界线仍受冷却约束，回到 normal 后重置节流，下一次跌入低压可立即响应。探针失败保留上一次状态、不处置并累计错误。显式 `memoryPressure: off`（或 `-memory-pressure=off`）停止监控并报告 `off`。

**处置顺序**　一次处置先释放最便宜的缓存：对每个本进程加载的副本直接清理空闲自动前缀（只删除空闲条目，不标记在途请求的前缀丢弃，也不转存到 offload），再调用 `Tier.DropHost` 丢弃驻留主机内存的已卸载 KV（包括显式会话的 offload 副本：这些句柄随后返回 stale，需要调用方重建；仍在内存中的显式会话不受影响；磁盘副本保留，不占 RAM；正在写盘的条目跳过丢弃，等待写入完成后成为磁盘副本，不计入本次释放字节）。之后重新探测一次可用量，若仍低于高水位目标，则按 `last_release` 从旧到新选择空闲副本卸载，直到文件大小估算的释放量达到目标或无候选；文件大小未知时每轮最多卸载一个副本。估算使用权重、投影与适配器的文件大小，是可能高于实际常驻释放量的上界。只有 `leases == 0`、非加载/卸载中、未被重载暂存且未标记移除的副本可被卸载；在途请求永不中断。`persistent` 与 `preload` 模型在 `pressure` 级别受保护，只有 `critical` 才会卸载它们（仍须空闲）；`criticalPercent: 0` 可关闭该级别，使受保护模型永不被压力卸载。未 offload 的显式会话句柄保持到模型卸载或过期；隔离 worker 内的前缀与 offload 不可见，卸载空闲模型会释放其整个进程。

**配置与观测**　YAML 写在 `spec.runtime.memoryPressure`：可写 `off`/`on`，或映射 `lowPercent`、`highPercent`、`criticalPercent`、`interval`、`cooldown`；等价的命令行参数为 `-memory-pressure`、`-memory-pressure-low`、`-memory-pressure-high`、`-memory-pressure-critical`、`-memory-pressure-interval`、`-memory-pressure-cooldown`。管理服务默认开启；Go 调用方需显式调用 `Manager.SetMemoryPressure`。这些是进程级设置，热重载修改会被拒绝。仅 Manager（托管模型）响应压力；单模型/目录模式没有自动 LRU 卸载路径。`/healthz` 顶层 `memory_pressure` 给出 `state`（`off`/`unknown`/`normal`/`pressure`/`critical`）、可用/总量与百分比、阈值、最近探测/处置时间、`actions`、`unloads_pressure`、`unloads_critical`、`prefix_evictions`、`offloaded_evictions`、`offloaded_bytes_freed`、`probe_errors`，以及 PSI/macOS 压力等级。`/metrics` 导出 `memory_pressure_state{state}`、`memory_pressure_available_bytes`、`memory_pressure_total_bytes`、`memory_pressure_available_ratio`、`memory_pressure_actions_total`、`memory_pressure_probe_errors_total`、`memory_pressure_unloads_total{level}`、`memory_pressure_evictions_total{kind}` 与 `memory_pressure_offloaded_bytes_freed_total`。

**验证**　[TestController*](../internal/memory/pressure_test.go) 用假时钟覆盖状态转换、滞回、节流、critical 升级、禁用与探针错误；[probe_linux_test.go](../internal/memory/probe_linux_test.go) 用夹具校验 meminfo/PSI 解析，并读取本机 `/proc/meminfo` 与 PSI 输出实测值；[memory_pressure_test.go](../internal/runtime/memory_pressure_test.go) 用假探针验证 LRU 只卸载空闲副本、serving 与 sticky/preload 保护、前缀与 offload 回收、`/healthz` 与 `/metrics`；[probe_windows_test.go](../internal/memory/probe_windows_test.go) 在 GOOS=windows 下用注入调用覆盖 `GlobalMemoryStatusEx` 的 BOOL/GetLastError 语义（成功忽略陈旧错误码、失败保留真实错误或给出通用错误）。本机输出与测试结果记录在 [HISTORY](../HISTORY.md#2026-12-18--操作系统内存压力响应)。

## 多卡分层的取舍

优先解决单卡容量不足的问题。Infer 选择有序的本地设备、校验正权重并规划预留，llama.cpp 以 SplitModeLayer 分布层与 KV。单卡保持 SplitModeNone。设备列表以空指针结尾，比例数组补齐到 MaxDevices，两者在模型加载调用期间固定。详见[配置](../LLAMA.md#多卡分层)。自持绑定走这份选择，把同一组名称、比例、层数和切分模式写入 `llama_model_params`，并对显存账本使用相同比例。

按比例估算无法精确反映离散层、输出头和临时缓冲区。每个上下文在每张卡上均按完整配置额预留，避免假定工作区一定按权重比例缩减。TestLayers 验证参数和顺序，TestGroupAtomic 验证失败不扣费及释放幂等；自持绑定的 `TestSelectOwnDevices`、`TestApplyOwnPlacement` 验证名称映射、单卡不切分、layer/tensor 与 SYCL 上的 row（其他后端回退 layer）。双卡推理、峰值与吞吐仍需实机验收；自持绑定的 GPU 路径同样未在真机验收。

## 自动选卡与实测校准

按需加载时，[Manager](../internal/runtime/manager.go) 为未指定设备的 llama GPU 实例选卡，并记录估算与实测，为后续校准提供数据。

**问题**　多模型、多副本共享异构显卡时，逐个手写 devices 和 split 容易失配。空闲量随其他模型的加载和卸载变化，启动时的静态分配也会过期。原先省略设备时固定选第一张卡，大卡空闲也不会使用。

**方案**　考虑过三种做法：启动时一次性装箱；加载时贪心选卡；交给 llama.cpp 的默认多卡分配。启动装箱无法覆盖按需加载以后的空闲量变化。llama.cpp 默认把所有可见设备都纳入分层，既不避开其他模型所在的卡，也不受 Infer 账本约束。

**选择**　在每次冷启动时，由 [placement.go](../internal/runtime/placement.go) 读取 GGML 空闲量并交给共享规划器 [internal/placement](../internal/placement/placement.go)（`plan` 命令与 `setup.Plan` 调用同一个函数，见[多设备](multi-gpu.md#6-已处理的缺口发现于-main-5f7c0db)）。规划器，扣除 10% 余量，开启预算时再取账本剩余额度的较小值。需求见下文[逐层估算](#逐层估算)：GGUF 张量表可读时按逐层权重、对齐窗口的每序列 KV 和按模型维度估算的每序列计算缓冲区计算，并复现 llama.cpp 的层分配；张量表不可用时沿用 [Metal 规划](metal.md) 的公式（文件大小、部分卸载按层数折算加 20%、每序列 256 MiB 工作区、权重和 KV 按比例分摊）。工作区在每张卡上全额计入，和账本一致。

- 单卡能放下时选空闲最多的卡，使负载分散，也省掉跨卡传输。同一模型其他副本所在的卡排在最后。另一种做法是选恰好能放下的卡，把大卡留给大模型，代价是同一张卡上的计算竞争更多。目前采用前者，待有实测数据后再比较。
- 单卡放不下时，在同一后端内按空闲量从大到小加卡，比例取扣除工作区后的余量。不同后端不混用，按 GGML 枚举顺序尝试，避免把同一张卡的 CUDA 和 Vulkan 视图同时算作容量。
- 多卡也放不下、且 `OffloadLayers` 为 -1 时降级为部分卸载：在同一后端内取能放下最多层数的单卡或多卡组（有张量表时按真实层大小与 llama.cpp 的分配顺序求最深的层数，KV 随层；没有时权重按层数折算加 20%，KV 全额计入设备；工作区每卡全额计入，和账本一致），把剩余层留在主机；部分卸载也不行时降为纯 CPU（`OffloadLayers` 0），没有任何 GPU 时同样走 CPU 并记录警告（驱动失效时不至于静默变慢）；GGUF 头缺少层数时无法表达部分卸载深度，也直接走 CPU。显式层数 N 只选设备，不改深度。部分卸载时账本只按卸载到设备的权重份额计费（`partialWeightBytes`），手动指定层数也一样。
- “清空空闲模型就能全部放下”时返回包装 ErrBusy 的 ErrNoPlacement，其中列出候选设备并标记是否存在可立即使用的较低档位（Fallback）。Manager 只释放位于候选设备上、最久未用的空闲实例，再重新读取空闲量放置；已没有可释放的实例而 Fallback 为真时，以 degrade 重新加载一次，接受部分卸载或 CPU，而不是拒绝请求。即使全部清空也放不下时直接降档，不为注定失败的请求逐个卸载其他模型。降档后的实例在下次冷启动前保持该放置。
- 显式设备、CPU 实例与 Metal -2 规划不经过自动选卡。命令行的设备 profile 只生成候选列表 AutoDevices。

**观测**　Status.placement 新增 level（device、multi-device、offload、cpu）与 offload_layers。llama 后端在加载权重前读取所选设备的空闲量，加载权重并创建共享批处理上下文后再读一次。Status.placement 和 ManagedStatus.placement 逐卡给出 estimated_mib、free_before_mib、free_after_mib 和 measured_mib，卸载后仍保留最后一次记录。显式放置同样记录，便于对照。

**代价**　张量表给出逐层与输出头的真实大小，但 KV 仍按每层稠密注意力估算（滑窗与混合/循环层未区分，偏保守），计算缓冲区是公式估算，不含驱动缓存。测量依赖驱动报告，其他进程并发分配会干扰结果，也不包含按需创建的会话 KV。贪心策略不保证全局最优，也不考虑拓扑与互联带宽。

### 逐层估算

**问题**　原估算把 GGUF 文件大小当作设备权重，部分卸载按层数均摊再加 20%。它把留在主机的词嵌入算进设备，看不到大词表的输出头（Qwen2.5-0.5B Q8_0 的绑定输出头 138 MiB，约占设备权重的 28%），多卡比例也只按空闲量切分，输出头所在的最后一张卡可能超出。

**做法**　[model.ReadWeights](../internal/model/tensors.go) 只读 GGUF 头（不超过 32 MiB）的张量表，按 b13865 `ggml_type` 的块大小计算每个张量的字节，未知类型取到下一个张量偏移的间隔（最后一个用文件末尾）。张量按 llama.cpp `llama_model::load_tensors` 的层归类：`token_embd.*` 是输入层，始终在主机；`blk.N.*` 是第 N 个重复层，再分注意力、FFN（含共享专家）、路由专家（`ffn_*_exps`）与其他；`output.*`/`output_norm.*` 是输出层，缺少 `output.weight` 时 llama.cpp 把词嵌入复制一份到输出层，同样计入。`Spec.Weights` 与 `Descriptor.Weights` 携带结果，Manager、`plan` 与 `setup` 经 `EstimateCapacity` → `Demand` 使用同一份数字。

- **层分配**：`n_gpu_layers = n` 时 llama.cpp 把 n_layer+1 个层（重复层加输出层）中的最后 n 个放到设备，所以先放输出层，再放最后 n-1 个重复层。`tensor_split` 把这 n 个层按“第 j 层落在累计比例首次超过 j/n 的设备”连续切分。`placement.Demand.DeviceMiB` 复现这一规则，`LayeredMiB(n)` 给出 n 层的设备权重。
- **规划**：多卡先按扣除工作区后的余量设比例；不均匀的层使某卡超出时，改为按顺序整层填满各卡，比例写成层数。部分卸载从深到浅找第一个所有份额都放得下的 n。显式层数 N 的需求只保留输出层和最后 N-1 层及其 KV。
- **KV**：每 token 字节按 `spec.KV.BytesPerToken(kv_type)`（含 KV 量化），乘对齐到 256 的上下文和上下文数（parallel + sessions + prefix 槽 + 批处理适配器私有上下文）；按重复层均分并随层上设备，输出层没有 KV。滑窗层（SWA）与混合/循环层仍按稠密注意力计，结果偏保守。
- **计算缓冲区**：每个上下文 `4 B × ubatch × (n_vocab + 4·n_embd + 2·n_ff)`，ubatch 取 llama.cpp 默认 512（文本上下文实际用 256），下限 256 MiB。假定 b13865 在 GPU 后端自动开启 flash attention，不计 KQ 分数矩阵。它是估算，用 `measured_mib` 校准。
- **回退**：张量表不可解析、层数与 `block_count` 不一致或 CPU 加载时，沿用文件大小与 20% 折算（`weight_source: file`）。
- **账本**：有张量表时 `partialWeightBytes` 对任何卸载（-1 或 N）都返回设备权重，账本、隔离 worker 预留与模拟引擎按它扣费，不再把留在主机的词嵌入算进设备。`ResidentWeightBytes`/`TotalBytes` 包含主机上的权重（词嵌入与未卸载层），是主机加设备的总量。

**验证**　`TestReadWeightsClassifies`（合成头：绑定输出头、专家/共享专家/路由、未知类型按偏移间隔）、`TestReadWeightsReal`（`TINGLY_QWEN`：本地 Qwen2.5-0.5B Q8_0/Q4_K_M、Qwen3-0.6B、SmolLM2-135M 的张量字节与文件数据段相差不超过 8 MiB）、`TestDeviceMiBFollowsLlamaAssignment`、`TestPlanExactLayers`、`TestPlanExactSplitAvoidsOverflow`、`TestEstimateCapacityTensors`、`TestFitCapacityTensors` 与 vdevice 双 4090 配置上的 `TestExactDemandOnVDeviceProfile`。实卡上的 `measured_mib` 对照待用户多卡机器验收（命令见[多设备 §7](multi-gpu.md#7-风险与验证)）。

**验证**　internal/placement 的 TestPlanTiers、TestPlanPartialOffload、TestPlanOffloadNeedsEviction 用假设备覆盖各档位、异构容量、副本避让、分层、后端隔离、驱逐优先与降档（vdevice 落地后切换到它）。TestPlace 检查候选过滤、账本限额、行切分、部分卸载、显式深度与 CPU 降级。TestManagerAutoPlacement 验证显式优先、估算与测量记录、无可释放实例时降为部分卸载、释放空闲实例后全量放置，以及超大模型降档而不驱逐他人。设置 TINGLY_TEST_DEVICES=1、YZMA_LIB、TINGLY_QWEN 后运行 TestAutoPlacementCheckpoint 输出实卡的估算与测量。异构多卡的实机验证尚未完成。

## 切分模式

多卡实例的切分方式映射到 llama.cpp b13865 的 `llama_split_mode`：`layer`（默认，整层连同 KV 按比例分到各卡，单流每段只过一次卡间边界）、`row`（旧的按行切分，依赖后端的 split buffer `ggml_backend_split_buffer_type`；上游只在 SYCL 与 Hexagon 实现，Hexagon 不是这里的 llama 推理后端，CUDA、Vulkan、Metal 都没有，`llama-model.cpp` 的 `make_gpu_buft_list` 会报 `does not support split buffers`，因此其他后端一律回退 `layer` 并写明原因）、`tensor`（张量并行：把设备组包装成一个 meta 设备，每层在所有卡上同时计算、每块做归约，`tensor_split` 给出各卡的切片比例）。`-split-mode`、`placement.splitMode`、`-models` 的 `split_mode` 与 `CPUOptions.SplitMode` 取 `layer`、`row`、`tensor` 或 `auto`；比例数组含义不变。

**规则**（[split.go](../internal/placement/split.go) `ChooseSplit`，自动选卡、`plan` 与 setup 共用）：

- `layer` 总是有效，也是默认值。用户明确声明“layer 保持默认”，`auto` 必须显式开启。
- `row` 只在 SYCL 上生效：llama.cpp 只在 SYCL（与 Hexagon）实现 split buffer，CUDA 不支持（此前把 CUDA 列为支持后端是错误假设）。整组不在 SYCL 上时按 `layer` 放置并在 `placement.reason` 写明原因（`row split needs a SYCL group, <backend> splits layers`）；显式设备同样如此，llama 后端与模拟引擎都回退 layer 并记录 `row split is not available on these devices; llama.cpp splits layer`，`Engine.SplitMode` 回报实际模式，状态的 `split_mode` 与 `reason` 随之更正；`vdevice predict` 也按设备后端回退并输出 `note`。选择回退而不是在加载时报错，是为了避免 llama.cpp 的 `make_gpu_buft_list` 抛错，并与 Vulkan 等其他后端的既有行为一致。
- `tensor` 要求同一后端，且模型能被 llama.cpp 按张量切：b13865 的 `llm_arch_supports_sm_tensor` 拒绝 51 个架构（deepseek2、olmoe、mamba、nemotron_h、quark 等，名单见 `tensorUnsupported`），带 `prism.hadamard.version` 的折叠权重也被拒绝。自动选卡遇到这些模型退回 `layer` 并写原因；显式设备加 `tensor` 时在加载前报 ErrUnsupported，而不是让 llama.cpp 在加载中途抛错。
- `auto` 只在 `tensor` 有效、卡相同（描述一致、容量相差不超过 15%）且每对卡之间都有快速链路（NVLink、XGMI 或不低于 50 GB/s）时选 `tensor`，其余选 `layer`。PCIe 上每块两次归约的同步延迟通常抵消并行读权重的收益（[模式调研](../.research/multi-device-modes.md)），异构卡则每层等最慢的成员。`auto` 不自动选 `row`：`tensor` 是 row 的后继，row 只保留给显式请求。
- 单卡永不切分；部分卸载的多卡组在 `auto` 下保持 `layer`，显式 `row`/`tensor` 仍交给 `ChooseSplit`（`row` 在非 SYCL 上照常回退 `layer` 并写原因；n_gpu_layers 计入 meta 设备上的层）。

**链路来源**：vdevice 实例读模拟拓扑的链路；CUDA 设备读一次 `nvidia-smi topo -m`（`NV#` 记为 nvlink，PIX/PXB/PHB/NODE/SYS 记为 pcie），按 nvidia-smi 序号映射到 `CUDA<i>`，并按数字形式的 `CUDA_VISIBLE_DEVICES` 重新编号，UUID 形式则放弃映射。nvidia-smi 序号与 CUDA 默认的“最快优先”顺序只在相同型号的卡上一致，而 `auto` 只会在相同型号的卡上选 `tensor`，所以这个假设不影响结论。其他后端没有链路信息，`auto` 保持 `layer`。

**观测**：`Status.placement` 的 `split_mode` 是实际传给 llama.cpp 的模式，`reason` 解释 `auto` 的选择或显式请求的回退；`tingly_infer_placement_info{level,split_mode}` 指标给出同样的信息。

**代价与验证**：显存份额沿用按比例的估算，tensor 的镜像小张量（norm 等）忽略不计。sim 引擎把 row/tensor 的设备段并成一个并行阶段，加上每层两次（row 记四次）归约的链路时间，NVLink 双 3090 上 tensor 解码快于 layer、增益大于 PCIe 双 4090（TestTensorSplitCost、TestVDeviceAutoSplitMode）；sim 只在运行时解析后的模式上建模，CUDA 上的显式 row 请求会先回退成 layer（TestVDeviceRowSplitFallback）。internal/placement 的 TestChooseSplit、TestSplitModesOnProfiles、TestParseNvidiaTopo 覆盖规则（包括 CUDA row 回退与 SYCL row 生效），llamacpp 的 TestApplyOwnPlacement 覆盖参数映射。实卡吞吐与显存分布需在多卡机器上按[多卡验收](multi-gpu.md#7-风险与验证)测量。

## 专家下放（MoE）

混合专家模型的大部分权重是路由专家（`blk.N.ffn_{gate,up,down,gate_up}_exps`），每个 token 只读其中几个；注意力、共享专家（`_shexp`）、范数与 KV 每个 token 都读。单卡放不下时，把专家留在主机、其余全部上卡，比按层部分卸载快得多：llama.cpp 的 `--cpu-moe`/`--n-cpu-moe` 就是这么做的，底层是 `tensor_buft_overrides`（张量名正则 → 缓冲类型）。

**绑定**：`surface.yaml` 增加 `ggml_backend_dev_buffer_type`、`llama_max_tensor_buft_overrides` 和 `llama_model_tensor_buft_override` 结构体（由 llamagen 生成）。`llama.ModelParams.TensorOverrides` 接收 `{Pattern, Device}`，设备来自同一 `Library.Devices()`，CPU 设备即主机内存（其缓冲类型就是 `ggml_backend_cpu_buffer_type()`，llama.cpp 据此启用 CPU 额外缓冲类型）。LoadModel 构造以 NULL 结尾的数组并在加载期间固定；b13865 只在加载时读取这些规则（`llama_model_loader`），模型构造时只记录“有无覆盖”。

**配置**：`CPUOptions.CPUExperts`（`-cpu-experts`、`placement.cpuExperts`、`-models` 的 `cpu_experts`）取 -1（全部专家在主机）、N（N 个块的专家在主机）或 0；`CPUOptions.TensorOverrides`（`-override-tensor pattern=device` 可重复、`placement.tensorOverrides`、`tensor_overrides`）是通用的 `-ot`，设备写引擎名或 `CPU`。显式规则排在专家规则前面，先匹配者生效。模式用 Go 正则预检，并拒绝 `(?`、`\A`、`\z`、`\Q`、`\E`、`\p` 等 std::regex 不接受的写法；实测畸形正则只让 llama.cpp 加载失败（`error loading model: Parenthesis is not closed.`），不会终止进程。两者都要求 llama 后端且卸载层数为 -1（与部分卸载合用时主机规则会与 CPU 层重叠，账本无法区分，因此拒绝）；显式规则固定了主机部分，自动选卡只选设备（最多到多卡档），任何设备组清空后都放不下时整体走 CPU；模型没有 `expert_count` 时 `CPUExperts` 在加载前报 ErrUnsupported。

**规划**（`placement.Plan`，自动选卡、`plan` 与 setup 共用）：MoE 由 GGUF 元数据 `<arch>.expert_count` 识别，逐层专家字节取自[逐层估算](#逐层估算)的张量表（`Spec.Weights.Blocks[i].Experts`），没有张量表时由 `model.TensorSizes` 映射张量目录读取（类型未知时按全文件平均字节数估算），放入 `Demand.ExpertBytes`。档位顺序为 单卡 → 同后端多卡 → **专家档** → 部分卸载 → CPU。专家档在单卡或增长的同后端卡组上求最小 N：设备承担全部层（-1）、固定权重、全部 KV 与每卡工作区，N 个块的专家进主机；有张量表时把这 N 层的专家从各自的块字节中扣掉，再按 llama.cpp 的层分配求逐卡份额（`Demand.WithHostExperts` + 精确布局），否则按比例。N 个块在有专家的块中均匀分布（`SpreadExperts`），这样层切分下每张卡按层数比例少掉专家，规划的比例依然成立；连全部专家都放到主机仍放不下时交给部分卸载。驱逐规则与部分卸载一致：现在能放下就取较多主机专家，不为更少的主机专家驱逐；只有清空空闲模型后专家档或全量能放下时才请求驱逐。

**记账**：设备账本按“设备权重 − 主机张量字节”计费（`partialWeightBytes`；有张量表时设备权重已不含嵌入）；`placement.host_mib`、`placement.cpu_experts` 与 `tingly_infer_placement_host_bytes` 报告主机份额；隔离 worker 的预留走同一函数。sim 引擎把主机专家作为每步一次的 CPU 读，从设备读量中扣除。

**代价**：均匀分布的 N 块不等同于 llama.cpp `--n-cpu-moe` 的“前 N 块”，但内存总量相同且不破坏比例。规则只看路由专家，不处理 DeepSeek 首几层的稠密 FFN（它们本来就不匹配）。主机内存压力视野目前只看系统读数，不按实例的主机份额估算释放量。

**验证**：`TestTensorOverridesNative`（桩符号检查原生数组、NULL 结尾、缓冲类型与校验）、`TestSelectTensorOverrides`、`TestTensorSizesAndExperts`、`TestExpertTierOnProfiles`（vdevice `rtx4060-8g-32g`、`2x-rtx4090-pcie4`、`mac-m2pro-32g` 上的 MoE 走专家档，同尺寸稠密模型仍按层卸载）、`TestExpertTierMinimal`、`TestExpertTierExact`、`TestExpertBytesFromTensorTable`、`TestPlanTensors`、`TestPlaceExpertTier`、`TestVDeviceExpertTier`（Manager + sim 引擎端到端）、`TestHostExpertsCost`。实卡加载与吞吐需在多卡机器上按[多卡验收](multi-gpu.md#7-风险与验证)测量。

## KV 放置与主设备

**KV 放主机**：llama.cpp 的 `offload_kqv=false`（`-nkvo`）让 KV 缓存与注意力里的 KQV 运算留在主机内存，层权重仍按 `n_gpu_layers` 上卡。`CPUOptions.KVPlacement`（`-kv-placement`、`placement.kv`、`-models` 的 `kv_placement`）取 `device`（默认，KV 随层）或 `host`；`host` 要求 llama 后端且有设备卸载（-1 或 N），不与 Metal 自动规划合用（统一内存下没有意义）。后端只改 `OffloadKQV`，`op_offload` 不变；嵌入上下文同样处理。

**规划与记账**：`EstimateCapacity` 标记 `kv_host`，KV 仍计入 `total_bytes`，但不再计入 `total_mib` 与各卡份额（`DeviceParts`），`Demand` 把它挪进 `HostMiB`；Manager、`plan`（读配置的 `placement.kv`）与 setup 共用这一估算，规划器（单卡 → 多卡 → 专家档 → 部分卸载）因此在每卡只留权重与工作区的前提下选档位，长上下文、多路并发的模型更可能整模型上卡。KV 放主机是显式选择，不进入自动档位：注意力在 CPU 上逐 token 读完整 KV，解码速度随上下文线性下降，是否值得取决于上下文长度与主机带宽，规划器没有实测数据可依。`placement.kv_placement`、`placement.kv_mib` 报告位置与估算，`host_mib` 包含它；sim 引擎把 KV 读与注意力计算从设备段移到每步的 CPU 时间（`max(KV 字节/主机带宽, 注意力 FLOPs/主机算力)`），`TestKVOnHostCost` 检查长上下文下的减速。设备账本的每上下文预留（`-device-context-mib`）不区分 KV 位置，KV 放主机时偏保守。

**主设备与输出层**：b13865 的 `main_gpu` 只在 `split_mode=none` 时决定整模型所在的设备（行切分下还放中间结果，tensor 模式忽略）。Infer 把选中的设备列表直接传给 `devices`，单卡时列表只有一张、`MainGPU` 固定为 0，多卡时用 layer/row/tensor，所以不需要单独的主设备选项：要换主设备就换 `-devices` 的顺序或单卡名称。输出层（`output.weight` 与最终范数）计入 `n_gpu_layers`：全部卸载或部分卸载时它先上设备，层切分时落在最后一张卡上（llama.cpp 按 `tensor_split` 把 `n_layer+1` 个位置连续切分）。[逐层估算](#逐层估算)的精确布局已经按此把 `OutputBytes` 记到最后一张卡，大词表模型因此在最后一张卡上占用更多；需要把输出层单独放到别处时可用 `-override-tensor 'output\.weight=CPU'` 之类的通用规则。

**验证**：`TestOwnKVPlacementLive`（以真实 b13865 CPU 库的默认上下文参数为底，`offload_kqv` 随选项变化、`op_offload` 不变）、`TestKVPlacementHost`（单卡放不下 KV 时改放主机后整模型上卡，非法组合报错）、`TestKVOnHostCost`。

## 容量规划

`tingly-infer plan` 在不加载权重和原生库的前提下回答“模型能否在此设备运行、能开多少个完整上下文”。它只读 GGUF 有界头部（[Describe](../internal/model/describe.go)，最多 32 MiB，不计算摘要，也不解析分词器/模板），并复用准入公式，避免命令与实际加载产生两套数字。选项、配置与路径解析沿用 `validate`/`pull` 的公共代码。

估算与准入一致：

- 权重按[逐层估算](#逐层估算)取设备上的张量字节（`weight_source: tensors`）；张量表不可用时取 GGUF 文件大小，部分卸载按层数比例并保留 20% 余量（`weight_source: file`）；mmproj 与 LoRA 文件整份计入。
- KV 为 `padding(context, 256) × 块数 × (row(K) + row(V))`，row 按 ggml 块大小计算（f16 每 32 元素 64 B、q8_0 34 B、q4_0 18 B），见 [KV 量化](#kv-量化)。
- 每个上下文在每个设备计一份计算缓冲区（`workspace_mib_per_context`，下限 256 MiB）；多卡按 llama.cpp 的层分配分摊权重与 KV（无张量表时按比例），每卡各计一份工作区。比例与 Manager 一致：未给 `--devices`/`--device-count` 且检测到设备时，命令运行与 Manager 相同的规划器（单卡 → 同后端多卡 → 部分卸载 → CPU），只报告选中的设备，比例为扣除工作区后的余量，JSON 增加 `placement`（level、partition、offload_layers、fraction、host_mib），推荐语附带一行自动放置结论；显式 `--devices` 时按 `--split` 的权重，未给则均分，与运行时对显式设备的处理一致。`FitCapacity` 按每卡比例与每卡预算求最小值，异容量多卡不再按最小卡均摊。
- 位置上限为 `(parallel + sessions + prefixSlots) × context ≤ 8192`；合批 LoRA 的每路私有上下文另计。`ValidateCapacity` 同时服务选项解析与 `plan`。
- 副本共享每张卡的预算；预算不足、请求超过模型窗口或 token 位置超限都报告 infeasible 并以 1 退出。

`--reserve-mib` 指定每卡预算。没有它时，若 `--lib` 或配置文件给出可加载的 llama.cpp 库，则用 `LlamaDevices` 的可用量并保留 10% 驱动余量（默认考虑全部检测到的设备，`--device-count N` 只取前 N 张）；否则预算未知，`--devices` 只是信息性名字，输出标注 `theoretical`。`--json` 输出 schema 1，字段固定，不含路径。生图路径（`--image`）按组件文件大小加 `working_set_mib_per_megapixel × 像素` 估算，只读组件大小与头部、不算摘要，分别给出默认尺寸与最大准入尺寸的总量，并按最大请求计算可容纳副本数。配置中的纯嵌入模型按 `kind=embedding` 只报权重。

验证：`TestEstimateCapacityGolden` 固定 Qwen2.5-0.5B 的每 token 字节、槽位与总量，并覆盖 f16/q8_0/q4_0 与多个窗口；`TestEstimateCapacityPartialOffloadAndComponents` 覆盖部分卸载、投影与适配器；`TestFitCapacity` 覆盖位置受限、内存受限、多卡与副本，`TestFitCapacityRatios` 覆盖异容量按余量切分；`TestPlanAutoPlacementMatchesManager` 覆盖命令走共享规划器的多卡比例、部分卸载与显式均分；`TestPlanGoldenText`、`TestPlanGoldenKVTypes` 与 `TestPlanJSONSchemaStable` 固定命令文本和 JSON；`TestPlanImpossibleConfiguration` 要求 8192 窗口 × 4 路被拒绝。真实 Qwen2.5-0.5B 与 SD-Turbo 输出见 [GUIDE](../GUIDE.md#容量规划plan)。
