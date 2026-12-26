# 模型生命周期、调度和会话

## 加载、发布、退出

[Open](../internal/runtime/runtime.go) 按模型文件计算 SHA-256，由 [model](models.md) 选择兼容 ID 或生成内容相关 ID，按元数据确定能力。文件名不提供可信身份。当前清单内每个 ID 只有一个散列，Qwen2.5 的两种量化使用不同 ID。目录必须由运营方控制，替换权重采用原子重命名，加载期间不得原地修改文件。

单模型 Runtime 在 Chat、ChatSession 和 Handler 活动期间持有读锁，Close 取得写锁后释放实例，重复关闭安全。Close 应由外部生命周期调用，不能在生成回调中调用。旧 OpenCPU 使用者仍需先自行排空再关闭。

[Directory](../internal/runtime/directory.go) 只管理独立服务的一组模型。启动和重载都扫描普通 GGUF 文件，拒绝空目录、重复 ID 及无效 GGUF，严格模式另拒绝未知摘要。配置对整组生效。Unix 命令行通过 SIGHUP 触发重载。

```mermaid
flowchart LR
  A[当前快照] --> B[扫描并校验新清单]
  B --> C[复用相同 ID 的实例和槽位]
  C --> D[按序加载新增模型]
  D -->|失败| E[只关闭本轮新增实例]
  E --> A
  D -->|成功| F[切换当前快照]
  F --> G[旧请求和流排空]
  G --> H[释放移除的模型]
```

切换锁只保护快照引用和活动计数，加载期间仍可使用旧快照。旧实例关闭失败记录日志，不回滚已经发布的快照。重载高峰需要容纳新旧权重，当前没有跨模型显存预留。

## 准入

[准入队列](../internal/scheduler/admission.go) 为每个模型维护执行槽位和有限等待队列。先尝试立即执行，再尝试占用等待名额，名额耗尽或等待超时返回 ErrBusy。取消与获得槽位同时发生时再检查上下文，归还已取得的槽位。
模型执行槽位覆盖生成及增量回调，HTTP 最终封装在生成返回后完成。慢客户端可能施加反压。准入与 llama 合批支持请求优先级（`ChatOptions.Priority`，仅 Go 调用方与批处理项可设置），但没有全局公平性或抢占保证。

| 设置 | 约束 |
|---|---|
| Parallel | 1 至 4，GoInfer GPU 或 Inkling 限 1，llama GPU 多路需要 -batch |
| Queue / QueueTimeout | 默认 0 个等待名额，最多 128 个。默认等待 10 秒，上限 1 分钟 |
| Context | 默认 2048，允许 128 至 8192，Inkling 限 512 |
| Sessions | 默认关闭，最多 8。加载配置须满足 (Parallel + Sessions + PrefixSlots) × Context ≤ 8192；批处理且配置适配器时再计入 Parallel |

最后一条是单模型 token 位置预算，无法据此推算实际内存字节数。TB 原生模式默认使用 4 个等待名额。

## KV 所有权

[sessions.go](../internal/cache/sessions.go) 控制 GoInfer CPU 和 llama.cpp 的显式会话。会话池属于模型实例，底层 decoder.Session 存储和复用实际状态。只有支持会话的模型且配置 Sessions > 0 才启用。llama.cpp 在显式会话内保留独立上下文，GoInfer GPU 禁用面向其他请求的驻留状态复用。

| 操作 | Go 调用者 | 独立服务 |
|---|---|---|
| 无缓存 | Chat 不传 Prefix | 不带会话头 |
| [自动前缀](prefix.md) | Chat 传 Prefix 且开启 PrefixSlots | 未开放 |
| 创建 | ChatSession 的 key 传空字符串 | X-Tingly-Infer-Session 传 new |
| 续用 | 原 owner 和上次成功返回的 key | 原 Authorization 和响应返回的句柄 |
| 主动释放 | ForgetSession(owner, key) | 无单独释放端点，依赖过期、淘汰或关闭 |

每次都传完整消息历史。调用者要从可信身份生成 owner，不能直接采用外部提交的 ID。Go 和 HTTP 的所有者摘要带有不同的域前缀。未设置 bearer 的 worker 无法区分匿名客户端，部署时宜限制在可信边界内。
同一 key 禁止并发使用。申请新会话时优先淘汰最久未使用的空闲项，全部忙时拒绝。成功返回后重新计算空闲期限，活动期间不计时。取得句柄后若生成失败或取消，删除对应缓存。过期、未知、跨身份均给出相同的 ErrStale。

```go
r, err := infer.Open(path, infer.CPUOptions{Sessions: 1, SessionTTL: 2 * time.Minute})
if err != nil { return err }
defer r.Close()
opt := infer.ChatOptions{MaxTokens: 64}
_, key, err := r.ChatSession(ctx, owner, "", history, opt, nil)
if err != nil { return err }
defer r.ForgetSession(owner, key)
_, _, err = r.ChatSession(ctx, owner, key, updatedHistory, opt, nil)
return err
```

设置 ChatOptions.Identity 后，句柄同时绑定 owner 和可信终端用户。其他用户持有该句柄只得到 ErrStale，绑定身份的句柄用 ForgetSessionAs 释放，见[终端会话映射](prefix.md#终端会话映射)。Infer 侧已支持，TB 原生客户端还需把鉴权结果填入 Identity。测试覆盖 [重载与回滚](../internal/runtime/directory_test.go)、[等待与取消](../internal/scheduler/admission_test.go)、[会话隔离](../internal/runtime/sessions_test.go)、[终端身份隔离](../internal/runtime/identity_test.go) 和 [原生缓存命中](../internal/runtime/control_test.go)。

## 按需加载与空闲卸载

大型 GGUF 的总量可以超过可用显存。原有 Open 和 Directory 继续预加载并维持各自的关闭、重载契约。新增 [Manager](../internal/runtime/manager.go) 让原生调用与独立 HTTP 入口共享一份模型清单，清单只经 [Reload](#热重载) 整体变更。这样既能保留低延迟的常驻实例，也能让低频模型只在用到时占用计算资源。[启动与配置](../GUIDE.md#按需加载与空闲卸载)。

```mermaid
stateDiagram-v2
  registered --> loading: 首次请求或预热
  loading --> registered: 加载失败
  loading --> running: 有等待请求
  loading --> idle: 等待者已取消
  running --> idle: 最后一个请求释放
  idle --> running: 新请求
  idle --> unloading: 超时、主动释放、容量或 OS 内存压力
  unloading --> registered: 关闭完成
```

**注册与校验**　注册时读取元数据并计算完整文件摘要，启动时间仍包含磁盘读取。未预热的条目只保留配置和描述，不创建推理实例。每次冷启动先重新核对模型和模板摘要，再考虑淘汰。发现文件变化时拒绝加载，[重载配置](#服务配置)后按新摘要替换。文件及其目录必须可信，运行期间避免原地修改。预热阶段同时持有全部预热实例，装不下时整体启动失败并释放已加载实例。

**冷启动阶段**　解析先读有界头部，随后整文件摘要的流式读取与 GGUF 解析、分词器构建、模板选择并行；严格模式仍摘要每个字节，验证不变。目录扫描用最多 4 个 goroutine 并行解析多个检查点与投影，再按目录顺序校验并以串行方式加载新实例；失败时停止派发新哈希并回收在途任务，旧快照保持不变。`-timing` 把各阶段耗时提升到 info，默认在 debug 输出；目录扫描的阶段记录带 `model` 与 `workers`，并以 `model_scan` 汇总本次扫描的模型数、并发上限与总耗时。llama 后端的上下文在首次请求创建，记录为 `context_create`。摘要缓存在服务进程内默认开启，按大小、mtime、设备号与 inode 复用未变化文件的摘要，任一不匹配即重算；`-digest-cache` 可把范围收窄到显式目录，`-strict-digest` 关闭复用，`-pinned`/`pinnedOnly` 准入始终忽略缓存；隔离 worker 不共享缓存。`-digest-cache-file` 额外把受信摘要持久化到跨进程文件，新进程命中时只读一个小文件而不重新摘要；文件键包含绝对路径、设备号、inode、大小与 mtime，写入原子且受 advisory lock 保护，严格模式忽略且不写入，详见[模型身份](models.md#文件身份与信任)。图像组件与多个 LoRA 适配器并行校验，边界为 4 个 goroutine。


**请求保护**　同一模型的等待者共享一次加载和结果。请求取消只退出自身等待，已进入原生库的加载不能中断。加载等待计入请求总超时，后端队列限制在加载完成后生效。租用范围包括排队、生成和流式回调。最后一个请求离开后重设计时器，旧计时器不能释放已被再次使用的实例。Close 拒绝新请求并排空加载和回调，在回调之外调用。

**容量与代价**　数量上限和预热都按副本计数。管理器内加载和释放串行执行，已加载模型的推理仍可并发。数量达到上限时优先释放最久未用的空闲实例。加载遇到[设备预算](resources.md#多卡分层的取舍)不足时，优先在受限设备上挑选空闲实例，自动 Metal 规划只选自动规划的实例，[自动选卡](resources.md#自动选卡与实测校准)可选任一 GPU 实例。常驻或在途实例受保护，无候选时返回 ErrBusy。仅重试加载阶段，生成过程中创建 KV 失败不会重放请求。已卸载的实例在后续加载失败时保持注册，下一次访问重新加载。原生动态库保持进程级加载，释放模型不保证进程 RSS 或驱动缓存立即归零。

**缓存与观测**　卸载关闭实例及其 KV，旧会话句柄失效。模型空闲期限和 KV 会话期限独立。管理模式的 /healthz 按 ID 展示 state、leases、loads、unloads、load_failures、last_load_ms 和 last_release。已加载时 runtime 提供本次实例的状态。placement 保留最后一次 GPU 加载的估算与实测，多副本时 replicas 列出各副本。registered 仅表示登记成功，不能证明实际硬件加载成功。

**操作系统内存压力**　Manager 按 `spec.runtime.memoryPressure`（或 `-memory-pressure*` 参数）周期采样主机可用内存，默认低于 10% 进入压力、回升到 20% 恢复，低于 5% 为 critical；细节与理由见[操作系统内存压力](resources.md#操作系统内存压力)。处置时先丢弃空闲前缀并释放驻留主机的已卸载 KV，再按上述空闲 LRU 规则卸载副本，直到估算释放量达到高水位。仅空闲副本可被卸载，在途请求不受影响；`persistent` 与 `preload` 模型在 pressure 级别受保护，仅在 critical 才可卸载。`memoryPressure: off` 关闭监控。状态通过 /healthz 顶层 `memory_pressure` 与 `/metrics` 的 `tingly_infer_memory_pressure_*` 暴露；进程级配置热重载时不可修改。

**验证**　TestManagerLease 使用虚拟时间验证并发冷启动、取消、计时器和关闭。TestManagerLRU、TestManagerPressureAndRetry、TestManagerInvalidReplacementPreservesReadyModel 验证淘汰顺序、设备范围和失败恢复。设置 YZMA_LIB 与 TINGLY_QWEN 后运行 TestManagedCheckpoint 验证真实加载和释放。TestMemoryPressure* 与 internal/memory 的 Controller 测试覆盖 OS 压力阈值、滞回、节流、受保护与在途模型语义及指标。

## LoRA 适配器生命周期

适配器属于模型实例，而不是请求或进程。清单中的每个 `adapters` 条目在实例加载时读入，摘要和基座元数据校验通过后由 llama.cpp 建立句柄；实例关闭时先释放适配器缓冲区再释放权重。多个请求共享同一组句柄，请求只选择名称和 scale。

加载失败不会传播到模型：文件缺失、摘要不符、架构或层数不匹配、张量形状不支持都只把该适配器标记为 failed，基座随即可用。命名 failed 适配器的请求在已驻留实例上由准入前的检查直接拒绝；冷启动必须先加载实例，因此这一次可能触发淘汰，之后同样在准入前拒绝。请求不会占用生成槽。Status 的 `lora_adapters` 给出每个适配器的状态、字节数、请求数、请求失败数和加载失败标志；`ManagedStatus.load_failures` 仍只统计模型实例加载失败。

空闲卸载、LRU 淘汰或显式 Unload 会释放实例及适配器，下一次请求按清单重新加载和校验，因此原子替换适配器文件后重载实例即可生效；摘要固定意味着内容变化需要更新清单并重启。自动 Metal 规划把适配器文件字节计入权重估算，批处理模式下为适配器私有 KV context 多留一组并行额度。

```sh
YZMA_LIB=... TINGLY_QWEN=... TINGLY_LORA=... \
  CGO_ENABLED=0 go test -count=1 -run '^TestLoRA' ./internal/runtime
```

TestLoRAHotReload 走 Manager 的卸载/重载路径；其余真实权重用例见[模型适配](models.md#lora-适配器)。

## 服务配置

模型清单需要同时描述服务端口、资源上限和多个模型各自的生命周期。独立服务接受带版本的本地 [InferenceService 配置](../config/local.yaml)。借用 Kubernetes 的 apiVersion、kind、metadata 和 spec 层次，避免为每个模型重复传入进程级参数。无需集群或控制器。

[解析器](../cmd/tingly-infer/config.go)只接受单个文档，校验版本、类型、字段、时间与设备列表。全局字段按现有 flag 解析，指针区分省略和显式零值。显式 CLI 参数覆盖全局配置，模型的 placement 再覆盖全局设备默认值。YAML 和旧 JSON 清单都经 [resolveModels](../cmd/tingly-infer/manager.go) 转换成 ModelConfig，复用同一 Manager、后端校验和共享显存账本。解析依赖只引入独立服务，Go 调用方仍直接传入类型化配置。

配置文件最多读取 1 MiB，超出时启动和热重载都会拒绝。代价是文档结构需要单独维护版本。变更字段时同步更新示例和 TestServiceExamples，[副本示例](../config/replicas.yaml)也经过 resolveModels 校验。TestConfig 验证路径、覆盖顺序和双卡转换，TestInvalidConfig 覆盖拼写、重复键、版本、生命周期和非法比例。示例与启动命令见[使用指南](../GUIDE.md#yaml-服务配置)。

### 按模型的运行参数

**问题**　会话、批处理 token、KV offload 与 KV 类型原先只能设置成整组共用。同一进程内同时提供聊天模型和 bge 这类仅嵌入模型时，聊天所需的 `sessions` 与 offload 也会落到嵌入模型上，解析阶段即报 “embedding model has no chat KV state”，迫使运维为两类模型各起一个 worker，浪费进程和显存。

**方案**　考虑过三种做法：按模型种类自动丢弃不兼容的全局设置；只允许整组配置并继续拆进程；让 `spec.models[]` 覆盖部分运行参数。自动丢弃会把运维写下的值静默改掉；拆进程成本最高。选择显式覆盖：`spec.runtime` 仍是默认值，`spec.models[].runtime` 可覆盖 sessions、sessionTTL、prefixSlots、kvType、kvOffloadMiB、kvOffloadDiskMiB、kvOffloadDir、batchTokens、batch 与 parallel，未写的字段继承默认值。offload 三个字段按叠加后的有效值成对校验，因此模型可以只覆盖磁盘预算而沿用命令行/全局的 host 预算。`kvType` 与旧的模型级 `kvType` 不能同时出现，避免一个值被静默忽略。

**校验与能力过滤**　覆盖值在转换成 `ModelConfig` 时叠加到默认值上，再与 GGUF 描述一起执行 `CPUOptions.resolve`，因此 Manager 构造、`validate` 和热重载都会在加载前检查。仅嵌入模型没有聊天 KV：sessions、prefixSlots、batch 以及 KV 量化/offload 都会被拒绝，错误信息点名该模型，而不是等到第一次冷启动。生图条目不能设置 `runtime`；`kvOffloadDir` 必须是绝对路径，且与叠加后的磁盘预算成对。默认值本身若与模型种类冲突，同样在解析阶段拒绝，不会静默改写。运维需要为同一进程内的嵌入模型显式写 `sessions: 0` 等零值，或把聊天参数放在聊天模型自己的 `runtime` 块里。

**全局约束**　覆盖只影响单个实例的准入与 KV 布局。进程级账本不受影响：`-kv-offload-host-limit-mib` 的 host 账本仍由所有模型共享，每个模型的 `kvOffloadMiB` 会先按进程预算截断，再据此创建 offload tier 和报告 `/healthz`；设备账本、`maxLoaded` 与每模型的 8192 token 位置预算仍在原有位置统一执行。热重载按解析后的 `ModelConfig` 比较，只有覆盖值变化的模型被替换，其他模型的实例、会话和 KV 保留。

**观测**　`/healthz` 的每个文本模型新增 `options`：context、parallel、queue、sessions、sessionTTL、prefixSlots、kvType、batch、batchTokens、kvOffloadMiB 与 kvOffloadDiskMiB，已加载和未加载时都可用，值是 resolve 后的生效值。`validate` 逐模型打印叠加后的配置子集，标注为 configured，因为 GGUF 上下文上限与嵌入默认值要到实例创建时才确定；两者以 `/healthz` 为准。示例见 [config/mixed.yaml](../config/mixed.yaml)。

**验证**　TestModelRuntimeConfig 覆盖继承、覆盖与显式零值；TestInvalidModelRuntime 覆盖范围、KV 类型、offload 成对与生图条目；TestValidateMixedModelRuntime 在同一份配置里放聊天模型与 bge，确认 validate 通过，并把 bge 的 `sessions: 1` 报为配置错误。TestOffloadBudgetClampedByProcess 检查进程预算截断；TestHealthRuntimeOptions 检查 `/healthz` 的 `options`；TestReloadPerModelRuntimeOptions 检查只改一个模型的覆盖时另一个模型的会话继续可用。

### 热重载

**问题**　原先 Manager 的清单在构造后固定，权重替换后冷启动被拒绝，修改 YAML 必须重启进程。重启会清空所有已加载实例、会话和 KV，正在生成的请求也被中断。目录模式已有 SIGHUP 重载，但它按目录整组替换，不区分生命周期和放置。

**方案**　考虑过两种做法：构造新 Manager 后整体切换，或在同一 Manager 内按模型 ID 计算差异。整体切换实现简单，但未变化的模型也要重新加载，会话句柄全部失效，峰值需要两份显存。按 ID 差异只替换变化的条目，代价是 Manager 的清单、路由和计数要支持并发变更。选择后者。

**选择**　[Manager.Reload](../internal/runtime/manager.go) 接收完整的新清单与 maxLoaded，先完成全部校验（摘要、选项、重复 ID、预热数量），再按 ID 归类：

| 类别 | 判定 | 处理 |
|---|---|---|
| 未变化 | 解析后的 ModelConfig 相同，文件与模板摘要相同。共享显存账本按指针比较 | 保留原实例、租用、计时器、会话和 KV |
| 新增 | 旧清单没有该 ID | 注册，preload 时立即加载 |
| 替换 | 其他任何差异，包括 placement、replicas、keepAlive、persistent、运行参数和新摘要 | 先加载后切换。旧实例已加载或新条目 preload 时，新实例先预热，旧实例在此期间继续服务。旧实例未加载则只登记，首次请求加载 |
| 移除 | 新清单没有该 ID | 立即停止接受新请求，等在途请求结束后卸载 |

新实例预热时已计入 m.all，参与数量上限和显存淘汰，但在切换前不可路由。切换在一次加锁内替换模型表、HTTP 路由和模型列表，并递增 generation。被替换和移除的服务标记 removed。之前已取得服务引用的请求在租用时发现 removed，会重新按 ID 查找，被替换的模型因此落到新实例。在途请求结束、最后一个租用释放后，idle 改为调用 drop 卸载并从 m.all 删除。/healthz 顶层的 generation 标识当前配置，draining 统计仍在排空的旧副本。/metrics 只列出当前模型表中的副本，替换后的新副本从零开始计数，未变化模型的直方图延续。

**原子性**　校验失败、预热失败、上下文取消、等待超时或 Manager 已关闭时，整个重载被拒绝。已预热的新实例随即卸载，模型表、路由、上限和 generation 保持不变，旧配置继续完整生效。预热为腾出位置卸载的被替换模型旧实例会[重新加载](#满载下的重载)，排队的请求随后由它处理。预热按 LRU 卸载的其他空闲实例只是回到 registered，下次请求重新加载，配置本身没有变化。

**显存约束**　先加载后切换需要新旧实例同时驻留。容量不足时，加载按现有规则淘汰空闲实例。没有空闲实例时按[满载下的重载](#满载下的重载)等待或原地替换。降低 maxLoaded 只约束之后的加载，不主动卸载超出上限的已加载实例。

**进程级字段**　监听端口、请求超时、observe、llama.cpp 库路径以及 deviceMiB、deviceContextMiB、deviceLimits 无法在运行中修改。端口和超时属于已启动的 http.Server，动态库在进程内只加载一次，显存账本被所有实例共享。文件中这些字段变化时，重载被拒绝并提示 `cannot change without a restart`。鉴权来自环境变量 TINGLY_INFER_API_KEY，不在文件中。其余全局字段（context、parallel、queue、sessions、offloadLayers、pinnedOnly 等）和 maxLoaded 可以实时修改，修改后受影响的模型全部归为替换。

**触发**　独立服务以 -config 启动时，Unix 上 SIGHUP 触发重载。设置 TINGLY_INFER_API_KEY 后另开放 `POST /admin/reload`，与推理接口使用同一 bearer 校验，返回 ReloadResult。配置或预热被拒绝时返回 409，关闭或超时返回 503，均附带当前 generation。SIGHUP 重载不设超时，进程退出时取消。未设置密钥时不注册该端点。[重载器](../cmd/tingly-infer/reload.go)与启动共用 defineServiceFlags：在新的 FlagSet 上先套用启动时的命令行参数，再读取文件，因此命令行参数继续覆盖文件，文件中删去的字段回到默认值，结果与重启一致。TB 等 Go 调用方直接调用 Manager.Reload 和 Generation。旧 JSON 清单（-models）不支持重载。

**验证**　[reload_test.go](../internal/runtime/reload_test.go) 使用假文件和假后端。TestReloadDiff 覆盖四类差异、摘要变化、先加载后切换和重复重载。TestReloadRejectsAtomically 覆盖空清单、重复 ID、缺失文件、非法 keepAlive、预热超限、预热失败、取消和关闭后重载。TestReloadDrainsInFlight 在 synctest 中验证在途请求跨越重载完成后旧实例才卸载。TestReloadKeepsSessions 验证未变化模型（含多副本）的会话句柄在重载后继续可用，被替换模型的句柄返回 ErrStale。TestReloadHealth 检查 generation 与模型列表。满载等待与原地替换的验证见[满载下的重载](#满载下的重载)。命令行侧 TestReloadConfig 覆盖命令行覆盖、字段回到默认值、重载策略和进程级字段拒绝，TestReloadEndpointRequiresKey 检查鉴权。

### 满载下的重载

**问题**　[混沌套件](benchmarks.md#跨特性压力与混沌测试)在接近 maxLoaded 的持续流量下热重载，约 85% 至 90% 替换已加载模型的重载被拒绝，原因是 `no idle model to unload`。先加载后切换要求有空闲槽位或显存，预热遇到 ErrBusy 立即失败，也不等待。运维因此无法在忙碌的服务上热重载。

**方案**　考虑过三种做法：

1. 只在预热时有界等待，直到出现可淘汰的空闲实例。
2. 强制排空任意一个其他模型，为新实例腾位置。
3. 只排空被替换模型自己的旧实例，原地替换。

第 1 种保持被替换模型零中断，但实测持续满载时所有模型的租用几乎从不归零。关闭原地替换后，10 秒套件每次只有 0 至 5 次重载生效，多数重载等满 30 秒仍超时。第 2 种让一个无关模型中断，之后还要冷启动。第 3 种只影响本来就要换掉的模型，加载数量不变。旧实例本来会在切换后卸载，代价只是排空和加载期间该 ID 的请求需要排队。选择 1 与 3 组合，并用 [ReloadPolicy](../internal/runtime/manager.go) 控制。

**选择**　预热的新副本遇到数量上限或显存压力（ErrBusy）时：

1. 有空闲实例时照常按 LRU 淘汰。
2. 没有空闲实例时进入等待。期间第一个变为空闲、且能缓解该压力的非 persistent 实例由重载保留（hold），新请求在 Manager 层排队，不能再租用它，随后由预热淘汰。这样空闲时刻不会被新请求抢走。普通冷启动不能淘汰被保留的实例。
3. InPlace 开启且被替换模型的旧副本已加载、位于受限设备上时，同时排空租用最少的旧副本。它和其他实例谁先空闲就淘汰谁。persistent 只防止自动淘汰，运维替换该模型本身时也可以原地替换。
4. 被淘汰的旧副本保持保留状态，新请求排队直到发布，发布后由新实例处理。拒绝时它按旧配置重新加载，然后放行队列。仍在服务的旧副本在本副本预热结束后立即放行。
5. 没有任何实例能在等待中释放资源时立即拒绝。例如其他实例都是 persistent，且没有在途加载或卸载。

等待受 ReloadPolicy.Wait（默认 30 秒）和重载上下文截止时间共同约束，二者先到者生效。Wait 超时返回 ErrBusy（HTTP 409），上下文超时只返回 DeadlineExceeded（HTTP 503），不再同时匹配 ErrBusy。排空中超时同样整体拒绝，未卸载的旧副本继续服务队列。Wait 为 0 时不等待，与原来的行为一致。InPlace 为 false 时被替换模型零中断，但满载下可能等到超时。等待期间每次容量变化（租用归零、卸载、加载结束）都会唤醒重试。进入等待前如果发现已有可淘汰的空闲实例，就立即重试，避免错过唤醒。新副本复用已校验的加载器，不会重复计算文件摘要。

恢复旧实例同样有界等待，但不原地替换其他模型。所有恢复共用一个截止时间，取 Wait 和重载上下文截止时间中较早者。上下文已结束时只尝试一次。等待中途腾出的位置可能被其他模型的冷启动抢先占用。恢复失败时错误一并返回，旧实例回到 registered，下次请求重新加载。

YAML 的 `spec.reload.wait` 与 `spec.reload.inPlace`（命令行 -reload-wait、-reload-in-place）配置该策略。重载经 Manager.ReloadWithPolicy 使用新文件中的策略，只有生效时才保存该策略，不修改共享状态。Go 调用方也可以用 SetReloadPolicy 设置之后 Reload 的默认策略。

**代价**　原地替换期间该模型在排空和加载期间不可用，请求在 Manager 层排队，受各自截止时间约束。在途请求不受影响。旧实例的会话句柄与普通替换一样失效。多副本模型逐个排空，未保留的副本继续服务。等待期间被保留的其他空闲模型，其新请求要等该副本预热结束。如果它已被淘汰，这些请求随后冷启动。

**验证**　TestReloadWaitsForIdleModel 检查两个槽位都忙时重载等待，直到另一模型空闲并被淘汰，在途请求跨越切换完成。TestReloadSwapsInPlace 检查只剩 persistent 模型时排空旧实例，新请求排队后由新实例处理。TestReloadSwapFailureRestoresOld 检查新配置加载失败时，旧实例在 Reload 返回前已重新加载，状态不残留。TestReloadWaitDeadline 检查 Wait 超时、Wait 为 0、上下文截止时间（包括排空途中）都按时拒绝，排队请求由旧实例完成。混沌套件在 -race 下 5 次 20 秒运行共生效 1491 次、拒绝 140 次（91.4%，改动前约 14%）。拒绝全部来自注入的加载失败和随机生成的非法清单，容量不足导致的拒绝为零。

## 多实例调度

**问题**　单个模型 ID 只有一个实例时，并发受限于该实例的槽位，多卡主机上其他卡闲置。卸载或加载失败会让整个 ID 不可用。

**方案**　考虑过两种做法：为每张卡注册不同的 ID，由 TB 选择；在 Manager 内为同一 ID 管理多个副本。前者把设备细节暴露给调用方，会话句柄也无法跨 ID 保持。后者只需在 Manager 内增加路由。

**选择**　ModelConfig.Replicas 为每个副本覆盖设备、比例、切分方式或层数，副本可以是 CPU 实例。YAML 用 replicas.count 或 replicas.placements，JSON 清单用 replicas 数组，单模型命令行用 -replicas。每个副本是独立的 managed 条目，拥有自己的租用、计时器、加载状态和 KV 池，原有的按需加载、空闲卸载、LRU 和预热逻辑不变。

路由按以下顺序选择副本：

1. 请求携带显式会话句柄时，固定回到句柄编码的副本；该副本已卸载则返回 ErrStale。
2. 在就绪且有空闲槽位的副本中，取 `租用数 − 前缀权重 − pin 权重` 最低者。副本自己的前缀池对 (Scope, Identity) 有空闲、未过期条目时减 Cache，条目带活动 `cache_control` pin 时再减 Pinned，见[多副本缓存局部性路由](prefix.md#多副本缓存局部性路由)。
3. 尚有余量的加载中副本，或失败次数最少的未加载副本，对应按需扩容。
4. 全部满载时选租用最少的已加载副本排队。

冷启动失败时在同一请求内换下一个副本，坏卡不会让整个 ID 不可用。会话句柄编码为 `r<副本>.<key>`，续用直接回到原副本。原副本已卸载时返回 ErrStale，不会为失效句柄重新加载。单副本保持原句柄格式。前缀偏好读取副本前缀池的实时索引，卸载、容量淘汰或 TTL 到期后自然失效；分层卸载中的 KV 不参与。隔离副本的 KV 在 worker 内无法查看，改用 Manager 内以哈希摘要为键的上次服务提示，卸载时删除、请求未命中时也删除，属于尽力而为，见[多副本缓存局部性路由](prefix.md#多副本缓存局部性路由)。

**代价**　满载扩容可能按 LRU 淘汰其他模型的空闲实例，冷启动失败也会计入该副本的 load_failures。副本之间不共享 KV，同一前缀在不同副本上各自计算。负载以 Manager 租用数衡量，不区分请求长度。缓存命中可能选中更忙的副本，令该请求排队更久；偏好强度由 `Manager.SetRouteWeights`、`-route-cache-weight`/`-route-pin-weight` 或 YAML `spec.routing` 调整，Cache=0 即退回盲目最少租用。HTTP 尚未开放自动前缀，因此前缀偏好只对 Go 调用者生效。

**验证**　TestReplicaLoadBalancing 检查按需扩容、复用最空闲副本和整体卸载。TestReplicaFailover 检查单副本加载失败时切换到健康副本，全部失败时返回错误。TestReplicaSessionAffinity 检查句柄前缀、忙碌时仍回到原副本、伪造句柄和副本卸载后返回 409 且不触发加载。TestReplicaPrefixAffinity、TestReplicaRouteWeights、TestReplicaPinnedPrefixWeight、TestReplicaRouteHitRate、TestReplicaUnloadedNotPreferred 与 TestReplicaWarmup 覆盖前缀偏好与溢出、权重与 pin、命中率对照、卸载与淘汰后的失效，以及按副本计数的上限。

## 排空、就绪与进程退出

**问题**　原先 `SIGTERM`/`SIGINT` 直接调用 `http.Server.Shutdown`，没有排空阶段：进程停止监听后立刻等待在途请求，超过操作系统或编排器宽限期就被杀死，正在输出的 SSE 和长生成被截断。`/healthz` 只描述模型状态，负载均衡器无法区分“进程可接新请求”和“模型详情”。运维也没有主动把实例移出轮换的接口。

**方案**　考虑过三种做法：在每个 Runtime/Manager 内实现排空；由外部 supervisor 负责；在独立服务入口增加进程级生命周期。前两者中，Runtime/Manager 的 `Close` 契约是“调用方先排空”，嵌入 TB 的原生调用不应被 HTTP 语义改变；外部 supervisor 又看不到传输层。选择在 [drainState](../cmd/tingly-infer/drain.go) 中实现进程级状态机，包在最终 HTTP handler 之外，覆盖所有传输入口。

**就绪与健康**　`GET /readyz` 只回答进程级问题：配置已加载（handler 已构建）、监听器已启动、未进入排空。排空后返回 503 并带 `Retry-After: 1`。`GET /healthz` 保持原义，继续按模型 ID 报告 backend、quant、resident、租用、加载次数和 worker 状态，排空期间照常返回 200。`/v1/models` 与 `/metrics` 在排空期间也可读；`/metrics` 额外包含进程级 `tingly_infer_draining`、`drain_inflight_requests`、`drain_starts_total`、`drain_admitted_requests_total`、`drain_canceled_requests_total`、`drain_aborts_total` 与 `drain_workers_killed_total`。两个探针与 `/healthz` 一样位于 `TINGLY_INFER_API_KEY` 的 bearer 之后，与现有 worker 路由一致。

**主动排空**　`POST /admin/drain` 与 `/admin/reload` 使用同一鉴权规则：只在设置了 API 密钥时注册，且必须携带 bearer。请求先置为 draining，此后所有非探针请求（聊天、嵌入、生图、批次、重载等）立即返回 503 与 `Retry-After`，已在途的请求、SSE 流、请求内的冷加载和生图任务继续执行。可选的 `?grace=30s` 限定调用等待多久，缺省使用 `-drain-timeout`/`spec.server.drainTimeout`（默认 30 秒）。全部结束时返回 `status=drained`；宽限期到仍有在途请求时返回 `status=draining` 与剩余数量，进程保持运行。再次调用并带 `?abort=1` 会取消所有在途请求的上下文，返回 `canceled_now` 计数；取消在解码步或批次边界生效，管理调用最多再等一个 grace 让处理器返回本已阻塞的写操作。被取消的请求随后按空排空报告 `drained`。排空不可逆，重新接流量需要重启进程。

**终止信号**　设置 `-drain-timeout` 或 YAML `spec.server.drainTimeout`（0 至 1 小时，进程级字段，热重载时不可修改，`0s` 表示立即强制退出）后，`SIGTERM`/`SIGINT` 先调用同一状态机：停止准入，然后在宽限期内 `Shutdown` 等待在途 HTTP 请求和 SSE 完整结束，再调用 Runtime/Manager 的 `Close` 排空共享加载并停止子进程。全部完成时记录 `drained in ...` 并正常返回，进程以 0 退出。宽限期到仍有工作、或 `Close` 未在剩余时间内结束时，取消在途请求、终止隔离子进程、强制关闭连接，记录 `drain grace ... exceeded`，进程以 1 退出。排空期间再次收到信号会立即取消剩余工作并关闭连接，不必等满宽限期。`os.Exit` 放在强制路径，保证卡住的 native 调用或慢客户端不会拖住退出。

**隔离 worker**　正常路径由 Manager/Directory/Runtime 的 `Close` 关闭子进程，监管者先关闭管道，让子进程释放模型后退出，超过其 `stopGrace` 才强杀。强制路径调用 `TerminateWorkers`：运行时在 `isolate.Start` 成功后就把子进程登记到对应 `Isolation`，因此即使模型仍在 native 里冷加载、endpoint 尚未发布，也能被直接杀死，使在途调用立即以 `ErrWorker` 结束；登记在 endpoint 关闭时移除。`Worker.Stats.Kills` 和 `tingly_infer_worker_kills_total` 记录强杀，排空计数 `drain_workers_killed_total` 另外记录本次强制终止的数量。监管者仍按崩溃处理同一次退出，所以强杀也会同时增加 crashes 计数；这是既有 `Kill` 语义。这样排空不会等待一个卡死的 native 加载。

**代价**　计数发生在传输层，因此只覆盖独立服务的 HTTP 入口；TB 原生调用仍遵循“调用方先排空再 Close”的既有契约。没有 API 密钥时 `/admin/drain` 不注册，只能依赖信号排空。进程级字段不能在热重载中修改。`?abort=1` 会主动中断调用方可见的生成，只应在需要立即退出或迁移时使用。

**验证**　[drain_test.go](../cmd/tingly-infer/drain_test.go) 使用假 handler 覆盖：排空等待慢 SSE 完成并收到 `[DONE]`；排空期间新请求得到 503 与 `Retry-After`，`/healthz` 与 `/v1/models` 仍可用；`abort=1` 取消在途请求且随后报告空排空；`/metrics` 合并进程级计数与模型指标；bearer 鉴权；信号路径在宽限期内等待流完成并以 0 返回，以及宽限期到强制退出码 1、调用 `TerminateWorkers`。配置侧 TestDrainConfig 与 TestReloadConfig 校验 `drainTimeout` 的解析、范围和不可热改。真实 Qwen2.5-0.5B Q4_K_M 上以流式长回答在生成中途发送 `SIGTERM`，流完整收到 `[DONE]`，进程退出码为 0，见 [HISTORY](../HISTORY.md)。

## 部署前校验与拉取

**问题**　InferenceService 的模型路径、摘要、库与设备只有在执行 `serve` 时才会被检查；错误要等到加载或第一次请求才暴露。运维还缺少“按配置把缺失权重取到目标路径”的入口，只能记住每个示例的文件名和仓库，手动重复 `task fetch`。

**方案**　考虑过三种做法：在服务启动参数里加 `-validate` 后退出；让 `validate` 与 `pull` 各自读取 YAML；新增一个独立配置格式。第一种与大量服务参数混在一起，退出前还会执行启动路径的设备与预算初始化；第二种会复制 `readConfig`，两套解析迟早分叉；第三种迫使部署维护两份清单。选择把两个子命令放在同一二进制里，但在 `main` 最前面分派，完全不进入服务启动路径；两者调用与启动、热重载相同的 `readServiceConfig`、`resolveModelsWith`、`inference.ResolveImageModel` 和 `model.Resolve`，只把设备检查改成可选的警告。

**下载计划**　`spec.models[].source` 描述权重，`mmprojSource` 描述投影，`adapters[].source` 描述 LoRA，`image.source.{diffusion,textEncoder,vision,vae}` 描述生图组件。字段为 `repo`、`revision`、`file`、`sha256`、`size`。解析时即拒绝非 `org/name` 的仓库、绝对路径或含 `..` 的文件名、非 64 位十六进制的摘要和负 size；`image.source` 的某个角色有下载计划但对应组件为空时也拒绝，避免拉取部署不会加载的文件。没有 source 的模型保持纯本地语义；`pull` 在文件缺失时报错而不是猜测仓库。

**validate**　`validate --config FILE` 先按启动逻辑解析与校验配置（版本、未知字段、ID 唯一、placement/split、副本数量、keepAlive、KV、隔离、routing、预算成对、reload.wait），再逐个模型检查：文本模型调用 `runtime.ValidateModel`，先像加载实例一样用 `model.ResolveWith` 读 GGUF 头并流式计算 SHA-256、声明 mmproj 时用 `model.WithProjector` 核对固定摘要，再执行与 `NewManager` 相同的 `CPUOptions.resolve`，因此后端、KV、并发、会话、策略、offload 与放置中服务会拒绝的组合都会在这里报错；LoRA 用 `modelfetch.VerifyFile` 核对配置中的 SHA-256，生图模型用 `ValidateImageModel` 重算所有组件的组合摘要并检查 image 准入选项；声明了 source 时再把磁盘大小/摘要与 source 对照。设备检查只在本机存在 llama.cpp 库时加载 `LlamaDevices`，显式 placement 的设备名必须出现在其中，非 cpu profile 还要满足 `profile.Device`；库缺失、设备缺失、模型需要 llama 而本机没有库都记为 warning，因为同一份配置可能先在其他主机上检查。`--strict` 把 warning 视为失败，适合 CI。输出包含服务级设置、每个模型的元数据、生命周期、placement/replica 与实际检查结果，结尾是 model/error/warning 计数；任何 error 或严格模式下的 warning 返回退出码 1。

**pull**　`pull --config FILE [--model ID] [--dry-run] [--offline]` 从同一份已解析配置生成文件计划，顺序与文件一致。已有目标文件先用 `modelfetch.VerifyFile` 核对完整摘要与大小，通过则计为 present，不触网；不通过则报错，绝不覆盖（硬链接的目标与 HF 缓存共享 inode，就地改写会同时改坏缓存）。缺失文件按 `source.repo`/`source.revision` 分组，每组经一次 `modelfetch.FetchMany` 调用下载：仓库元数据与文件树只取一次，组内多个文件（如生图组件的 DiT 与 VAE）走 `hfcache` 的按文件并发；各文件仍按自己的 SHA-256 和大小校验。一组文件全部下载并校验后才逐个链接到目标，任何文件失败都会取消其余文件、不留下该组任何目标，并使命令以非零退出且指明失败文件；已存在的目标与其他组已成功放置的文件不受影响。镜像（`HF_ENDPOINT`）、标准 hub 缓存、LFS 摘要、Range 续传、token 与离线模式全部沿用 [#38](https://github.com/tingly-dev/tingly-infer/pull/38) 的单一实现。`--dry-run` 只 stat 目标并打印 present/missing/size 不符与预计下载字节，不计算摘要、不联网、不写文件。其余文件失败时继续处理后面的组，最后汇总 present/fetched/失败字节数并返回非零。

**生产安全**　两者都不启动监听器、不加载模型权重；`validate` 只在有 GPU 目标或库路径时加载 llama.cpp 以枚举设备，不加载 sd.cpp（生图库只检查文件存在，设备名标为未探测），因此可用于生产主机在重载前做检查。`pull` 只写 `path`、`mmproj`、adapter 与 image 组件声明的目标文件，不删除、不改写已有文件。

**代价**　`validate` 会为每个文本模型完整读取一遍权重以计算摘要，大模型需要数秒到数十秒；它不能替代真正的加载探测（模板渲染、后端张量支持、sd.cpp 组件兼容性仍由启动时的探针负责）。`pull` 无法修正已存在的坏文件，只能报告并提示删除；source 的 revision 若不是完整 commit 只给 warning，因为允许跟踪分支是运维选择。生图后端设备名没有在 validate 中探测，避免与 llama.cpp 的 ggml 守卫冲突。

**验证**　[deploy_test.go](../cmd/tingly-infer/deploy_test.go) 覆盖有效配置、缺失文件、摘要/大小不符、未知字段、坏预算、带 placement 的副本与数量不一致、生图组件与 source、JSON 配置，以及 `--strict` 把缺少 llama.cpp 的 warning 变为失败；`pull` 用 `internal/modelfetch/hubtest` 的假镜像验证下载、二次运行零网络请求、`--dry-run` 不写文件且计划字节正确、`--model` 过滤与 `--offline` 失败；`internal/modelfetch` 的批量测试还覆盖一次调用只取一次仓库元数据/文件树、分片确实并发、单文件失败取消兄弟且不落任何目标、单文件摘要不符、已存在目标预检不触网与离线缺缓存。`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；用真实的 Qwen2.5-0.5B Q8_0 对 `config/local.yaml` 与 [config/qwen-0.5b.yaml](../config/qwen-0.5b.yaml) 运行 `validate`，篡改 source 摘要的副本返回 1；`pull --dry-run` 在目标缺失时打印 644.4 MiB 的计划。
