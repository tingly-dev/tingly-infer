# 调用方指定范围的 KV 前缀复用

```mermaid
flowchart LR
  A[调用方决定 Scope、Identity 与可选 SessionID] --> B[Runtime.Chat]
  B --> C[渲染模板并编码完整历史]
  C --> D{启用且有范围和足够 token}
  D -->|否| E[普通解码]
  D -->|是| F[同模型、同范围、同一终端身份内挑选空闲 KV]
  F -->|全部占用| E
  F -->|命中或分配新槽| G[后端核对前缀并计算剩余输入]
  G --> H[成功保留，取消或错误丢弃]
```

## 接口和责任

调用方负责鉴权、租户隔离、是否允许缓存以及 ID 的来源和生命周期。TB 在[原生调用](gateway-usage.md)时填入这些字段。Infer 不读取 Agent 的会话头，不从 IP、消息或凭据推断范围，不向 OpenAI 或 Anthropic 协议添加身份字段。

```go
r, err := infer.Open(path, infer.CPUOptions{
    Backend: "llama", Library: lib, PrefixSlots: 2, MinPrefixTokens: 16,
})
if err != nil { return err }
defer r.Close()
opt := infer.ChatOptions{
    MaxTokens: 64,
    Prefix: infer.PrefixKey{Scope: trustedScope, SessionID: optionalSessionID},
    // 可选：TB 鉴权后得到的终端用户，见下文“终端身份”
    Identity: infer.Identity{Tenant: tenant, User: user, Session: conversation},
}
result, err := r.Chat(ctx, fullHistory, opt, nil)
if err != nil { return err }
fmt.Println(result.CachedTokens)
```

- Scope 与 Identity 共同构成共享边界。不同范围或不同身份永不匹配。两者都为空白时跳过查询和写入。同一范围允许跨会话复用。要严格隔离会话，调用方应为每个会话提供独立 Scope。请勿将提供商名称或所有人共用的 API key 当作用户边界。
- SessionID 是可选提示。相同 ID 也要逐 token 核验，缺省时直接查找最长前缀。缓存池只持有两个标识的 SHA-256 摘要，KV 和 token 仍属于敏感数据。
- Anthropic `cache_control` 断点在同一边界内钉住前缀，见[缓存断点](#缓存断点anthropic-cache_control)。
- 不填 ChatOptions.Prefix 和 Identity 可逐请求跳过。Runtime.ForgetPrefixes(scope) 删除该范围下所有身份的已空闲条目，已租用条目归还时销毁。它不阻止未来请求重新创建缓存。原有 ChatSession 和 HTTP 显式会话优先，拥有独立池和原来的失效语义。

## 终端身份

ChatOptions.Identity 是宿主填写的可信终端身份，包含 Tenant、User 和 Session 三级，字段带 `json:"-"`，HTTP 请求体无法设置。Infer 只把三个字段按长度前缀编码后取 SHA-256，不保存原文。

- 前缀池的匹配键为 (Scope, Tenant, User, Session)。同一提供商凭据（同一 Scope）下不同用户即使提示完全相同也各自建槽，同一用户同一会话继续复用。
- 显式会话句柄的所有者为 (owner 命名空间, Tenant, User, Session)。其他用户持有句柄也只得到 ErrStale，与句柄不存在无法区分。
- Session 为空表示该用户可跨对话复用前缀。需要严格按对话隔离时填写 Session。PrefixKey.SessionID 仍只是同长度时的亲和提示。
- 只填 Identity、不填 Scope 也会启用前缀复用，以身份为边界。
- 三个字段都为空白时视为未提供，行为与引入身份之前完全相同：前缀按 Scope 共享，显式会话按 owner 共享。
- Runtime.ForgetIdentity(id) 与 Manager.ForgetIdentity(id) 按层级撤销：只填 Tenant 撤销整个租户，填到 User 撤销该用户，填到 Session 撤销单个对话。覆盖显式会话与前缀条目，在用条目归还时销毁。全空返回 ErrIdentity。删除单个身份绑定句柄用 ForgetSessionAs(owner, key, id)，ForgetSession 只删除无身份句柄。

## 执行与限制

[前缀池](../internal/cache/prefix.go) 默认关闭。PrefixSlots 为 1 至 8 时启用，复用 [cache.Pool](../internal/cache/sessions.go) 的 TTL、LRU 与释放路径。独立池共享模型预算，满足 (Parallel + Sessions + PrefixSlots) × Context ≤ 8192；批处理且配置适配器时再计入 Parallel 个私有 context。每实例最多扫描 8 个候选，直接比较后端已解码 token，无需复制整份历史或维护前缀树。

模板、工具定义、思考模式都经过实际分词。至少保留最后一个输入位置重算 logits。可复用长度达到 MinPrefixTokens（默认 16）才选取该条目，优先最长，相同长度时优先相同 SessionID。输入过短时直接跳过。无匹配时申请新槽，满时淘汰最久未使用的空闲项。命中后独占并更新该槽，旧分支不会另外保存。全部忙时使用普通路径。显存预算不足仍按原有准入规则拒绝。

引擎使用相同选择逻辑，各自负责回退及实际命中计数。当前限支持序列回退的白名单模型。llama.cpp 租用的 KV 使用独立 context，计入显存预留，不参与共享批处理。Status.PrefixCache 仅报告配置、条目数、成功命中次数与累计实际复用与写入的输入 token。

[池测试](../internal/cache/prefix_test.go)与[运行时测试](../internal/runtime/prefix_test.go) 覆盖阈值、无范围、同 ID 不同范围、跨会话、最长前缀、忙时绕过、过期、主动清理、取消以及显式会话优先。设置 TINGLY_QWEN 和 YZMA_LIB 后运行 `go test -count=1 -v -run '^TestPrefix' ./internal/cache ./internal/runtime`。

含图片的请求不进入前缀池，也不复用显式会话的 KV：llama.cpp 的 mtmd 图像 chunk 是投影后的嵌入，不是可比较的 token，无法从 token 前缀验证图片是否相同。这类请求每次重新预填充，会话句柄保留但 KV 不记录可匹配的 token，因此换图不可能命中旧前缀。实现与限制见[图像输入](generation.md#图像输入)。

## 缓存隔离

按可信范围和 token 前缀复用 KV。

**背景**　相同会话可能编辑历史，不同用户也可能发送相同开头。仅依赖会话号会产生错误命中或跨用户共享。

**决策**　调用方提供可信 Scope 和可选 SessionID。Infer 在实例与范围内租用空闲槽，按完整历史重新编码并核对实际前缀。llama.cpp 至少重算最后一个输入位置，以刷新 logits。请求带适配器时，Infer 把适配器名称和 scale 作为缓存条目的变体参与匹配；基座、每个适配器和非零 scale 各自拥有独立条目，scale 0 与基座等价并共用分区。跨适配器的旧会话句柄返回 ErrStale；ForgetSession、ForgetPrefixes 和 ForgetIdentity 仍按所有者/范围/身份清除全部变体。终端用户维度由[终端会话映射](#终端会话映射)补充。

**影响**　命中量按跳过的位置统计。没有可用槽时可继续普通解码，错误或取消时丢弃相关状态。空闲 KV 占用内存，需限制数量和寿命。

**验证**　覆盖不同范围、改写、缩短、取消和重复请求。运行 TestLlamaReuse 比较冷、热输出及实际命中量。

## 终端会话映射

按可信终端身份划分 KV，同一提供商下的不同终端用户不能共享句柄或前缀。

**背景**　TB 通常以一个提供商凭据调用 Infer。原有边界只有 Scope（原生）或 Authorization（worker），同一凭据下的所有终端用户共享前缀池，显式句柄泄露后也能被同凭据的其他用户使用。把用户拼进 Scope 依赖每个调用方自行约定格式，worker 也没有可信通道传递用户。

**方案**　(1) 要求调用方把用户拼进 Scope：零改动，但约定分散，显式会话和 worker 无法覆盖。(2) 从消息、Anthropic metadata 或会话头推断：客户端可伪造，违背“Infer 不推断范围”的原则。(3) 新增结构化 Identity，只能由宿主代码或通过 worker 凭据校验的网关设置，同时作用于前缀池与显式会话。

**决策**　采用 (3)。Identity 放在 ChatOptions，Runtime.Chat、ChatSession、Manager.Chat 共用。前缀池和显式会话的匹配键都包含身份摘要，另保存租户、用户、会话三级摘要以支持层级撤销。worker 默认拒绝身份头（400），只有以 `-trust-identity` 启动且请求先通过 TINGLY_INFER_API_KEY 校验时，才把 `X-Tingly-Infer-Tenant`、`X-Tingly-Infer-User`、`X-Tingly-Infer-User-Session` 移入请求上下文，见[协议与身份](gateway-usage.md#终端身份)。

**代价**　同一凭据下的用户不再共享系统提示前缀，命中率下降，前缀槽占用随活跃用户数增长，仍受 PrefixSlots 与 LRU 限制。每个条目多保存四个摘要。身份字段的语义和稳定性由宿主负责，换了 User 值即视为新用户。worker 的信任以持有 API key 为前提，持有者可以声明任意身份。

**验证**　[池测试](../internal/cache/identity_test.go)覆盖同 Scope 不同用户、会话级隔离、字段边界、无身份兼容和层级撤销。[运行时测试](../internal/runtime/identity_test.go)用真实的端点租用路径证明：同一提供商 Scope、相同提示，两个用户冷请求均无命中、各自重复请求命中；他人句柄返回 ErrStale；worker 未信任时拒绝身份头，缺凭据返回 401，请求体字段无法注入。运行 `CGO_ENABLED=0 go test -count=1 -run Identity ./internal/cache ./internal/runtime`。

## 分层 KV 卸载

**问题**　前缀池与显式会话的槽数受 `(Parallel + Sessions + PrefixSlots) × Context ≤ 8192` 和显存预算限制。槽满或[显存回收](metal.md#kv-cache)时，最久空闲的条目被销毁。同一范围再次请求时需重算整段 prefill，长系统提示和 Agent 历史的首 token 延迟最受影响。

**约束**　不写新内核，只用引擎已有接口。保持 `CGO_ENABLED=0`。卸载后的 KV 仍是敏感数据，沿用现有隔离键。恢复必须核对模型、上下文参数和 token 前缀，失败时退回冷算而非报错。内存有界，磁盘默认关闭。跨实例迁移（prefill/decode 分离）不在范围内。

**方案**

| 方案 | 优点 | 代价 |
| --- | --- | --- |
| 只扩大槽数 | 无新代码 | 受 8192 位置和显存上限约束，空闲槽占设备内存 |
| 自写 KV 序列化 | 格式可控 | 需按架构处理布局，违背[引擎范围](packages.md) |
| 引擎序列状态接口加主机/磁盘分层（选用） | llama.cpp 已提供（GoInfer 后端当时也提供，已删除），格式由引擎校验 | 恢复需拷贝；拷贝与读写在锁外，写盘由后台协程完成 |

**选择**　[cache.Tier](../internal/cache/offload.go) 由每个模型的前缀池和显式会话池共享。只有容量淘汰和压力回收（`dropOldestIdleLocked`）会写入分层。TTL 过期、ForgetPrefixes、Forget 和取消仍直接销毁，并同步删除已卸载副本。条目保留原有空闲期限，卸载不会延长会话寿命。

- 键与池相同：`owner` 摘要（前缀为 Scope 加[终端身份](#终端会话映射)，显式会话为凭据加身份）。前缀条目没有句柄，显式会话按原句柄和 owner 恢复，两类条目不会互相匹配。分层同时保存 Scope 摘要和三级身份摘要，ForgetPrefixes 与 ForgetIdentity 一并删除已卸载副本。
- 前缀查找只在分层条目比所有空闲槽更长时才恢复，并要求达到 MinPrefixTokens。恢复的条目移出分层。恢复失败时若原空闲槽仍在则改用它，否则冷算。同一 owner 中被更长序列覆盖的条目直接删除。
- llama.cpp 使用 `llama_state_seq_get_data` / `set_data`（自持绑定 `Context.StateSeqGetData` / `StateSeqSetData`），负载前缀为指纹摘要。运行时层的池、指纹、隔离键、预算、LRU 和指标共用，状态拷贝与写入由自持绑定完成。新 context 需要显存租约，不能在池锁内创建，所以恢复延迟到 decode 时写入，并用 `MemorySeqPosMax` 核对位置数。失败时清空序列冷算并计数。
- 已删除的 GoInfer 后端当时使用 `decoder.Session.Snapshot` 和 `Model.LoadSession`，指纹作为快照 ID，引擎检查几何、CRC 与模型身份，再逐个比较 token。引擎拒绝快照的状态（循环层、MLA、多模态）在淘汰时丢弃，计为 rejected。
- 指纹为模型 SHA-256、后端、量化、设备、GPU 层数与切分、Context 的摘要。分层另存负载 SHA-256，磁盘文件头带指纹和负载摘要，读取时逐项核对。
- 主机预算按字节 LRU，是硬上限：`host_bytes` 统计分层在内存中持有的全部负载（常驻、排队写盘与写盘在途，包括在途期间已被移除的条目），任何时刻都不超过预算。接收新负载前，若只剩写盘在途的负载会占着内存而放不下，直接拒绝且不动其他条目；否则先删除被新负载覆盖的同 owner 前缀条目，仍放不下再淘汰本模型最旧的、内存可立即释放的条目（常驻或仍在排队写盘，计入 evictions），拒绝计入 rejected，不等待磁盘。接收后若启用磁盘层，把最旧的常驻条目排队写盘，直到常驻字节给下一个同样大小的负载留出空间，写完即释放内存，下一次卸载通常无需淘汰。磁盘关闭、条目超过磁盘预算或磁盘预算被在途写入占满时，条目留在内存，需要空间时再按 LRU 淘汰。负载必须先进入内存才能写盘，所以单个负载超过主机预算时不保存（计入 rejected），即使磁盘层更大。磁盘目录须为绝对路径且权限 0700，每个模型在其中创建独立的 `kv-*` 子目录，文件 0600，Close 时整体删除，不跨进程复用。进程崩溃会留下该子目录，需由运维清理。

```go
r, err := infer.Open(path, infer.CPUOptions{
    Backend: "llama", Library: lib, PrefixSlots: 2,
    OffloadMiB: 512,                                     // 主机层，0 关闭
    OffloadDiskMiB: 4096, OffloadDir: "/var/lib/infer/kv", // 可选磁盘层
})
```

独立服务对应 `-kv-offload-mib`、`-kv-offload-disk-mib` 与 `-kv-offload-dir`。`Status().KVOffload`（JSON `kv_offload`）报告预算、主机与磁盘字节、条目数、offloads、disk_spills、restores、restore_failures、rejected 和 evictions。restores 统计成功恢复，llama.cpp 延迟写入失败时从 restores 移到 restore_failures。

- 淘汰不在锁内拷贝。池锁内只把最久空闲条目移出池，并在分层登记一个占位（`snapshotting`）。随后由发起淘汰的请求在两把锁之外调用 Offload 拷出序列状态、计算 SHA-256，再短暂加分层锁填入占位，最后释放旧状态。状态已脱离池且空闲，拷出的 KV 与其 token 一致。压力回收（`ReclaimIdlePrefix`）同样在锁外拷贝，但在返回前释放设备内存，账本重试不受影响。
- 占位让遗忘和过期在拷贝期间依然生效：Forget、ForgetPrefixes、ForgetIdentity 删除占位后，拷贝完成即丢弃。显式会话在拷贝期间被请求时等待占位完成再恢复；前缀查找跳过占位，直接冷算或使用其他条目。
- 写盘交给每个模型一个后台写入协程。需要腾出余量的最旧条目标为 `writing` 入队，负载留在内存中（计入 `host_bytes`）直到文件写完并关闭，之后才发布路径并释放内存。恢复正在写的条目直接取内存副本，写入协程发现条目已离开分层后删除文件，因此不会读到半个文件。写入失败计入 write_failures 并淘汰该条目。条目在写盘在途时被遗忘、恢复认领、淘汰或去重删除时，负载与临时文件仍由写入协程持有，`host_bytes`、`writing_bytes`、`disk_bytes`、`pending_writes` 与进程账本保留该字节数，写入返回后才释放并删除文件（写入失败计入 write_failures）；`DropHost` 不把在途写入计为已释放字节，也不删除该条目，而是留给写入完成后成为磁盘副本。需要删除的磁盘文件（已落盘条目被遗忘、淘汰或去重，以及写盘在途时被移除条目的临时文件）只在分层锁内摘除条目并登记路径，由写入协程在锁外 unlink，并与排队写入交替执行，慢速或网络文件系统不会阻塞认领、预算统计或入队；已落盘条目在摘除时立即从 `disk_bytes` 扣减，待删文件不计入磁盘预算，淘汰判断只按仍保留的条目计算，因此慢速删除既不会多淘汰磁盘缓存条目，也不会让 `disk_bytes` 超过预算（物理文件在 unlink 完成前可能短暂留在私有目录中）。unlink 失败（不存在除外）最多尝试 3 次（含首次），重试之间在无其他工作时短暂退避，仍失败时计入 `unlink_failures` 并放弃该路径，文件留给 Close 的目录清理或运维处理；恢复认领后的删除与写盘失败后的临时文件清理也走同一重试与计数路径。写盘在途条目的字节（包括在途期间被移除的条目）在写入返回前仍计入 `disk_bytes` 与 `writing_bytes`；在途期间新溢出条目若会使 `disk_bytes` 超过磁盘预算，则新条目留在内存而不是为腾出预算淘汰已落盘缓存条目，写入返回后预算释放。Close 等待写入协程清空写队列与删除队列后再移除目录。遗忘请求返回时物理删除可能仍在进行，进程若在队列清空前崩溃，残留文件仍位于私有 `kv-*` 目录，与进程崩溃遗留目录一样由运维清理。排队与在途写入的内存与常驻条目共用主机预算，主机内存峰值不超过预算；放不下时淘汰或拒绝，以一次冷算换取有界内存且淘汰不等待磁盘。早先版本把写盘中的字节排除在预算判断之外，峰值可达预算的两倍（`script/limit --only memory` 在 2 MiB 预算下测得 2.75 MiB）。池关闭时等待仍在锁外拷贝的被淘汰状态，避免引擎关闭后再访问它。
- 恢复也分两步：池锁内认领条目（移出分层并保留文件），锁外读盘、校验并写入新状态。失败时重新加锁，若原空闲候选仍空闲且匹配则改用它，否则冷算。

**主机内存账本**　分层占用的主机内存（含正在写盘的负载，即使条目已在写盘在途时被遗忘、恢复认领或淘汰）计入进程级 [memory.HostBudget](../internal/memory/host.go)，与设备显存账本并列。选择进程级共享账本而不是只报告，因为每模型的 `-kv-offload-mib` 相加可能超出机器内存。`-kv-offload-host-limit-mib`（Go API 为 `CPUOptions.OffloadHost`，`infer.NewHostBudget`）设定所有模型合计上限，0 表示只统计。账本已满时，分层先淘汰本模型最旧的内存条目，仍不够则拒绝本次卸载（计入 rejected），不会跨模型淘汰。未提供账本的运行时共用包内一个不限额账本。`kv_offload` 新增 pending_writes、writing_bytes、write_failures、unlink_failures、process_host_bytes 与 process_host_limit_bytes。

**代价**　发起淘汰的请求仍要等自己的 Offload 拷贝完成，设备到主机的拷贝无法省去，但其他请求不再等待。拷贝期间被淘汰条目对前缀查找不可见，可能多一次冷算。写盘期间同一负载同时占内存与磁盘预算。主机层占进程 RAM，可由进程级账本限制，但不计入显存账本。磁盘文件与内存中的 KV 一样敏感，依赖目录权限保护，未加密。（已删除的 GoInfer CPU 的 KV 本就在主机内存，卸载只节省槽位。）

**验证**　[分层测试](../internal/cache/offload_test.go)用假状态覆盖淘汰与恢复、范围隔离、优先空闲槽与更长前缀、覆盖去重、预算与拒绝、磁盘权限与清理、篡改文件冷算、指纹不符、显式会话句柄恢复与过期、压力回收、终端身份隔离与撤销。锁外拷贝由慢写盘不阻塞同模型请求、写盘中恢复取内存副本、写盘中遗忘删除文件、写盘在途时遗忘/恢复认领/淘汰/去重与 DropHost 仍保留主机账本计费、写盘在途移除期间新溢出不会额外淘汰已落盘缓存条目、写盘排队与在途的字节计入主机预算（写入停滞时三个负载不会挤进只容两个的预算、只剩在途写入时拒绝、超过主机预算的负载即使有磁盘层也拒绝、覆盖去重先于淘汰腾出空间、并发卸载不同大小负载时采样的 `host_bytes` 与进程账本始终不超预算）、删除磁盘文件（已落盘条目移除与写盘在途条目）不持分层锁阻塞认领与统计、unlink 临时失败重试与持续失败计数报告、拷贝期间池锁空闲且会话请求等待或遗忘生效、进程账本跨模型限额等测试覆盖，均在 `-race` 下运行。[运行时测试](../internal/runtime/offload_test.go)在设置 TINGLY_QWEN 和 YZMA_LIB 后，以单槽 694 token 提示比较冷算与恢复的贪心输出和耗时，覆盖自持绑定 `own` 的主机层、强制写盘和 GoInfer CPU。[对拍门禁](../benchmark/parity.yaml)的 `qwen25-offload` 把前缀 KV 拷出、关闭源上下文、恢复进新会话并重放尾部，要求恢复后的 logits 与基线逐位一致。结果记录在 [HISTORY](../HISTORY.md)。

## 缓存断点（Anthropic cache_control）

**问题**　Anthropic Messages 用 `cache_control` 在 tools、system 块和消息块上标记断点，并按 `ttl`（5m 或 1h）保留断点之前的前缀，用量按断点区分写入与读取。[#16](https://github.com/tingly-dev/tingly-infer/pull/16) 之后 TB 只能把 system 块拼成纯文本，断点丢失。自动前缀池按 LRU 和统一的空闲期限淘汰，长系统提示在多用户交替时会被挤掉，1h 断点更无从表达。

**约束**　不新增 Anthropic HTTP 端点，协议解析仍在 TB。断点只在调用方的隔离范围（Scope 与 Identity）内生效。预算（槽数、显存、分层卸载）优先，无法保留断点时尽力而为、计入指标，不返回错误。不改模板，也不依赖某个模型的分词细节。

**方案**

| 方案 | 结论 |
| --- | --- |
| 断点只作提示，前缀池行为不变 | 不采用。无法表达 1h，也无法让断点优先于自动条目 |
| 每个断点复制一份 KV（llama `seq_cp` 或状态导出） | 不采用。前缀池每槽独立 context，跨槽复制等于一次卸载加恢复，开销与槽位都翻倍 |
| 在现有槽上钉住（pin）断点长度，淘汰时让位，条目随分层卸载携带（选用） | 每槽一份 KV 即可覆盖同一序列上的多个断点，复用已有 TTL、LRU、卸载和隔离逻辑 |

**定位 token 边界**　[生成层](../internal/generation/cachecontrol.go)先校验标记：type 只能是 ephemeral，ttl 为空、5m 或 1h，每请求至多 4 个，1h 必须排在 5m 之前（顺序 tools → system → messages），thinking 块和 tool_result 内层块上的标记报错，与 Anthropic 一致。随后在请求副本的断点位置插入哨兵字符（Unicode 非字符 U+FDD0 至 U+FDD3），用同一模板再渲染一次。每个哨兵之前的片段单独编码，与完整提示的 token 取最长公共前缀作为边界，所以跨边界合并的 token 不会算进去。位置规则：

- text 块在其文本末尾。system 块以换行连接，断点正好落在所标块之后，不受后续块影响（ChatOptions.SystemBlocks）。
- tool_result 块在其结果文本末尾。
- tool_use 块在下一条消息开头，覆盖整个 assistant 轮及下一轮的轮次头。
- tools 上的标记在第一条消息开头。本地模板把工具定义放进系统轮，所以 tools 断点同时覆盖系统提示；系统提示变化时它不会命中，这是与 Anthropic 的差异。

提示本身含哨兵字符、模板丢弃或复制了哨兵时，该断点的边界记为 0，由前缀池计为 dropped。只有带断点的请求才多一次渲染和至多 4 次编码。

**前缀池行为**　[cache.Pool](../internal/cache/breakpoints.go) 在 Finish 时把 MinPrefixTokens 以上且已被 KV 实际保留的断点记为条目的 pin（长度、TTL、截止时间），每个条目至多 8 个。

- 寿命：条目的截止时间取空闲期限与最长 pin 截止时间中较晚者。包含该前缀的后续请求（不论是否再带标记）都会刷新 pin，与 Anthropic 读取刷新 TTL 一致。
- 保护：请求只有完整包含某条目所有存活 pin 时才能租用它，否则会改写被钉住的前缀，这时改用其他条目或新槽。分层卸载中的条目同样跳过。
- 淘汰顺序：先淘汰没有存活 pin 的空闲条目（LRU）。不带断点的请求不能淘汰带 pin 的条目，没有空槽时走普通解码。带断点的请求可以淘汰 pin 最早到期的条目，计入 breakpoint_evictions。显存压力回收（ReclaimIdlePrefix）也可回收带 pin 的条目，同样计数。
- 分层卸载：被淘汰条目的 pin 随负载进入分层，分层条目的期限取 pin 截止时间，恢复时带回。被更长序列覆盖而去重的分层条目，其 pin 并入覆盖者。
- 隔离与撤销：pin 属于条目，匹配键仍是 (Scope, Identity)。ForgetPrefixes 与 ForgetIdentity 照常删除带 pin 的条目。显式会话（ChatSession、HTTP 会话头）忽略断点，没有前缀池或请求没有 Scope 与 Identity 时断点被忽略。

**用量**　设 P 为提示长度，R 为实际读取，B 为本次被钉住的最长断点，H 为其中 1h 断点的最长者。带断点的请求报告 cache_creation_input_tokens = max(0, B − R)，其中 1h 部分为 max(0, min(H, B) − R)，input_tokens = P − R − 写入。断点之后的 token 即使留在 KV 中也算普通输入，与 Anthropic 相同。读取仍报告实际跳过的位置，可能超过最后一个断点（自动前缀覆盖了更长的历史）。不带断点的请求沿用自动前缀口径（新保留的提示位置都算写入）。断点未被保留（无槽、过短、失败、边界未找到）时写入为 0。Result.CacheWrite1hTokens 与 Usage().CacheCreation 给出按 TTL 的拆分。

**指标**　PrefixStats 与 `/metrics` 新增 pinned_entries（当前带 pin 的条目数）、breakpoints（到达前缀池的断点数）、breakpoint_pins（成功钉住或刷新的断点）、breakpoint_hits（读取了钉住前缀的请求）、breakpoint_dropped（因无槽、过短、边界未找到、请求失败或被改写而未保留的断点）和 breakpoint_evictions（pin 未到期即被容量或显存压力淘汰的条目）。

**代价**　带 pin 的条目在 1h 内占住槽位，同一 Scope 下标记很多断点的用户会让其他用户的自动前缀走普通解码，槽数仍受 PrefixSlots 与显存预算约束，TB 需要决定谁可以标 1h。tools 断点与系统提示绑在一起。带断点的请求多一次模板渲染和至多 4 次编码。

**验证**　[池测试](../internal/cache/breakpoints_test.go)覆盖 pin 超过空闲期限、读取刷新与到期、分叉请求不改写 pin、槽满时的淘汰顺序与计数、显存回收、写入拆分与丢弃计数、身份隔离以及经分层卸载恢复 pin。[运行时测试](../internal/runtime/cache_control_test.go)经真实生成层（字节分词器、ChatML 模板）驱动：同身份跨请求命中、跨身份不命中、pin 比自动条目活得久、单槽压力下不报错、tools/tool_use/tool_result 断点边界、标记校验与哨兵冲突。设置 TINGLY_QWEN 后运行 `go test -count=1 -v -run TestCacheControlLive ./internal/runtime`，在真实 BPE 分词器上验证 GoInfer CPU 的 1h 系统断点写入与读取；设置 YZMA_LIB 后同一测试再跑 llama.cpp，未设置时该子测试以明确消息跳过。

## 多副本缓存局部性路由

同一模型 ID 的多个副本各自持有前缀池、显式会话和 KV。只按最少租用选择副本会把相同 Scope 的连续请求分到不同副本，每次重新预填充。管理器在路由时读取副本自己的前缀池摘要，把前缀位置作为选择权重。

```mermaid
flowchart LR
  A[请求带 Scope 与 Identity] --> B{显式会话句柄?}
  B -->|是| C[固定到句柄所在副本]
  B -->|否| D[遍历就绪且有空槽的副本]
  D --> E[前缀池 Hold: 空闲未过期条目、保留位置、活动 pin]
  E --> F[得分 = 租用数 - Cache 权重 - Pin 权重]
  F --> G[最低分; 平局取租用少、序号小]
  G -->|都没有前缀| H[按最少租用回退]
```

**摘要与新鲜度**　[cache.Pool.Hold](../internal/cache/prefix.go) 报告该副本对 `(Scope, Identity)` 是否有空闲、未过期的条目、可复用的位置上限，以及是否有活动 `cache_control` pin。它直接读前缀池索引，不复制 token，也不把 Scope 或身份写进指标。租用中的条目不计：其租约是独占的，并发请求此刻无法复用它。副本卸载后没有 endpoint，池随实例关闭；容量淘汰或 TTL 到期后 `Hold` 也不再返回，因此陈旧偏好不会出现。分层 KV 卸载不算局部性：只有仍在实例内的条目才参与路由。隔离副本的 KV 在工作进程里，本侧无法查看，改用 Manager 内以 `cache.Boundary` 摘要为键的“上次服务副本”提示（最多 4096 项，卸载时删除，请求未命中时也删除）；worker 内部的淘汰无法观察，因此这一路是尽力而为，只在进程内副本缺失时才使用。

**权重与取舍**　在就绪且有空槽的副本中，选 `租用数 - Cache - (有活动 pin ? Pinned : 0)` 最低者；分数相同时优先持有前缀者，再取租用更少、序号更小者。Cache 是“持有该前缀的副本最多可以多忙几个租用仍被优先”，默认 2；Pinned 默认 2，即活动 pin 合计 4。Cache=0 完全关闭前缀偏好（Pin 权重也不再生效），退回盲目的最少租用，便于对照测量。代价是命中路由可能选中更忙的副本，令该请求排队更久；`Manager.SetRouteWeights`、`-route-cache-weight`/`-route-pin-weight` 与 YAML `spec.routing` 暴露这个旋钮（运行期不可热改）。独立 HTTP 服务尚未开放自动前缀（请求不带 Prefix），因此该旋钮实际作用于启用了 PrefixSlots 的 Go 嵌入调用。显式会话句柄始终回到其副本，不受权重影响；句柄所在副本已卸载时仍返回 `ErrStale`。

**指标**　每个副本的 `ManagedStatus.Route` 与 `/metrics` 的 `tingly_infer_route_decisions_total{reason=cache_hit|least_loaded|affinity}` 统计成功选中的原因，`tingly_infer_route_saved_tokens_total` 累计命中路由预计复用的位置数（保留位置减一，最后一个位置仍需重算 logits）。这些是估计值：请求仍逐 token 核对，跨身份共享与 `cache_control` 语义不变。

**验证**　[副本测试](../internal/runtime/replica_test.go)用确定性分词和真实前缀池跑两副本：交替的无关流量下缓存感知路由的命中率高于盲目最少租用；会话句柄仍固定；卸载或淘汰后不再命中；pin 权重生效。真实 Qwen2.5 0.5B Q8_0（当时的 GoInfer CPU，现已删除；两副本、单前缀槽）的数字见 [HISTORY](../HISTORY.md)，设置 `TINGLY_QWEN` 后运行 `go test -run TestReplicaCacheLocalityLive ./internal/runtime`。混沌套件检查“每次命中估算的复用位置不超过一个上下文窗口”。

## 运维缓存管理

**问题**　Go API 已有 `Runtime.ForgetPrefixes`、`Runtime.ForgetIdentity` 与 `ForgetSessionAs`，但独立 HTTP 服务的运维方没有入口：无法在排空、压测或租户下线后立即释放前缀 KV，也看不到当前有哪些显式会话和自动前缀条目占用槽位。

**决策**　在 `/admin/reload`、`/admin/drain` 同一鉴权规则下新增三个只读/控制端点，另外只依赖已有池操作，不改变请求路径：

| 端点 | 方法 | 语义 |
| --- | --- | --- |
| `/admin/cache/flush` | POST | 按 model、scope、identity 过滤，丢弃自动前缀条目与（可选）其已卸载副本；不触碰显式会话 |
| `/admin/cache/forget` | POST | 撤销一个身份层级（镜像 `ForgetIdentity`）或一个显式会话句柄（镜像 `ForgetSessionAs`） |
| `/admin/sessions` | GET | 列出活动显式会话与前缀条目的模型、副本、年龄、空闲时间、保留 token、busy/pinned 与脱敏标识 |

- **路由与范围**　Runtime 只服务一个模型，Directory 与 Manager 按 model 过滤；Manager 的多副本会话句柄带 `rN.` 前缀，forget 解析后只发给持有该 KV 的副本。省略 model 时 Manager/Directory 作用于所有模型。
- **在途请求**　[cache.Pool.Flush](../internal/cache/admin.go) 对空闲条目立即 `drop`，对已租用条目只置 `discard`。请求继续使用它已经拿到的 KV 并正常完成，`Finish` 时再丢弃，所以清理不会破坏在途生成，也不会让显式会话半途失效。flush 不驱逐、不写入分层，只删除；`Offloaded` 打开时在同一池锁内按同一过滤器删除已卸载的前缀副本（explicit 会话副本有 handle，不会被匹配）。
- **隔离实例**　隔离 worker 的 KV 在子进程内，主机侧的前缀池为空：flush 的该副本标记 `unsupported`，`/admin/sessions` 不列出它。身份与会话 forget 仍经既有 `forget` 帧转发给 worker，响应标记 `remote`，计数由 worker 掌握（主机记为 0）。
- **脱敏**　列表中的句柄为“最多 4 个字符 + `…` + SHA-256 前 8 字节”，Scope 与身份只给摘要与层级；原句柄、Scope、身份值和凭据从不进入响应、指标标签或日志。审计日志只写 action、`actor`（Authorization 头 SHA-256 前 8 字节）、模型 ID、过滤标记与计数。列表只包含仍在实例内的条目；已卸载到主机或磁盘的副本不列出，可由 flush 清理。租用中的条目只报告 busy/pinned，不读取其 token 数，避免与请求线程争用同一个状态。
- **身份句柄**　forget 同时带 session 与 identity 时，identity 用于匹配该句柄的所有者（与 `ForgetSessionAs` 相同）；只带 identity 时按层级撤销该身份的全部条目；只带 session 时按零身份匹配，即撤销没有身份的 HTTP 句柄。
- **幂等**　身份遗忘是幂等的：没有匹配条目也返回 200 与零计数，因为租户下线可能重试。会话句柄是能力：未知或已撤销返回 404，租用中返回 409，与 `ErrStale`/`ErrBusy` 一致。
- **计数**　每个副本新增 `Status.CacheAdmin`，`/metrics` 导出 `tingly_infer_cache_flushes_total`、`_flush_entries_total`、`_flush_inflight_total`、`_flush_offloaded_total` 与对应的 `_forgets_*`。native `ForgetIdentity`/`ForgetSessionAs` 也走同一计数路径。计数器随实例重载从零开始，与其余 runtime 计数器一致。

**代价**　flush 与列表持有池锁复制元数据或删除空闲状态；前缀池条目数量受 `PrefixSlots` 限制，开销有界。已卸载副本的摘除与计数在池锁和分层锁内完成（与 `ForgetPrefixes` 相同），磁盘文件由写入协程在分层锁外删除，不阻塞认领或其他分层操作。显式会话列表包含 K 个条目，每个只复制摘要与计数，不含 token。

**验证**　[cache 测试](../internal/cache/admin_test.go)覆盖 scope/identity 过滤、在途租用标记后请求仍可用且结束时丢弃、已卸载副本删除而不误删显式会话副本、身份/会话计数、零身份错误与列表脱敏；[runtime 测试](../internal/runtime/admin_test.go)用真实前缀池与假状态覆盖 Runtime 在途 flush、身份 flush/forget、未知模型、Manager 多副本 `rN.` 路由、会话列表与指标导出；[HTTP 测试](../cmd/tingly-infer/admin_test.go)用假后端覆盖鉴权、405、JSON 模式与默认值、幂等/404/409 映射、审计日志 actor 与“日志不含 Scope/身份/句柄”的断言。运行 `CGO_ENABLED=0 go test ./internal/cache ./internal/runtime ./cmd/tingly-infer`。
