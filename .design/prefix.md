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

[前缀池](../internal/cache/prefix.go) 默认关闭。PrefixSlots 为 1 至 8 时启用，复用 [cache.Pool](../internal/cache/sessions.go) 的 TTL、LRU 与释放路径。独立池共享模型预算，满足 (Parallel + Sessions + PrefixSlots) × Context ≤ 8192。每实例最多扫描 8 个候选，直接比较后端已解码 token，无需复制整份历史或维护前缀树。

模板、工具定义、思考模式都经过实际分词。至少保留最后一个输入位置重算 logits。可复用长度达到 MinPrefixTokens（默认 16）才选取该条目，优先最长，相同长度时优先相同 SessionID。输入过短时直接跳过。无匹配时申请新槽，满时淘汰最久未使用的空闲项。命中后独占并更新该槽，旧分支不会另外保存。全部忙时使用普通路径。显存预算不足仍按原有准入规则拒绝。

GoInfer CPU 和 llama.cpp 使用相同选择逻辑，各自负责回退及实际命中计数。当前限支持序列回退的白名单模型。llama.cpp 租用的 KV 使用独立 context，计入显存预留，不参与共享批处理。Status.PrefixCache 仅报告配置、条目数、成功命中次数与累计实际复用与写入的输入 token。

[池测试](../internal/cache/prefix_test.go)与[运行时测试](../internal/runtime/prefix_test.go) 覆盖阈值、无范围、同 ID 不同范围、跨会话、最长前缀、忙时绕过、过期、主动清理、取消以及显式会话优先。设置 TINGLY_QWEN 和 YZMA_LIB 后运行 `go test -count=1 -v -run '^TestPrefix' ./internal/cache ./internal/runtime`。

## 缓存隔离

按可信范围和 token 前缀复用 KV。

**背景**　相同会话可能编辑历史，不同用户也可能发送相同开头。仅依赖会话号会产生错误命中或跨用户共享。

**决策**　调用方提供可信 Scope 和可选 SessionID。Infer 在实例与范围内租用空闲槽，按完整历史重新编码并核对实际前缀。llama.cpp 至少重算最后一个输入位置，以刷新 logits。终端用户维度由[终端会话映射](#终端会话映射)补充。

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
| 引擎序列状态接口加主机/磁盘分层（选用） | llama.cpp 和 GoInfer 均已提供，格式由引擎校验 | 恢复需拷贝；拷贝与读写在锁外，写盘由后台协程完成 |

**选择**　[cache.Tier](../internal/cache/offload.go) 由每个模型的前缀池和显式会话池共享。只有容量淘汰和压力回收（`dropOldestIdleLocked`）会写入分层。TTL 过期、ForgetPrefixes、Forget 和取消仍直接销毁，并同步删除已卸载副本。条目保留原有空闲期限，卸载不会延长会话寿命。

- 键与池相同：`owner` 摘要（前缀为 Scope 加[终端身份](#终端会话映射)，显式会话为凭据加身份）。前缀条目没有句柄，显式会话按原句柄和 owner 恢复，两类条目不会互相匹配。分层同时保存 Scope 摘要和三级身份摘要，ForgetPrefixes 与 ForgetIdentity 一并删除已卸载副本。
- 前缀查找只在分层条目比所有空闲槽更长时才恢复，并要求达到 MinPrefixTokens。恢复的条目移出分层。恢复失败时若原空闲槽仍在则改用它，否则冷算。同一 owner 中被更长序列覆盖的条目直接删除。
- llama.cpp 使用 `llama_state_seq_get_data` / `set_data`（yzma `StateSeqGetData` / `StateSeqSetData`），负载前缀为指纹摘要。新 context 需要显存租约，不能在池锁内创建，所以恢复延迟到 decode 时写入，并用 `MemorySeqPosMax` 核对位置数。失败时清空序列冷算并计数。
- GoInfer 使用 `decoder.Session.Snapshot` 和 `Model.LoadSession`，指纹作为快照 ID，引擎检查几何、CRC 与模型身份，再逐个比较 token。引擎拒绝快照的状态（循环层、MLA、多模态）在淘汰时丢弃，计为 rejected。
- 指纹为模型 SHA-256、后端、量化、设备、GPU 层数与切分、Context 的摘要。分层另存负载 SHA-256，磁盘文件头带指纹和负载摘要，读取时逐项核对。
- 主机预算按字节 LRU。超出时先把最旧条目写盘，磁盘关闭或超出磁盘预算则淘汰。单个负载超过两层预算时不保存。磁盘目录须为绝对路径且权限 0700，每个模型在其中创建独立的 `kv-*` 子目录，文件 0600，Close 时整体删除，不跨进程复用。进程崩溃会留下该子目录，需由运维清理。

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
- 写盘交给每个模型一个后台写入协程。超出主机预算的最旧条目标为 `writing` 入队，负载留在内存中直到文件写完并关闭，之后才发布路径并释放内存。恢复正在写的条目直接取内存副本，写入协程发现条目已离开分层后删除文件，因此不会读到半个文件。写入失败计入 write_failures 并淘汰该条目。排队写入占用的内存以主机预算为上限（单个负载更大时为一个负载），超出时直接淘汰而非排队（计入 evictions），以一次冷算换取有界内存且淘汰不等待磁盘，所以主机内存峰值约为预算的两倍。池关闭时等待仍在锁外拷贝的被淘汰状态，避免引擎关闭后再访问它。
- 恢复也分两步：池锁内认领条目（移出分层并保留文件），锁外读盘、校验并写入新状态。失败时重新加锁，若原空闲候选仍空闲且匹配则改用它，否则冷算。

**主机内存账本**　分层占用的主机内存（含正在写盘的负载）计入进程级 [memory.HostBudget](../internal/memory/host.go)，与设备显存账本并列。选择进程级共享账本而不是只报告，因为每模型的 `-kv-offload-mib` 相加可能超出机器内存。`-kv-offload-host-limit-mib`（Go API 为 `CPUOptions.OffloadHost`，`infer.NewHostBudget`）设定所有模型合计上限，0 表示只统计。账本已满时，分层先淘汰本模型最旧的内存条目，仍不够则拒绝本次卸载（计入 rejected），不会跨模型淘汰。未提供账本的运行时共用包内一个不限额账本。`kv_offload` 新增 pending_writes、writing_bytes、write_failures、process_host_bytes 与 process_host_limit_bytes。

**代价**　发起淘汰的请求仍要等自己的 Offload 拷贝完成，设备到主机的拷贝无法省去，但其他请求不再等待。拷贝期间被淘汰条目对前缀查找不可见，可能多一次冷算。写盘期间同一负载同时占内存与磁盘预算。主机层占进程 RAM，可由进程级账本限制，但不计入显存账本。磁盘文件与内存中的 KV 一样敏感，依赖目录权限保护，未加密。GoInfer CPU 的 KV 本就在主机内存，卸载只节省槽位。

**验证**　[分层测试](../internal/cache/offload_test.go)用假状态覆盖淘汰与恢复、范围隔离、优先空闲槽与更长前缀、覆盖去重、预算与拒绝、磁盘权限与清理、篡改文件冷算、指纹不符、显式会话句柄恢复与过期、压力回收、终端身份隔离与撤销。锁外拷贝由慢写盘不阻塞同模型请求、写盘中恢复取内存副本、写盘中遗忘删除文件、拷贝期间池锁空闲且会话请求等待或遗忘生效、进程账本跨模型限额等测试覆盖，均在 `-race` 下运行。[运行时测试](../internal/runtime/offload_test.go)在设置 TINGLY_QWEN 和 YZMA_LIB 后，以单槽 694 token 提示比较冷算与恢复的贪心输出和耗时，覆盖 llama.cpp 主机层、强制写盘和 GoInfer CPU。结果记录在 [HISTORY](../HISTORY.md)。
