# 调用方指定范围的 KV 前缀复用

```mermaid
flowchart LR
  A[调用方决定 Scope 与可选 SessionID] --> B[Runtime.Chat]
  B --> C[渲染模板并编码完整历史]
  C --> D{启用且有范围和足够 token}
  D -->|否| E[普通解码]
  D -->|是| F[同模型同范围内挑选空闲 KV]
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
}
result, err := r.Chat(ctx, fullHistory, opt, nil)
if err != nil { return err }
fmt.Println(result.CachedTokens)
```

- Scope 是共享边界。不同范围永不匹配。空白范围跳过查询和写入。同一范围允许跨会话复用。要严格隔离会话，调用方应为每个会话提供独立 Scope。请勿将提供商名称或所有人共用的 API key 当作用户边界。
- SessionID 是可选提示。相同 ID 也要逐 token 核验，缺省时直接查找最长前缀。缓存池只持有两个标识的 SHA-256 摘要，KV 和 token 仍属于敏感数据。
- 不填 ChatOptions.Prefix 可逐请求跳过。Runtime.ForgetPrefixes(scope) 删除已空闲条目，已租用条目归还时销毁。它不阻止未来请求重新创建缓存。原有 ChatSession 和 HTTP 显式会话优先，拥有独立池和原来的失效语义。

## 执行与限制

[前缀池](../internal/cache/prefix.go) 默认关闭。PrefixSlots 为 1 至 8 时启用，复用 [cache.Pool](../internal/cache/sessions.go) 的 TTL、LRU 与释放路径。独立池共享模型预算，满足 (Parallel + Sessions + PrefixSlots) × Context ≤ 8192。每实例最多扫描 8 个候选，直接比较后端已解码 token，无需复制整份历史或维护前缀树。

模板、工具定义、思考模式都经过实际分词。至少保留最后一个输入位置重算 logits。可复用长度达到 MinPrefixTokens（默认 16）才选取该条目，优先最长，相同长度时优先相同 SessionID。输入过短时直接跳过。无匹配时申请新槽，满时淘汰最久未使用的空闲项。命中后独占并更新该槽，旧分支不会另外保存。全部忙时使用普通路径。显存预算不足仍按原有准入规则拒绝。

GoInfer CPU 和 llama.cpp 使用相同选择逻辑，各自负责回退及实际命中计数。当前限支持序列回退的白名单模型。llama.cpp 租用的 KV 使用独立 context，计入显存预留，不参与共享批处理。Status.PrefixCache 仅报告配置、条目数、成功命中次数与累计实际复用与写入的输入 token。

[池测试](../internal/cache/prefix_test.go)与[运行时测试](../internal/runtime/prefix_test.go) 覆盖阈值、无范围、同 ID 不同范围、跨会话、最长前缀、忙时绕过、过期、主动清理、取消以及显式会话优先。设置 TINGLY_QWEN 和 YZMA_LIB 后运行 `go test -count=1 -v -run '^TestPrefix' ./internal/cache ./internal/runtime`。

## 缓存隔离

按可信范围和 token 前缀复用 KV。

**背景**　相同会话可能编辑历史，不同用户也可能发送相同开头。仅依赖会话号会产生错误命中或跨用户共享。

**决策**　调用方提供可信 Scope 和可选 SessionID。Infer 在实例与范围内租用空闲槽，按完整历史重新编码并核对实际前缀。llama.cpp 至少重算最后一个输入位置，以刷新 logits。

**影响**　命中量按跳过的位置统计。没有可用槽时可继续普通解码，错误或取消时丢弃相关状态。空闲 KV 占用内存，需限制数量和寿命。

**验证**　覆盖不同范围、改写、缩短、取消和重复请求。运行 TestLlamaReuse 比较冷、热输出及实际命中量。

## 分层 KV 卸载

**问题**　前缀池与显式会话的槽数受 `(Parallel + Sessions + PrefixSlots) × Context ≤ 8192` 和显存预算限制。槽满或[显存回收](metal.md#kv-cache)时，最久空闲的条目被销毁。同一范围再次请求时需重算整段 prefill，长系统提示和 Agent 历史的首 token 延迟最受影响。

**约束**　不写新内核，只用引擎已有接口。保持 `CGO_ENABLED=0`。卸载后的 KV 仍是敏感数据，沿用现有隔离键。恢复必须核对模型、上下文参数和 token 前缀，失败时退回冷算而非报错。内存有界，磁盘默认关闭。跨实例迁移（prefill/decode 分离）不在范围内。

**方案**

| 方案 | 优点 | 代价 |
| --- | --- | --- |
| 只扩大槽数 | 无新代码 | 受 8192 位置和显存上限约束，空闲槽占设备内存 |
| 自写 KV 序列化 | 格式可控 | 需按架构处理布局，违背[引擎范围](packages.md) |
| 引擎序列状态接口加主机/磁盘分层（选用） | llama.cpp 和 GoInfer 均已提供，格式由引擎校验 | 恢复需拷贝，磁盘层同步读写 |

**选择**　[cache.Tier](../internal/cache/offload.go) 由每个模型的前缀池和显式会话池共享。只有容量淘汰和压力回收（`dropOldestIdleLocked`）会写入分层。TTL 过期、ForgetPrefixes、Forget 和取消仍直接销毁，并同步删除已卸载副本。条目保留原有空闲期限，卸载不会延长会话寿命。

- 键与池相同：`owner` 摘要（现为 Scope 或会话凭据的 SHA-256，引入终端用户 Identity 后沿用同一 owner）。前缀条目没有句柄，显式会话按原句柄和 owner 恢复，两类条目不会互相匹配。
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

**代价**　淘汰时在池锁内同步拷贝序列状态，磁盘层还在锁内写文件，大 KV 会延长同模型其他请求取槽的等待。主机层占进程 RAM，不计入显存账本。磁盘文件与内存中的 KV 一样敏感，依赖目录权限保护，未加密。GoInfer CPU 的 KV 本就在主机内存，卸载只节省槽位。

**验证**　[分层测试](../internal/cache/offload_test.go)用假状态覆盖淘汰与恢复、范围隔离、优先空闲槽与更长前缀、覆盖去重、预算与拒绝、磁盘权限与清理、篡改文件冷算、指纹不符、显式会话句柄恢复与过期、压力回收。[运行时测试](../internal/runtime/offload_test.go)在设置 TINGLY_QWEN 和 YZMA_LIB 后，以单槽 694 token 提示比较冷算与恢复的贪心输出和耗时，覆盖 llama.cpp 主机层、强制写盘和 GoInfer CPU。结果记录在 [HISTORY](../HISTORY.md)。
