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
