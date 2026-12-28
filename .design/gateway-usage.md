# TB 原生启动与缓存用量

```mermaid
flowchart LR
  O[OpenAI Chat] <--> TB[TB 鉴权、协议转换、SSE]
  A[Anthropic Messages] <--> TB
  TB <-->|同一原生 provider| C[TB nativeClient]
  C -->|完整消息、Scope、Identity、可选 SessionID| R[Infer Runtime.Chat]
  R --> P[同模型、同范围、同终端身份前缀匹配]
  P --> B[llama.cpp]
  B -->|实际读取与保留长度| R
  R -->|增量回调与最终 Result| C
```

[task tb:start](../NATIVE.md#一键启动) 先构建带 infer 标签的 TB，注册时探测 GGUF、试生成一个 token 并释放。服务阶段只加载一个模型，两个协议共享进程内 Runtime。注册与服务使用同一组环境变量。设备选择和托管库校验共用 [profile](../profile/profile.go)。独立 worker 仍可单独启动。

## 身份与隔离

[TB 鉴权](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/internal/middleware/auth.go) 成功后在请求上下文中传递带类别的身份摘要。全局模型密钥对应一个本地范围，验证过的企业上下文再区分用户，团队共享密钥按团队、用户和令牌 ID 区分。缺失必要身份时绕过缓存。共用本地密钥的多个客户端能复用共同前缀，彼此不信任时应关闭复用或分开部署。

[原生客户端](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/internal/client/native.go) 仅把 TB 已解析的会话头或 Anthropic 用户字段当作匹配长度相同情况下的提示。IP 不参与。客户端无法指定 Scope。Infer 只接收 [PrefixKey](prefix.md) 和 Identity，不解析协议。Anthropic cache_control 断点由 TB 原样放进原生块字段，Infer 在同一边界内钉住前缀，见[缓存断点](prefix.md#缓存断点anthropic-cache_control)。

### 终端身份

[Identity](prefix.md#终端身份) 把 TB 已鉴权的终端用户带进 Infer，使同一提供商凭据下的用户互不共享 KV。只有宿主能设置：

- **原生 provider**：TB 在 nativeClient 中填写 `ChatOptions.Identity`。Tenant 取企业或团队 ID，User 取已验证的用户 ID，Session 可取 TB 已解析的会话 ID（需要跨对话复用时留空）。字段带 `json:"-"`，经 SDK 规范化的请求体无法写入。
- **独立 worker**：默认收到 `X-Tingly-Infer-Tenant`、`X-Tingly-Infer-User`、`X-Tingly-Infer-User-Session` 任一头即返回 400，避免网关误以为已隔离。以 `-trust-identity` 启动（必须同时设置 TINGLY_INFER_API_KEY，否则拒绝启动）后，请求先通过 Bearer 校验，再把这三个头移入上下文，后续处理不再读取原始头。每个字段最长 256 字节，重复的头返回 400。携带身份时，worker 以“凭据 + 身份”为边界启用前缀复用，并把显式会话句柄绑定到该身份。Go 宿主自行鉴权时可用 `infer.WithIdentity(ctx, id)` 再调用 Handler。
- **未提供身份**：行为不变。原生按 Scope 共享，worker 按 Authorization 共享显式会话，不启用自动前缀。

TB 侧仍需后续改动：nativeClient 把鉴权结果映射为 Identity，HTTP provider 在 worker 开启 `-trust-identity` 时转发三个头。本仓库不修改 TB。

## 统计口径

[归还缓存时](../internal/cache/sessions.go) 计算本次写入。设 P 为完整输入长度，R 为实际跳过的输入位置，K 为成功解码后保留的 token 数。W = max(0, min(P, K) − R)。生成部分不计入 W，取消、失败、丢弃或未取得缓存的请求不记写入。显式会话也返回这组数字，PrefixStats 只累计自动前缀池。

| 含义 | Infer Result | OpenAI Chat | Anthropic Messages |
|---|---|---|---|
| 输入 | PromptTokens | prompt_tokens = P | input_tokens = P − R − W |
| 读取 | CachedTokens | prompt_tokens_details.cached_tokens | cache_read_input_tokens |
| 写入 | CacheWriteTokens | prompt_tokens_details.cache_write_tokens（TB 扩展） | cache_creation_input_tokens |

带 cache_control 断点的请求改用 Anthropic 口径：W 只计到本次被保留的最长断点 B，即 W = max(0, B − R)，断点之后的位置计入 input_tokens，见[缓存断点的用量](prefix.md#缓存断点anthropic-cache_control)。Result.CacheWrite1hTokens 是 1h 断点下的写入。

Result.Usage() 按此表直接给出 Anthropic 的四个字段，以及按 TTL 拆分的 cache_creation。这些数字描述本地 KV 工作量，不能据此推算云端账单。零值字段可能省略。流式以最终用量为准，OpenAI 需设置 stream_options.include_usage，Anthropic 读取 message_delta。相同提示重复时重算最后一个位置获取 logits，例如 62 个输入 token 读 61、写 1，此时 Anthropic 的 input_tokens 为 0。更换协议也可能命中相同模板前缀。

## 验收

运行 [双协议测试](../gateway_tools_test.go) 比较同一提示的普通响应、重复响应和 SSE 末帧。Linux amd64、llama.cpp CPU、Qwen2.5 Q4 实测两种协议都得到上例的重复请求计数。单元测试另覆盖身份摘要、不同范围、丢弃、失败和生成 token 排除。思考块、预算、停止序列与工具组合的真实权重验证见下文 [Anthropic Messages 对齐](#anthropic-messages-对齐)的验证段，由 `TestThinkingBlocksLive` 在设置 `TINGLY_QWEN3` 时执行。

## 协议与身份

由 TB 统一处理协议和身份。

**背景**　TB 已有鉴权、路由和多协议接口。让每次本地调用再经过 HTTP 会增加序列化开销，也需要维护两套协议行为。

**决策**　原生 provider 直接调用 Runtime.Chat。Infer 通过回调传递增量内容，通过 Result 返回用量和停止原因。TB 负责 OpenAI 和 Anthropic 的报文、令牌及身份范围。

**影响**　同一实例能为两种协议服务。独立 worker 仍可提供 OpenAI 兼容入口，原生模式无需同时启动它。TB 保持自身 CGO 构建环境。

**验证**　按照[原生接入](../NATIVE.md#一键启动)运行 TestBoxCacheUsage，检查两个协议的普通与流式用量。

终端用户的 KV 隔离见[终端会话映射](prefix.md#终端会话映射)：身份只由宿主或通过 worker 凭据的网关设置，客户端报文无法伪造。TestWorkerIdentityHeaders 验证 worker 的信任边界。

## Anthropic Messages 对齐

Anthropic Messages 是首要协议。TB 负责报文、SSE、鉴权、路由和协议适配，Infer 的原生 Go 类型提供 1:1 映射所需的字段。下表按 TB 直接调用 Runtime.Chat、ChatSession 或 Manager.Chat 审计，“改前”指 [#13](https://github.com/tingly-dev/tingly-infer/pull/13) 合并后的状态。

状态：一致（字段直接对应）、有损（能映射但丢信息或受限，超限报错而不静默）、缺失、不做（属于 TB，或对本地模型没有意义）。

### 请求

| Anthropic 字段 | 改前 | 现在 | Infer 字段与说明 |
|---|---|---|---|
| model | 一致 | 一致 | Runtime 只有一个模型。Manager.Chat 用 id 选择 |
| max_tokens | 一致 | 一致 | MaxTokens，受窗口和 Policy.MaxOutputTokens 限制 |
| system（字符串） | 有损：要改写成首条 system 消息 | 一致 | ChatOptions.System。与首条 system 消息同时给出时报错 |
| system（text 块数组） | 有损 | 一致 | ChatOptions.SystemBlocks，文本以换行连接，断点所在块的边界保留。与 System 同时给出时报错 |
| content 字符串 | 一致 | 一致 | Message.Content |
| text 块 | 有损：由 TB 拼接 | 一致 | Message.Blocks。同一消息的多个 text 块用换行连接 |
| tool_use 块 | 有损：改成 ToolCalls | 一致 | Blocks 中的 tool_use，input 必须是对象。模板总是先文本后调用，交错顺序按此渲染 |
| tool_result 块 | 有损：要拆成 tool 消息，同一条 user 消息里的文本无法表达 | 一致 | tool_result 必须在 text 之前。随结果发送的文本渲染为工具循环内的用户轮（Turn.ToolLoop），不会打断推理保留规则 |
| tool_result.content 块数组 | 有损 | 一致（仅文本） | 图片等块报错 |
| tool_result.is_error | 缺失 | 有损 | 渲染为 `Error: ` 前缀（内容为空时为 `Error`）。没有模板能读到错误标志：GoInfer v0.27 的 chat.Turn 没有该字段，Jinja 路径不渲染工具轮（工具能力只来自内置模板）。GoInfer 增加 Turn 错误字段后再传给模板 |
| cache_control（system 块、tools、text / tool_use / tool_result 块） | 缺失 | 一致（尽力而为） | Block.CacheControl、Tool.CacheControl、SystemBlocks 中块的 CacheControl。在 Scope 与 Identity 的前缀池内钉住断点之前的 KV，见[缓存断点](prefix.md#缓存断点anthropic-cache_control)。预算不足时不保留、计入指标、不报错。需要 PrefixSlots 与 Scope 或 Identity，显式会话忽略 |
| cache_control.ttl 5m / 1h | 缺失 | 一致 | 两种 TTL 都支持，读取刷新。1h 须在 5m 之前，最多 4 个断点，违反时报错 |
| cache_control 在 tools 上 | 缺失 | 有损 | 本地模板把工具放进系统轮，断点落在第一条消息开头，同时覆盖系统提示 |
| cache_control 在 thinking 块或 tool_result 内层块上 | 缺失 | 一致 | 报错，与 Anthropic 一致 |
| 顶层自动 cache_control | 缺失 | 不做 | TB 可把它放到最后一个可缓存块上；不带断点的请求本来就走自动前缀复用 |
| 最小可缓存长度 | 缺失 | 有损 | 短于 MinPrefixTokens（默认 16）的断点不保留、不报错，Anthropic 的 512 至 4096 下限不适用于本地模型 |
| thinking 块（历史回放） | 缺失：只能丢弃 | 一致 | 转为 Turn.Reasoning，按模型模板的历史规则在当前工具循环内保留。Qwen3-0.6B 实测 thinking+text 历史可回放；只有思考、没有可见文本的轮次仍被拒绝 |
| thinking.signature | 缺失 | 不做 | 输入保留但不校验，输出为空字符串 |
| redacted_thinking | 缺失 | 有损 | 接受后丢弃，本地模型无法解读 |
| image 块 | 缺失 | 一致（需视觉投影） | Message.Blocks 中的 image，source 支持 Anthropic 的 base64 与 url；块顺序与文本保持一致。模型必须加载 mmproj，否则返回 ErrUnsupported；只允许 user 消息，每个请求至多 4 张、每张至多 8 MiB。OpenAI 入口只接受 data URI。图像请求不使用前缀池与会话 KV，见[图像输入](generation.md#图像输入) |
| audio 块（扩展） | 缺失 | 一致（需音频投影） | Message.Blocks 中的 audio，source 复用图像的 source 形状但只接受 base64 `audio/wav` 或 `audio/mpeg`（MP3）。公开 Anthropic Messages 没有 audio 类型，这是 Infer 的文档化扩展；OpenAI 入口把 `input_audio`（base64，format 为 wav 或 mp3）映射到同一种块。模型必须加载音频投影，否则返回 ErrUnsupported；只允许 user 消息，每个请求至多 4 段、每段编码后至多 8 MiB（解码另受 1670 万采样上限约束）。音频请求不使用前缀池与会话 KV，见[音频输入](generation.md#音频输入) |
| document 等块 | 缺失 | 缺失 | 报错，不静默丢弃 |
| 相邻同角色消息 | 缺失：报错 | 一致 | 相邻的 Blocks 消息合并，与 Anthropic 相同 |
| 末尾 assistant 预填充 | 缺失 | 缺失 | 报错 |
| tools：name、description、input_schema | 一致 | 一致 | Tool{Type:"function"}，input_schema 填入 Function.Parameters |
| 服务器工具（web_search 等） | 不做 | 不做 | 由 TB 或客户端处理 |
| tool_choice auto / any / tool / none | 一致 | 一致 | ToolChoice 分别取 `"auto"`、`"required"`、`{"type":"function","function":{"name":…}}`、`"none"` |
| disable_parallel_tool_use | 一致 | 一致 | ParallelToolCalls=false |
| any 或 tool 与 thinking 同用 | 一致 | 一致 | 两边都拒绝；Qwen3-0.6B 上强制调用与 thinking 在原生和 HTTP 入口均返回 400 |
| thinking.type enabled / disabled | 一致 | 一致 | EnableThinking。模型不支持时返回 ErrUnsupported |
| thinking.budget_tokens | 缺失 | 一致 | ThinkingBudget，取值 1 到 MaxTokens−1。本地窗口小，不强制 Anthropic 的 1024 下限。模板没有推理标记时报错。预算用尽后强制家族收尾短语和结束标记（短语不计入预算，见[思考预算收尾短语](generation.md#思考预算收尾短语)）。Qwen3-0.6B Q8_0 上预算 8 得到 8 个思考 token、约 15 个中文短语 token 后结束并回答 |
| stop_sequences | 有损：至多 4 个 | 一致 | Stop。原生至多 16 个，每个至多 256 字节。OpenAI 入口仍限 4 个。Qwen3-0.6B 实测只匹配可见正文，隐藏思考中的匹配不触发 |
| temperature | 一致 | 一致 | 取值 [0,2]，覆盖 Anthropic 的 [0,1] |
| top_p | 一致 | 一致 | TopP |
| top_k | 缺失 | 一致 | TopK，两个后端都由采样器实现 |
| metadata.user_id | 不做 | 不做 | 不作为身份，身份只来自 TB 鉴权后填写的 ChatOptions.Identity。TB 可以把它当作 PrefixKey.SessionID 的提示 |
| stream | 一致 | 一致 | 回调 |
| service_tier、container、mcp_servers | 不做 | 不做 | 网关功能 |

图像或音频块与 cache_control、tools、thinking 不能同时使用：媒体 prompt 只用模型自带模板渲染角色与内容，这些组合会返回 400 而不是被静默丢弃。媒体 prompt 不进入前缀池，带媒体的请求返回 400 而不是忽略断点。媒体 token 计入 PromptTokens / input_tokens；由于不复用 KV，这些输入位置不会出现在 cache_read_input_tokens 中。

### 响应

| Anthropic 字段 | 改前 | 现在 | Infer 字段与说明 |
|---|---|---|---|
| content[] | 有损：只有 Text 和 ToolCalls，推理不可见 | 一致 | Result.Blocks，按生成顺序排列 thinking、text、tool_use。Text 和 ToolCalls 保持不变。Qwen3-0.6B 实测 thinking→text 与 thinking→tool_use 顺序 |
| tool_use.id | 一致 | 一致 | 以 `call_` 开头的随机字符串，客户端视为不透明值 |
| stop_reason | 有损：FinishReason 的 stop 无法区分 end_turn 和 stop_sequence | 一致 | Result.StopReason：end_turn、max_tokens、stop_sequence、tool_use。FinishReason 仍是 OpenAI 值。Qwen3-0.6B 实测四种值 |
| stop_sequence | 缺失 | 一致 | Result.StopSequence。多个序列同时命中时取最早出现的位置，位置相同取 Stop 中靠前的一个。Qwen3-0.6B 实测可见正文命中并回显，隐藏思考不命中 |
| pause_turn、refusal | 不做 | 不做 | 本地没有服务器工具或安全拦截 |
| usage.input_tokens | 有损：TB 自行计算 P−R−W | 一致 | Result.Usage().InputTokens，三项输入之和等于 PromptTokens |
| usage.cache_read_input_tokens | 一致 | 一致 | Usage().CacheReadInputTokens，即 CachedTokens |
| usage.cache_creation_input_tokens | 一致 | 一致 | Usage().CacheCreationInputTokens，即 CacheWriteTokens。带断点时只计到最后一个被保留的断点 |
| usage.cache_creation.ephemeral_5m / 1h_input_tokens | 缺失 | 一致 | Usage().CacheCreation，1h 部分来自 CacheWrite1hTokens。自动前缀的写入计为 5m |
| usage.output_tokens | 一致 | 一致 | 包含思考 token，与 Anthropic 计费口径相同 |
| id、type、role、model | 不做 | 不做 | TB 生成 |

### 流式事件

| Anthropic 事件 | 改前 | 现在 | 说明 |
|---|---|---|---|
| message_start | 有损 | 有损 | TB 在调用前发送。此时提示还未编码，usage 以 message_delta 为准 |
| content_block_start / delta / stop（text） | 有损：emit 只有文本，没有块边界 | 一致 | ChatOptions.OnBlock，delta 的 Block.Text 对应 text_delta |
| thinking 块与 thinking_delta | 缺失 | 一致 | OnBlock 的 thinking 块。不产生 signature_delta。Qwen3-0.6B 实测 thinking_delta 与块边界 |
| tool_use 块与 input_json_delta | 有损：OnToolCall 一次给出完整调用 | 一致 | start 带 ID 和 Name，随后一个包含完整 Input 的 delta，然后 stop。参数通过校验后才发出，不逐 token 输出 |
| message_delta | 有损 | 一致 | 由 Result 的 StopReason、StopSequence 和 Usage() 构造 |
| message_stop、ping、error | TB | TB | 错误按 TB 现有规则映射 |

块事件的顺序由生成层保证：每个块依次是 start、若干 delta、stop，Index 从 0 递增，块之间不交错。通常顺序是 thinking、text、tool_use。生成失败或取消时回调可能停在块中间，Chat 返回错误，TB 应发送 error 事件，不补发 stop。

### OpenAI 路径保持不变

TB 现有 nativeClient 用 `infer.ChatRequest` 严格解码并调用 `Options()`，读取 Message、ToolCall、Result 的原有字段。新增字段都是追加的：Message.Blocks 带 `json:"-"`，OpenAI 请求体里出现 blocks 键仍按未知字段返回 400；Result 的 Text、ToolCalls、FinishReason 和用量字段含义不变，推理仍不进入 Text 和 emit。唯一的入口差异是第 5 个 stop 序列由 Options() 拒绝（param 为 stop），而不是在生成层拒绝，HTTP 状态和结果相同。

### 决策：在原生类型中采用 Anthropic 内容块

**问题**　TB 的 Anthropic 入口先把请求转换成 OpenAI 形状，再交给 Infer。工具结果里的 is_error、同一条消息中的工具结果和文本、思考块、budget_tokens、top_k、stop_sequence 回显和 stop_reason 在这一步丢失或报错，流式输出也没有块边界。

**方案**

| 方案 | 结论 |
|---|---|
| 在独立 worker 上增加 Anthropic HTTP 端点 | 不采用。协议适配属于 TB，worker 的 OpenAI 入口保持最小 |
| 新增一套 Anthropic 专用的 Chat 方法和类型 | 不采用。两套入口需要分别维护准入、缓存和策略，容易产生差异 |
| 在现有 Message、ChatOptions、Result 上追加块字段和块回调 | 采用。所有入口仍经过 endpoint.run，旧调用方不受影响 |

**实现**　[contracts/blocks.go](../internal/contracts/blocks.go) 定义 Block、BlockEvent 和 Usage，JSON 键与 Anthropic 相同。[对话展开](../internal/generation/tools.go) 把块消息展开为模板使用的轮次。[块流](../internal/generation/blocks.go) 从可见文本、回复分离器得到的推理和已校验的工具调用生成块事件，并用 GoInfer 库的 ReasoningBudget 在预算用尽时强制结束推理。stop_reason 在生成层与 FinishReason 一同确定。

**代价**　思考内容现在会出现在 Result.Blocks 和 OnBlock 中。需要隐藏推理的部署由 TB 决定是否转发，或用 Policy.DisableThinking 关闭思考。is_error 只能以文本前缀表达（见上表）。tool_use 的参数在校验后整体发出，客户端看不到逐 token 的参数。原生 stop 上限从 4 提高到 16，过滤器开销随序列数线性增长。

**验证**　[Anthropic 对齐测试](../internal/runtime/anthropic_test.go) 用脚本化后端驱动真实生成层，覆盖文本块事件顺序、四种 stop_reason 及 stop_sequence 回显、tool_use 块与 OnToolCall 的 ID 一致、块形式与 OpenAI 形式的工具往返渲染出相同提示、is_error 和随结果发送的文本、各类非法块在解码前被拒绝、System 字段、top_k 透传、思考块、思考预算强制截断、思考在工具循环中回放、用量拆分，以及 OnBlock 计入流式能力检查、历史中的工具块受工具策略约束。原有 OpenAI 测试全部通过。

[真实权重测试](../internal/runtime/anthropic_live_test.go) 现在覆盖 Qwen3-0.6B Q8_0（SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`，`task fetch` 经 `hfcache` 取得，内置 ID `qwen3-0.6b`）。`TestThinkingBlocksLive` 在 GoInfer CPU（当时的默认后端，现已删除）、窗口 2048 上验证：

- 提示 `只回答数字：1+1等于几？`（18 prompt tokens）、预算 8、上限 200：生成 72 token，思考块 8 token（文本重编码 7），块为 thinking→text，`end_turn`；`Result.Blocks`、每个 `OnBlock` delta 的累加和可见 `Text` 一致。
- 块事件按每块 `content_block_start`、若干 `content_block_delta`、`content_block_stop` 排列（Index 递增、不交错），测试断言块顺序与 delta 累加；`message_start`、`message_delta`、`message_stop` 由网关在调用前后添加，测试不验证网关的这层报文。
- 上限 2 时 2 token、空文本、`max_tokens`；预算 ≥ `max_tokens` 或未开启思考会在解码前报错。另一次单独探测中，预算 16 的思考块在 16 token 后结束；不设预算、上限 128 时 0.6B 把 128 token 全部用于思考，只有 thinking 块、`max_tokens`、无可见文本。这两项没有进入自动化断言。
- 可见文本中的停止序列命中后返回 `stop_sequence` 并回显，文本在命中前截断；只出现在隐藏思考中的停止序列不触发，输出与思考逐字不变。
- 自动工具调用与思考同用得到 thinking→tool_use 两块（`get_weather`，`{"city": "Paris"}`，`tool_use`）；强制调用（语法约束）或 `response_format` 与思考同用，原生返回错误、独立 OpenAI HTTP 入口返回 400。
- thinking+text 助手块通过 `Message.Blocks` 回放后模型继续回答；只有思考、没有可见文本的助手轮次仍被拒绝（与其他非法块相同）。
- `TestThinkingBudgetLive` 继续在设置 `TINGLY_QWEN3`/`TINGLY_QWEN35` 时做跨模型预算烟测，无思考模式的权重跳过。

真实运行没有暴露块、预算、停止序列或工具组合的产品缺陷；此前“共享权重目录没有 Qwen3、真实模型思考预算未实测”的限制已解除，剩余限制只有 0.6B 无预算时容易把输出预算耗在思考上，以及思考-only 轮次不能回放。数字与完整输出见 [HISTORY](../HISTORY.md#2026-12-15--qwen3-真实权重上的思考块anthropic-对齐复验)。

### TB 后续改动

本仓库不修改 TB。TB 的原生 Anthropic 处理需要以下改动才能用上这些字段：

1. nativeClient 增加 Anthropic 入口，把 MessageNewParams 直接映射为 `[]infer.Message{Blocks: …}` 和 ChatOptions（System 或带 cache_control 的 SystemBlocks、MaxTokens、Temperature、TopP、TopK、Stop、Tools、ToolChoice、ParallelToolCalls、EnableThinking、ThinkingBudget），不再经过 OpenAI 转换。tool_choice 按上表映射。Identity 只取鉴权结果，metadata.user_id 最多作为 PrefixKey.SessionID 提示。保留现有的 32 KiB 输入上限和模型 ID 校验。
2. 非流式响应：content 取 Result.Blocks（thinking 块的 signature 填空字符串），stop_reason 和 stop_sequence 取 Result.StopReason、Result.StopSequence，usage 取 Result.Usage()。
3. 流式响应：调用前发送 message_start（usage 可填 0），OnBlock 的 start、delta、stop 分别转为 content_block_start、content_block_delta（text_delta、thinking_delta、input_json_delta）和 content_block_stop。tool_use 的 content_block_start 带 `input: {}`。Chat 返回后发送 message_delta（stop_reason、stop_sequence、usage）和 message_stop。Chat 返回错误时发送 error 事件。
4. cache_control：把 system 块、tools 和消息块上的 cache_control 原样填入 SystemBlocks、Tool.CacheControl 和 Block.CacheControl，不再拼接 system 块。顶层自动 cache_control 由 TB 放到最后一个 text、tool_use 或 tool_result 块上。usage 增加 cache_creation 的两个 TTL 字段。TB 需决定哪些凭据或用户可以使用 1h 断点（它们会长期占住前缀槽），并在部署配置里开启 PrefixSlots。
5. OpenAI 入口无需改动。

### 决策：把 cache_control 映射为前缀池中的 pin

**问题**　cache_control 是 Anthropic 用户控制缓存的唯一手段。TB 拼接 system 块后断点消失，Infer 的自动前缀按 LRU 和统一空闲期限淘汰，无法表达“这段系统提示保留 1h”，用量里也没有按断点划分的写入。

**方案**　(1) 由 TB 把断点折算为 PrefixKey.SessionID 等提示：不改 Infer，但表达不了 TTL 和优先级。(2) 为每个断点复制 KV：语义最接近，但每个断点多一个槽和一次跨 context 拷贝。(3) 原生类型携带 cache_control，生成层用哨兵渲染求出 token 边界，前缀池在现有槽上钉住边界、按 TTL 延长寿命、淘汰时让位，用量按 Anthropic 口径计算。

**决策**　采用 (3)，细节见[缓存断点](prefix.md#缓存断点anthropic-cache_control)。断点永远不会让请求失败：没有槽、过短、边界找不到、被预算淘汰都只计入 breakpoint_dropped 或 breakpoint_evictions。字段带 `json:"-"`（Tool）或只在原生 Block 上，OpenAI 入口无法设置。

**代价**　带 pin 的条目长期占住槽位，不带断点的请求在槽满时退回普通解码；同一 Scope 下的槽位公平性由 TB 控制谁能标记断点。tools 断点与系统提示绑定。带断点的请求多一次模板渲染。

**验证**　见[缓存断点](prefix.md#缓存断点anthropic-cache_control)的验证段。真实权重：Qwen2.5 0.5B Q8_0、GoInfer CPU（当时的默认后端，现已删除）上 1h 系统断点冷请求写 27、读 0，第二个问题读 38、写 0，结果记录在 [HISTORY](../HISTORY.md)。
