# TB 原生启动与缓存用量

```mermaid
flowchart LR
  O[OpenAI Chat] <--> TB[TB 鉴权、协议转换、SSE]
  A[Anthropic Messages] <--> TB
  TB <-->|同一原生 provider| C[TB nativeClient]
  C -->|完整消息、Scope、Identity、可选 SessionID| R[Infer Runtime.Chat]
  R --> P[同模型、同范围、同终端身份前缀匹配]
  P --> B[GoInfer CPU 或 llama.cpp]
  B -->|实际读取与保留长度| R
  R -->|增量回调与最终 Result| C
```

[task tb:start](../NATIVE.md#一键启动) 先构建带 infer 标签的 TB，注册时探测 GGUF、试生成一个 token 并释放。服务阶段只加载一个模型，两个协议共享进程内 Runtime。注册与服务使用同一组环境变量。设备选择和托管库校验共用 [profile](../profile/profile.go)。独立 worker 仍可单独启动。

## 身份与隔离

[TB 鉴权](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/internal/middleware/auth.go) 成功后在请求上下文中传递带类别的身份摘要。全局模型密钥对应一个本地范围，验证过的企业上下文再区分用户，团队共享密钥按团队、用户和令牌 ID 区分。缺失必要身份时绕过缓存。共用本地密钥的多个客户端能复用共同前缀，彼此不信任时应关闭复用或分开部署。

[原生客户端](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/internal/client/native.go) 仅把 TB 已解析的会话头或 Anthropic 用户字段当作匹配长度相同情况下的提示。IP 不参与。客户端无法指定 Scope。Infer 只接收 [PrefixKey](prefix.md) 和 Identity，不解析协议。此阶段没有实现 Anthropic cache_control 断点或按块 TTL。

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

这些数字描述本地 KV 工作量，不能据此推算云端账单。零值字段可能省略。流式以最终用量为准，OpenAI 需设置 stream_options.include_usage，Anthropic 读取 message_delta。相同提示重复时重算最后一个位置获取 logits，例如 62 个输入 token 读 61、写 1，此时 Anthropic 的 input_tokens 为 0。更换协议也可能命中相同模板前缀。

## 验收

运行 [双协议测试](../gateway_tools_test.go) 比较同一提示的普通响应、重复响应和 SSE 末帧。Linux amd64、llama.cpp CPU、Qwen2.5 Q4 实测两种协议都得到上例的重复请求计数。单元测试另覆盖身份摘要、不同范围、丢弃、失败和生成 token 排除。

## 协议与身份

由 TB 统一处理协议和身份。

**背景**　TB 已有鉴权、路由和多协议接口。让每次本地调用再经过 HTTP 会增加序列化开销，也需要维护两套协议行为。

**决策**　原生 provider 直接调用 Runtime.Chat。Infer 通过回调传递增量内容，通过 Result 返回用量和停止原因。TB 负责 OpenAI 和 Anthropic 的报文、令牌及身份范围。

**影响**　同一实例能为两种协议服务。独立 worker 仍可提供 OpenAI 兼容入口，原生模式无需同时启动它。TB 保持自身 CGO 构建环境。

**验证**　按照[原生接入](../NATIVE.md#一键启动)运行 TestBoxCacheUsage，检查两个协议的普通与流式用量。

终端用户的 KV 隔离见[终端会话映射](prefix.md#终端会话映射)：身份只由宿主或通过 worker 凭据的网关设置，客户端报文无法伪造。TestWorkerIdentityHeaders 验证 worker 的信任边界。
