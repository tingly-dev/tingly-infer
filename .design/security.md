# 安全边界：HTTP 面与原生 API

[鉴权](../internal/server/auth.go)、[身份](../internal/server/identity.go)、[HTTP 路由](../internal/server/http.go)、[媒体解析](../internal/media/media.go)、[故障隔离](../internal/isolate/)。

## 信任边界

Infer 不是公网网关。独立 HTTP 服务固定监听 `127.0.0.1`，TLS、公网路由、按用户限流与协议适配由 TB 负责；TLS 由部署方在外层终结。原生 Go API 的调用方与本进程同权限，模型、适配器、投影与库路径都来自运营方配置。

设置 `TINGLY_INFER_API_KEY` 后，`RequireBearer`（或 `TrustIdentity`）包住所有端点，包括 `/v1/*`、`/healthz`、`/metrics`、`/debug/requests`、`/admin/reload` 与 `/admin/drain`；`/admin/*` 只在配置密钥时注册。未设置密钥时端点对本地进程开放，这是独立的开发面，由回环绑定而非凭证限制。TB 生产部署必须配置密钥；`-trust-identity` 要求非空密钥，只有持有该密钥的网关能指定终端身份。

## 审计表

| 编号 | 范围 | 发现 | 严重性 | 状态 |
|---|---|---|---|---|
| SEC-01 | Bearer 比较 | 对完整 `Authorization` 头做 SHA-256 后 `subtle.ConstantTimeCompare`，要求恰好一个头；空密钥一律拒绝。 | — | 验证通过（`auth_test`） |
| SEC-02 | 端点门禁 | 密钥存在时全部端点位于鉴权中间件内；`/admin/reload`、`/admin/drain` 仅在密钥存在时挂载。 | 低 | 验证通过 |
| SEC-03 | 无密钥行为 | 未配置密钥时监听仍为 `127.0.0.1`，`/v1/models`、`/healthz`、`/metrics`、`/debug/requests` 对本地进程开放。 | 低 | 接受：开发面；绑定回环、无提示/输出/凭证内容；生产由 TB 鉴权 |
| SEC-04 | `-trust-identity` | 需非空密钥；重复身份头 400；字段 ≤256 字节；消费后从头部删除，只以摘要进入缓存与指标；无中间件时 chat 拒绝身份头。 | 低 | 验证通过 |
| SEC-05 | 请求体上限 | chat 上限原先把互斥的图像与音频预算相加；batch 1 MiB/1024 项，embeddings 4 MiB/2048 条，生图 64 KiB，编辑 2×16 MiB+1 MiB。现 chat 取较大者。 | 中 | 已修复 `maxBodyBytes`；其余验证通过 |
| SEC-06 | 批量条目 | 批量条目原先绕过 chat 的 32 KiB 文本预算（1 MiB 内单条可超大）；现与单请求共用 `checkPrompt`。 | 低 | 已修复 |
| SEC-07 | 超时与上传 | `ReadTimeout` 10s 覆盖头与体；`WriteTimeout`=请求期限+10s，SSE 慢读在期限后断开并取消生成；`IdleTimeout` 60s；分块上传受 `MaxBytesReader` 限制；不解析 `Content-Encoding: gzip`，压缩体只得到 400，不存在解压膨胀。 | — | 验证通过（无代码） |
| SEC-08 | MLX store 路径 | 图清单路径在 store 根内 `EvalSymlinks`+`Rel`+常规文件+大小+SHA-256，清单读取有上限（#33）。 | 高（已修） | 验证通过（`manifest_test` 覆盖逃逸） |
| SEC-09 | hfcache 远端路径 | 只接受 `wanted` 白名单或调用方过滤表中经 `safeRelName` 校验的路径；远端 tree 的 `..`、绝对路径、反斜杠条目不会被下载或链接。 | 高（已修） | 验证通过（`TestResolveIgnoresEscapingTreeEntries`） |
| SEC-10 | 适配器与图像组件 | 适配器、图像组件、mmproj 与库是运营方配置的本地路径；加载前校验常规文件与摘要，图像每次冷启动重新摘要。符号链接按目标校验。 | 中 | 接受：配置属可信输入；校验到原生打开之间存在 TOCTOU，由文件系统完整性负责 |
| SEC-11 | KV 卸载目录 | 必须绝对、0700、真实目录；文件用 `CreateTemp`，名称不含请求内容；请求不能指定本地文件。 | 低 | 验证通过 |
| SEC-12 | 远程媒体抓取 | OpenAI `image_url` 远程 URL 在解码即 400；原生 URL 由 `media.Resolve` 抓取。默认客户端只连接公网地址（排除回环、私有、链路本地、多播、保留段与 NAT64/6to4/Teredo 等 IPv4 嵌入前缀），先解析后直连所选 IP，禁用代理，重定向 ≤3 且仅 http(s)，15s 超时、8 MiB 上限，错误不含响应体。 | 中 | 已修复：此前默认客户端可跟随重定向访问内网；原生调用方本可自行请求，但常见嵌入方会把用户 URL 直接交给 `Resolve` |
| SEC-13 | 响应头与回显 | 无 `Server`、无 CORS 头；JSON 与 SSE 增加 `X-Content-Type-Options: nosniff`；未知路径不再回显请求路径。 | 低 | 已修复 |
| SEC-14 | 错误内容 | 适配器打开失败曾把本地路径记入 `AdapterInfo.Error`，经 `/healthz` 与选择该适配器的 400 返回；`open` 与 `stat` 失败现只保留操作与 errno。冷启动 `LoadError`/`Probe.Error` 中的模型、投影、适配器、模板、库与隔离命令路径（含同目录兄弟文件）替换为 `<path>`。 | 中 | 已修复 |
| SEC-15 | 隔离边界 | 子进程令牌 32 字节随机、常量时间比较，读取后清除环境变量；通道是继承的匿名管道，无网络监听；worker 帧只承载生成结果、状态与计时，主机不因帧内容写文件。 | 中 | 验证通过（`isolate_test`：坏令牌、环境清除、重启） |
| SEC-16 | 指标端点 | 标签只来自模型 ID、副本序号与设备名并做转义；`/metrics` 源为空时此前会 panic，现返回 404。 | 低 | 已修复 |

## 接受项与剩余风险

- 未配置密钥时本地端点开放（SEC-03）。任何本地用户可读诊断信息；摘要、路径与身份已脱敏，但仍包含能力、队列、设备与加载计数。
- 图像编辑请求最多 32 MiB 在准入前驻留内存。单请求有上限，并发内存由部署方通过反向代理或系统限额控制。
- 原生 URL 抓取禁止内网与 IPv4 嵌入地址（SEC-12）。需要内网或代理图源的嵌入方应自行获取图片并以 base64 source 传入；`media.Policy.Client` 只是模块内测试接缝，不构成对外配置面。
- 隔离 worker 与主机来自同一二进制，gob 帧没有额外大小上限；worker 失陷等价于本地代码执行，不在本审计边界内。
- 审计覆盖独立 HTTP 面与原生 API 边界，不覆盖 TB 网关、TLS 终结、防火墙与主机账户权限。

## 验证

`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过。新增测试：`internal/server/security_test.go`（响应头、404 不回显、空指标源、批量文本预算）、`internal/media/media_test.go`（地址分类含 IPv4 嵌入前缀、重定向策略、默认客户端拒绝本地地址、大小上限）、`internal/backend/llamacpp/lora_redact_test.go`（适配器错误不含路径）、`internal/runtime/manager_test.go`（冷启动错误路径脱敏）。
