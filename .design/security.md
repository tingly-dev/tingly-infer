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
| SEC-17 | 模板宏深度 | 宏深度计数器存于渲染上下文，同名 `{% set %}`、宏参数或宏名可将其覆盖为非计数器，使每层调用新建计数器，递归最终栈溢出（Go 无法 recover）。现键存在但类型不符即返回渲染错误。 | 中 | 已修复（`TestMacroDepthCannotBeShadowed`） |
| SEC-18 | 模板块与 range | gonja 的 `{% set x %}…{% endset %}` 与 `{% filter %}…{% endfilter %}` 先在无界缓冲生成 body，`range` 每轮约分配 1.8 KiB；百字节模板可分配数百 MiB。现词法层拒绝这两种块标签，`range` 每渲染上限 16384 项。 | 中 | 已修复（`TestBlockTagsBufferedBodiesRejected`、`TestRangeBudgetBounded`） |
| SEC-19 | 分词器加载 | added-token trie 每个字节节点一个 Go map（1.4 MiB JSON 约 232 MiB live，32 MiB 头可到 GB 级）；`markAdded` 按 id 精确扩容 O(N²)；`match` 对长 token O(N·L)；嵌套 JSON 节点重复反序列化；GGUF 数组先按声明分配；sibling 配置 `os.ReadFile` 无上限；tiktoken 整文件 Split（约 19 倍）。现用有序切片紧凑 trie（单 token ≤256 字节、节点上限 2^21）、几何扩容、有界匹配、JSON 深度 64、按剩余字节校验数组、有界读取、逐行扫描、`maxTokenID=1<<19`、跳过 SPM charsmap 复制。 | 高 | 已修复（`tokenizer/bounds_test.go`、`tokenizer_test.go`、`model_file_test.go`、`FuzzLoadBytes`） |
| SEC-20 | 语音音频解码 | MP3 固定按 48 kHz 给 3 倍解码上限，解码后才检查时长：5.4 MiB 的 16 kHz MPEG-2 低码率流分配约 700 MiB、耗 35 s。WAV 同样在分配后限长。现按流实际采样率计算源帧上限并在分配前拒绝（`DecodeMP3Resampled`/`DecodeWAVResampled`）。 | 中 | 已修复（`TestDecodeMP3ResampledCapUsesStreamRate`、`TestDecodeWAVResampledCapUsesStreamRate`） |
| SEC-21 | 语音 worker 看门狗 | worker 无条件每 250 ms 发进度帧，持续重置宿主看门狗，原生调用卡死或取消后不确认会永久占用槽位。现仅在 whisper.cpp 轮询 abort callback 时发送进度，卡死调用由 `HangTimeout` 杀掉。 | 中 | 已修复（`TestPollAbortProgress`、`TestSpeechHangWatchdog`） |
| SEC-22 | Apple OCR 内存 | 64MP 上限下 `RecognizeBytes` 同时持有解码图、RGBA 拷贝和 CFData（约 12 字节/像素），1.3 MiB PNG 可致约 768 MiB/调用。上限降至 16MP（4096²），语言标签拒绝 NUL。 | 中 | 已修复（`TestImagePixelBound`；darwin 内存未实测） |
| SEC-23 | Apple TTS 与列表 | 交错 PCM 读取忽略通道偏移并可能越界读通道指针；样本切片每次回调精确扩容呈二次；`Voices` 未受并发信号量约束；取消超时后晚到缓冲仍写结果。现交错/非交错分开读取、几何扩容、`Voices` 共用信号量、返回前标记状态结束。真机 AVFoundation 极晚回调的生命周期未验。 | 中 | 代码已修复（darwin build/vet；真机待验） |
| SEC-24 | 评测 YAML schema | `RawSchema.JSON` 只限节点数与深度，重复别名把 64 KiB 标量展开成数百 MB/GB JSON。现限制转换输出 4 MiB。 | 中 | 已修复（`TestYAMLSchemaAliasByteBudget`） |
| SEC-25 | 评测 JSON 提取 | 畸形重复开括号让提取反复扫描剩余后缀，呈 O(n²) CPU。现限制总扫描工作量，畸形字段前瞻限 1 KiB。 | 中 | 已修复（`TestExtractJSONMalformedPatternIsBounded`） |
| SEC-26 | HF 端点凭证 | `HF_ENDPOINT` 的 basic auth 经 modelfetch/CLI/setup JSON 明文输出；hfcache 自身已脱敏。现统一 `RedactEndpoint`。 | 中 | 已修复（`TestEndpointRedactsCredentials`） |
| SEC-27 | 报告/基线写入 | 报告与基线用 `os.WriteFile` 跟随目标符号链接，可覆盖链接指向的任意文件。现统一 `internal/atomicfile` 临时文件+rename。 | 中 | 已修复（`atomicfile_test`） |
| SEC-28 | bundle 导入导出 | 导入无总载荷/解压膨胀上限；清单允许 world-writable 模式与带控制字符的标签；whisper 运行时 pack 被校验拒绝。现载荷上限为 32 MiB + 64×归档大小，拒绝 world-writable 与控制字符，支持 whisper pack。 | 中 | 已修复（`internal/bundle/bounds_test.go`） |
| SEC-29 | 评测/语料读取 | 套件、基线、报告、corpus、媒体 fixture 整文件无上限读取；媒体存在 stat 后 ReadFile TOCTOU。现统一走 `limitread.File`（8/64/256 MiB 上限）。 | 低 | 已修复 |
| SEC-30 | 评测报告输出 | 不可信报告字段可带 ANSI/OSC 转义；CSV 未中和公式前缀。现文本输出剥离控制字符，CSV 单元格中和 `= + - @` 前缀（数字与占位符保持原样）。 | 低 | 已修复（`TestRenderSanitizesControlCharacters`） |
| SEC-31 | 巨型十进制指数 | 极长指数数字串转 `big.Int` 超线性。现有效指数超过 1024 位按无效数字拒绝。 | 低 | 已修复（`TestParseJSONDecimalExponentBound`） |
| SEC-32 | 语音库路径脱敏 | 相对 `speech.library` 未绝对化，worker 加载错误经 `/healthz` 泄露绝对父目录。现解析配置时绝对化。 | 低 | 已修复（`TestSpeechLibraryAbsoluteRedaction`） |
| SEC-33 | 参数与脚本校验 | 转写 `temperature=NaN` 通过解析；whisper/Apple/llama TTS 文本未拒绝 NUL；AudioGen 未检查 `nEmbd>0`、TopP NaN/越界、Temp NaN、`StepPrompt` 批上限；CLI 脚本整文件读与输出跟随符号链接。现均已校验/有界读取/原子写。 | 低 | 已修复（`TestParamsRejectNUL`、`TestParseTranscribeForm`） |

## 接受项与剩余风险

- 未配置密钥时本地端点开放（SEC-03）。任何本地用户可读诊断信息；摘要、路径与身份已脱敏，但仍包含能力、队列、设备与加载计数。
- 图像编辑请求最多 32 MiB 在准入前驻留内存。单请求有上限，并发内存由部署方通过反向代理或系统限额控制。
- 原生 URL 抓取禁止内网与 IPv4 嵌入地址（SEC-12）。需要内网或代理图源的嵌入方应自行获取图片并以 base64 source 传入；`media.Policy.Client` 只是模块内测试接缝，不构成对外配置面。
- 隔离 worker 与主机来自同一二进制，gob 帧没有额外大小上限；worker 失陷等价于本地代码执行，不在本审计边界内。转写回复同样未加帧大小上限。
- 分词器 added-token trie 的单 token 上限 256 字节、节点上限 2^21；超过上限的资产加载报错。tokenizer.json/model 本身仍允许到 256 MiB，词表映射内存与文件大小成正比。`maxTokenID` 为 1<<19（524288），覆盖现有 262k 词表并限制小文件的 id 表分配。
- bundle 载荷上限为 32 MiB + 64×归档大小：gzip 膨胀炸弹被挡住，但攻击者可用随机字节填充归档按比例抬高上限；导入超大归档仍是操作方的显式选择，没有绝对磁盘配额。
- Apple TTS 取消/超时路径（含格式错误的提前返回）会停止合成并在返回前标记状态结束，但 AVFoundation 是否可能在 500 ms 宽限后仍回调已释放的 block/utterance 只能在真实 macOS 上验证；本次只做 darwin 交叉编译与 vet，未做真机压测。
- 语音转写仍需完整解码长音频（默认 `max_seconds=1800`），内存与耗时随配置上限增长；`max_seconds` 属运维配置。
- `eval-report` 的文本/CSV/Markdown 输出去除控制字符并中和 CSV 公式；`asrbench`/`tokenizerbench` 等本地 CLI 表格直接打印本地报告字段，未做同样的显示净化。
- 审计覆盖独立 HTTP 面与原生 API 边界，不覆盖 TB 网关、TLS 终结、防火墙与主机账户权限。

## 验证

`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`GOOS=darwin CGO_ENABLED=0 go build/vet ./apple ./script/appleocr ./script/applesay` 与 `GOOS=windows CGO_ENABLED=0 go build ./apple` 通过。新增测试：`internal/server/security_test.go`（响应头、404 不回显、空指标源、批量文本预算）、`internal/media/media_test.go`（地址分类含 IPv4 嵌入前缀、重定向策略、默认客户端拒绝本地地址、大小上限）、`internal/backend/llamacpp/lora_redact_test.go`（适配器错误不含路径）、`internal/runtime/manager_test.go`（冷启动错误路径脱敏）；以及 SEC-17..33 对应的 `internal/template/render_test.go`、`tokenizer/bounds_test.go`、`internal/media/{mp3,wav}_test.go`、`internal/runtime/speech_test.go`、`whisper/abort_test.go`、`whisper/params_test.go`、`apple/{ocr_test.go,speech_test.go}`、`internal/eval/{schema_yaml_test.go,check_test.go,jsonnumber_bounds_test.go}`、`internal/modelfetch/modelfetch_test.go`、`internal/atomicfile/atomicfile_test.go`、`internal/bundle/bounds_test.go`、`internal/evalreport/sanitize_test.go`、`protocol/requests_test.go`。相关包通过 `-race`；`FuzzLoadBytes`（新增）及 `FuzzCompile`、`FuzzSegments`、`FuzzParseHeader`、`FuzzDecodeMP3`、`FuzzParseChatRequest` 各运行 10–20 秒无失败。
