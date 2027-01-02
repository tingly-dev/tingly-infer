# 生成、工具和协议

## 端到端边界

| 调用路径 | 数据如何到达引擎 | 谁生成最终协议 |
|---|---|---|
| TB 原生 | [客户端池](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/internal/client/pool.go) 识别 infer://local，[nativeClient](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/internal/client/native.go) 规范化 SDK 请求，直接调用 Backend.Chat | TB 现有的 OpenAI 和 Anthropic 处理器 |
| 独立 worker | [HTTP](../internal/server/http.go) 接收 OpenAI Chat 子集，通过同一模型端点调用生成逻辑 | 独立服务输出 OpenAI JSON 或 SSE，经 TB 时由 TB 做客户端协议适配 |
| Go 应用 | 传入完整 []Message、ChatOptions 和回调 | 调用者自行消费 Result |

原生提供商保留 OpenAI SDK 数据类型以复用现有网关。输入在内存中通过 JSON 规范化 SDK union 和额外字段，文本限制 32 KiB（图像另有预算，见[图像输入](#图像输入)）。非流式工具结果恢复 SDK union 的原始字段，流式文本与工具调用经类型化迭代器送给 TB。Anthropic 仍经过 TB 内部协议映射。原生路径无需监听 worker 端口。

[注册](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/internal/usecase/infer.go) 先校验模型 ID 和真实单 token 生成，再创建或复用提供商与规则。原生模式预检两种场景的别名冲突，创建失败尝试回滚本次新增项。独立模式默认只建 OpenAI 规则，接入 Anthropic 须另配规则。[服务启动和退出](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/internal/server/server_lifecycle.go) 管理原生实例。模型路径和动态库目录来自服务运行环境，单个请求不能指定本地文件。

## 从历史到输出

1. [对话与工具](../internal/generation/tools.go) 校验角色顺序、函数名、参数对象及调用 ID，工具结果要匹配未结束的调用。模型模板决定系统提示、工具定义和历史布局。模板标记与用户文本分段编码（自持 `tokenizer` 包的 `EncodeSegments`，见[分词一致性](models.md#分词一致性)），SmolLM2 仍由 libllama 原生编码处理其预分词规则。
2. [生成入口](../internal/generation/chat.go) 在编码后检查输入与生成总预算；超窗时按[上下文溢出策略](#上下文溢出策略)拒绝或裁剪。Qwen3 系列按请求配置思考模式，回复分离器只把可见文本交给 emit 和 Text，思考仍计入生成预算。原生调用方可从 Result.Blocks 和 OnBlock 的 thinking 块读取推理，OpenAI 入口不输出推理。ThinkingBudget 用 [internal/chat](../internal/chat/budget.go) 的 ReasoningBudget 在预算用尽时强制输出家族的收尾短语和结束标记，见[思考预算收尾短语](#思考预算收尾短语)。
3. 自动调用遵循已适配的模型模板；llama.cpp 上 auto 使用惰性 GBNF，模型写出模板的调用标记后才开始约束，未调用时逐 token 与原来一致。强制工具调用（tool_choice 为 required/any 或指定函数）同样把声明的 schema 编译成 GBNF，交给原生语法采样器；没有原生语法的后端（如 MLX）把同一段 GBNF 交给自研 Go masker（[internal/grammar](../internal/grammar/engine.go)），auto 只走提示解析。完整解析后检查允许的名称和参数，非严格调用在 schema 禁止额外属性时删除未声明字段，严格模式额外验证 schema。response_format 在所有后端都用自研 Go masker 做结构化输出，见下文参数审计、[工具调用语法约束](#工具调用语法约束)与[小模型工具参数可靠性](#小模型工具参数可靠性)。
4. 文本以增量回调发出。工具参数通过校验后才触发 OnToolCall，截断时不下发未完成的参数。上层按索引分开发送函数名和参数。Infer 不执行工具。客户端执行后须带调用 ID 和完整历史重入。
5. Result 返回全文、工具列表、按生成顺序排列的内容块、提示和生成 token 数、缓存命中数，以及 OpenAI 的 FinishReason（stop、length、tool_calls）和 Anthropic 的 StopReason 与 StopSequence。已消费回调的客户端应避免重复输出全文。Anthropic 字段的完整对照见[Anthropic Messages 对齐](gateway-usage.md#anthropic-messages-对齐)。

## 上下文溢出策略

输入与生成共用模型窗口。分词发生在模板渲染之后，所以只有生成层能给出真实提示词 token 数。过去所有超窗路径都在深处返回普通错误，客户端只看到 `400` 和一句不含预算数字的消息。现在由部署策略 `-context-overflow=error|truncate`（YAML `spec.runtime.contextOverflow`，默认 `error`）统一处理。

### 审计（策略之前）

| 场景 | 触发点 | 错误文本（HTTP 400） |
|---|---|---|
| max_tokens 非法（0、负数或不小于窗口） | 生成层入口 | `max_tokens must be between 1 and window-1` |
| 提示词 + 显式 max_tokens 超窗 | 编码后 | `conversation and generation exceed N tokens` |
| 省略 max_tokens 且提示词占满窗口 | 编码后按剩余窗口取预算 | `conversation fills the N-token context` |
| 多轮历史增长到超过窗口 | 同上，历史越长提示词越多 | 同「提示词 + max_tokens」 |
| 图像/音频提示词超窗 | mtmd 分词后 | `conversation and generation exceed N tokens` 或 `conversation fills the N-token context` |

这些错误都没有 `param`、`code`，也不说明提示词和输出各占多少，客户端无法判断该缩短历史还是调低 `max_tokens`。32 KiB 文本和媒体大小限制在更早的 HTTP 解码阶段返回，与本策略无关。

### error（默认）

提示词加输出预算超过窗口时返回 400，错误对象包含 `code=context_length_exceeded`、`param=messages`，消息同时给出提示词 token 数、窗口和 `max_tokens`，例如：

```json
{"error":{"message":"context length exceeded: prompt is 780 tokens, context is 512 and max_tokens is 32 (300 over); reduce max_tokens or shorten the conversation","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}
```

Go 调用方可用下方 `errors.As` 读取 `PromptTokens`、`Context` 和 `MaxTokens`；`errors.Is(err, infer.ErrContextOverflow)` 也成立。

```go
var ce *infer.ContextOverflowError
if errors.As(err, &ce) { /* ce.PromptTokens, ce.Context, ce.MaxTokens */ }
```

### truncate

超窗时按固定顺序裁剪，直到 `提示词 + max_tokens <= 窗口`：

1. 从最旧的一轮开始整轮删除。一轮从一条普通 `user` 消息开始，包含其后的 assistant、tool 和 `ToolLoop` 续写消息，直到下一条普通 `user`。因此工具调用与其全部 tool_result 永远一起保留或一起删除，不会留下孤立的 tool_result 或 assistant。
2. 只保留最后一轮仍然超窗时，从末尾裁剪系统提示词。裁剪按 Unicode 码点进行，绝不切断多字节字符，也不改写最后一条用户消息或任何媒体块。
3. 最后一轮加 `max_tokens` 仍放不下时返回 400，错误消息说明「after truncation」，不会把一条消息截成两半。

被删除的 token 数记入 `Result.TruncatedTokens`，HTTP 用量里是 `usage.truncated_tokens`（成功请求也带，未裁剪时为 0），指标为 `tingly_infer_truncated_requests_total` 与 `tingly_infer_truncated_prompt_tokens_total`。`prompt_tokens` 只统计实际发送的提示词。裁剪后被丢弃轮次里的 `cache_control` 断点不再生效（请求会忽略本次的全部断点），会话/前缀 KV 仍按裁剪后的提示词匹配。

### 媒体

图像和音频在 mtmd 里是嵌入而非文本 token，无法按 token 裁剪。带媒体的请求不执行 truncate：完整对话交给后端分词，超窗时返回 400 `context_length_exceeded`，并在消息中说明媒体无法裁剪（`ContextOverflowError.Media`）。这样不会为了塞进窗口而静默丢掉一张图或一段音频。带媒体的提示词 token 数由后端给出。

### 裁剪规则与验证

- 不裁剪 `tool` 消息、assistant 的 `tool_use` 或 `tool_result`：它们只随整轮删除。
- 不拆分多字节字符、媒体块或单条消息；最后一条用户消息过大时直接报错。
- `error` 与 `truncate` 都先生成 `prompt_tokens` 再返回，不影响准入顺序和缓存记账。
- 假后端覆盖：TestContextOverflowErrorPolicy（400 体）、TestContextOverflowTruncateOldestRounds、TestContextOverflowTruncateWithOmittedLimit、TestContextOverflowTruncateSystemRuneBoundary、TestContextOverflowTruncateKeepsToolPairs、TestContextOverflowTruncateCannotSplitLastTurn、TestContextOverflowMediaIsNeverTruncated。
- 真实模型：TestContextOverflowLive 在 Qwen2.5-0.5B Q8_0、窗口 512 上确认 780 token 提示词在 `error` 下返回带预算数字的 400，在 `truncate` 下丢弃 741 token、保留 39 token 并正确回答「北京」，见[实验记录](../HISTORY.md#2026-12-16--上下文溢出策略)。

## 图像输入

llama.cpp 通过 mtmd 处理视觉输入。启动时必须同时提供文本模型和独立的 mmproj 投影文件：单模型使用 `-mmproj`，托管模型在 YAML/JSON 条目的 `mmproj` 字段声明，Go 调用方设置 `CPUOptions.MMProj`。只有 llama 后端接受该选项；加载成功后 `ModelInfo.Vision`、`Status.Capabilities.Vision` 与 `/v1/models` 的 `capabilities.vision` 都为真，`ModelInfo.Projector` 记录投影组件的摘要与大小。投影文件按部署方信任的文件处理，和权重一样在加载前计算完整摘要；严格模式还要求清单中该权重的条目声明同一投影摘要，见[文件身份与信任](models.md#文件身份与信任)。

- 原生 API：user 消息的 `Message.Blocks` 接受 `{"type":"image","source":{...}}`，source 支持 Anthropic 的 base64 与 url 两种形式。url 只由可信原生调用方抓取（http/https，15 秒超时，8 MiB 上限）；默认客户端只解析并连接公网地址，私有、回环、链路本地、多播与 IPv4 嵌入前缀以及非 http(s) 重定向一律拒绝。需要内网或代理图源时，调用方应自行获取图片并以 base64 source 传入，HTTP 入口只接受 data: URI。图片与文本块按出现顺序渲染：每个图片块在模板输出中变成一个 mtmd 图像 chunk，前后的文本保持原位置。
- OpenAI：`content` 数组接受 `image_url`，但只接受 base64 `data:` URI；远程 URL 返回 400 并说明原因，不静默丢弃。图片只允许出现在 user 消息，system、assistant 与 tool 消息中的图片返回 400。
- 限制：每个请求至多 4 张图，每张解码后至多 8 MiB；文本仍限制 32 KiB，图片按 base64 解码后的字节另计预算。图像与音频不能同时出现，因此请求体总上限取文本预算加 base64 膨胀后的较大者（图像或音频），不再相加。PNG、JPEG、GIF 可用；mtmd 的 stb 解码器不支持 WebP，提前返回明确错误。
- 缓存：带图片的请求不使用自动前缀池，也不复用显式会话的 KV。图像 chunk 是嵌入而非 token，无法用 token 匹配验证；因此每次图像请求都重新预填充，会话 KV 不保留可匹配的 token。图片变化不可能命中旧前缀；同一会话随后发纯文本请求时，后端会先清空旧图像位置再解码。`cache_control` 与图片同用返回 400。图片 token 计入 `Result.PromptTokens` 和窗口预算。
- 工具与思考：图片提示使用模型自带的模板，只渲染角色与内容；因此 `tools`、强制工具调用、思考模式以及回放的 thinking 历史不能与图片同用，显式返回 400，而不是静默丢弃。
- 渲染：加载投影文件后，视觉得到启用时使用模型自带的 GGUF 聊天模板（llama.cpp 渲染并以掩码分段区分模板文本与用户文本），避免通用 ChatML 适配器丢失模型训练时的图像与轮次标记。
- OCR 与文档理解：推荐 `glm-ocr`（GLM-OCR Q8_0 + Q8_0 投影，MIT），备选 `qwen3-vl-2b`（Qwen3-VL-2B-Instruct Q8_0 + Q8_0 投影，通用视觉问答）与 `qwen2.5-vl-3b`（Qwen2.5-VL-3B-Instruct Q4_K_M + Q8_0 投影），都走同一条 mtmd 路径。`task ocr IMAGE=...` 是单图入口，`eval/suites/ocr.yaml` 用提交的英文发票、中文收据和表格图片验证编号、金额与表格数值，`task eval SUITE=ocr` 自动解析模型、投影与 llama.cpp。GLM-OCR 的模板以字面量 `[gMASK]<sop>` 开头并使用辅助宏，由 Jinja 沙箱通用处理。它们都是 OCR/视觉语言模型而非版面分析引擎，模糊扫描可能补出合理但错误的字段；见[OCR 入口](models.md#ocr-入口glm-ocr--qwen3-vl--qwen25-vl)。

## 音频输入

llama.cpp b13865 的 mtmd 同时支持音频输入，Infer 复用同一条 parts 管线，不另建音频后端。投影文件通过 `clip.has_vision_encoder` 与 `clip.has_audio_encoder` 声明编码器；`model.ResolveProjector` 读出两者，`ModelInfo.Vision`/`ModelInfo.Audio`、`Status.Capabilities` 与 `/v1/models` 的 `capabilities.vision`/`capabilities.audio` 分别上报。一个投影可以带视觉、音频或两者；请求本身只允许一种媒体，图像与音频同用返回 400。

- 原生 API：user 消息的 `Message.Blocks` 接受 `{"type":"audio","source":{"type":"base64","media_type":"audio/wav","data":"..."}}`，`media_type` 为 `audio/wav`（含 `audio/x-wav`、`audio/wave`、`audio/vnd.wave` 别名）或 `audio/mpeg`（含 `audio/mp3` 别名，规范化为 `audio/mpeg`）。这是 Anthropic 内容块的文档化扩展（公开 Anthropic Messages 没有 audio 类型），source 复用图像的 `source` 形状，但只接受 base64；URL 不抓取。
- OpenAI：`content` 数组接受 `input_audio`，`input_audio.data` 为 base64、`input_audio.format` 接受 `wav`（映射为 `audio/wav`）与 `mp3`（`mpeg` 为别名，映射为 `audio/mpeg`）；`aac` 与其它格式返回 400。音频只允许出现在 user 消息。
- 解码：`internal/media` 的纯 Go WAV 解析器支持 PCM 8/16/24/32 位与 IEEE float 32/64 位，多声道按平均下混为单声道；支持 8–192 kHz。纯 Go MP3 解码使用 `github.com/hajimehoshi/go-mp3` v0.3.4（Apache-2.0，约 2.7k 行，源自 PDMP3，无 CGO、无运行时依赖），支持 16–48 kHz 的 MPEG-1/2 Layer III，跳过 ID3v2 标签与前导杂字节，多声道按平均下混为单声道；MPEG-2.5、Layer I/II 与 free-bitrate 流明确拒绝：MPEG-2.5（含 11025 Hz）在帧扫描阶段按 MPEG-2.5 采样率识别并返回明确版本错误；go-mp3 v0.3.4 对带 padding 的 MPEG-2 帧会少算 1 字节帧长（未填充帧长为偶数时）从而破坏位池解码，扫描器按 ISO 帧长识别并明确拒绝这类流，避免输出错误 PCM。解码保留文件中的全部帧（不解析 Xing/LAME gapless 延迟元数据），输出原始采样率，投影采样率不同时由后端用同一线性插值重采样（例如 44.1 kHz → 16 kHz），放大比例超过 8 倍或输出超过 1670 万采样时拒绝。MP3 的编码字节上限不能单独约束解码规模（低码率小文件可展开到数十分钟 PCM），因此解码前按帧头扫描的总长度检查 1670 万采样（64 MiB float32）上限，流式解码时再按同一上限截断，损坏帧不会绕过；该上限同时约束最坏解码 CPU 与内存（每段最多约 64 MiB float32）。ID3v2 与尾部 ID3v1/APEv2/附加 ID3v2 元数据先校验或剥离，帧链校验跳过前导假同步、中间损坏间隙与尾部杂字节，避免尾部数据被误解析或触发逐字节扫描；ID3v2 声明长度也先按剩余输入校验，避免恶意头触发大分配。选库而非自研的取舍：自研需要维护 Huffman 码表、IMDCT/合成滤波等约 2k 行表与数值细节，回归风险高；`minimp3` 的 Go 封装需要 CGO，违反 `CGO_ENABLED=0`；`go-mp3` 体积小、纯 Go、许可清晰，引入一个固定版本依赖并在 `internal/notices` 与 `THIRD_PARTY_LICENSES.txt` 记录。AAC 评估后暂不实现：生态中没有小而成熟、许可兼容的纯 Go AAC-LC（ADTS）解码器——FDK-AAC 的 Go 移植放在 83 MB 的通用媒体工具包里，需要 `aacfdk` 构建标签且受 FDK-AAC 自定义许可约束；`skrashevich/go-aac`（LGPL-3.0）与 `llehouerou/go-aac`（GPL-2.0）是 copyleft；其余方案依赖 CGO 或 FFmpeg。自研 AAC-LC 还涉及声道耦合、TNS/PNS、滤波器组与专利许可核查，规模与风险远大于 MP3，故保留在路线图中等待独立评估。
- 限制：每个请求至多 4 段、每段编码后至多 8 MiB；文本仍限制 32 KiB，音频按 base64 解码后的字节另计预算。与图像互斥，请求体总上限取两者中较大者。
- 缓存：与图像相同，音频 chunk 是嵌入而非 token，带音频的请求不使用自动前缀池，也不复用显式会话的 KV；每次重新预填充，`cached_tokens=0`，`cache_control` 与音频同用返回 400。音频 token 计入 `Result.PromptTokens` 与窗口预算。
- 工具与思考：音频提示同样使用模型自带模板，只渲染角色与内容；`tools`、强制调用、思考模式与回放 thinking 历史不能与音频同用，显式返回 400。
- 实测模型：`ggml-org/LFM2-Audio-1.5B-GGUF` Q8_0（模型 1.25 GB + mmproj 0.33 GB，投影类型 `lfm2a`）。10 秒新闻片段问发布者，模型回答 `The publisher name of the newspaper is **The New York Times**.`；原生与 OpenAI HTTP 路径一致，见[音频输入实测](../HISTORY.md#2026-12-15--音频输入mtmd)。同一片段编码为 MP3 后，原生 `audio/mpeg` 与 OpenAI `input_audio` format `mp3` 路径得到相同回答，见[纯 Go MP3 解码](../HISTORY.md#2026-12-19--纯-go-mp3-解码)。

## OpenAI 参数审计

目标是让 OpenAI SDK、LangChain 和 Open WebUI 的常见请求可以直接使用，且不静默忽略任何会改变语义的字段。请求解码使用 DisallowUnknownFields，表外字段一律返回 400，param 为字段名，code 为 `unsupported_parameter`。所有错误对象包含 message、type、param、code 四个键，type 按状态码取 invalid_request_error、authentication_error、not_found_error、rate_limit_error 或 server_error。

状态：支持、部分支持（有限制，超出限制返回 400）、拒绝（400 或 404）、忽略（只用于不改变生成结果的字段）。

### POST /v1/chat/completions

| 字段 | 状态 | 说明 |
|---|---|---|
| model | 支持 | 未知模型返回 404，code 为 model_not_found |
| messages | 部分支持 | system、developer（映射为 system）、user、assistant、tool。content 接受字符串、null、text 片段数组、含 `image_url` 的片段数组或含 `input_audio` 的片段数组；`image_url` 只接受 base64 `data:` URI，且只允许 user 消息，远程 URL 与 file 片段返回 400；`input_audio` 接受 `format:"wav"` 或 `format:"mp3"` 的 base64 数据，aac 与其它格式返回 400。user 消息的 name 返回 400。图像或音频输入还需要模型加载对应投影，见[图像输入](#图像输入)与[音频输入](#音频输入) |
| max_tokens、max_completion_tokens | 支持 | 互为别名，同时给出返回 400。省略时按剩余窗口取值，见下文[默认输出长度](#默认输出长度)。显式值超过窗口或策略上限返回 400。提示词与输出合计超窗时按[上下文溢出策略](#上下文溢出策略)返回 `context_length_exceeded` 或裁剪 |
| temperature、top_p | 支持 | 范围 [0,2] 和 [0,1] |
| seed | 支持 | 省略时每个请求随机取种子。原先省略等于 0，所有采样请求结果相同，与 OpenAI 不一致。贪心解码（temperature=0，TinyStories 只支持这一种）不使用种子 |
| stop | 支持 | 字符串或至多 4 个非空字符串，每个不超过 256 字节。见下文停止序列 |
| n | 部分支持 | 仅 1。多候选需要并行解码多条序列，收益不足以覆盖准入与 KV 成本 |
| stream | 支持 | SSE，提交前失败保留 HTTP 状态码 |
| stream_options.include_usage | 支持 | 结束帧后追加 choices 为空的用量帧。stream=false 时给出返回 400 |
| response_format | 支持 | text、json_object、json_schema。与 tools 或 enable_thinking 同用返回 400；schema 无法编译返回 400 |
| logprobs、top_logprobs | 部分支持 | 仅 llama.cpp 后端，非流式，top_logprobs ≤ 20，不能与 tools 或 thinking 同用。其他引擎只返回 token ID 时返回 400 |
| presence_penalty、frequency_penalty | 支持 | [-2,2]，由 GoInfer 库的采样器实现，llama.cpp 路径补上了提示词历史 |
| logit_bias | 支持 | 键为词表 ID，值 [-100,100]，越界 400 |
| tools、tool_choice、parallel_tool_calls | 支持 | 见上文工具流程 |
| enable_thinking | 支持 | Infer 扩展，仅思考模型 |
| user | 忽略 | 只为兼容 SDK。身份只来自可信中间件，user 从不参与会话或前缀隔离 |
| functions、function_call | 拒绝 | 旧接口，请改用 tools |
| store、metadata、service_tier、prediction、modalities、audio、reasoning_effort、web_search_options | 拒绝 | 需要存储、多模态或托管能力，Infer 不提供 |

响应包含 choices[].logprobs（未请求时为 null）和 message.refusal（恒为 null），usage 含 prompt_tokens_details.cached_tokens 与 `truncated_tokens`。

### 其他路由

| 路由 | 状态 | 说明 |
|---|---|---|
| GET /v1/models | 支持 | 当前快照内全部模型，并附带 `capabilities`（chat、embeddings、images、transcriptions、vision、audio） |
| GET /v1/models/{id} | 支持 | 未知 ID 返回 404 |
| POST /v1/completions | 支持（OpenAI 已弃用） | 原始提示补全，绕过聊天模板；只有 `n=1`，没有 `suffix`/`best_of`，见[旧补全](#旧补全-v1completions) |
| POST /v1/embeddings | 支持 | 独立的嵌入引擎路径，见[嵌入请求](#嵌入请求) |
| POST /v1/audio/transcriptions | 支持 | whisper.cpp 语音转写；`json`/`text`/`verbose_json`，`srt`/`vtt` 返回 400，见[语音转文字](audio.md#服务集成第二阶段) |
| POST /v1/rerank | 支持 | 嵌入相似度重排，不是 cross-encoder，见[重排](#重排-v1rerank) |
| 其他 /v1 路由 | 拒绝（404） | 返回 OpenAI 错误对象，code 为 unknown_url。已知路由用错方法返回 405 和 Allow |

### 默认输出长度

Open WebUI 等 OpenAI 客户端常省略 max_tokens。原先 HTTP 默认 64，长回答被截断。现在请求同时省略 max_tokens 和 max_completion_tokens 时，输出上限取以下三者的最小值：

- 提示词分词后窗口的剩余量。
- 部署默认上限 Policy.DefaultMaxTokens（`-default-max-tokens`、YAML `spec.runtime.defaultMaxTokens`），0 表示 [contracts.DefaultOutputTokens](../internal/contracts/chat.go) 即 4096。
- 设置了 Policy.MaxOutputTokens 时取该值。

用满上限时 finish_reason 为 length，流式结束帧相同。提示词占满窗口时按[上下文溢出策略](#上下文溢出策略)返回 400 或裁剪；`truncate` 先裁剪到至少留一个输出 token，再按剩余窗口重算上限。显式给出的值仍按原规则校验，不会被缩小：超过策略上限、不小于窗口，或与提示词合计超出窗口时返回 400（`truncate` 只裁剪提示词，不缩小显式上限）。

实现上，[protocol.ChatRequest.Options](../protocol/chat.go)（`server.ChatRequest` 保留同名公开方法）只在省略时设置 ChatOptions.FitContext，不写死数值。[准入](../internal/runtime/control.go)在策略检查前用部署默认值和策略上限填入 MaxTokens，[生成层](../internal/generation/chat.go)分词后用协议无关的 contracts.FitOutput 收紧到剩余窗口。TinyStories 演示后端用自己的分词计数做同样的收紧。尺寸逻辑不放在 OpenAI 代码里，以后加入 Anthropic Messages 等协议时可以复用。Anthropic Messages 要求 max_tokens，TB 和原生 Go 调用方继续显式传值。ChatOptions.MaxTokens=0 且未设 FitContext 时仍返回错误，原生语义不变。

考虑过两种替代方案。一是在 HTTP 层把默认值直接换成窗口大小，但提示词长度只有分词后才知道，大多数请求会因合计超窗被拒。二是让原生 MaxTokens=0 表示自动，这会悄悄改变 TB 和 Go 调用方的语义。选定方案的代价是默认回答可能很长，CPU 上可能接近 timeout（默认 3m），部署可用 -default-max-tokens 调低。

长输出不改变缓存和批处理不变式：生成层始终保证提示词与输出合计不超过窗口，与显式请求相同。会话和前缀 KV 按窗口分配，llama.cpp 批处理上下文为每条序列保留完整窗口，步预算只限制每步提交的 token 数，与单个请求的输出长度无关。TestOmittedMaxTokens 用假后端覆盖短提示、接近满窗、满窗、部署默认、策略上限、显式值和流式 length。

### 停止序列

stop 作用于可见正文，位于回复分离器和工具解析之后，所以隐藏思考和工具调用语法不会触发截断。[过滤器](../internal/generation/controls.go)暂存可能成为某个停止序列前缀的尾部，跨 token 和跨 SSE 片段的匹配不会漏出首字节。匹配后解码回调返回 contracts.ErrHalt，后端把它当作结束 token：llama.cpp 跳出循环，KV 与 token 记录保持一致，会话可以继续复用。finish_reason 为 stop，即使恰好用满 max_tokens；StopReason 为 stop_sequence，StopSequence 给出命中的序列。OpenAI 入口限 4 个序列，原生调用方至多 16 个。

考虑过在 HTTP 层包装 emit 并取消上下文，但取消会被准入层记为失败并丢弃会话 KV，且原生 Go 调用方得不到同样的行为，因此放在生成层。

### 结构化输出

json_schema 由 [gbnf.Schema](../internal/gbnf/schema.go) 编译成 GBNF（子集与工具调用相同；成员按 schema 声明顺序，结构 token 之间允许至多 64 个空白字节、值前至多 1 个，与 GoInfer 的界限相同），[internal/grammar](../internal/grammar/mask.go) 的 Masker 逐步屏蔽非法 token，并在文档完整后只允许结束 token。json_object 使用 `gbnf.JSONObject`：任意 JSON 对象，同样的空白界限。子集之外的 schema 返回 400 并带 keyword 名。约束需要模板的结束 token，原生模板程序（无 StopIDs）的模型返回 400。截断时 finish_reason 为 length，JSON 可能不完整，与 OpenAI 一致。strict=false 仍按 schema 约束，比 OpenAI 更严格但不改变有效输出的含义。

### 工具调用语法约束

> 2026-12-27 起 GoInfer 后端已删除，下文所说“GoInfer 路径”指当时与 llama.cpp 并列的 CPU 后端，见[移除 GoInfer CPU 后端](execution.md#移除-goinfer-cpu-后端2026-12-27)；没有原生语法的后端现在用自研 Go masker 执行同一段 GBNF，见[Go 侧语法引擎](#go-侧语法引擎替换-goinfer-constrain)。

**背景**　强制工具调用（tool_choice 为 `"required"`，Anthropic 的 `any`，或指定函数 `tool`）必须产生一次合法调用；自动调用（auto）不强制，但模型一旦决定调用，参数同样应当是 schema 合法的。原先两个后端都用 GoInfer `constrain` 的 Go 侧 logit mask，逐 token 试探语法。它可靠，但工具 schema 走宽容编译，且每步掩码都在 Go 里计算（之后 constrain 被自研引擎替换，见[Go 侧语法引擎](#go-侧语法引擎替换-goinfer-constrain)）。目标是把声明里的 schema 编译成 llama.cpp 的 GBNF，让原生采样器执行约束；auto 只在模型写出调用标记之后才启用语法，普通回答不受影响。

**决策**

- 新增 [internal/gbnf](../internal/gbnf/gbnf.go)：把工具定义编译成一段 GBNF。root 用模板给出的 wrapper（prefix、suffix、arguments key）包住工具对象；工具名是每个分支的 const，arguments 按声明的属性约束。属性按名称排序，因此约束输出使用规范顺序。
- 支持的 JSON Schema 子集：object（required/optional；省略 type 但写了 properties/required 时按 object 处理）、string、number、integer、boolean、null、array（单一 items，`minItems`/`maxItems` 至多 1024）、enum/const（任意 JSON 值，对象与数组按规范编码匹配；与同级 `type` 不符的值不可达，直接丢弃，全部不符则 400）、type 数组（如 `["string","null"]`）、局部 `$ref`（同一文档内，每个目标编译成一条命名规则；允许递归，但循环上必须有对象或数组，否则是左递归，400）、任意分支的 `anyOf`、可证明互斥的 `oneOf`（分支类型两两不相交，integer 与 number 视为相交；或所有分支都是对象且共同 required 一个取值各不相同的 const/单值 enum 标签属性，即判别联合，`discriminator` 只作注解）、anchored `pattern`、`format`（date、time、date-time、uuid、ipv4、email 精确约束，定义与 GoInfer 相同；其余 format 按 JSON Schema 2020-12 视为注解；与 `pattern` 同用则 400），以及 integer 的 `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`（数值形式）和 number 的 `minimum: 0`（不带负号，因此也不接受与 0 相等的 `-0`，只窄不宽）。对象或数组类型的 enum/const 只接受其规范编码（紧凑、成员排序），与其余输出的规范形式一致。`$id`、`$anchor` 是注解。任意嵌套至 32 层，每个对象至多 64 个属性。对象一律闭合：显式 `additionalProperties:false`；工具最外层的参数对象若没有 properties，按无参数工具的惯例闭合。嵌套的无 properties 对象表示“任意对象”，无法精确表达，按不支持的 keyword 拒绝。
- `pattern` 只编译完整锚定的 `^...$`，支持字面量、`.`、字符类（含 `\d`、`\w`、`\D`、`\W`、`\S`）、分组与 `* + ? {m} {m,} {m,n}`。JSON 字符串不能裸写的字符（引号、反斜杠、控制字符）会从字符类中扣除；取反字符类与 `\S`/`.` 保持取反形式，因此语法只会比 schema 更窄，不会放宽。反向引用、lookaround、未锚定的表达式、未识别的字母转义（如 `\n`、`\p`）以及只匹配不可裸写字符的表达式都返回 400 并带 keyword 名。
- integer 的边界用精确的十进制区间语法表达：按位数分段，边界段用前缀树而不是枚举全部值，负数、跨零与单边边界都支持；`minimum` 先向上取整、`maximum` 先向下取整，区间为空则 400。number 上只支持 `minimum: 0`（不带负号），其余边界仍不支持（无法廉价地精确表达小数范围）。
- 子集之外的 keyword（可能重叠的 oneOf、allOf、minLength、draft 4 布尔形式的 exclusiveMinimum、additionalProperties:true 等）在 llama.cpp 上返回 400，错误信息带 keyword 名。静默放宽的语法会让调用方以为某个约束生效，却仍可能产出非法调用。没有原生语法的后端现在用同一个编译器，同样返回 400；此前 GoInfer 的宽容编译会把这类 schema 降级为提示解析。
- llama.cpp 后端把 GBNF 放进 `generation.Sampling.Grammar`，[decodeLlama](../internal/backend/llamacpp/own.go) 用 `llama_sampler_init_grammar` 创建原生语法采样器，每步对候选 logits 应用后交给现有 Go 采样器，接受 token 后推进语法状态。
- auto 的惰性约束：`Sampling.Triggers` 非空时，llama.cpp 改用 `llama_sampler_init_grammar_lazy_patterns`。触发词取模板 wrapper 的前缀去掉分隔空白（ChatML/Hermes 为 `<tool_call>`，Mistral 为 `[TOOL_CALLS]`），并作为正则转义后交给采样器；llama.cpp 只在生成文本首次匹配后从匹配处开始套用语法，之前的文本逐 token 完全不受约束。因此模型不调用工具时输出与原来逐 token 一致，一旦写出 `<tool_call>`，调用对象、工具名、参数和 `</tool_call>` 都由语法保证合法。多个调用仍由 wrapper 之间的 `\n` 连接，`parallel_tool_calls=false` 时语法只接受一次调用；llama3 的裸对象没有标记可触发，gemma4/Qwen3.5 的原生 XML 没有 JSON wrapper，这些模板的 auto 继续只走提示解析。GoInfer 没有原生语法采样器，auto 也不变。
- tool_choice 语义不变：none 丢弃工具且不装语法，required/any 立即约束任一已声明工具，指定函数只约束该函数。auto 在 llama.cpp 上现在会因 schema 超出子集而 400（与强制调用一致），不再静默不约束。
- 回退：schema 在子集之外是客户端错误，不静默解码；原生采样器创建失败（例如 llama.cpp 拒绝这段 GBNF）时每个原因只记一次日志、计入 grammar failures，并继续用提示解析，请求不失败。GoInfer 的 masker 编译失败时同样记日志并改用提示解析。解析器拒绝的调用计入 parse failures；语法不可用但仍恢复出的调用计入 repaired（auto 没有 repaired 计数，因为它本来就允许不调用）。
- 观测：每个已加载模型的 `ToolStats` 经 `Status.ToolStats` 与 `/metrics` 暴露 `tingly_infer_tool_grammar_failures_total`、`tingly_infer_tool_parse_failures_total`、`tingly_infer_tool_repaired_total`。`CPUOptions.DisableToolGrammar` 是诊断和基准开关，默认关闭；打开后强制与 auto 都改走提示解析。

**影响**　工具调用的约束输出使用规范属性顺序（按名称排序），不保留 schema 的书写顺序（response_format 保留）；数组只支持单一 items。auto 现在在 llama.cpp 的 enveloped 模板上受惰性语法保护，普通回答不受影响；GoInfer 的 auto 仍不约束。`pattern` 的与 schema 的差异只在 JSON 转义字符上，是收窄而非放宽；局部 `$ref` 不能跨文档。原生采样器只在 llama.cpp 生效，其他后端由 Go masker 执行同一段 GBNF。原生语法以模型的 EOG token 结束调用，终止符不是 EOG 的模板需要改走 Go masker。语法在请求准备阶段构建，逐 token 掩码在 C++ 内，未测 CPU 性能差异；惰性触发在触发前的接受只累积一个文本缓冲。

考虑过的替代方案：只保留 Go 侧 masker（可行且后端无关，但用不上 llama.cpp 原生采样器，工具 schema 也仍走宽容编译）；对 auto 使用非惰性语法（会约束普通回答，不可接受）；用触发 token 列表代替正则（特殊 token 在不同分词器中不稳定，且分词边界可能切开标记）；把未锚定 pattern 或任意整数范围翻译成语法（会显著扩大编译器，且容易在边界上出错，留作后续）。

**验证**　[gbnf 单元测试](../internal/gbnf/gbnf_test.go)覆盖子集、可选属性、enum 转义、多调用 wrapper、type 数组、`$defs`/`$ref`、primitive `anyOf`、`pattern`、整数区间与每个被拒绝的 keyword；[假后端测试](../internal/runtime/tool_grammar_test.go)覆盖强制调用、auto 惰性语法与触发词、普通回答不变、`tool_choice:none`、多调用块顺序、拒绝路径与计数；[真实模型测试](../internal/runtime/grammar_live_test.go)在 Qwen2.5-0.5B-Instruct Q8_0 上对同一强制调用比较语法约束与提示解析，[auto 对照](../internal/runtime/tool_lazy_live_test.go)在同类提示上比较惰性语法与提示解析并核对普通回答逐字一致，数字见 [HISTORY](../HISTORY.md#2026-12-15--自动工具调用惰性语法与更宽-schema-子集)。

### Go 侧语法引擎（替换 GoInfer constrain）

**背景**　GoInfer 依赖要整体移除（工作流 F）。现在 GoInfer `constrain` 承担三件事：response_format（json_object / json_schema）在所有后端上的 Go 侧 masker；没有原生语法的后端（GoInfer、MLX）上强制工具调用的 masker；`strict` 工具参数的事后校验。llama.cpp 上的工具语法已经走 [internal/gbnf](../internal/gbnf/gbnf.go) 加原生采样器。

**决策**

- 新增 [internal/grammar](../internal/grammar/engine.go)：在 Go 里解析并执行 GBNF。schema 只有一个编译器 internal/gbnf，原生路径和 Go 路径执行的是同一段 GBNF，语言一致，不再维护第二套宽容编译。
- 引擎沿用 llama.cpp `src/llama-grammar.cpp` 的设计（MIT，只借鉴设计，未复制源码）：规则拍平成元素序列，`*`/`+`/`{m,n}` 改写成右递归规则，解析状态是一组栈，栈顶是下一个字符类；规则引用位于序列末尾时不压续延帧（尾调用），所以重复不会让栈变深。拒绝左递归（含可空的循环）。字符类按码点匹配，不完整的 UTF-8 前缀按其可能的码点区间判断，因此字节级 token 可以拆开多字节字符，非法 UTF-8 一律拒绝。
- 性能：栈帧做 hash-consing，状态集合再驻留成按字节惰性构建的 DFA；token 掩码沿词表的前序字节 trie 走一遍，每个 trie 节点一次缓存的转移，死状态整棵子树跳过；每个 DFA 状态的整张掩码位图也缓存（字符串内部等重复状态直接复用）。DFA 超过 16384 个状态时在两步之间清空并保留当前状态，掩码缓存随之作废。一次掩码遍历新增的状态数受语法位置数乘以最长 token 长度约束，不在遍历中途清空；Qwen2.5 词表上语料里最坏的首步只建了 78 个状态（json_object）。GBNF 降级展开后的元素总数限制在 2^20，叠加的重复（`x{1024}{1024}`）在解析时报错。
- 掩码规则与 GoInfer masker 相同：结束 token 只在句子完整时放行；没有字节的 id（控制 token、填充词表）永远屏蔽；`StopWhenComplete` 在完整后只屏蔽纯空白 token，不屏蔽能继续延长值的 token；已提交 token 不合语法时只放行结束 token。
- internal/gbnf 新增 `Schema`（单个 schema 的紧凑规范形式，供 json_schema）、`JSONObject`（任意 JSON 对象，token 之间至多 64 个空白字节，对应 GoInfer 的 `maxStructuralWS`）与 `Canonical`（紧凑、成员按名排序、数字原样、重复键报错，用于按值而不是按格式校验 strict 参数）。enum/const 字面量与 `Canonical` 只转义引号、反斜杠和控制字符，`<`、`&`、U+2028/U+2029 按模型自然写法原样出现。
- 分阶段：[#210](https://github.com/tingly-dev/tingly-infer/pull/210) 加引擎与等价测试；[#214](https://github.com/tingly-dev/tingly-infer/pull/214) 扩大 gbnf 子集，覆盖 GoInfer 支持而 gbnf 拒绝的 keyword（见上文子集，llama.cpp 原生路径同样受益）；第三步切换 generation，生产代码不再 import `goinfer/constrain`，只剩 `internal/grammar/goinfer_equiv_test.go`，随 G 删除。
- 切换后的调用方：response_format 用 `gbnf.Schema`/`gbnf.JSONObject` 加 Go masker（所有后端，与之前一样走 Go 侧）。强制工具调用在没有原生语法的后端改用 `gbnf.ToolCalls` 加 Go masker，与 llama.cpp 原生路径执行同一段语法；Go masker 在第一个完整调用处停止，所以仍只接受一次调用（与之前相同），llama.cpp 原生路径的多调用不变。schema 超出子集时两条路径都返回 400，不再记 grammar failure 后退回提示解析。`strict` 工具在 planTools 时用 `gbnf.Arguments` 编译参数语法，发布前把参数经 `gbnf.Canonical` 规范化后匹配，按值校验，空白和成员顺序不影响结果，重复键被拒绝。词表 trie 按模型在第一次约束请求时构建一次。
- response_format 的成员按 schema 声明顺序（例如先 `reasoning` 后 `answer` 的 schema 依赖这个顺序），并允许格式化空白（结构位置至多 64 字节、值前至多 1 字节，同 GoInfer）：只排序且紧凑的第一版让 json 套件 11/12 个输出改变（含一个答错），保留顺序和空白后与 GoInfer 基线逐字一致。`gbnf.CanonicalSchema` 给出同一 schema 的排序紧凑形式，供按值校验与等价测试使用。
- **2026-12-29 修正（Go masker 的工具调用允许格式化空白）**：上一条“Go masker 执行与 llama.cpp 同一段语法”让 MLX 的强制工具调用回归。GoInfer 的 `ToolCallsGrammar` 底层是 schema 语法，允许 JSON 结构位置的空白；`gbnf.ToolCalls` 是紧凑的。Qwen2.5 按训练写 `{"name": "get_weather", "arguments": {...}}`，紧凑语法在第一个 `":` 之后就屏蔽了空格，Mac 上的 `TestEngineToolCallQwen`（脚本化 logits、真实 Qwen2.5 分词器）因此偏离脚本、写不出调用，跑满 64 个 token 返回空结果（`FinishReason: length`）。现在没有原生语法的后端用 `gbnf.SpacedToolCalls`：名称、键、成员顺序和参数类型与 `ToolCalls` 一样精确，只额外允许 `Schema` 的空白界限（结构位置至多 64 字节、值前至多 1 字节，`:` 前不允许）。llama.cpp 原生路径保持紧凑语法不变，工具基线是用它录的；原生路径是否也放开空白另行用 eval 衡量后决定。回归测试：`internal/runtime` 的 `TestMaskerAdmitsTrainedSpacing`（假解码器把 masker 真正作用到 logits 上再取 argmax，与 mlxgo 一致，无需 MLX 与权重，Linux CI 运行）和 `internal/grammar` 的 `TestSpacedToolCalls`。此前的 `TestMaskerWithoutNativeGrammar` 只检查 masker 已安装，没有把它作用到 logits 上，所以没发现。

**等价性（相对 GoInfer v0.27.0）**　依赖还在时的实时对拍在 141 个 schema 上比较（eval json/tools 套件、GoInfer 自带的 schema_pin/pydantic/opencode 夹具、手写用例）。工作流 G 删依赖前把 GoInfer 的行为录成 [testdata/goinfer_grammar.json](../internal/grammar/testdata/README.md)：每个 schema 是否可编译与 GoInfer 生成的文档，以及 200 条 json_object 游走的逐步 ASCII 可接受字节集；[goinfer_golden_test.go](../internal/grammar/goinfer_golden_test.go) 回放它（完备性与 json_object 逐字节一致仍是硬断言；“GoInfer 接受自研的每个前缀”无法录制，退化为自研文档必须是合法 JSON；真实词表的 token 掩码对比随依赖删除）。当时的实时结果：

- 两边都能编译的 126 个（扩大子集前为 98 个）：自研语法生成的每个前缀与完整文档 GoInfer 都接受（自研语言从不更宽）；GoInfer 去掉空白生成的文档经 `Canonical` 后自研语法全部接受。response_format 的 schema 用 `CanonicalSchema` 检查。唯一例外是 GoInfer 宽容编译工具参数时丢掉的约束（opencode `read` 的 `maximum`、`bash` 的 `exclusiveMinimum`），这类文档被自研语法拒绝，计数而不判失败。
- json_object：300 条随机游走上每一步的 ASCII 下一字节集合完全一致；差异只在非 ASCII 字节（GoInfer 不校验 UTF-8）。
- Qwen2.5 真实词表（`TINGLY_QWEN`）：所有 schema 与 json_object 的掩码游走中，自研放行集合始终是 GoInfer 的子集；json_object 上 GoInfer 多放行的只有使 UTF-8 非法的 token。schema 上多出的是空白、非规范成员顺序与原始字节。
- 只有 GoInfer 能编译的剩下 5 个：eval tools 套件里 3 个故意非法的工具（参数不是对象、参数是字符串、未锚定 `pattern`；planTools 本来就先拒绝，或套件期望 400），以及 `{"type":"string","enum":[1,2]}` 与 `{"type":"integer","const":"x"}`：GoInfer 忽略同级 type 接受这些值，按 JSON Schema 它们不可达，自研返回 400。只有自研能编译的：integer `maximum`、`exclusiveMinimum`、`pattern`。

扩大后的构造（`{m,n}` 重复、递归规则、format 规则、结构化 enum 字面量）由 [native_live_test.go](../internal/gbnf/native_live_test.go) 交给 llama.cpp b13865 自己的 GBNF 解析器，全部可创建采样器（需要 `YZMA_LIB` 与 `TINGLY_QWEN`）。

**评测**　切换后 Qwen2.5-0.5B Q8_0，seed 固定：GoInfer CPU 上（工作流 A 删除该后端之前测）json 11/12、tools 20/20，与 `goinfer-cpu-v0.27.0` 基线比较 0 个输出变化（逐字一致，json-bool 在基线中就失败）；llama.cpp b13368 CPU 上 json 11/12、tools 20/20，与切换前的 main（含 A、E 合并后）相比 32 个用例 0 个输出变化，总耗时 json 5.6 s 对 5.7 s、tools 24.9 s 对 26.8 s（主机负载有波动）。

**实测**　Qwen2.5 词表（151,936）、3 字段 schema、40 步从新 masker 开始（含 DFA 预热），Xeon E5-2698 v4：自研约 1.08 ms/步，GoInfer 约 1.95 ms/步；词表 trie 每个模型构建一次约 150 ms。

### 小模型工具参数可靠性

> 本节的 GoInfer CPU 实测记录于该后端存在期间（2026-12-27 已删除），数字保留为历史记录；默认路径现为 llama.cpp，解析期裁剪对所有引擎仍然生效。

**背景**　GoInfer 的 auto 工具调用只靠提示解析，没有语法约束。本地 Qwen2.5-0.5B 在 `script/agent` 演示中会把 schema 关键词回显进参数（例如 `calculator {"expression":"23*17","required":["expression"]}`），多步提示里还会把 `note` 的字段混进 `weather` 调用；`tool_choice=required` 下模型会连续生成同一调用。公开 tools 套件的 `tool_call` 检查只要求声明的参数子集匹配，因此这些多余键不会让套件失败，基线原本 16/16。

**决策**

- [toolargs.go](../internal/generation/toolargs.go) 在 `planTools` 时为每个工具编译可裁剪的 schema 树，`toolReply.publish` 在返回调用前对**非严格**调用递归删除未声明属性：只有当对象 schema 显式写 `additionalProperties:false` 时才删除该层不在 `properties` 中的键，并继续处理已声明对象属性和 `items` 数组元素；`additionalProperties` 为 true、省略或为子 schema 时原样保留。`$ref`/`$dynamicRef`、组合子（anyOf/oneOf/allOf/not/if-then-else/dependentSchemas）、`patternProperties`、`prefixItems`/元组 items、`unevaluatedProperties` 等可能声明或约束属性但不在 `properties` 里的关键词一律让该层 schema 返回 nil、跳过裁剪，不做猜测。客户端省略 parameters 时注入的闭合默认 schema 只用于语法与严格校验，不参与裁剪，无 schema 的工具仍透传模型参数。没有键被删除时返回原始参数字节（保留数字类型与格式）；缺少 required 属性或类型错误不补造、不强制转换，交由调用方校验。
- `function.strict: true` 不裁剪而是按 schema 校验并拒绝非法调用，保持严格模式语义；裁剪只让非严格调用在发出前符合声明 schema，不改变调用名、必需参数或声明属性的值。
- **未加入提示词提示**：试过在 ChatML/Hermes 工具说明里追加一行“参数只含声明字段、不要复制 schema 关键词”的提示（约 20–30 prompt token）。在 Qwen2.5-0.5B 上它改变了生成轨迹（agent 额外生成 `note` 调用，个别种子甚至把 JSON 写坏），而对参数契约没有比解析期裁剪更可靠的效果，因此不注入提示，保持模板与普通生成不变。
- **重复调用**：运行时按请求无状态生成，不执行工具，也不在生成层拦截重复调用——同一调用在重试或状态变化后可能合法。轮次上限与重复检测属于调用方；[script/agent](../script/agent/agent.go) 用规范化后的名称与参数检测重复，注入一次 "duplicate call ignored" 提醒后若仍重复则带 `errLoop` 停止。
- **llama.cpp 语法约束对照**：本机有 llama.cpp b13171 CPU 库时，对 Qwen2.5 的 ChatML 模板，auto 的惰性 GBNF 与 required 的完整 GBNF 都会直接保证参数符合 schema，tools 套件同为 16/16，且 agent 不再出现 schema 回显。但同一默认提示在 llama.cpp 上模型选了 `UTC` 而不是 `Asia/Shanghai`，还多写了一条 `note`，耗时约 10.2s（GoInfer 约 5.5s）；required 模式下仍会重复调用计算器（约 50s，语法只约束形状不约束选哪个工具），最终由 agent 的重复保护停止。因此 llama.cpp 语法适合参数形状保证，但需要动态库、更慢，且不解决选错工具/参数值；GoInfer 默认路径仍以解析期裁剪保证参数符合 `additionalProperties:false`。
- **评测检查未放宽**：`tool_call` 仍要求工具名匹配、参数是合法 JSON 对象、每个期望键存在且值匹配；未修改检查逻辑或公开套件用例。

**实测（Qwen2.5-0.5B Q8_0，GoInfer CPU，seed 0）**

| 项目 | 改进前 | 改进后 |
|---|---|---|
| tools 套件 | 16/16，硬检查 11/11，输出哈希与基线一致 | 16/16，硬检查 11/11，输出哈希 0 变化（未重录基线） |
| json / text 套件 | 11/12 / 19/20 | 11/12 / 19/20（不变） |
| agent 默认提示 | 2 步 2 调用，calculator 参数含 `"required":["expression"]`，1272 prompt token | 2 步 2 调用，参数 `{"expression":"23*17"}` 干净，1264 prompt token（回放参数更短） |
| agent `required` | 第 3 步重复后 `errLoop` 停止 | 同样由 nudge + `errLoop` 停止（运行时不去重，文档化由调用方处理） |
| llama.cpp 后端 tools / agent | 16/16；参数受语法约束但选错时区/多写 note，约 10s | 同上（本次改动不改变语法约束路径） |

**验证**　[toolargs_test.go](../internal/generation/toolargs_test.go) 覆盖顶层/嵌套/数组裁剪、保留允许额外属性的 schema、数字保持、无变化/尾随非法字节时保留原始字节、`$ref`/组合子/`patternProperties`/`prefixItems` 跳过、无 schema 工具透传以及严格模式拒绝；[tools_test.go](../internal/generation/tools_test.go) 继续覆盖正常解析与流式调用。tools 套件与 agent 默认流程的实测见上表与[智能体演示](#智能体演示)。

### 智能体演示

[script/agent](../script/agent/README.md) 把上面这条工具路径完整用在本地 Qwen2.5-0.5B 上：声明 `calculator`、`clock`、`weather`（模拟数据）和 `note`，以 `tool_choice` auto 生成调用，把纯文本结果作为 `tool` 消息回传，直到模型给出最终回答。它验证调用与结果的往返、重复调用检测和每步用量；非严格调用的未声明参数由运行时在返回前裁剪，它不再需要自行忽略 schema 回显，重复调用仍由 agent 的提醒/停止逻辑兜底。`task agent:qwen` 是入口，假模型测试覆盖异常路径，`TestAgentLive` 在设置 `TINGLY_QWEN` 时检查至少两次调用与计算结果。

### 采样器（2026-12-27）

宿主侧采样在自研的 [internal/sampling](../internal/sampling/sampling.go)，取代 GoInfer `decoder` 的采样器（移除 GoInfer 依赖的 B 线）。算法逐步沿用 GoInfer，目的是同一 seed 继续产出同样的 token：纯温度采样是 Philox4x32-10 Gumbel-max（流只取决于 seed、步数与 logits）；带 top-k/top-p/min-p 时在 logit 空间选候选、按（概率降序、id 升序）排序后用 `math/rand` 做累积抽样；top-p 的归一化分母按固定 64 块折叠，结果与核数无关。exp、log、log1p 用 [portable.go](../internal/sampling/portable.go) 而非标准库：`math.Exp` 在 amd64 与 arm64 上是不同的汇编（amd64 还按 CPU 是否有 FMA 分支），`math.Log` 只有 amd64 有汇编，arm64 上编译器会把纯 Go 代码里的 `x*y+z` 融合为 FMA，2026-12-28 在 M2 Max 上 `task validate` 因此出现 logprobs 末位不同（qemu-aarch64 复现：所有开启 logprobs 的 4 组参数失败，只抽 token 的流全部一致）。portable.go 以 `math.FMA`（各架构都正确舍入）复写 amd64 FMA 汇编的 exp，并对 fdlibm 的 log/log1p 每个乘积加显式 `float64()` 防止融合；它与录制主机上的标准库逐位相同（GoInfer 流哈希不变），在 arm64 上也逐位相同，min-p 阈值 `maxL+T·ln(minP)` 同样显式舍入。惩罚只在配置时记录历史，全窗口用增量计数。

两处有意与 GoInfer 不同：单独的 top-p ≥ 1 视为关闭，走纯温度路径（GoInfer 会每步对整个词表排序，并换用另一条随机流，而 OpenAI 客户端常默认发 top_p=1）；整行都被屏蔽为 -Inf 时取 argmax（GoInfer 的过滤路径会从 NaN 概率里返回任意 token）。

**验证**　依赖还在时的等价测试把两个采样器放在同一多步流上逐位比较 ID、logprob 与 top 候选：24 组参数（贪心、各温度、各过滤及组合、三种惩罚与窗口、bias、logprobs）× 5 种行形状（宽分布、尖峰、近均匀、grammar 式屏蔽、整数并列）× 多个 seed，词表 1 到 8192 默认跑，`-args -qwen-vocab` 再加 32000 与 151936，全部一致。工作流 G 删依赖前把 GoInfer 在默认 2760 条流（53280 行）上的结果逐流哈希、NaN 行的选择录成 [testdata/goinfer_streams.json](../internal/sampling/testdata/README.md)，[golden_test.go](../internal/sampling/golden_test.go) 回放，逐位比较的覆盖不变（大词表的可选项不再保留）。[sampling_test.go](../internal/sampling/sampling_test.go) 不依赖 GoInfer：Random123 Philox 已知答案、从 GoInfer 记录的 seed 流、过滤与屏蔽边界、惩罚、logprobs 数值，以及 GOMAXPROCS 1/2/8 下同一条流。

### 对数概率

后端回调从 token ID 改为 `sampling.Result`（原 GoInfer `decoder.SampleInfo`）。llama.cpp 路径改用采样器的 SampleWithInfo（Sample 本身就调用它，无额外成本），已删除的 GoInfer 后端当时只给出 ID，generation.Model.Logprobs 现在只在 llama.cpp 后端为真。条目按可见正文长度截断，停止序列之后的 token 不返回。流式 logprobs 需要把 token 对齐到暂存后的片段，暂不支持。

### 验证

[假后端 HTTP 测试](../internal/runtime/openai_test.go)用无合并的字节级分词器驱动真实的生成层，逐字段检查拒绝、透传、跨片段 stop（含多字节字符和流式）、include_usage、两种 response_format 在非 JSON 脚本下仍产出有效 JSON、logprobs 截断和路由 404。[真实权重测试](../internal/runtime/openai_live_test.go)在设置 TINGLY_QWEN（llama.cpp 另需 YZMA_LIB）时对两个后端验证 json_schema、流式 stop、seed 复现和 logprobs。

## 思考预算收尾短语

**问题**　预算用尽时只强制一个裸 `</think>`，推理在半句处被截断。Qwen3-0.6B 常在可见回答里重新开始推理（「好的，用户的问题是…」），直到 max_tokens。

**决策（草案，待用户确认）**　参照 Qwen 的预算建议和 llama.cpp b13368 的 `--reasoning-budget-message`（[common/reasoning-budget.cpp](https://github.com/ggml-org/llama.cpp/blob/b13368/common/reasoning-budget.cpp)：预算计满后逐 token 强制 `message + </think>`，消息不计入预算，默认不注入），预算用尽后先强制一段收尾短语，再强制 `</think>`：

- 短语按家族配置：`Reasoning.budgetClose`（`BudgetClose{Default, Chinese}`），`Template.WithBudgetClose` 可覆盖，零值退回裸 `</think>`。`<think>` 家族（Qwen3、Qwen3.5、Flint）默认英文用 Qwen 原句 `Considering the limited time by the user, I have to give the solution based on the thinking directly now.`；最后一条 user 轮含汉字且不含假名（日文保持英文）时用中文 `考虑到用户的时间有限，我现在必须根据已有的思考直接给出答案。`。Harmony、Gemma 4 不加短语。
- 与 llama.cpp 一致，短语排在预算之后（推理块 = 预算 + 短语 + `</think>`），`ThinkingBudget` 注释与 Anthropic 映射都写明了这个超出量；Harmony 仍把强制序列放在预算内。短语挤占预算的方案在小预算下必须退回裸标记，实测更差。
- 生成层用 `FitOutput(max_tokens)`：放不下预算 + 短语 + `</think>` + 16 个回答 token 时退回裸 `</think>`，免得输出上限都花在短语上。
- 短语以纯文本编码（不解析特殊 token），编码里含结束标记时放弃短语。
- 与 llama.cpp 的 `WAITING_UTF8` 一样，预算落在被拆到多个 token 的多字节 UTF-8 字符中间时，先让模型写完这个字符再强制（看推理末尾至多 4 个字节，最多多等 4 个 token，畸形字节不再等），避免中文推理以半个字符收尾。

**测量**　llama.cpp b13368 CPU，贪心解码。自建 96 例测量套件（中英各 8 题 × 预算 16/32/48/64/96/128，max_tokens 384）。「干净答对」= 以 stop 结束、包含正确答案、可见文本没有重启推理的痕迹：

| 模型 | 变体 | 以 stop 结束（作答率） | 可见推理泄漏 | 干净答对 | 平均 token |
|---|---|---|---|---|---|
| Qwen3-0.6B | 裸 `</think>` | 76% | 53% | 47% | 217 |
| Qwen3-0.6B | 短语放在预算内 | 94% | 20% | 75% | 128 |
| Qwen3-0.6B | 短语放在预算后（按语言） | 100% | 2% | 93% | 105 |
| Qwen3-0.6B | 短语放在预算后（全英文） | 100% | 0% | 96% | 110 |
| Qwen3-1.7B | 裸 `</think>` | 77% | 35% | 65% | 216 |
| Qwen3-1.7B | 短语放在预算后（按语言） | 100% | 2% | 98% | 141 |
| Qwen3-1.7B | 短语放在预算后（全英文） | 100% | 1% | 99% | 155 |

中文提示用中文短语和用英文短语相差 1–3 例（共 48 例），在噪声范围内；中文短语回答更短，1.7B 上中文回答也更多（45/48 对 42/48），所以默认按语言选择。thinking 套件的预算用例原先锁定裸标记下的贪心原文，现改为检查简短回答、不重启推理，token 窗口加上约 23 个短语 token。基线 19/20：`on-budget-48-add-zh` 不再泄漏，但 0.6B 回答「1」，判为失败并保留可见（裸标记下这个用例只是靠泄漏文本里的「1加1等于2」通过）。

## 嵌入请求

嵌入不经过聊天模板和生成循环，由单独的 `Embedder` 接口执行，见[计算后端](execution.md)。原生 API 为 `Runtime.Embed(ctx, []string) ([][]float32, Usage, error)` 与 `Manager.Embed(ctx, id, []string)`：返回顺序与输入一致，每条文本一个 L2 归一化向量，Usage.InputTokens 为编码后的输入 token 数。文本按调用方给出的内容原样编码，Infer 不添加模型特定前缀；BGE 的查询指令等由调用方自行拼接。对没有池化元数据的聊天模型调用 Embed 返回 `ErrUnsupported`，对编码器嵌入模型调用 Chat 同样拒绝。隔离 worker 也承载嵌入调用（`EmbedRequest`/`EmbedReply`）：带池化元数据的聊天模型在隔离下同时提供 Chat 与 Embed，编码器-only 模型可以声明隔离并只提供 Embed；崩溃、卡死、取消与重启语义与 Chat 相同，见[故障隔离](isolation.md)。

独立服务开放 `POST /v1/embeddings`，这是少数适合直接采用 OpenAI 形状的接口；TB 仍负责对外协议、鉴权和用量。请求接受 `model`、`input`（字符串或字符串数组）、`encoding_format`（省略或 `float`）、`dimensions` 和 `user`。`input` 不接受 token ID 数组；`encoding_format=base64` 与 `dimensions` 返回 400（`dimensions` 需要模型侧截断，当前一律拒绝）；`user` 仅为 SDK 兼容而接受，不构成身份。请求体上限 4 MiB。响应为 `{object:"list", data:[{object:"embedding", index, embedding}], model, usage:{prompt_tokens,total_tokens}}`。数组顺序、索引与输入一致；单次请求最多 2048 条文本，文本合计不超过 4 MiB；这两个上限对原生 `Runtime.Embed`/`Manager.Embed` 与 HTTP 路径同样生效（隔离 worker 另需限制经管道传输的载荷，见[故障隔离](isolation.md)）。`BatchTokens`（零值默认 1024）限制每次原生调用的编码 token 数，超过预算或 llama.cpp 的 256 序列/8192 上下文位置上限时拆成多次调用，结果顺序不变；单条文本自身超过预算时返回 400。

`/v1/models` 的每个条目增加 `capabilities`：`chat`、`embeddings`、`images`、`transcriptions`。编码器模型只列 `embeddings: true`，带池化元数据的聊天模型同时为真；生图模型只列 `images: true`；speech 模型只列 `transcriptions: true`。`GET /v1/models/{id}` 返回同一标志，网关可在调用前判断端点。

[假后端测试](../internal/server/embedding_test.go)覆盖输入形状、字段拒绝、错误映射和能力标志；[真实模型测试](../internal/runtime/embed_live_test.go)在设置 TINGLY_EMBED 与 YZMA_LIB 时验证语义相近句子的余弦相似度更高、重复调用一致、单条与批次结果一致、前缀由调用方控制以及 HTTP 形状。bge-small-en-v1.5 Q8_0 的实测见 [HISTORY](../HISTORY.md)。

## 补全与重排

两个兼容客户端的老接口，都复用现有生成与嵌入路径，不新增计算实现。

### 旧补全 `/v1/completions`

OpenAI 已弃用补全接口。Infer 只为客户端兼容保留：它属于独立 worker 的 OpenAI 形状表面，不进入 Anthropic 形状的原生 API，也不新增原生方法。请求接受 `model`、`prompt`（字符串或字符串数组）、`max_tokens`、`temperature`、`top_p`、`stop`（至多 4 个）、`seed`、`stream`、`echo`、`n`（仅 1）、`logprobs`（0–5）、`stream_options.include_usage` 与 `user`（仅为 SDK 兼容而忽略）。请求体上限 32 KiB，未知字段返回 400。字符串数组按顺序逐条生成，每条一个 choice，`index` 为提示下标，最多 64 条；`stream` 只接受单个字符串提示。`logprobs` 不能与 `stream` 或 `echo` 同时使用：流式不支持 logprobs，echo 需要提示 token 的切分而当前不提供。

请求走与聊天相同的 `Run`：提示变成一条 user 消息，`ChatOptions.Raw` 让生成层原样编码这条消息，**不应用模型聊天模板**，base 与 instruct 模型都一样。Raw 模式只允许单条 user 消息，不能带 system、工具、思考、结构化输出或媒体；编码时补 BOS，与 llama.cpp 的原始补全一致。省略 `max_tokens` 时为 16、省略 `temperature` 时为 1，与旧 OpenAI 默认一致，不同于聊天路由的剩余窗口与贪心默认。因此同一提示的 PromptTokens 远小于聊天路径：SmolLM2-135M-Instruct Q8_0 上为 5 对 35，可见模板确实被绕过。`echo` 把原始提示拼在生成文本前；非流式返回 `choices[].text`，流式首帧发送提示、随后逐 delta、末帧给 `finish_reason`，可选 usage 帧与 `[DONE]`。`logprobs` 使用旧形状 `{tokens, token_logprobs, top_logprobs, text_offset}`，只覆盖生成 token。该路径共享准入、指标、追踪、前缀/会话与错误契约，见[生成入口](../internal/generation/chat.go)和[补全路由](../internal/server/completions.go)。

[假后端测试](../internal/server/completions_test.go)覆盖非流式、提示数组、echo、logprobs、SSE、拒绝与错误映射；[真实测试](../internal/runtime/completion_rerank_live_test.go)在设置 TINGLY_COMPLETION 与 YZMA_LIB 时比较 Raw 与模板 prompt token 数并验证 echo，结果见 [HISTORY](../HISTORY.md)。

### 重排 `/v1/rerank`

Cohere/TEI 风格的嵌入重排。请求接受 `model`、`query`、`documents`（Cohere）或 `texts`（TEI，二选一）、`top_n` 与 `return_documents`。请求体上限 4 MiB，文档至多 2048 篇，空查询、空文档与未知字段返回 400。服务把 query 与全部文档拼成一批交给该模型的嵌入路由，按余弦相似度排序并返回 `results[{index, relevance_score, document?}]`，`top_n` 截断，`return_documents` 为真时才带 `document.text`。响应另带 `usage.prompt_tokens/total_tokens`，即嵌入编码的输入 token。

这是**嵌入相似度重排，不是 cross-encoder**：query 与文档分别编码后比较向量，专用 reranker 则联合编码二者并输出交互特征，因此质量与专用模型不同，只适合作为零额外成本的粗排或客户端兼容。路线图按此记录。与嵌入接口一致，Infer 不添加 BGE 等模型的查询指令；需要时调用方把指令并入 `query`。文档按嵌入批次上限 2048 分块，块内再由 `BatchTokens` 拆分，结果保持输入顺序；重排因此自动复用嵌入路由的准入、隔离 worker、指标、追踪与 429/500/400 错误映射。带池化元数据的聊天模型与 encoder-only 模型都可重排；`/v1/models` 的 `capabilities.embeddings` 即表示该模型可重排。实现见[重排路由](../internal/server/rerank.go)。

[假后端测试](../internal/server/rerank_test.go)覆盖排序、并列、top_n、文档分块、别名、拒绝、错误映射与余弦计算；[真实测试](../internal/runtime/completion_rerank_live_test.go)在设置 TINGLY_EMBED 与 YZMA_LIB 时用 bge-small-en-v1.5 Q8_0 重排三条句子，相关句 0.8688、厨房句 0.5165、股市句 0.2986，见 [HISTORY](../HISTORY.md)。

## 流式失败处理

[独立 SSE](../internal/server/stream.go) 推迟到首个生成 token 或完成时才提交响应，事件字节由 [protocol 的 SSE 编码](../protocol/stream.go) 生成。首帧前保留 HTTP 状态码，提交后失败发送错误帧，不伪造正常结尾。原生客户端使用无缓冲通道提供反压，消费者关闭迭代器会取消上下文，终止错误通过迭代器返回。TB 控制对外认证和用量统计，独立服务的可选 bearer 仅保护本地服务。

[工具解析测试](../internal/generation/tools_test.go) 覆盖标签跨片段、截断和参数类型。[真实模型测试](../internal/runtime/tools_live_test.go) 验证强制调用和结果回传。[双协议回归](../gateway_tools_test.go) 检查 OpenAI 的 tool_calls、Anthropic 的 tool_use 与 input_json_delta、结束事件以及第二轮答案。
