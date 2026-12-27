# Tingly Infer 原生调用

Go 1.27，CGO_ENABLED=0。用 Open(path, CPUOptions{Backend: "llama", Library: dir}) 创建 Runtime（没有纯 Go 引擎，Library 为 llama.cpp 库目录），
通过 Backend.Chat(ctx, messages, options, emit) 传入完整历史及正数 MaxTokens。
原生形状以 Anthropic Messages 为首要协议：System、内容块、cache_control、thinking 与 stop_sequence 都有 1:1 字段，OpenAI 文本与工具请求复用同一个 Chat。
emit 接收可见文本，ChatOptions.OnToolCall 接收校验后的函数调用。
回调返回错误会停止解码。最终 Result 包含全文、调用、用量和停止原因，流式调用方不要重复输出全文。
同一个 Runtime 的 Handler 和 Chat 共享排队与并发额度。停止接收请求后在回调外调用 Close，等待在途调用退出。

[推理观测](.design/observability.md)提供单请求采样和累计指标。原生自动装载使用 `OffloadLayers: infer.AutoMetal`，见 [Metal 与 KV 预算](.design/metal.md)。

## llama.cpp

Open 的 CPUOptions{Backend:"llama", Library:dir} 默认选择 llama.cpp CPU。可用 OffloadLayers、Devices 配置 [GPU 卸载](LLAMA.md)。可用 `infer.Inspect(path)` 预览[适配结果](.design/models.md)。默认接受可信清单外权重，严格模式使用 OpenPinned 或 OpenPinnedDirectory。
自持 `llama` 绑定在同一进程中固定一个可信库目录，升级动态库后需重启。释放模型和请求上下文时保留进程级函数表。
SmolLM2 和通用适配器使用 libllama 编码。具体选择见 native_tokenizer 字段。Infer 在 Go 侧（含 GoInfer 库的采样、约束与工具解析）处理模板、采样与工具，llama.cpp 负责加载 GGUF、构图和计算 logits。
读取 logits 后直接采样，下一次 Decode 前结束借用。取消在每批预填充和每个解码步骤间检查。
使用现有 Qwen 三个权重，设置 YZMA_LIB、TINGLY_QWEN、TINGLY_QWEN3、TINGLY_QWEN35 后运行
CGO_ENABLED=0 go test -run TestLlamaTools -count=1 ./internal/runtime 验证强制调用、结果回传和增量文本。

## macOS 原生能力

macOS 自带的推理能力不需要权重或动态库，也不经过 HTTP。公共包 `apple` 已接入 Apple Vision 文字识别与 AVSpeechSynthesizer 语音合成，根包提供 `infer.NewNativeOCR`、`infer.NewNativeSpeech`、`infer.NativeCapabilities` 与对应类型别名。

```go
caps := infer.NativeCapabilities()
// [{"name":"apple-vision.ocr","available":true,...},
//  {"name":"apple-avspeech.tts","available":true,...}]
engine, err := infer.NewNativeOCR(infer.NativeOCROptions{
    Languages: []string{"en-US", "zh-Hans"},       // 省略则用 Vision 默认顺序
    Level:     infer.NativeOCRLevelAccurate,        // 零值 accurate，fast 更快
})
if err != nil { return err } // 非 macOS: ErrNativeUnsupported；框架缺失: ErrNativeUnavailable；本次识别失败: ErrNativeRecognition
result, err := engine.RecognizeBytes(ctx, pngBytes)
for _, line := range result.Lines {
    log.Println(line.Confidence, line.Box, line.Text)
}
```

`Lines` 保持 Vision 的观察顺序，`Text()` 以换行连接；`Box` 为归一化坐标（左下原点）。参数在 `New` 时校验，不支持的语言在 macOS 12+ 直接返回 `ErrNativeInvalidParam` 并列出支持项。`Engine` 默认最多两个并发原生调用，`context` 取消立即返回，已开始的识别在后台跑完才归还槽位。`NewWithRecognizer` 可注入假实现，用于 Linux 与 TB 单测。

```go
speech, err := infer.NewNativeSpeech(infer.NativeSpeechOptions{
    Language: "en-US", // 或 Voice: "com.apple.voice.compact.en-US.Samantha"
    Rate:     0.5,     // 0 表示默认
})
if err != nil { return err } // 非 macOS: ErrNativeUnsupported；框架缺失: ErrNativeUnavailable；语音/语言未安装: ErrNativeInvalidParam
audio, err := speech.Synthesize(ctx, "Hello from Tingly Infer.")
if err != nil { return err } // ErrNativeSynthesis；context 取消或超时返回对应错误
wav := audio.WAV() // 16-bit PCM RIFF/WAVE；audio.Samples 是交错 PCM
voices, err := speech.Voices(ctx)
```

TTS 的 `Voice` 与 `Language` 互斥，未安装的语音或语言在 `NewNativeSpeech` 时直接返回 `ErrNativeInvalidParam`；单次文本上限 16 KiB。合成在锁定 OS 线程上泵 run loop，缓冲经 `objc.NewBlock` 回调，完成以 `AVSpeechSynthesizerDelegate` 的 `didFinishSpeechUtterance:` 为准；`context` 取消或默认 2 分钟超时会停止合成并归还并发槽。

原生 OCR 与 TTS 都不是模型，不进入 Manager 的准入、KV 与 LRU；调用方持有 Engine 并把它接到 TB 自己的协议。真机验证用 `go test -run 'TestVision|TestSpeech' ./apple`、`go run ./script/appleocr -image ...` 或 `go run ./script/applesay -text ... -out ...`；分工、候选能力（STT 等）与许可边界见 [macOS 原生能力](.design/apple-native.md)。

## 嵌入调用

嵌入使用独立接口，不需要聊天模板。Open 一个带池化元数据的 GGUF 后调用：

```go
r, err := infer.Open(path, infer.CPUOptions{Backend: "llama", Library: lib, Context: 512})
if err != nil { ... }
defer r.Close()
vectors, usage, err := r.Embed(ctx, []string{
    "A man is playing a guitar.",
    "The stock market fell sharply.",
})
// vectors[i] 对应 texts[i]，已做 L2 归一化；usage.InputTokens 是编码 token 数。
```

Manager 通过模型 ID 复用同一套冷启动、准入、设备预算和指标：

```go
vectors, usage, err := m.Embed(ctx, "bge-small", texts)
```

`Capabilities().Embedding` 表示该实例可以嵌入，`EmbeddingOnly` 表示它没有聊天模板、只能嵌入；对没有池化元数据的聊天模型调用 Embed 返回 `ErrUnsupported`，反向调用 Chat 同样拒绝。调用方负责拼接模型要求的指令前缀，Infer 原样编码。HTTP 入口见[使用指南](GUIDE.md#嵌入模型与-v1embeddings)，`/v1/models` 的 `capabilities` 用于路由判断。生图模型不提供嵌入；隔离 worker 经 `EmbedRequest` 帧同样提供，编码器-only 模型可以隔离并只开放嵌入，见[故障隔离](.design/isolation.md)。

## 生图调用

`Manager.GenerateImage(ctx, id, ImageRequest)` 与 `Runtime.GenerateImage` 复用同一套冷启动、准入、显存预算、取消与请求追踪。`ImageRequest.InitImage`、`Mask` 与 `Strength` 对应 img2img 和局部重绘；`Manager` 用模型 ID 选择实例。模型在 `ModelConfig.Image`（YAML 为 `spec.models[].image`）中描述，文件由 `task image:fetch` 供给，运行库由 `task sdcpp:fetch` 安装。HTTP 形状见[使用指南](GUIDE.md#图像生成与编辑)，设计与实测见[图像生成](.design/image.md)。

## TB 进程内调用

```mermaid
flowchart LR
  O[OpenAI Chat] --> TB[TB 鉴权、路由与协议适配]
  A[Anthropic Messages] --> TB
  TB <-->|Go 方法与增量回调| R[Infer Runtime]
  R --> L[llama 绑定 + llama.cpp CPU / GPU]
  TB -.可选 HTTP.-> W[独立 Infer worker]
```

### 一键启动

先准备同级的 Tingly Box 实验分支。已有检出可用 `task tb:start TB_DIR=/path/to/tingly-box`。在 Infer 仓库根目录执行，需要 Go 1.27、Task v3 和 TB 的 CGO 编译环境。

```sh
git clone -b experiment/tingly-infer https://github.com/tingly-dev/tingly-box.git ../tingly-box  # 已有可跳过
task example:qwen:fetch   # 已有 .local/qwen.gguf 可跳过
task llama:fetch          # 已安装当前平台的库可跳过
task tb:start
```

启动后用同一模型名 `local-chat` 和同一个 TB 模型令牌访问两个端点。不要启动独立 worker。

- OpenAI Chat 走 `http://127.0.0.1:18477/tingly/openai/v1/chat/completions`
- Anthropic Messages 走 `http://127.0.0.1:18477/tingly/anthropic/v1/messages`

另开终端进入 infer，以下示例用 Bash 读取令牌并验证普通响应和流式用量。

```sh
export TINGLY_TOOL_BOX_TOKEN=$(.local/bin/tingly-box --config-dir "$PWD/.local/tb" token view model --reveal | awk '/^Token:/{print $2}')
TINGLY_CACHE_TEST=1 TINGLY_TOOL_BOX_PORT=18477 CGO_ENABLED=0 go test -count=1 -v -run '^TestBoxCacheUsage$' .
```

默认配置单独保存在 `.local/tb`。可用 `task tb:start MODEL=/path/to/model.gguf TB_CONFIG=/path/to/config TB_PORT=18478 ALIAS=my-model` 覆盖。相同配置可重复注册，换模型遇到冲突时指定新配置目录。测试默认使用 local-chat。模型若不支持序列回退，需指定 `PREFIX_SLOTS=0`。

macOS 默认 Metal，Linux 和 Windows 默认 CPU。用与 llama:fetch 相同的 TARGET（如 mac:cpu、linux:cuda、win:amd）选择本机设备。LIB 可显式指定库目录；没有纯 Go 回退，GGUF 必须有 llama.cpp 库。

本地任务默认 PREFIX_SLOTS=2。共享密钥的客户端共用缓存范围。需要关闭或加载不支持前缀复用的模型（如 Qwen3.5、Inkling）时使用 `task tb:start PREFIX_SLOTS=0`。手工启动 TB 时按需设置 TINGLY_INFER_PREFIX_SLOTS，未设置默认关闭。详见[缓存用量与身份](.design/gateway-usage.md)。

### 终端用户隔离

TB 通常以同一提供商凭据调用 Infer。要让不同终端用户互不共享 KV，在每次调用时填入鉴权后得到的可信身份：

```go
opt := infer.ChatOptions{
    MaxTokens: 256,
    Prefix:    infer.PrefixKey{Scope: providerScope},
    Identity:  infer.Identity{Tenant: orgID, User: userID, Session: conversationID},
}
res, err := rt.Chat(ctx, history, opt, emit)
// 显式会话同样绑定身份：其他用户拿到 key 也只会得到 ErrStale
res, nextKey, err := rt.ChatSession(ctx, providerScope, prevKey, history, opt, emit)
// 结束单个对话：rt.ForgetSessionAs(providerScope, nextKey, opt.Identity)
// 用户注销或撤权时按层级清理（Tenant / Tenant+User / Tenant+User+Session）
_ = rt.ForgetIdentity(infer.Identity{Tenant: orgID, User: userID})
```

不要把客户端可控的字段（请求体、未经校验的头、IP）直接当作 Identity。Session 留空时同一用户可跨对话复用前缀。不填 Identity 时行为与之前相同。独立 worker 的 `-trust-identity` 和身份头见[协议与身份](.design/gateway-usage.md#终端身份)，取舍见[终端会话映射](.design/prefix.md#终端会话映射)。

### 构建边界

Infer 在 Linux amd64 下可用 CGO_ENABLED=0 编译和运行两种 CPU 后端。
llama.cpp 仍需要配套原生动态库。TB 沿用 Taskfile.yml 的 CGO_ENABLED=1 和
mattn/go-sqlite3。关闭 CGO 会选中该驱动的 static_mock.go，打开数据库直接失败。
[跨仓库构建](.design/migration.md) 使用临时工作区。手工注册时从本仓库根目录执行，先按 [README](README.md) 准备权重和动态库。

```sh
task tb:build
export TINGLY_INFER_MODEL="$PWD/.local/qwen.gguf"
# 下面以 Linux amd64 CPU 为例。TINGLY_INFER_LIB 必须指向 llama.cpp 库目录
export TINGLY_INFER_LIB="$PWD/lib/b13368/linux-amd64-cpu"
cfg="$(mktemp -d)"
./.local/bin/tingly-box --config-dir "$cfg" infer connect --native --model qwen2.5-0.5b-instruct --alias local-chat
./.local/bin/tingly-box --config-dir "$cfg" start --no-daemon --browser=false --port 18477 --host 127.0.0.1
```

注册先做一次真实生成，然后写入 infer://local 提供商和两条场景规则，冲突时拒绝覆盖。
模型和动态库路径仅来自启动环境，两次命令及后续重启都需要设置。提供商 local 字段为本地占位值。
客户端仍需使用 TB 的模型令牌，原生路径无需 worker 密钥或 18191 端口。
单个 TB 实例加载一个模型，默认窗口 2048（Inkling 限 512），单并发，等待队列 4，超过 10 秒停止排队，
推理请求上限 3 分钟。服务退出时停止分派并释放模型。进程内加载时原生库崩溃会影响网关，
开启[进程隔离](#进程隔离)后只影响对应实例。多模型热加载可使用 Manager 或独立 worker。

### 数据流和验收

提供商沿用 TB OpenAI 类型，Anthropic 复用 TB 现有转换。SDK 输入在内存中做一次 JSON 规范化，
保留 union 字段及 32 KiB 限制。Runtime.Chat 直接返回 Result，文本和已校验的工具回调
由 SDK 的 BetaIterator 交给 TB 输出，无内部 HTTP 或 SSE。TB 实验分支的原生入口仅接文本 Chat 和工具调用；嵌入、生图与批量目前走独立 HTTP 或 `Manager` 方法。当前 TB 实验分支的 Anthropic 入口仍经过 OpenAI 转换，改为直接映射块字段的改动见[TB 后续改动](.design/gateway-usage.md#tb-后续改动)。
工具由调用方执行。请求取消、模型不匹配和推理失败均不得转发到网络。

在独立的本地测试配置上启动 TB 后，在另一个终端把 TINGLY_TOOL_BOX_TOKEN 设置为该配置的模型令牌，
然后运行下列命令。对两种后端分别执行，覆盖 OpenAI 与 Anthropic 的流式和非流式工具调用及结果回传。

```sh
(TINGLY_TOOL_BOX_PORT=18477 CGO_ENABLED=0 go test -count=1 -run '^TestBoxToolBridge$' -v .)
```

## Anthropic Messages 映射

Anthropic Messages 是首要协议，TB 负责报文和 SSE，Infer 只提供能 1:1 映射的 Go 字段。字段对照和尚存的有损项见[Anthropic Messages 对齐](.design/gateway-usage.md#anthropic-messages-对齐)。

```go
opt := infer.ChatOptions{
    System:         system,          // 独立的 system 字段
    MaxTokens:      1024,
    TopK:           40,
    Stop:           stopSequences,   // 原生至多 16 个
    EnableThinking: true,
    ThinkingBudget: 256,             // thinking.budget_tokens
    Tools:          tools,           // input_schema 填入 Function.Parameters
    Identity:       identity,        // 只来自鉴权结果，不用 metadata.user_id
    OnBlock: func(e infer.BlockEvent) error {
        // e.Kind 为 start、delta、stop，e.Index 是块序号；
        // 转成 content_block_start / content_block_delta / content_block_stop
        return nil
    },
}
history := []infer.Message{
    {Role: "user", Blocks: []infer.Block{{Type: infer.BlockText, Text: "巴黎天气？"}}},
    {Role: "assistant", Blocks: prev.Blocks}, // 原样回放 thinking 与 tool_use
    {Role: "user", Blocks: []infer.Block{{Type: infer.BlockToolResult, ToolUseID: id,
        IsError: false, Content: []infer.Block{{Type: infer.BlockText, Text: "18°C"}}}}},
}
res, err := rt.Chat(ctx, history, opt, nil)
// content = res.Blocks；stop_reason = res.StopReason；stop_sequence = res.StopSequence
// usage = res.Usage()：InputTokens、CacheReadInputTokens、CacheCreationInputTokens、OutputTokens
```

### 缓存断点

Anthropic `cache_control` 原样放进原生字段。system 块数组用 SystemBlocks 传入，不要拼接，否则断点丢失。断点需要前缀池（CPUOptions.PrefixSlots）和 Scope 或 Identity。

```go
cc := &infer.CacheControl{Type: "ephemeral", TTL: "1h"} // ttl 可为空（5m）、5m 或 1h
opt := infer.ChatOptions{
    MaxTokens:    1024,
    SystemBlocks: []infer.Block{{Type: infer.BlockText, Text: longPolicy, CacheControl: cc}, {Type: infer.BlockText, Text: today}},
    Prefix:       infer.PrefixKey{Scope: providerScope},
    Identity:     identity,
}
opt.Tools = tools // tools[i].CacheControl 同样可设
res, err := rt.Chat(ctx, history, opt, nil)
u := res.Usage() // CacheCreationInputTokens 只计到最后一个断点；CacheCreation 按 5m / 1h 拆分
```

text、tool_use 和 tool_result 块的 CacheControl 同样生效。每请求至多 4 个断点，1h 须在 5m 之前，thinking 块上的标记报错。预算不足时断点不保留也不报错，`Status().PrefixCache` 的 breakpoint_dropped 与 breakpoint_evictions 记录原因，语义见[缓存断点](.design/prefix.md#缓存断点anthropic-cache_control)。

user 消息中 tool_result 块须在 text 之前，相邻同角色的块消息会合并。图片等块、末尾 assistant 预填充和 Blocks 与 Content 混用都会报错。emit、OnToolCall 与 OnBlock 可以同时设置，emit 和 Text 仍不含推理。

## 按模型 ID 冷启动

Go 调用方可以持有一个长生命周期的 Manager。以下示例中的 lib 指向可信运行库目录，ctx 是请求上下文。

```go
m, err := infer.NewManager([]infer.ModelConfig{
    {ID: "chat", Path: ".local/qwen.gguf", KeepAlive: 5*time.Minute,
        Options: infer.CPUOptions{Library: lib}},
}, 1)
if err != nil { return err }
defer m.Close()
_, err = m.Chat(ctx, "chat", []infer.Message{
    {Role: "user", Content: "你好"},
}, infer.ChatOptions{MaxTokens: 64}, nil)
return err
```

将初始化和 Close 放到服务生命周期，在每个请求中调用 Chat。Status 返回清单状态，Unload 可主动释放空闲模型。多卡预算通过相同的 DeviceBudget 指针在多个 ModelConfig.Options 之间共享。当前 TB 实验分支仍按原 Runtime 入口接入，使用 Manager 需要调用方显式采用这个 API。参见[清单和空闲策略](GUIDE.md#按需加载与空闲卸载)。

## 进程隔离

llama.cpp 在 TB 进程内崩溃（段错误、GGML 断言、驱动内存耗尽）会带走网关。为模型设置 `Isolation` 后，每个实例在一个受监管的子进程中加载 llama.cpp，宿主仍以 `CGO_ENABLED=0` 构建，Go API 不变。设计与取舍见[故障隔离](.design/isolation.md)。

```go
func main() {
    infer.MaybeRunWorker() // 必须最先调用：被监管者启动时在这里变成 worker 并退出
    // ...TB 原有初始化
}

opts := infer.CPUOptions{Library: lib, Isolation: &infer.Isolation{}}
rt, err := infer.Open(".local/qwen.gguf", opts) // 或放进 ModelConfig.Options
```

- 子进程默认重新执行当前二进制。不想改 `main` 时，用 `Isolation{Command: []string{"/path/to/tingly-infer"}}` 指定 tingly-infer 可执行文件，它已调用 `MaybeRunWorker`。两者都未满足时 Open 报错，而不是把宿主程序当作 worker 启动。
- 子进程崩溃或被看门狗判定卡死（`HangTimeout`，默认 2 分钟无进度）时，在途请求返回 `infer.ErrWorker`。它包装 `ErrBusy`，可以重试，HTTP 返回 429 与 `Retry-After`。监管者按指数退避重启并重新加载模型，期间新请求等待就绪。
- 会话、前缀缓存和 KV 卸载都在子进程内，崩溃后全部丢失：旧会话句柄返回 `ErrStale`，调用方用完整历史重开会话。
- `Status().Worker` 给出状态、PID、崩溃、卡死与重启次数和最近退出原因，`/metrics` 导出 `tingly_infer_worker_*`。
- 流式回调、OnToolCall、OnBlock、取消、Identity、Prefix 与 Priority 语义不变。回调在宿主执行，回调出错时取消子进程中的生成，子进程可能已多算几个 token。
- 显存预算和 KV 卸载的宿主内存账本在启动子进程前按上限一次性预留，自动 Metal 规划（`AutoMetal`）不能与隔离同时使用。
- 实测 Qwen2.5 0.5B Q8_0 CPU 上贪心输出与进程内一致，逐 token 间隔增加约 3–4%，见 [HISTORY.md](HISTORY.md)。
