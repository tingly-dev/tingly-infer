# macOS 原生能力接入

2026-12-22 · 已接入 Apple Vision 文字识别与 AVSpeechSynthesizer 语音合成，公共包 [`apple`](../apple/doc.go)，根包别名见 [native.go](../native.go)。

## 结论

macOS 自带一批不依赖模型权重、不依赖下载的推理能力，适合在 Apple Silicon 上做低延迟的文档与语音预处理。本主题把它们作为**宿主原生能力**接入 Go：

- 新增公共包 `apple`，用 purego 打开 Foundation、CoreFoundation、CoreGraphics、Vision 与 AVFoundation，经 Objective-C 运行时调用公开 API，`CGO_ENABLED=0` 不变。
- 第一项能力是 OCR：`VNRecognizeTextRequest`（`apple-vision.ocr`）。输入 Go `image.Image` 或 PNG/JPEG/GIF 字节，输出逐条观察的文本、置信度与归一化包围盒。
- 第二项能力是 TTS：`AVSpeechSynthesizer` 的 `writeUtterance:toBufferCallback:`（`apple-avspeech.tts`）。输入文本与可选的系统语音、语言、语速、音高、音量，输出交错的 16-bit PCM 与 WAV，并报告实际使用的语音。
- 能力通过 `apple.Capabilities()` / `infer.NativeCapabilities()` 上报，不新增 HTTP 端点。TB 负责对外协议，直接调用 `infer.NewNativeOCR` 或 `infer.NewNativeSpeech` 即可。
- 两条原生路径都不替代模型路径：Vision 与 Qwen2.5-VL OCR 的分工见[下文](#与-vlm-ocr-的分工)；系统 TTS 与 llama.cpp Qwen3-TTS 的分工见[下文](#与-llamacpp-tts-的分工)。

## 背景与约束

用户要求：macOS 的原生方案要能接入，但**不额外做 API**（对外 API 由 TB 提供），需要的是 Go 侧可调用的接入能力。仓库约束：

- 独立模块保持 `CGO_ENABLED=0` 可构建；原生库一律经 purego 动态加载。
- TB 通过根包 `infer` 做进程内调用；Infer 不新增 HTTP 端点，也不引入 Python 或 ONNX。
- 新能力要与现有能力/错误约定一致，并在不可用时明确上报而不是静默降级。

## 可行性：从 Go 调 Apple 框架

### 调用路径

| 环节 | 做法 |
|---|---|
| 加载框架 | `purego.Dlopen` 打开 `/System/Library/Frameworks/{Foundation,CoreFoundation,CoreGraphics,Vision,AVFoundation}.framework/...`，符号用 `purego.Dlsym` 从 `RTLD_DEFAULT` 解析 |
| 消息发送 | [`purego/objc`](https://pkg.go.dev/github.com/ebitengine/purego/objc) 注册 `objc_msgSend`，按选择子收发；`objc.GetClass` / `objc.RegisterName` 取类与 SEL |
| 字符串/数组 | `NSString stringWithUTF8String:` 建标签，`NSMutableArray`/`NSArray` 传语言与请求；结果经 `UTF8String` 复制回 Go，**不保留** Objective-C 对象 |
| 图像 | Go 像素转 `image.RGBA`（已是预乘 alpha），经 `CFDataCreate` + `CGDataProviderCreateWithCFData` + `CGImageCreate` 建 `CGImage` |
| 返回值 ABI | `CGRect` 是四个 `double` 的 HFA：arm64 按 v0–v3 返回，amd64 超过两个 eightbyte 走 `objc_msgSend_stret`；`minimumTextHeight` 是 C `float` 而非 `CGFloat`，按 `float32` 传；`confidence` 也是 `float` |
| 线程（OCR） | `performRequests:error:` 同步执行、不需要 run loop。每次调用 `runtime.LockOSThread` 并配一个 `objc_autoreleasePoolPush/Pop`，否则无 run loop 的线程不会自动回收对象 |
| 并发（OCR） | Vision 的 `perform` 会阻塞调用线程，内部还需要可用的线程；苹果示例与社区实践都把并发压在个位数。`Engine` 默认限制 2 个并发，可由 `Options.Concurrency` 调整（上限 16） |
| 取消（OCR） | 原生调用本身没有取消钩子；`Engine.Recognize` 在 `context` 取消时立即返回，已开始的原生调用在后台跑完才归还并发槽，避免取消后超发 |
| 音频缓冲 | `writeUtterance:toBufferCallback:` 的回调是 Objective-C block。`objc.NewBlock` 把 Go 函数变成堆上的 block，回调收到 `AVAudioBuffer`；实现只读取 `AVAudioPCMBuffer`，支持 Float32、Int16、Int32，按 `format.channelCount` 与 `buffer.stride` 复制成交错 16-bit PCM |
| 完成信号 | 回调里的空缓冲不是可靠终点（内部 chunk 边界也会发空缓冲）。用 `objc.RegisterClass` + `objc.NewIMP` 注册一个 `AVSpeechSynthesizerDelegate`，以 `didFinishSpeechUtterance:` 作为唯一完成信号，`didCancelSpeechUtterance:` 映射为取消 |
| 线程（TTS） | 合成在 `runtime.LockOSThread` 的线程上创建 synthesizer、注册 delegate 并发起写缓冲，然后在该线程上以 `CFRunLoopRunInMode(kCFRunLoopDefaultMode, 50ms, false)` 反复泵 run loop（等待到 50 ms 超时或被 `CFRunLoopStop` 唤醒；`true` 会在每次处理 source 后立即返回，空 run loop 时容易空转），直到 delegate 回调或超时。macOS 27.3 把回调投递到进程主线程，所以调用线程要么是主线程，要么有 `apple.Main` 在主线程泵 run loop（见[实现](#实现)）；状态用互斥锁保护 |
| 取消（TTS） | 每 50 ms 检查 `context`；取消或超时时调用 `stopSpeakingAtBoundary:AVSpeechBoundaryImmediate`，最多再等 500 ms 让 `didCancel` 到达，然后归还并发槽 |

### 平台、许可与分发

- Vision 文字识别自 macOS 10.15 起提供；arm64 与 amd64 都可用。`supportedRecognitionLanguagesAndReturnError:` 自 macOS 12 起可枚举当前识别级别支持的语言，更早的系统只能按传入标签执行。
- `writeUtterance:toBufferCallback:` 与 Vision 文字识别同为 macOS 10.15 起提供。`speechVoices`、`voiceWithLanguage:`、`voiceWithIdentifier:`、`quality` 与 `gender` 都是公开 API；能力探测在类或选择子缺失时返回 `ErrUnavailable`。
- Foundation、CoreFoundation、CoreGraphics、Vision 与 AVFoundation 随 macOS 提供，本仓库**不分发**这些二进制，因此无需在第三方许可中列出，也不存在再分发条款。调用全部是公开 API；私有 API（例如 Siri 语音或私有 TTS 框架）会违反 Apple 开发者协议，本实现未使用。
- 静态图片 OCR 与系统语音合成不需要 entitlement、不需要 `NSCameraUsageDescription` 或 TCC 授权；App Store 与沙箱应用都可直接使用。语音识别（SFSpeechRecognizer）不同，见候选表。
- 运行期用 `dlopen` 打开系统框架不改变二进制的链接方式；发行归档仍只含 Go 程序，不需要签名框架。

### 候选能力对比

| 能力 | 框架/API | 离线可用 | 权限/成本 | 结论 |
|---|---|---|---|---|
| OCR | Vision `VNRecognizeTextRequest` | 是，系统内置识别器 | 无权限；需处理 pragma 线程与 autorelease；多语言按 revision | **已实现**。无权重、毫秒级、英文/中文/表格都能读，收益最高 |
| TTS | AVFoundation `AVSpeechSynthesizer` | 是，使用系统已安装语音 | 无权限；`write:toBufferCallback:` 需要 run loop，回调 PCM 缓冲与 delegate 完成信号更复杂 | **本次实现（第二项）**。直接把文本转成 WAV，适合朗读 OCR 结果与系统提示音；音色受系统语音限制 |
| STT | Speech `SFSpeechRecognizer` | 部分语言需联网；`requiresOnDeviceRecognition` 可强制本地 | 需要 `NSSpeechRecognitionUsageDescription` 与 TCC 用户授权；无头守护进程无法弹窗 | 暂缓。网关进程拿不到稳定授权，且与已有 whisper.cpp 路径重叠 |
| 句向量 | NaturalLanguage `NLEmbedding` | 依赖按语言下载的系统资产 | 维度小、语义弱，不能替代 BERT 类嵌入 | 不做。现有 bge-small 路径质量更高 |
| 翻译 | Translation framework | 需下载语言包 | 程序化 API 以 Swift `TranslationSession`（`@MainActor`）为主，ObjC 桥接成本高 | 不做。TB 可优先调用外部或模型路径 |
| 通用模型 | CoreML `MLModel` | 是 | 需要 `.mlmodelc` 编译链（Xcode 工具）与 MLMultiArray 桥接，模型供给与许可需逐一手工维护 | 延后。等有明确的 CoreML 模型供给与契约再做 |

结论：OCR 与 TTS 共用一套 ObjC/能力上报/取消/并发骨架；STT 的授权模型不适合无头网关，暂不进入本轮。

## 实现

### 公共 API

```go
engine, err := infer.NewNativeOCR(infer.NativeOCROptions{
    Languages: []string{"en-US", "zh-Hans"}, // 省略则用 Vision 默认顺序
    Level:     infer.NativeOCRLevelAccurate, // 零值即 accurate；fast 更快
})
if err != nil {
    // ErrNativeUnsupported：非 macOS 构建
    // ErrNativeUnavailable：macOS 上框架/类缺失
    // ErrNativeRecognition：框架已加载但本次识别失败，能力仍可用
    // ErrNativeInvalidParam：语言、级别等参数在本机不支持
}
result, err := engine.Recognize(ctx, img) // 或 engine.RecognizeBytes(ctx, pngBytes)
for _, line := range result.Lines {
    fmt.Println(line.Confidence, line.Box, line.Text)
}

speech, err := infer.NewNativeSpeech(infer.NativeSpeechOptions{
    Language: "en-US",          // 或 Voice: "com.apple.voice.compact.en-US.Samantha"
    Rate:     0.5,              // 0 表示默认 0.5
    Pitch:    1,                // 0 表示默认 1
    Volume:   1,                // 0 表示默认 1
    Timeout:  2 * time.Minute,  // 0 表示默认 2 分钟
})
if err != nil {
    // ErrNativeUnsupported / ErrNativeUnavailable / ErrNativeInvalidParam（语音或语言未安装）
}
audio, err := speech.Synthesize(ctx, "Hello from Tingly Infer.")
wav := audio.WAV() // 或 audio.WriteWAV(w)
fmt.Println(audio.SampleRate, audio.Channels, audio.Duration(), audio.Voice)
```

- OCR 的 `Result.Lines` 保持 Vision 的观察顺序；`Result.Text()` 以换行连接。`Box` 是 Vision 的归一化坐标：左下原点，宽高为图像比例。
- OCR 的 `Options` 在 `New` 时规范化并校验：级别、`MinimumTextHeight ∈ [0,1]`（含 NaN）、并发 0–16、语言去空白/去重/UTF-8 与 NUL 校验。图像上限为 16MP（4096×4096）：解码后的图像、RGBA 副本与 CFData 会同时存在（约 12 字节/像素），旧 64MP 上限下单个约 1.3 MiB 的压缩 PNG 可分配约 768 MiB。macOS 12+ 还会用当前识别级别的支持列表校验语言并换成框架的规范拼写；不支持的标签返回 `ErrNativeInvalidParam` 并列出支持项，避免框架静默输出错误文字。
- TTS 的 `SpeechOptions` 在 `NewSpeech` 时规范化：`Voice` 与 `Language` 互斥；`Rate ∈ [0,1]`、`Pitch ∈ [0.5,2]`、`Volume ∈ [0,1]`（含 NaN 拒绝，零值取默认）；`Timeout` 默认 2 分钟；并发 0–4，默认 1。指定语音或语言时会解析一次，未安装直接返回 `ErrNativeInvalidParam`，不会静默换声。
- `SpeechResult` 保存 `SampleRate`、`Channels`、交错 `Samples []int16` 与实际 `Voice`。`WAV()` 生成 16-bit PCM RIFF/WAVE；`WriteWAV` 返回写入错误，并拒绝超过 WAV 32 位长度字段的音频。空文本、超过 16 KiB 的文本与非 UTF-8 文本在进入原生调用前被拒绝。
- `NewWithRecognizer` 与 `NewSpeechWithSynthesizer` 暴露 `Recognizer` / `Synthesizer` 接口，Linux 测试与 TB 单测可注入假实现；路由、参数校验、并发、超时与取消逻辑都由 `Engine` / `SpeechEngine` 承担。
- `SpeechEngine.Voices(ctx)` 列出已安装语音，按语言、名称、标识符排序；`Voice` 包含标识符、名称、语言、质量（default/enhanced/premium）与性别。语音列表是快照，之后仍可能被用户安装或删除。`Voices` 与合成共用并发信号量，超时返回后仍在运行的原生调用占用槽位而不是无限累积锁定线程。交错 PCM 缓冲按 `frame*channels+ch` 读取（旧实现重复通道 0 且可能越界读通道指针），样本切片按几何容量增长；取消超时返回前把状态标记为结束，忽略晚到缓冲。

### TTS 的格式、线程与完成语义

- **格式**：`AVSpeechSynthesizer` 决定输出采样率与声道数（常见为 22050 Hz 单声道 Float32）。实现从 `AVAudioPCMBuffer.format` 读取 `sampleRate`、`channelCount`、`commonFormat` 与 `isInterleaved`，并按 `buffer.stride` 读取每个声道；同一 utterance 内格式变化会报错。Float32 裁剪到 `[-1,1]` 后四舍五入为 Int16，Int16 直接复制，Int32 右移 16 位。
- **run loop 与主线程**：`writeUtterance:toBufferCallback:` 是异步 API。2026-12-28 首次真机验证（M2 Max，macOS 27.3）中 `TestSpeechSynthesizeDarwin` 60 s 超时：测试 goroutine 不在主线程，而 macOS 27.3 把 PCM 缓冲与 `didFinish` 都投递到**进程主线程**（与 [SignalLadder #277](https://github.com/JWhite212/SignalLadder/pull/277)、[apple-speech-synthesis-mcp](https://github.com/eneko-codes/apple-speech-synthesis-mcp) 的实测一致：主线程被阻塞时既收不到缓冲也收不到 didFinish；主 run loop 有人服务时一秒内完成），只泵调用线程自己的 run loop 永远等不到。Go 进程的主线程平时停在运行时里，不服务主队列。现在的规则：合成仍固定在 `runtime.LockOSThread` 的调用线程上，用 `CFRunLoopRunInMode` 以 50 ms 一片泵循环；调用线程是主线程（`pthread_main_np`，如 `script/applesay` 在 `init` 里锁定主线程）时这就服务了主队列；否则程序须经 [`apple.Main`](../apple/mainloop.go)（根包 `infer.NativeMain`）启动——它在主线程上泵主 run loop，程序本体在另一个 goroutine 运行，`apple` 的测试用 `TestMain` + `init` 中的 `runtime.LockOSThread` 接入。两者都不满足时 `Synthesize` 立即返回 `ErrUnavailable` 并说明原因，而不是等到超时；超时错误会附带已收到的缓冲数、帧数与空缓冲数，便于区分"回调没投递"与"缺结束信号"。TB 若要提供 TTS，需要在其 `main` 中接入 `NativeMain`。
- **完成**：实现**不**把 `frameLength == 0` 的空缓冲当作结束：Apple 论坛的 DTS 回复说明 macOS 在写完后调用 delegate，iOS 17 起又不再发送零帧缓冲，把空缓冲当 EOS 在长文本上可能提前截断。只有 `speechSynthesizer:didFinishSpeechUtterance:` 结束一次合成，`didCancelSpeechUtterance:` 标记系统取消。若两者都未在超时前到达，返回 `context.DeadlineExceeded`，并停止 synthesizer。
- **取消**：`SpeechEngine.Synthesize` 在调用方 goroutine 上运行原生调用，保留调用线程的 run loop 归属（CLI 与 TB 的主线程调度因此有效）；原生实现每 50 ms 检查 `context`，取消或超时后调用 `stopSpeakingAtBoundary:`，最多再等 500 ms，然后返回。注入的 `Synthesizer` 必须遵守 `context`；不遵守时调用方会等它返回。并发槽在原生调用真正返回后才释放。
- **为什么默认并发 1**：每次合成独占一个 OS 线程与 run loop，系统语音服务本身也会串行调度；默认 1 最稳，确有需要可提高到 4。
- **为什么不用零帧缓冲结束**：社区实现与上游文档对空缓冲的语义不一致；delegate 的 `didFinish` 是明确的生命周期事件，用它作为唯一完成信号可以避免把长文本在中途截断。

### 能力上报与降级

`apple.Capabilities()` 在 macOS 上分别探测 Vision 与 AVFoundation，二者互不影响，返回：

```json
[
  {"name":"apple-vision.ocr","available":true,"detail":"Apple Vision VNRecognizeTextRequest"},
  {"name":"apple-avspeech.tts","available":true,"detail":"AVSpeechSynthesizer writeUtterance:toBufferCallback:"}
]
```

非 macOS 返回同名条目，`available=false`，`detail="requires macOS"`；macOS 上框架、类或选择子缺失时 `detail` 带缺失项。`infer.NativeCapabilities()` 是同一份数据的根包入口，TB 只依赖根包即可。

原生 OCR 与 TTS 都不是“模型”：没有权重、没有 checkpoint、没有生命周期与 KV，因此**不**注册为 `ModelConfig` 的一种，也不进入 Manager 的准入/LRU。它们是进程级能力，由调用方持有 Engine。这样避免把无权重的系统和 `Path` 模型混在同一张表里。

### 与 VLM OCR 的分工

| 场景 | 选择 |
|---|---|
| 干净截图、票据字段、需要毫秒级与坐标 | `apple-vision.ocr` |
| 需要理解版面语义、表格结构、问答式抽取，或非 macOS | GLM-OCR / Qwen3-VL-2B / Qwen2.5-VL（`task ocr`，[OCR 入口](models.md#ocr-入口glm-ocr--qwen3-vl--qwen25-vl)） |
| 两者都要 | Vision 先出文本与框，VLM 只在低置信或结构化需求时介入 |

### 与 llama.cpp TTS 的分工

| 场景 | 选择 |
|---|---|
| 朗读 OCR 结果、系统提示、需要零下载与低延迟 | `apple-avspeech.tts`，使用系统已安装语音 |
| 需要指定音色克隆、参考音频、模型侧多语种或可控音质 | llama.cpp Qwen3-TTS（[TTS 选型](tts.md)）与后续正式服务接入 |
| 非 macOS 或无系统语音 | llama.cpp 路径 |

两个能力可以同时存在：TB 按场景选择，Infer 不把系统 TTS 伪装成模型，也不在原生路径里重复 llama.cpp 的权重与生命周期管理。

### TB 使用方式

TB 在 macOS 构建中导入根包，启动时读一次 `infer.NativeCapabilities()` 决定是否对外声明 OCR 与 TTS；请求路径直接调用 `Engine.RecognizeBytes` 或 `SpeechEngine.Synthesize`，把 TB 已解码的图片字节或文本交给 Infer，不经过任何 Infer HTTP 路由。返回的文本、置信度、框、PCM/WAV 与语音信息由 TB 映射成自己的协议。

## 验证

Linux 与交叉构建：

```sh
CGO_ENABLED=0 go test ./apple . ./script/appleocr ./script/applesay
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build ./...
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go vet ./apple ./script/appleocr ./script/applesay
CGO_ENABLED=0 GOOS=darwin GOARCH=amd64 go build ./...
CGO_ENABLED=0 GOOS=darwin GOARCH=amd64 go vet ./apple ./script/appleocr ./script/applesay
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build ./apple ./script/appleocr ./script/applesay
CGO_ENABLED=0 go run ./script/check all
```

Linux 测试覆盖：OCR 与 TTS 的参数规范化与拒绝、假实现的路由、错误与 panic 透传、并发上限、取消与超时后槽位归还、语音列表排序、WAV 头与采样编码、能力上报、根包别名契约。darwin 专用测试在真实 Mac 上运行：

- [`vision_darwin_test.go`](../apple/vision_darwin_test.go)：用提交的发票图片校验文本、置信度与框范围，并验证不支持的语言被拒绝。
- [`speech_darwin_test.go`](../apple/speech_darwin_test.go)：列出系统语音；合成一句英文，校验采样率/声道数、时长、非静音比例与 WAV 头；验证未安装语音被拒绝与已过期 context 的映射。
- `script/applesay` 是同一能力的命令行入口：在 `init` 中 `runtime.LockOSThread` 把 main goroutine 固定在主线程，主线程上的合成自己服务主 run loop。`apple` 测试包经 `TestMain` 调用 `apple.Main`，`TestMainServesMainThread` 确认接线有效。

Mac 真机命令（需要 macOS 10.15+；macOS 12+ 才能验证 OCR 语言枚举）：

```sh
go test -count=1 -v -run 'TestVision|TestSpeech' ./apple
go run ./script/appleocr -capabilities
go run ./script/appleocr -image eval/fixtures/ocr-invoice-en.png
go run ./script/appleocr -image eval/fixtures/ocr-receipt-zh.png -lang zh-Hans,en-US -fast -json
go run ./script/applesay -voices
go run ./script/applesay -text "Hello from Tingly Infer. This is Apple speech synthesis." -out hello.wav
go run ./script/applesay -text-file speech.txt -lang en-US -rate 0.45 -json -out speech.wav
```

`-text-file` 的文件需小于 16 KiB（`NativeSpeechMaxTextBytes`），更长的文本由调用方切分。预期：`TestVisionFixture` 输出 `INVOICE`、`A-1024` 等文本，置信度与包围盒在 `[0,1]`；`-capabilities` 打印 `apple-vision.ocr available=true` 与 `apple-avspeech.tts available=true`；`TestSpeechSynthesizeDarwin` 与 `applesay` 生成可播放的 WAV，时长大于 0.5 秒且非静音。本仓库的 Linux 环境无法执行这些命令，**真机结果待补**。

## 限制

- 本次开发环境是 Linux，darwin 只做了交叉编译与 vet；真机识别质量、语音音色、run loop 回调的线程行为与 amd64（Intel Mac）的 `stret` 路径均未实测。
- TTS 使用系统已安装语音，音色与语言取决于用户的“系统设置 → 辅助功能 → 朗读内容”中的语音包；公开 API 不提供 Siri/个人语音。增强/高级语音需要用户预先下载。
- 只支持纯文本，不暴露 SSML、marker/逐词时间戳、音素或参考音频；长文本需调用方自行切分（单次上限 16 KiB），也不提供流式 PCM。
- `Rate`、`Pitch`、`Volume` 的零值表示默认值，因此无法请求语速 0 或音量 0；`Pitch` 限制在 0.5–2.0，超出会被拒绝。
- run loop 依赖：AVFoundation（macOS 27.3 实测）把缓冲与 delegate 事件投递到进程主线程；非主线程调用必须有 `apple.Main` 在主线程泵 run loop，否则立即报 `ErrUnavailable`。修复后的真机复验待用户在 Mac 上重跑 `task validate`。
- 观察是文本观察，不是版面行：一条观察可能覆盖整段，阅读顺序不保证；不做表格结构、字段抽取、方向校正。`image.Decode` 不读 EXIF 方向；GIF 只取首帧。
- 置信度是 Vision 的候选置信度，不等于业务准确率；关键字段仍需人工复核。
- OCR 原生调用开始后不能被中断，取消只保证调用方及时返回；大量取消会暂时占满并发槽。TTS 会调用 `stopSpeakingAtBoundary:`，但系统停止仍需短暂时间。
- 未做 App Store 打包、沙箱与签名验证；未接入 STT/CoreML。

## 参考

- [VNRecognizeTextRequest](https://developer.apple.com/documentation/vision/vnrecognizetextrequest)、[VNImageRequestHandler](https://developer.apple.com/documentation/vision/vnimagerequesthandler)、[Detecting Objects in Still Images](https://developer.apple.com/documentation/vision/detecting-objects-in-still-images)
- [AVSpeechSynthesizer](https://developer.apple.com/documentation/avfaudio/avspeechsynthesizer)、[write(_:toBufferCallback:)](https://developer.apple.com/documentation/avfaudio/avspeechsynthesizer/write(_:tobuffercallback:))、[AVAudioPCMBuffer](https://developer.apple.com/documentation/avfaudio/avaudiopcmbuffer)、[AVSpeechSynthesisVoice](https://developer.apple.com/documentation/avfaudio/avspeechsynthesisvoice)
- [`tmc/apple` 的 `speechbuffers` 示例](https://github.com/tmc/apple/tree/main/examples/avfaudio/speechbuffers)：锁定 OS 线程并泵当前 run loop 的 purego 用法（Apache-2.0）
- [purego](https://github.com/ebitengine/purego)（Apache-2.0）与 `purego/objc` 的 `NewBlock`/`RegisterClass`
- Vision 并发与 autorelease 实践：苹果示例把 `perform` 放在后台队列；社区报告无 run loop 的线程必须自建 autorelease pool，并发过高会卡住（[RawCull Vision 并发记录](https://github.com/rsyncOSX/RawCull/blob/main/Docs/visionupdate.md)）
- [Apple 论坛 DTS 回复：`writeUtterance` 完成后由 delegate 通知](https://developer.apple.com/forums/thread/682063)、[lispnik/objc 的 AVSpeech 示例：阻塞等待收不到回调，必须泵 run loop](https://github.com/lispnik/objc/blob/master/sources/av-speech-example.lisp)
- [iOS 17 起零帧缓冲不再出现](https://stackoverflow.com/questions/75122811/avspeechsynthesizer-writeutterancetobuffercallback-not-raising-the-callback-on-i)
- [SFSpeechRecognizer 授权](https://developer.apple.com/documentation/speech/sfspeechrecognizer)（暂缓项）
