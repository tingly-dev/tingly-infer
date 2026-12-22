# macOS 原生能力接入

2026-12-22 · 首个能力为 Apple Vision 文字识别，公共包 [`apple`](../apple/doc.go)，根包别名见 [native.go](../native.go)。

## 结论

macOS 自带一批不依赖模型权重、不依赖下载的推理能力，适合在 Apple Silicon 上做低延迟的文档与语音预处理。本主题把它们作为**宿主原生能力**接入 Go：

- 新增公共包 `apple`，用 purego 打开 Foundation、CoreGraphics 与 Vision，经 Objective-C 运行时调用公开 API，`CGO_ENABLED=0` 不变。
- 第一项也是本轮唯一实现的能力是 OCR：`VNRecognizeTextRequest`（`apple-vision.ocr`）。输入 Go `image.Image` 或 PNG/JPEG/GIF 字节，输出逐条观察的文本、置信度与归一化包围盒。
- 能力通过 `apple.Capabilities()` / `infer.NativeCapabilities()` 上报，不新增 HTTP 端点。TB 负责对外协议，直接调用 `infer.NewNativeOCR` 即可。
- 原生路径不替代现有 Qwen2.5-VL OCR 路径：前者无权重、毫秒级、只给文本与框；后者能理解文档语义。两条路径按场景选择，见[与 VLM OCR 的分工](#与-vlm-ocr-的分工)。

## 背景与约束

用户要求：macOS 的原生方案要能接入，但**不额外做 API**（对外 API 由 TB 提供），需要的是 Go 侧可调用的接入能力。仓库约束：

- 独立模块保持 `CGO_ENABLED=0` 可构建；原生库一律经 purego 动态加载。
- TB 通过根包 `infer` 做进程内调用；Infer 不新增 HTTP 端点，也不引入 Python 或 ONNX。
- 新能力要与现有能力/错误约定一致，并在不可用时明确上报而不是静默降级。

## 可行性：从 Go 调 Apple 框架

### 调用路径

| 环节 | 做法 |
|---|---|
| 加载框架 | `purego.Dlopen` 打开 `/System/Library/Frameworks/{Foundation,CoreFoundation,CoreGraphics,Vision}.framework/...`，符号用 `purego.Dlsym` 从 `RTLD_DEFAULT` 解析 |
| 消息发送 | [`purego/objc`](https://pkg.go.dev/github.com/ebitengine/purego/objc) 注册 `objc_msgSend`，按选择子收发；`objc.GetClass` / `objc.RegisterName` 取类与 SEL |
| 字符串/数组 | `NSString stringWithUTF8String:` 建标签，`NSMutableArray`/`NSArray` 传语言与请求；结果经 `UTF8String` 复制回 Go，**不保留** Objective-C 对象 |
| 图像 | Go 像素转 `image.RGBA`（已是预乘 alpha），经 `CFDataCreate` + `CGDataProviderCreateWithCFData` + `CGImageCreate` 建 `CGImage` |
| 返回值 ABI | `CGRect` 是四个 `double` 的 HFA：arm64 按 v0–v3 返回，amd64 超过两个 eightbyte 走 `objc_msgSend_stret`；`minimumTextHeight` 是 C `float` 而非 `CGFloat`，按 `float32` 传；`confidence` 也是 `float` |
| 线程 | `performRequests:error:` 同步执行、不需要 run loop。每次调用 `runtime.LockOSThread` 并配一个 `objc_autoreleasePoolPush/Pop`，否则无 run loop 的线程不会自动回收对象 |
| 并发 | Vision 的 `perform` 会阻塞调用线程，内部还需要可用的线程；苹果示例与社区实践都把并发压在个位数。`Engine` 默认限制 2 个并发，可由 `Options.Concurrency` 调整（上限 16） |
| 取消 | 原生调用本身没有取消钩子；`Engine.Recognize` 在 `context` 取消时立即返回，已开始的原生调用在后台跑完才归还并发槽，避免取消后超发 |

### 平台、许可与分发

- Vision 文字识别自 macOS 10.15 起提供；arm64 与 amd64 都可用。`supportedRecognitionLanguagesAndReturnError:` 自 macOS 12 起可枚举当前识别级别支持的语言，更早的系统只能按传入标签执行。
- Foundation、CoreGraphics、Vision 随 macOS 提供，本仓库**不分发**这些二进制，因此无需在第三方许可中列出，也不存在再分发条款。调用全部是公开 API；私有 API 会违反 Apple 开发者协议，本实现未使用。
- 静态图片 OCR 不需要 entitlement、不需要 `NSCameraUsageDescription` 或 TCC 授权；App Store 与沙箱应用都可直接使用。语音识别（SFSpeechRecognizer）不同，见候选表。
- 运行期用 `dlopen` 打开系统框架不改变二进制的链接方式；发行归档仍只含 Go 程序，不需要签名框架。

### 候选能力对比

| 能力 | 框架/API | 离线可用 | 权限/成本 | 结论 |
|---|---|---|---|---|
| OCR | Vision `VNRecognizeTextRequest` | 是，系统内置识别器 | 无权限；需处理 pragma 线程与 autorelease；多语言按 revision | **本次实现**。无权重、毫秒级、英文/中文/表格都能读，收益最高 |
| TTS | AVFoundation `AVSpeechSynthesizer` | 是，使用系统已安装语音 | 无权限；`write:toBufferCallback:` 需要 run loop，回调 PCM 缓冲管理更复杂 | 次选。适合朗读 OCR 结果，建议独立主题，先验证 run loop 与语音包可用性 |
| STT | Speech `SFSpeechRecognizer` | 部分语言需联网；`requiresOnDeviceRecognition` 可强制本地 | 需要 `NSSpeechRecognitionUsageDescription` 与 TCC 用户授权；无头守护进程无法弹窗 | 暂缓。网关进程拿不到稳定授权，且与已有 whisper.cpp 路径重叠 |
| 句向量 | NaturalLanguage `NLEmbedding` | 依赖按语言下载的系统资产 | 维度小、语义弱，不能替代 BERT 类嵌入 | 不做。现有 bge-small 路径质量更高 |
| 翻译 | Translation framework | 需下载语言包 | 程序化 API 以 Swift `TranslationSession`（`@MainActor`）为主，ObjC 桥接成本高 | 不做。TB 可优先调用外部或模型路径 |
| 通用模型 | CoreML `MLModel` | 是 | 需要 `.mlmodelc` 编译链（Xcode 工具）与 MLMultiArray 桥接，模型供给与许可需逐一手工维护 | 延后。等有明确的 CoreML 模型供给与契约再做 |

结论：先做 OCR，一次把 ObjC/CGImage/能力上报/取消/并发骨架搭好；TTS 是第二个值得做的能力，其余不进入本轮。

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
```

- `Result.Lines` 保持 Vision 的观察顺序；`Result.Text()` 以换行连接。`Box` 是 Vision 的归一化坐标：左下原点，宽高为图像比例。
- `Options` 在 `New` 时规范化并校验：级别、`MinimumTextHeight ∈ [0,1]`（含 NaN）、并发 0–16、语言去空白/去重/UTF-8 校验。macOS 12+ 还会用当前识别级别的支持列表校验语言并换成框架的规范拼写；不支持的标签返回 `ErrNativeInvalidParam` 并列出支持项，避免框架静默输出错误文字。
- `NewWithRecognizer` 暴露 `Recognizer` 接口，Linux 测试与 TB 单测可注入假实现；路由、参数校验、并发与取消逻辑都由 `Engine` 承担。

### 能力上报与降级

`apple.Capabilities()` 在 macOS 上探测框架与类是否可用，返回：

```json
[{"name":"apple-vision.ocr","available":true,"detail":"Apple Vision VNRecognizeTextRequest"}]
```

非 macOS 返回同名条目，`available=false`，`detail="requires macOS"`；macOS 上框架缺失时 `detail` 带缺失项。`infer.NativeCapabilities()` 是同一份数据的根包入口，TB 只依赖根包即可。

原生 OCR 不是“模型”：没有权重、没有 checkpoint、没有生命周期与 KV，因此**不**注册为 `ModelConfig` 的一种，也不进入 Manager 的准入/LRU。它是进程级能力，由调用方持有 Engine。这样避免把无权重的系统和 `Path` 模型混在同一张表里。

### 与 VLM OCR 的分工

| 场景 | 选择 |
|---|---|
| 干净截图、票据字段、需要毫秒级与坐标 | `apple-vision.ocr` |
| 需要理解版面语义、表格结构、问答式抽取，或非 macOS | GLM-OCR / Qwen3-VL-2B / Qwen2.5-VL（`task ocr`，[OCR 入口](models.md#ocr-入口glm-ocr--qwen3-vl--qwen25-vl)） |
| 两者都要 | Vision 先出文本与框，VLM 只在低置信或结构化需求时介入 |

### TB 使用方式

TB 在 macOS 构建中导入根包，启动时读一次 `infer.NativeCapabilities()` 决定是否对外声明 OCR；请求路径直接调用 `Engine.RecognizeBytes`，把 TB 已解码的图片字节交给 Infer，不经过任何 Infer HTTP 路由。返回的文本、置信度与框由 TB 映射成自己的协议。

## 验证

Linux 与交叉构建：

```sh
CGO_ENABLED=0 go test ./apple . ./script/appleocr
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build ./...
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go vet ./apple ./script/appleocr
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build ./apple ./script/appleocr
CGO_ENABLED=0 go run ./script/check all
```

Linux 测试覆盖：参数规范化与拒绝、假 recognizer 的路由、错误透传、并发上限、取消后槽位归还、图像解码与大小上限、能力上报、根包别名契约。darwin 专用测试 [`vision_darwin_test.go`](../apple/vision_darwin_test.go) 在真实 Mac 上用提交的发票图片校验文本、置信度与框范围，并验证不支持的语言被拒绝；非 macOS 构建不包含该文件。

Mac 真机命令（需要 macOS 12+ 以验证语言校验，10.15+ 可识别）：

```sh
go test -count=1 -v -run 'TestVision' ./apple
go run ./script/appleocr -capabilities
go run ./script/appleocr -image eval/fixtures/ocr-invoice-en.png
go run ./script/appleocr -image eval/fixtures/ocr-receipt-zh.png -lang zh-Hans,en-US -fast -json
```

预期：`TestVisionFixture` 输出 `INVOICE`、`A-1024` 等文本，置信度与包围盒在 `[0,1]`；`-capabilities` 打印 `apple-vision.ocr available=true`。本仓库的 Linux 环境无法执行这些命令，**真机结果待补**。

## 限制

- 本次开发环境是 Linux，darwin 只做了交叉编译与 vet；真机识别质量、框架版本差异与 amd64（Intel Mac）的 `stret` 路径均未实测。
- 观察是文本观察，不是版面行：一条观察可能覆盖整段，阅读顺序不保证；不做表格结构、字段抽取、方向校正。
- `image.Decode` 不读 EXIF 方向；竖拍 JPEG 需要调用方先旋转。GIF 只取首帧的通用解码结果。
- 置信度是 Vision 的候选置信度，不等于业务准确率；关键字段仍需人工复核。
- 原生调用开始后不能被中断，取消只保证调用方及时返回；大量取消会暂时占满并发槽。
- 未做 App Store 打包、沙箱与签名验证；未接入 TTS/STT/CoreML。

## 参考

- [VNRecognizeTextRequest](https://developer.apple.com/documentation/vision/vnrecognizetextrequest)、[VNImageRequestHandler](https://developer.apple.com/documentation/vision/vnimagerequesthandler)、[Detecting Objects in Still Images](https://developer.apple.com/documentation/vision/detecting-objects-in-still-images)
- [purego](https://github.com/ebitengine/purego)（Apache-2.0）与 `purego/objc`
- Vision 并发与 autorelease 实践：苹果示例把 `perform` 放在后台队列；社区报告无 run loop 的线程必须自建 autorelease pool，并发过高会卡住（[RawCull Vision 并发记录](https://github.com/rsyncOSX/RawCull/blob/main/Docs/visionupdate.md)）
- [SFSpeechRecognizer 授权](https://developer.apple.com/documentation/speech/sfspeechrecognizer)（暂缓项）
