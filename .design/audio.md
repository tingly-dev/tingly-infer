# 语音转文字（Whisper）

## 结论

语音输入已有 mtmd 音频理解（LFM2-Audio，模型"听懂"音频后回答），但缺少把语音转成文字的路径。经典本地模型是 OpenAI Whisper，C/C++ 引擎为 whisper.cpp（ggml）。本主题接入 whisper.cpp，方式与 `llama`、`sdcpp` 一致：

- 新增公共 [`whisper`](../whisper/doc.go) 包，用 purego 动态加载 `libwhisper`，保持 `CGO_ENABLED=0`。绑定覆盖库/上下文生命周期、模型信息、`whisper_full` 整段转写、语言识别、分段文本和时间戳、原生计时。
- 固定 whisper.cpp `b5907`（`whisper_version()` 报告 `1.9.6`），结构体布局按同一提交的公开头文件逐字段核对（[params_test.go](../whisper/params_test.go)）。
- 模型是 legacy ggml `.bin`（whisper.cpp 同时支持 GGUF 转换），由[模型目录](../catalog/models.yaml)固定仓库提交、字节数和 SHA-256：`whisper-base`、`whisper-small`、`whisper-large-v3-turbo`（Q5_0）。权重许可为 MIT。
- 运行库由 `script/whisper` 安装到 `lib/whisper/b5907/<平台>/`，只含共享库、ggml 后端与 upstream LICENSE；Linux amd64/arm64 与 Windows amd64 有预编译包，macOS 见 [LLAMA.md](../LLAMA.md#whispercpp-语音转文字运行库)。
- 第一阶段提供独立 CLI（`task whisper:transcribe`，别名 `task whisper`）：WAV/MP3 解码复用 [`internal/media`](../internal/media/media.go)，重采样到 16 kHz 单声道 float32，输出分段、纯文本或 JSON。**不接入** Manager、服务配置或 HTTP 端点。

## 备选方案

| 方案 | 取舍 |
|---|---|
| ONNX Runtime / sherpa-onnx | 用户明确要求不是"换成 ONNX"；会引入第二套运行时与图/算子资产，且没有现成的自持 purego 绑定 |
| 调用 `whisper-cli` 子进程 | 免 CGO 且实现简单，但失去库级生命周期、错误类型与将来的流式/取消；需要解析文本输出 |
| Python faster-whisper / transformers | 运行时禁止 Python |
| 纯 Go 实现 Whisper | 编码器与解码循环规模大，没有成熟、许可兼容的实现；违背"计算交给成熟引擎"的边界 |
| 新写 C 封装库（shim） | 需要在安装时依赖 C 工具链或额外分发二进制；purego 对 arm64/Windows 已能按引用传大结构体，只有 amd64 System V 需要处理 |

选择 whisper.cpp 的理由：与 llama.cpp 同属 ggml 生态，已有动态库分发、进程内 ggml 守卫和 no-CGO 绑定的经验；模型供给与 catalog/hfcache 模式一致；CPU 即可用，不需要 GPU 才能"接入即用"。

## ABI 与移植

whisper.cpp 的转写入口是 `int whisper_full(ctx, struct whisper_full_params params, const float *samples, int n)`，参数结构体 304 字节。purego 在 amd64 System V 上按栈槽传递大结构体，受 `maxArgs` 限制（26 个栈槽，208 字节），注册该符号会直接报 `too many stack arguments`。arm64（AAPCS64）与 Windows 对超过 16 字节的聚合类型按引用传递，purego 的现有路径可用。

因此：

- `whisper/full_sysv_amd64.s` 提供 amd64 Linux/macOS 的跳板：经 `runtime.cgocall` 进入系统栈（与 purego 相同），按 SysV 把 304 字节结构体放到调用栈上，寄存器传 `ctx`、`samples`、`n`，调用后把返回值写回参数块。`fullCall` 的偏移由 `params_test.go` 固定。其他平台仍走 purego。
- 其余符号（含 `whisper_context_default_params_by_ref`、`whisper_full_default_params_by_ref`）直接绑定；默认参数以指针返回，复制后立即用 `whisper_free_params` / `whisper_free_context_params` 释放。
- `whisper_full_params` 中指向字符串的字段以 `uintptr` 保存，C 字符串由调用方在原生调用期间用 `runtime.KeepAlive` 保活，避免把 Go 指针藏在 C 结构体里。
- 动态后端：release 的 `libggml` 按需加载 `libggml-cpu-*`，而 `ggml_backend_load_all` 只搜索可执行文件目录、工作目录和 `GGML_BACKEND_PATH`。`Load` 像 `sdcpp` 一样从 libwhisper 的依赖里解析 `ggml_backend_load_all_from_path` 并用库目录注册后端；Windows 从同目录的 `ggml.dll` 取符号。
- ggml 共存：whisper.cpp 自带一份 ggml，与 llama.cpp、stable-diffusion.cpp 的构建不同。`Load` 接入 [`ggml.Guard`](../ggml/ggml.go)，同一进程拒绝混载不同构建；将来若要在服务内并行使用，必须把转写放进独立进程（第二阶段 worker），而不是共享地址空间。
- 版本自检：`whisper_version()` 必须等于 `1.9.6`；结构体镜像与固定头文件绑定，换版本须重新核对布局。

## 模型供给

- catalog 新增 `hardware: speech` 类别，与 `audio`（mtmd 音频理解）区分：`speech` 只做转写，不能写进聊天 `service.yaml`。
- `tingly-infer setup --model whisper-small` 只下载并校验固定权重；它跳过 llama.cpp 安装、不写服务配置、不运行 `plan`，改为打印 `task whisper:transcribe MODEL=whisper-small AUDIO=...`。
- 运行库路径默认为 `lib/whisper/b5907/<系统>-<架构>-cpu/`；`-lib`/`WHISPER_LIB` 可指向任意已构建目录（例如 macOS 的 CMake 输出）。模型路径也可传 `-model`/`WHISPER_MODEL` 或已安装的 catalog 短名。
- 安装器复用 [`installpack`](../internal/installpack/installpack.go)：归档按大小与 SHA-256 校验并缓存，解压时保留符号链接链（libwhisper.so → .so.1 → .so.1.9.6），安装目录写入 `.sha256.json` 收据；损坏目录先改名备份再原子替换，`WHISPER_NO_REPAIR=1` 可关闭修复。

## 实测 2026-12-21

环境：Linux amd64 共享主机（80 逻辑核，负载波动），CPU 后端，whisper.cpp b5907 Ubuntu x64 包，`ggml-small.bin`（487,601,967 B），仓库内 `benchmark/media/audio-quick-brown-fox.wav`（16 kHz 单声道 PCM16，2.965 s）。

```sh
task whisper:fetch
task whisper:transcribe MODEL=whisper-small AUDIO=benchmark/media/audio-quick-brown-fox.wav WHISPER_LANG=en TIMING=1
```

| 项目 | 数值 |
|---|---|
| 转写 | `The quick brown fox jumps over the lazy dog.`（1 段，0.00–2.96 s） |
| 墙钟 | 约 7.3 s（4 线程，库默认） |
| 原生计时 | encode 约 6.45 s，decode 约 14 ms，sample 约 11 ms，batch 约 20 ms |
| 峰值 RSS | 约 727 MiB |
| 自动语言检测 | 额外做一次编码，墙钟约 13.0 s；已知语言时不会发生 |
| 确定性 | 贪心解码两次运行输出和分段完全一致（`go test ./whisper` 实测） |

开销主要是一次编码；3 秒音频仍按 whisper 的 30 秒窗口编码。decode 很短。`-lang` 指定语言可跳过检测，约为自动检测的一半耗时。主机为共享且负载有波动，以上数字只作量级参考，不是吞吐基准。

## 限制

- 只发布 Linux amd64/arm64 与 Windows amd64 的 CPU 预编译库；CUDA/Metal/Vulkan 需要与 b5907 匹配的自建库，未实测。
- macOS 上游只发布静态 XCFramework；按 [LLAMA.md](../LLAMA.md#whispercpp-语音转文字运行库) 用 CMake 构建共享库，未在真机验证。
- 第一阶段没有服务集成：无准入、加载/卸载、指标、隔离 worker，也没有 OpenAI 兼容的 `/v1/audio/transcriptions`。转写 API 允许调用方自行构建服务，但 Infer 尚未托管。
- 输入只支持 WAV 与 MP3（复用 `internal/media`）；AAC/FLAC/Ogg 明确拒绝。库按 16 kHz 单声道 float32 工作，CLI 负责下混与线性重采样。单次 CLI 调用上限 30 分钟（16 kHz 下 2880 万采样；MP3 源允许 48 kHz，解码上限为 3 倍），超过时明确报错而不是静默截断；请求路径的 `internal/media` 默认上限不变。
- 未暴露 VAD、说话人分离、词级时间戳（参数里可以打开 token 时间戳，但结果暂不导出）或流式增量结果。
- 没有质量评测套件或基线；`go test ./whisper` 的真实用例校验同一句夹具。

## 验证

```sh
CGO_ENABLED=0 go test ./whisper ./script/whisper ./script/transcribe ./catalog ./cmd/tingly-infer
CGO_ENABLED=0 go run ./script/check changed

# 真实转写（需要已安装运行库与模型）
task whisper:fetch
tingly-infer setup --model whisper-small
task whisper:transcribe MODEL=whisper-small AUDIO=benchmark/media/audio-quick-brown-fox.wav WHISPER_LANG=en TIMING=1
```

`go test ./whisper` 在无环境变量时跳过真实用例；设置 `WHISPER_LIB`（库目录或文件）和 `WHISPER_MODEL`（ggml 文件）后执行加载、模型信息、转写、确定性与计时断言。安装器的单元测试覆盖归档摘要、tar.gz/zip 提取、符号链接校验、离线复用与损坏修复，不联网。
