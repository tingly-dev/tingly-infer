# 音乐生成：ACE-Step 1.5 与 audio.cpp

2026-12-21 的调研，回答“音乐生成是否有不依赖 Python、不依赖 CGO、许可可用的本地引擎”。结论是：**有，但需要引入一个新引擎**。llama.cpp b13368 已经能生成音乐（YuE2、MiniMax Music 3），但这两个模型的权重许可都不适合作为默认能力；许可最干净的 ACE-Step 1.5（MIT）只有 audio.cpp 有 no-Python 的 GGUF 运行时。因此本域建议 **先出设计、暂不写引擎代码**；如果要马上可用，走 TB 外部 provider；如果要内生能力，按 audio.cpp + ACE-Step 1.5 立项。

约束沿用[纯 Go 路径的定位](execution.md#纯-go-路径的定位)、[TTS 的结论](tts.md#结论)：部署 `CGO_ENABLED=0`、不使用 Python、不引入 ONNX；计算交给成熟引擎；模型转换可以在离线阶段用 Python。

## 结论

| 方案 | 结论 | 运行时 | 许可 | 代价 |
|---|---|---|---|---|
| **audio.cpp + ACE-Step 1.5** | **推荐的内生路径** | C ABI、预编译 CPU/CUDA/Vulkan/Metal 共享库 | audio.cpp Apache-2.0；ACE-Step 1.5 权重 MIT | 新引擎绑定、模型包管理、worker 隔离；约 1–2 周；CPU 可能慢，建议 GPU |
| llama.cpp + YuE2 / MiniMax Music 3 | 能力已存在，但不做默认 | llama.cpp b13368 `libmtmd` | YuE2 CC-BY-NC-4.0；MiniMax Music 3 社区许可（UI 署名、2000 万美元收入门槛、安全措施） | 绑定已可复用；但权重许可限制商业默认；需自行转换 GGUF |
| TB 外部 Python（ACE-Step、MLX、ComfyUI） | 临时可用 | Python / PyTorch / MLX | 取决于模型 | 不满足“无 Python 运行时”，但不动 Infer 引擎；TB 已支持自定义端点 |
| MLX 音频图 | 暂不做 | Go mlx + mlx-c 需要新图 | — | 音频 codec/DiT/STFT 等算子与新架构，工作量大 |
| ONNX | 不做 | — | — | 用户已明确排除 |

**一句话**：TTS 已经能在现有 llama.cpp 引擎上落地；音乐生成没有同等低成本的路径。ACE-Step 1.5 是目前许可与运行时最匹配的经典模型，但它需要 audio.cpp 这个第二套 GGML 音频引擎。

## 上游事实

核对日期 2026-12-21。上游支持、构建成功与本机实测分开记录。

### llama.cpp b13368 的音乐生成

- [事实] `docs/multimodal/tts.md` 把 **YuE2** 和 **MiniMax Music 3** 列为 `libmtmd` 的音频生成模型；`mtmd_gen_audio_type` 中分别是 `YUE2` 与 `MINIMAX_MUSIC3`。两者都通过 `llama-tts` 工具从文本/歌词生成歌曲。
- [事实] YuE2：`m-a-p/YuE2-3B`，3.63B 参数，BF16 约 7.26 GB，另有 `YuE2-Vae` 0.53 GB；权重许可 **CC-BY-NC-4.0**，RS-FTW 变体为 CC-BY-NC-SA-4.0。llama.cpp 文档要求单独下载 VAE 到 `vae/` 子目录再转换。音频 48 kHz 立体声，最长约 6 分钟；流式按 30 秒分块，块之间可能可听。
- [事实] MiniMax Music 3：`MiniMaxAI/MiniMax-Music3`，F32 参数 2.43B，仓库文件合计约 9.73 GB；社区许可要求在产品 UI 显著展示 “MiniMax-Music3”，年收入超过 2000 万美元需书面授权，并对生成服务提出安全措施与机器生成披露。llama.cpp 文档给出 44.1 kHz 立体声、最长 6 分钟、CFG 1.5、30 步 flow matching 等参数。
- [限制] 两者在 ggml-org 上没有预转换的 llama.cpp 格式 GGUF（ggml-org 只有 Qwen3-TTS/Kokoro/LFM2-Audio）。需要用户用 `convert_hf_to_gguf.py` 离线转换；社区仓库（如 `audio-cpp`、`Serveurperso`）的多文件包是 audio.cpp 的布局，不是 llama.cpp 的单文件 + mmproj。
- [限制] 生成的音频只有 WAV/PCM 输出；没有音乐编辑、继续生成、分轨等能力。许可与体积使它们不适合作为默认目录条目。

### audio.cpp

- [事实] [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp) 是 Apache-2.0 的 GGML 音频引擎，C ABI（major 0、minor 7），预编译 `libaudiocpp` 归档覆盖 Linux/Windows/macOS 的 CPU、CUDA、Vulkan、Metal。详见 [TTS 的 audio.cpp 事实](tts.md#audiocpp)。
- [事实] 支持的音乐家族：`ace_step`（ACE-Step 1.5，music/edit）、`ace_music`（ACE Music V1 Flash）、`minimax_music3`、`yue2`、`magenta_realtime_2/3`。模型包是 `audio-cpp/audio.cpp-gguf` 上的多文件目录，带 `config.json`、组件 GGUF、tokenizer 与 sidecar。
- [事实] `ace_step` 的任务包括 text2music、cover、repaint、continuation、stem extraction、vocal-to-BGM 等；ACE-Step 1.5 权重在 [ACE-Music/Ace-Step1.5](https://huggingface.co/ACE-Music/Ace-Step1.5) 下为 **MIT**，`audio.cpp` 的[模型许可表](https://github.com/0xShug0/audio.cpp/blob/main/docs/model_licenses.md)也标为 “Yes”（允许商业使用）。
- [事实] ACE-Step 1.5 的 GGUF 包（`audio-cpp/audio.cpp-gguf`）：`ACE-Step1.5-GGUF/base/ace-step-1.5-base-bf16.gguf` 10.1 GB、`…-q8_0.gguf` 6.19 GB；turbo 同名文件大小相同。XL 变体约 20 GB（`CaptainArni/audio.cpp-gguf`）。官方仓库 `ACE-Music/acestep-v15-base` 是 2.39B BF16（4.79 GB），`acestep-v15-xl-turbo` 是 4.99B F32（19.95 GB）。
- [事实] ACE Music V1 Flash 的 GGUF：Q4_0 4.89 GB、Q8_0 6.77 GB、F16 10.3 GB；许可为 ACE Music v1 Flash Community License（**Conditional**：需要可见署名，收入与音乐生成服务条件）。
- [事实] Magenta RealTime 3 的 GGUF：Q8_0 3.59 GB、F16 5.72 GB；权重 CC-BY-4.0（允许商业使用，需署名）。它是实时音乐/音效模型，不是完整的歌曲生成，但可作为轻量替代。
- [限制] audio.cpp 自带一份 ggml。与 llama.cpp/sd.cpp 进程内共存会触发本仓库的 [ggml 构建检查](image.md#进程内共存)；默认应放进 worker，或只在同一 ggml 构建时进程内运行。
- [限制] 项目年轻（2026-06 创建，v0.9.8 于 2026-12 发布），C ABI 仍在增加；模型包格式与家族选择绑定到它的 `model_specs`。需要像 sd.cpp 一样固定发行版、文件摘要和真实库测试。
- [限制] 文档中的性能数据主要来自 CUDA（RTX 5090）；CPU 的音乐生成实时率没有权威数字。ACE-Step 在 CPU 上很可能远慢于实时，正式能力应以 GPU 或 worker 为目标。

### 其他候选

| 模型 | 规模/文件 | 许可 | 运行时 | no-Python 本地路径 | 结论 |
|---|---|---|---|---|---|
| **ACE-Step 1.5** | 2.39B base（BF16 4.79 GB；Q8 GGUF 6.19 GB）；XL 4.99B（约 20 GB） | **MIT** | PyTorch diffusers、MLX（Python）、audio.cpp GGUF | **audio.cpp** | **推荐** |
| MusicGen small/medium/large | 0.59B / 1.5B / 3.3B；small 权重约 2.36 GB | CC-BY-NC-4.0 | PyTorch audiocraft、MLX Python 端口 | 无 | 非商业；不做默认 |
| Stable Audio Open 1.0 | 1.21B；总文件约 4.85 GB | Stability AI Community License（年收入 <100 万美元可商用，需注册/署名） | PyTorch diffusers、MLX Python | audio.cpp 支持 Stable Audio 3，不是 1.0 | 条件许可；非首选 |
| Riffusion v1 | SD1.5 谱图路线 | CreativeML OpenRAIL-M（带使用限制） | 旧 PyTorch | 无 | 过时；不接入 |
| YuE2-3B | 3.63B + VAE 0.53 GB | CC-BY-NC-4.0 | llama.cpp b13368、audio.cpp、PyTorch | llama.cpp/audio.cpp | 非商业；仅实验 |
| MiniMax Music 3 | F32 2.43B，文件 9.73 GB | MiniMax 社区许可（条件） | llama.cpp b13368、audio.cpp、MLX Python | llama.cpp/audio.cpp | 条件许可；不做默认 |
| ACE Music V1 Flash | Q8 GGUF 6.77 GB | ACE Music 社区许可（条件） | audio.cpp、MLX Python | audio.cpp | 条件许可；备选 |
| Magenta RealTime 3 | Q8 GGUF 3.59 GB | CC-BY-4.0 | audio.cpp、MLX Python | audio.cpp | 轻量备选；非歌曲生成 |

### 本仓库现状

- [图像生成](image.md)已经用 purego 加载 sd.cpp 的不透明 C API，并完成模型组合摘要、生命周期、预算、隔离与 HTTP 端点。audio.cpp 的接入可以复用这套模式。
- [故障隔离](isolation.md)已有受监管子进程；音频引擎的崩溃、卡死与卸载可以复用。
- [模型目录](setup.md#模型目录)与 `hfcache`/`modelfetch` 可以承载多文件包；需要新增 `audio.cpp` 的包布局解析和组合摘要。
- 没有音乐生成的 Go 代码；本线程未引入 audio.cpp。

## 决策

**推荐**

1. **默认不做音乐生成本地能力**。原因是：唯一许可最干净的 ACE-Step 1.5 需要新引擎；llama.cpp 已有的音乐模型许可不适合默认分发；CPU 性能未验证。
2. **如果要现在可用**：由 TB 把请求路由到外部 provider（ACE-Step 官方 PyTorch、MLX 或 ComfyUI）。这不改 Infer 的 `CGO_ENABLED=0` 约束，但明确是网关层的临时方案，记录在 TB 的设计里。
3. **如果要做内生能力**：立项 **audio.cpp + ACE-Step 1.5（MIT）**。这是唯一同时满足“经典模型、许可可用、无 Python 运行时、预编译库”的组合。先做 worker 隔离版本，避免 ggml 共存问题；CPU 先验证可行性与实时率，再决定是否要求 GPU。

**不推荐**

- 把 YuE2 或 MiniMax Music 3 作为默认能力：权重非商业/条件许可，且需要用户自行转换。
- 在 Go 里逐架构实现 DiT/VAE/codec：与“不做逐架构引擎工作”的原则冲突。
- 通过 `mlx` 现有 Go 图跑音乐：缺少音频算子与模型图，工作量大于 audio.cpp 绑定。

## 接入设计（audio.cpp 方案）

### 绑定

- 新增 `audiocpp` 包，用 purego 的 `Dlopen`/`RegisterLibFunc` 绑定 `include/audiocpp.h` 的不透明 C ABI：`audiocpp_registry_create`、`audiocpp_model_load`、`audiocpp_session_create`、`audiocpp_request_create/set_text/set_option/set_audio`、`audiocpp_session_run`、`audiocpp_result_*`、`audiocpp_*_free`、日志/错误/版本查询。
- 不复制 C 结构体布局：`audiocpp_model_config`、`audiocpp_backend_config` 是少数需要布局的 by-value/指针结构；用 `gcc` 对固定头文件实测，写布局自检。
- 加载时检查 `audiocpp_abi_version()` 的 major 与 minor；缺失符号或版本不符直接拒绝。
- 固定发行版（如 v0.9.8）与每个 `lib-*` 归档的大小/SHA-256；安装器把 `libs/`、`include/audiocpp.h`、许可证与动态后端插件放在专用目录。`ggml_backend_load_all_from_path` 由引擎自己完成或按上游文档调用。

### 模型包与身份

- 模型由多个文件组成：`model_spec` 声明家族、配置、组件 GGUF、可选 LoRA。身份按角色与顺序计算组合摘要（类似 `ImageModel`），文件名不提供可信身份。
- 目录条目固定仓库、提交、每个文件的字节数与 SHA-256；ACE-Step 1.5 的许可为 MIT，可在 notices 中声明。YuE2/MiniMax/ACE Music 只作为 opt-in，不进入默认目录。
- 模型包布局由 `audio.cpp` 的 `model_specs` 决定；Infer 只读固定清单，不实现第二套下载/转换逻辑。转换在离线阶段完成。

### 生命周期与预算

- 实例 = registry + model + session（task=`gen`，mode=`offline`）。默认 `Parallel=1`，一次一个请求；并发用副本。
- 冷启动加载组件；空闲卸载与 LRU 复用现有 Manager。`audiocpp_session_create` 与 `session_run` 的耗时计入 `LoadTimeout`/`HangTimeout`。
- 预算：组件文件大小 + 工作区；GPU 时按设备预留。CPU 时按主机内存。ACE-Step Q8 约 6.2 GB 权重，工作区另计；16 GB 机器可尝试，32 GB 更稳。
- 隔离：默认 worker。原因：自带 ggml 与 llama.cpp/sd.cpp 冲突；原生崩溃可能带走宿主；卸载时子进程能确定地归还显存/内存。
- 取消：`audiocpp` 没有显式取消接口；取消只能放弃等待，worker 看门狗超时杀进程。首期在 API 文档中明确。

### API 与协议

```go
type MusicRequest struct {
    Prompt      string  // 风格/描述
    Lyrics      string  // 可选
    Duration    float64 // 秒；0 = 模型决定
    Seed        *int64
    Format      string  // "wav"
    Identity    Identity
    OnProgress  func(MusicProgress)
}
type MusicResult struct {
    Audio      []byte
    SampleRate int
    Channels   int
    Duration   time.Duration
    Seed       int64
    Usage      MusicUsage
}
func (r *Runtime) GenerateMusic(ctx context.Context, req MusicRequest) (MusicResult, error)
```

- HTTP：开发端点 `POST /v1/audio/music` 或 OpenAI 风格的扩展；首期只返回 `audio/wav`。流式音乐（按窗口返回）先不做。
- TB：由 TB 决定对外协议；Infer 只提供原生 API 与独立开发端点。
- 计量：音频秒数、生成耗时、实时率、组件加载耗时；不把歌词/提示放进标签。

### 工作量

| 项 | 估计 |
|---|---|
| purego 绑定 + 假库测试 + 布局自检 | 3–5 天 |
| 安装器/模型包/组合摘要/目录 | 2–4 天 |
| Manager/Runtime + worker 隔离 + 预算 | 3–5 天 |
| HTTP + TB 映射 + 测试 | 1–2 天 |
| 真实 ACE-Step CPU/GPU 验收、实时率与质量 | 2–4 天 |

总计约 2 周（单人、熟悉仓库的前提下）。风险主要在 audio.cpp 的 API 稳定性、CPU 实时率、模型包布局变化与 ggml 共存。

## 风险

- **许可**：ACE-Step 1.5 MIT 是核心优势；YuE2/MiniMax/ACE Music/Stable Audio 都有非商业或条件条款。默认目录只能放 MIT/Apache-2.0 且已核对权重的模型。
- **引擎年轻**：audio.cpp 2026-06 创建，C ABI 仍在小版本增加；固定版本与摘要、真实库测试、升级检查是必须的。
- **性能**：音乐扩散/flow matching 在 CPU 上可能远慢于实时；没有本机实测。正式能力应以 GPU 或至少 16 核 CPU 为目标，并在文档中明确实时率。
- **质量**：ACE-Step 1.5 的生成质量、歌词对齐、长曲稳定性需要试听/评测；不能只以“能生成 WAV”作为验收。
- **共存**：audio.cpp 自带 ggml；worker 隔离是默认，进程内只在同一构建时允许。
- **维护面**：新增第二个音频引擎后，TTS 是否迁移过去要重新评估；如果只是音乐一个域，收益/维护比需要用户确认。

## 验证方法

- 绑定：假库覆盖版本、缺失符号、选项映射、错误字符串、结果拷贝、释放顺序（子句柄先释放仍可用）、批量/流式拒绝路径。
- 模型：固定 ACE-Step 1.5 Q8 包与摘要；`audio-cpp` 的 `model_specs` 解析测试；拒绝缺文件/摘要不符。
- 真机：Linux amd64 CPU 先跑 30 秒纯音乐与带歌词各一条，记录实时率、峰值 RSS；GPU 机器再跑 CUDA/Metal。用同一提示与种子比较两次输出一致性。
- 回归：`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`go run ./script/check all`；真实模型测试按环境变量跳过。
- 隔离：worker 崩溃/卡死/取消各一条；卸载后显存与子进程归还。

## 参考

- [ACE-Step 1.5](https://huggingface.co/ACE-Music/Ace-Step1.5)、[ACE-Step 1.5 GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/ACE-Step1.5-GGUF)
- [audio.cpp](https://github.com/0xShug0/audio.cpp)、[C API](https://github.com/0xShug0/audio.cpp/blob/main/docs/c_api.md)、[模型许可表](https://github.com/0xShug0/audio.cpp/blob/main/docs/model_licenses.md)、[ACE-Step 文档](https://github.com/0xShug0/audio.cpp/blob/main/docs/models/ace_step.md)
- [llama.cpp TTS/音乐文档](https://github.com/ggml-org/llama.cpp/blob/b13368/docs/multimodal/tts.md)
- [MusicGen](https://huggingface.co/facebook/musicgen-small)、[Stable Audio Open 1.0](https://huggingface.co/stabilityai/stable-audio-open-1.0)、[Riffusion](https://huggingface.co/riffusion/riffusion-model-v1)
- [YuE2](https://huggingface.co/m-a-p/YuE2-3B)、[MiniMax Music 3](https://huggingface.co/MiniMaxAI/MiniMax-Music3)、[ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
- [mlx-audio](https://github.com/Blaizzy/mlx-audio)
