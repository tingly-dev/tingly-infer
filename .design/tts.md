# 语音合成：llama.cpp mtmd 与 audio.cpp 的取舍

2026-12-21 的调研（基于 llama.cpp b13368；升级到 b13865 后符号检查确认 `libmtmd` 音频生成符号仍导出，运行时实测仍是 b13368 的记录），回答“TTS 是否有不依赖 Python、不依赖 CGO、可直接接入的经典模型”。结论是：**有**。llama.cpp b13368 已通过 `libmtmd` 提供音频生成，Qwen3-TTS 有官方 GGUF，本仓库已完成绑定扩展和最小 CLI 验证。Kokoro-82M 仍是更“经典”的小模型，但它的英文文本前端需要额外的 G2P/模板支持，暂不作为首个接入。

约束沿用[纯 Go 路径的定位](execution.md#纯-go-路径的定位)：Infer 负责生命周期、准入、调度、预算与协议；计算交给成熟引擎；部署时 `CGO_ENABLED=0`、不使用 Python；不引入 ONNX。模型转换可以在离线阶段使用 Python（与现有 GGUF 流程一致），运行时不需要。

## 结论

| 域 | 选择 | 状态 | 理由 |
|---|---|---|---|
| TTS 首个模型 | **Qwen3-TTS-12Hz-1.7B-Base**（Apache-2.0） | 采用 | llama.cpp b13368 已支持；ggml-org 提供固定 GGUF；无外部音素器；复用现有 `llama` 绑定和模型管理层；本机已生成 4.88 s WAV |
| TTS 经典小模型 | **Kokoro-82M**（Apache-2.0） | 暂缓 | 82M、质量好、体积小；但 llama.cpp 的文本路径依赖 `tts` 模板、`tts_dict`/`tts_g2p`，不在 C API 中；audio.cpp 路径默认依赖 GPL-3.0 的 eSpeak-ng。需先决定 G2P 方案 |
| TTS 其他经典模型 | Piper、Orpheus、OuteTTS、MeloTTS、Bark | 不接入 | Piper 以 ONNX/eSpeak 为主，语音许可不一；Orpheus/Bark 没有 ggml 运行时；OuteTTS 权重非商业；MeloTTS 需 PyTorch/ONNX。见下表 |
| 音频引擎扩展 | **audio.cpp**（Apache-2.0，C ABI） | 已提议 | 一个引擎覆盖 TTS、音乐、ASR；预编译 CPU/CUDA/Vulkan/Metal 共享库；ACE-Step 1.5（MIT）音乐模型只有它有 no-Python 路径。见[音乐生成](music.md) |

推荐分两阶段：

1. **现在**：把 Qwen3-TTS 从演示提升为正式能力（`Runtime.Speech`/`Manager.Speech`、模型目录、`/v1/audio/speech` 或 TB 原生调用）。绑定扩展已完成，剩余工作集中在管理层和协议。
2. **之后**：如果用户要 Kokoro 或音乐，评估引入 audio.cpp。它是与 sd.cpp 同类的新引擎，不是改几行绑定；一旦引入，TTS 也可以统一走 audio.cpp，避免长期维护 llama.cpp 的实验性音频生成 API。

## 上游事实

核对日期 2026-12-21。上游支持、构建成功与本机实测分开记录。

### llama.cpp b13368 的 TTS

- [事实] b13368 的 `tools/tts` 是基于 `libmtmd` 的通用音频生成工具，PR [#26254](https://github.com/ggml-org/llama.cpp/pull/26254)。文档在 [`docs/multimodal/tts.md`](https://github.com/ggml-org/llama.cpp/blob/b13368/docs/multimodal/tts.md)，工具在 [`tools/tts`](https://github.com/ggml-org/llama.cpp/tree/b13368/tools/tts)。它不再是 OuteTTS 专用示例。
- [事实] 支持的模型：Qwen3-TTS、Pocket TTS、Phonon、Soprano、LFM3-Audio、Chatterbox、Drama 3、ZONOS3、Fish Audio S2 Pro、YuE2、MiniMax Music 3、Hibiki、Kokoro、tiny-voca、VoxCPM2、Reverb-TTS。前十六种在 `mtmd_gen_audio_type` 中有独立流水线；YuE2 与 MiniMax Music 3 是音乐生成。
- [事实] 音频生成 API 在 `tools/mtmd/mtmd.h` 与 `mtmd-helper.h` 中，标记为 **EXPERIMENTAL**，“subjected to breaking changes”。C 侧入口包括 `mtmd_gen_audio_get_info`、`mtmd_gen_audio_get_voice`、`mtmd_helper_gen_audio_init`、`mtmd_helper_gen_audio_set_input`、`step_prompt`、`step_gen`、`get_output`、`flush`。`mtmd_helper::gen_audio` 的 C++ 包装只是 RAII，真正的工作可由 C API 驱动。
- [事实] b13368 的 Linux CPU 发行包包含 `libmtmd.so`，本机用 `nm -D` 确认上述符号存在（包括 `mtmd_helper_gen_audio_*`）。因此不需要新的动态库，`libmtmd` 与 `libllama` 同目录加载。
- [事实] `libmtmd` 调用 `llama_get_embeddings_ith` 和 `llama_n_batch`，并把隐藏状态回传给 Go；Go 只需采样骨干 token、驱动 `step_gen`，不需要自己实现 codec 或声码器。
- [限制] 文本前端：`common_chat_get_tts_prompt()` 在 `libllama-common` 的 C++ 代码里，负责渲染模型的 `tts` 模板，并注入 `tts_norm_scan`、`tts_norm_sub`、`tts_dict`、`tts_g2p`。它不是 `libllama`/`libmtmd` 的 C API。我们的 [tokenizer](../tokenizer) Jinja 沙箱没有这些函数。**因此只有“没有 `tts` 模板、或模板已经由调用方渲染”的模型能直接使用**。Qwen3-TTS 的转换脚本明确写入 `add_chat_template(None)`，`libmtmd` 的 Qwen3-TTS 流水线自己拼 `<|im_start|>assistant` 包装和语言 token，所以它不需要外部模板。
- [限制] Kokoro 的英文路径依赖 `tts` 模板中的 misaki 词典、词性标注和 G2P；tiny-voca 依赖 dizione 模板。直接传音素可以绕过模板，但调用方要先做文本到音素。llama.cpp 的 `llama-server` 对部分模型（如 Chatterbox 多语种 CFG、YuE2）也还没有完整支持，`llama-tts` 工具是参考实现。
- [事实] Qwen3-TTS 的 ggml-org 仓库提供 1.7B Base 的 Q4_K_M、Q8_0、BF16 与配套 mmproj；没有 0.6B 的 ggml-org 仓库。0.6B 的 GGUF 由 audio.cpp 社区提供（`audio-cpp/audio.cpp-gguf`）。

### 候选模型

| 模型 | 规模/文件 | 许可 | 运行时 | 文本前端 | 结论 |
|---|---|---|---|---|---|
| **Qwen3-TTS-12Hz-1.7B-Base** | 1.7B；Q8_0 1.85 GB + mmproj Q8 0.45 GB | Apache-2.0 | llama.cpp b13368（`qwen3tts`）、audio.cpp、MLX（Python） | 无外部音素器；可选用参考音频克隆 | **采用** |
| **Kokoro-82M** | 82M；llama.cpp F32 62 MB + mmproj F16 209 MB；audio.cpp Q8 190 MB | Apache-2.0 | llama.cpp b13368（`kokoro`）、audio.cpp、MLX（Python） | llama.cpp 需 `tts` 模板/G2P；audio.cpp 默认 eSpeak-ng（GPL-3.0），可传音素 | 暂缓，先定 G2P |
| **Chatterbox 0.5B** | 0.5B；16/Q8 GGUF | MIT | llama.cpp b13368（`chatterbox`）、audio.cpp、MLX（Python） | GPT-2 tokenizer；预置声音 `conds.pt`；多语种 CFG 需要两序列 | 备选，但 ggml-org 无预转换 GGUF |
| **Pocket TTS** | 100M；16/Q8 GGUF | CC-BY-4.0 | llama.cpp b13368（`pockettts`）、audio.cpp、MLX（Python） | 需要参考音频或预置声音；无外部音素器 | 备选，需自行转换 |
| **ZONOS3-Mini** | 0.9B；Q8 GGUF + mmproj | Apache-2.0 | llama.cpp b13368（`zonos3`）、audio.cpp、MLX（Python） | 有 `tts` 模板做文本规范化；预置声音/克隆 | 备选，需转换 |
| **Supertonic 3** | 未核实 | OpenRAIL | audio.cpp、MLX（Python） | 未核实 | 不做默认 |
| **Piper** | 数十 MB/voice | MIT（部分 voice 数据集非商业） | audio.cpp（`piper_tts`）、ONNX | eSpeak-ng 前端 | 不做默认；ONNX 出范围 |
| **Orpheus-3B** | 3.78B；BF16 约 15 GB | Apache-2.0 | PyTorch/vLLM；llama.cpp/audio.cpp 未列 | SNAC codec | 无 no-Python 路径 |
| **OuteTTS-1B** | 1B | CC-BY-NC-SA-4.0 | 旧 llama.cpp 示例已移除；社区 GGUF 不保证 | 内置音素器 | 非商业，不接入 |
| **Bark** | 未核实 | MIT | PyTorch；无 ggml | 多语种 | 无 no-Python 路径 |
| **MeloTTS** | 未核实 | 未核实 | PyTorch/ONNX；无 ggml | 多语种 G2P | 无 no-Python 路径 |

### audio.cpp

- [事实] [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp) 是 GGML 上的纯 C++ 音频推理引擎，Apache-2.0，2026-06-23 创建，2026-12-21 有 4,943 star、655 fork；最新发行 `v0.9.8`（2026-12-08）与 `v0.9.8-mr3-acemusic`（2026-12-13）。README 声称 185 个模型家族、268+ 变体。
- [事实] [`docs/c_api.md`](https://github.com/0xShug0/audio.cpp/blob/main/docs/c_api.md) 与 `include/audiocpp.h` 提供不透明句柄的 C ABI（major 0、minor 7），预编译 `libaudiocpp.so`/`.dylib`/`.dll` 归档覆盖 Linux/Windows/macOS 的 CPU、CUDA、Vulkan、Metal。发布归档中的 `audio-<tag>-lib-*` 带 `include/audiocpp.h` 和 `libs/`。
- [事实] 支持 TTS（Kokoro、Qwen3-TTS、Piper、OuteTTS、Chatterbox、Pocket TTS、ZONOS3 等）与音乐（ACE-Step 1.5、ACE Music V1 Flash、MiniMax Music 3、YuE2、Magenta RealTime 2/3）。
- [限制] 项目年轻，C ABI 虽版本化但仍会新增/调整；模型包是 `audio-cpp/audio.cpp-gguf` 上的多文件布局（配置、GGUF、sidecar），与 GGUF 单文件模型不同。
- [限制] eSpeak-ng 是 GPL-3.0，默认不打包；Kokoro/Piper 的英文 G2P 需要用户安装 `libespeak-ng1` + `espeak-ng-data`，或调用方自己提供音素。Qwen3-TTS 不需要 eSpeak。
- [限制] audio.cpp 自带一份 ggml。与 llama.cpp/sd.cpp 进程内共存会触发本仓库的 [ggml 构建检查](image.md#进程内共存)；默认应放进 worker，或只在同一构建时进程内使用。

### MLX

- [事实] `mlx-audio`（Python）已覆盖 TTS、ASR、音乐：Kokoro、Qwen3-TTS、Chatterbox、ZONOS3、ACE Music V1 Flash、MiniMax Music 3、Stable Audio 3 等；`mlx-community` 有对应量化权重。
- [限制] 这些是 Python/MLX 运行时。本仓库的 [`mlx`](../mlx) 只提供数组、算子、`plan` 与 LLM 图；音频模型还需要 STFT/iSTFT、codec、DiT、声码器等新图和逐架构工作。`mlx.md` 的结论仍是“Go 图 + mlx-c 只覆盖 LLM”，音频要么新增图路径，要么走 TB 外部 Python。
- [结论] MLX 不是当前 TTS/music 的 no-Python 路径；只作为 TB 外部 provider 或未来的独立图工作。

### 本仓库已有基础

- [`llama/mtmd.go`](../llama/mtmd.go) 已能加载 mmproj、解码图像/音频、做 mtmd tokenize 与 chunk eval。
- `llama/surface.yaml` 与 `script/llamagen` 负责固定 b13865 头文件、符号、结构布局和运行时自检；新增音频生成符号沿用同一机制。
- [音频输入](generation.md#音频输入) 已有 WAV/MP3 解码与重采样，可复用于参考音频与输出格式校验；[语音转文字](audio.md) 已接入 whisper.cpp，可作为 TTS 输出的 ASR 回归。

## 最小验证（已完成）

### 绑定扩展

在 `llama/surface.yaml` 增加并重新生成：

- `llama_get_embeddings_ith`、`llama_n_batch`；
- `mtmd_gen_audio_get_info`、`mtmd_gen_audio_voice_name`、`mtmd_gen_audio_get_voice`；
- `mtmd_helper_get_capabilities`；
- `mtmd_helper_gen_audio_inp_default`、`init`、`free`、`max_frames`、`set_input`、`step_prompt`、`step_gen`、`get_output`、`flush`；
- 结构体 `mtmd_helper_cap`（9 B）、`mtmd_gen_audio_info`（32 B）、`mtmd_helper_gen_audio_inp`（96 B），布局用 `gcc` 对 b13368 头文件实测；
- 枚举 `mtmd_gen_audio_type`、`mtmd_helper_gen_audio_out_mode`、`mtmd_helper_gen_audio_outtype`；
- 采样器 `llama_sampler_init_temp/top_k/top_p/dist`。

新增 [`llama/tts.go`](../llama/tts.go)：`Projector.AudioGenInfo`、`VoiceNames`、`Voice`、`Library.NewAudioGen`、`AudioGen.SetInput/StepPrompt/StepGen/Output/Flush/Free`、`Context.EmbeddingsIth/NBatch`。`Context` 记录 `Embeddings` 是否开启，`NewAudioGen` 在未开启时拒绝；它同时校验 context 与 projector 属于同一模型。`AudioGenInput` 的采样字段用指针表示“未设置”：nil 保留 `mtmd_helper_gen_audio_inp_default` 的模型默认（温度、top-k 50、top-p 1.0、随机种子），非 nil 才覆盖（TopK/TopP 必须为正，Temp=0 为贪心）；语言与参考转录拒绝内嵌 NUL。`NewAudioGen` 会为 Qwen3-TTS 解析 `<|codec_0|>`/`<|codec_3071|>`，`StepGen` 拒绝带外 token，避免上游 `ggml_get_rows` 的断言直接 abort。`SetInput` 清理整个 context 的 KV，因此语音实例的 context 必须专用于该 `AudioGen`；共享 context 的其他序列状态会被清掉。

`go run ./script/llamagen -check -manifest llama/surface.yaml` 与 `CGO_ENABLED=0 go test ./llama ./script/tts` 通过。

### 真实样本

模型（ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF，main）：

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf` | 1,847,874,400 | `ac7931aeb2e7aad1a6ed6602d353a5679c9d096b18ce8204ac730a8408d572e1` |
| `mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf` | 446,422,912 | `6fd65188839bcd6ecc91b277ad471e22a0edfada4699a0fe82f1165c18cfcce2` |

参考音频为仓库内 `benchmark/media/audio-quick-brown-fox.wav`（16-bit PCM，SHA-256 `337f5582…0885`），转录文本 “The quick brown fox jumps over the lazy dog.”。

命令：

```sh
CGO_ENABLED=0 go run ./script/tts -lib lib/b13865/linux-amd64-cpu \
  -m .local/tts/Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf \
  -mm .local/tts/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf \
  -speaker benchmark/media/audio-quick-brown-fox.wav \
  -speaker-text "The quick brown fox jumps over the lazy dog." \
  -p "Hello from tingly infer. This is a test of the text to speech path." \
  -threads 24 -n 512 -seed 591289401 -o .local/tts/out.wav
```

结果（Linux amd64，Intel Xeon E5-2698 v4，24 线程）：

```
qwen3-tts, 24000 Hz, 1 ch
frames: 69
prompt: 237ms, generation: 8.517s, total: 18.065s
audio: 5.52 s (0.31x realtime), wrote .local/tts/out.wav (265004 bytes)
```

8 线程同一输入：prompt 391 ms、generation 8.376 s、total 18.221 s、0.30x realtime。生成受内存带宽影响，增加线程的收益有限。固定种子下 8 线程与 24 线程的输出 WAV 逐字节相同（SHA-256 `c6e7f0fb…b4e5`），说明采样在给定种子下可复现；多次运行的耗时会有数秒波动（共享主机）。WAV 为 24 kHz、16-bit、单声道，RMS 4782（峰值 28765），非静音比例 0.512。命令没有设置 `-top-k`/`-top-p`，因此 codec predictor 使用模型默认 top-p 1.0；显式设置会改变输出长度与内容。

用本仓库新接入的 whisper.cpp（[语音转文字](audio.md)）回写转写：

```sh
task whisper:fetch
task whisper:transcribe MODEL=.local/whisper/ggml-base.bin \
  AUDIO=.local/tts/out-seed4.wav WHISPER_LANG=en PLAIN=1 THREADS=16
```

输出为 `Hello from Tingli Infer. This is a test of the text to speech path.`，与输入只差 “tingly” 的拼写大小写。这说明音频是可理解的语音，而非噪声或截断；人耳听感与音色仍需主观验收。whisper-base 权重为 MIT，142 MB，未提交仓库。

`task tts` 已加入 Taskfile，可带 `MODEL`、`MMPROJ`、`TEXT`、`OUT`、`SPEAKER`、`SPEAKER_TEXT` 与 `CLI_ARGS`。默认路径为 `.local/tts/…`，不提交权重。

### 观察

- 参考音频编码阶段 `libmtmd` 会向 stderr 打印 `encode: output embedding shape [2048, 1, 1]`；不影响结果，但正式接入应关闭或重定向该日志。
- `mtmd_helper_gen_audio_*` 没有取消接口。一次原生调用只能等它返回；正式接入要把取消交给准入/worker 看门狗，或按帧拆分请求。
- Qwen3-TTS 的 Base 变体需要参考音频才能得到稳定音色；没有参考音频时仍能生成，但文档明确说效果会下降。CustomVoice 的预置声音只在 audio.cpp/上游 safetensors 中出现，ggml-org 的 llama.cpp GGUF 目前只有 Base。

## 接入设计（正式能力）

### 模型与能力

- 模型描述增加 `Speech *SpeechModel`：`Backbone`、`Projector`、`Language`、默认 `MaxFrames`、默认参考音频（可选）。身份按权重 + 投影的 `role:digest` 组合，与现有图像模型一致。
- 能力：`Capabilities.Speech` 与 `/v1/models` 的 `capabilities.speech`；文本接口调用语音模型返回 `ErrUnsupported`，反之亦然。
- 目录：固定 ggml-org 仓库、提交、文件大小与 SHA-256、Apache-2.0 许可；`min_ram_gib` 约 4 GiB（Q8 + mmproj + 631 MiB 计算缓冲 + KV），`recommended_ram_gib` 8 GiB。不要默认下载 2.3 GB 权重；按需 `fetch`。
- 模型角色：一个语音模型实例 = `llama_context`（`embeddings=true`）+ `mtmd_context` + `mtmd_helper_gen_audio`。上下文窗口 8192 足够常规句子；长文本按句切分，逐段生成后拼接 WAV。

### API 与协议

```go
type SpeechRequest struct {
    Text         string
    Voice        string   // 预置声音，可选
    Language     string   // 默认 english
    Speaker      []byte   // 参考音频 WAV，可选
    SpeakerText  string   // 参考音频转录，可选
    MaxFrames    int      // 0 = 模型上限
    Temperature  *float64 // nil = 模型默认
    Seed         *uint32  // nil = 随机，结果回报
    Format       string   // "wav"（首期）
    Identity     Identity
    OnProgress   func(SpeechProgress)
}
type SpeechResult struct {
    Audio       []byte // WAV
    SampleRate  int
    Duration    time.Duration
    Frames      int
    Seed        uint32
    Usage       SpeechUsage
}
func (r *Runtime) Speech(ctx context.Context, req SpeechRequest) (SpeechResult, error)
func (m *Manager) Speech(ctx context.Context, id string, req SpeechRequest) (SpeechResult, error)
```

- HTTP：开发端点 `POST /v1/audio/speech`（OpenAI 形状：`model`、`input`、`voice`、`response_format=wav`、`speed` 暂不支持），返回 `audio/wav`；错误沿用现有错误对象。TB 原生 provider 直接调用 `Manager.Speech`，对外协议由 TB 决定。
- 流式：`mtmd_helper_gen_audio` 支持 `stream=true`，按窗口返回 PCM/WAV 片段。首期先做离线 WAV；流式需要决定 SSE 分帧和 WAV 头（每段独立 WAV 还是裸 PCM），与 TB 的播放器约定后再做。
- 计量：字符数、音频秒数、帧数、生成耗时、实时率；不把文本/声音放进标签。

### 生命周期、隔离与预算

- 语音实例默认 `Parallel=1`；`AudioGen` 单实例串行。并发需求用副本。
- 预算：权重 + 投影 + 计算缓冲（本机 631 MiB）+ KV；不加 GPU 时 CPU 即可。GPU 复用现有 `-ngl`/设备预算。
- 隔离：`libmtmd` 与 `libllama` 共用同一份 ggml，不会触发 sd.cpp 那种 ggml 冲突；但原生崩溃仍可能带走宿主。可选 `isolation: worker`，与文本 worker 不同，需要新增 `SpeechRequest`/`SpeechReply` 帧。
- 取消：没有原生取消。上下文取消只能放弃等待；worker 模式下由看门狗在 `HangTimeout` 后杀进程。首期在文档中明确“取消不保证立即释放”。

### 工作量

| 项 | 估计 |
|---|---|
| 绑定与演示（本线程） | 已完成 |
| Manager/Runtime + 模型描述/目录 + fetch | 2–3 天 |
| HTTP `/v1/audio/speech` + TB 映射 + 测试 | 1–2 天 |
| 流式/长文本切分 + 听感/ASR 验收 | 2–4 天 |
| worker 隔离（可选） | 2–3 天 |

总计最小可用约 3–5 天；带流式、隔离和评测约 1–2 周。风险主要在实验性 C API、听感质量、CPU 实时率和 G2P（Kokoro）。

## 验证方法

- 单元：假 `libmtmd` 覆盖 `AudioGenInfo`、voice 选择、输入校验、`step_gen` 停止、WAV 拷贝、`Free` 幂等、未开 embeddings 拒绝；布局自检覆盖新增结构体。
- 真机：固定 Qwen3-TTS 权重与参考音频，生成固定文本；用现有 ASR（LFM2-Audio 或 audio.cpp）转写回文本，比较词错率；记录实时率、内存峰值。
- 回归：`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`go run ./script/check all`；真实模型测试按环境变量跳过。
- 协议：原生与 HTTP 路径返回同一 WAV；TB 原生 provider 的用量字段一致。

## 风险

- **实验性 API**：上游明确可能破坏兼容。我们固定 b13865、用 `surface.yaml` 自检；升级时必须重跑 `llamagen -check` 和真实样本。
- **G2P/模板**：Kokoro、tiny-voca 等模型在 llama.cpp 路径上需要 `tts` 模板函数；C API 不提供。若用户坚持“经典 Kokoro”，推荐路径是 audio.cpp（eSpeak 可选）或自研 Go G2P，而不是继续扩展 llama 绑定。
- **许可**：Qwen3-TTS 权重 Apache-2.0；参考音频和克隆声音的授权由部署方负责。Kokoro 的 eSpeak-ng 是 GPL-3.0，不能默认打包进商业分发。
- **质量**：本线程只验证了可生成、格式正确与非静音，没有听感评测；CPU 实时率约 0.27–0.28x，长文本需要流式或 GPU。
- **多引擎**：如果为音乐引入 audio.cpp，TTS 是否迁移过去需要重新评估；两条路径都保留会增加维护面。

## 参考

- [llama.cpp TTS 文档](https://github.com/ggml-org/llama.cpp/blob/b13368/docs/multimodal/tts.md)、[llama-tts](https://github.com/ggml-org/llama.cpp/tree/b13368/tools/tts)、[mtmd.h](https://github.com/ggml-org/llama.cpp/blob/b13368/tools/mtmd/mtmd.h)、[mtmd-helper.h](https://github.com/ggml-org/llama.cpp/blob/b13368/tools/mtmd/mtmd-helper.h)
- [Qwen3-TTS-12Hz-1.7B-Base-GGUF](https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF)、[Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)、[Kokoro-82M-GGUF](https://huggingface.co/ggml-org/Kokoro-82M-GGUF)
- [audio.cpp C API](https://github.com/0xShug0/audio.cpp/blob/main/docs/c_api.md)、[模型许可表](https://github.com/0xShug0/audio.cpp/blob/main/docs/model_licenses.md)、[eSpeak 说明](https://github.com/0xShug0/audio.cpp/blob/main/docs/espeak_phonemizer.md)
- [mlx-audio](https://github.com/Blaizzy/mlx-audio)
