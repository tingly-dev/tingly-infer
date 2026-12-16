# 后端对拍与依赖迁移基线

```text
YAML 用例矩阵 → 引擎 A 执行 ─┐
                            ├→ 逐用例比较 → 通过/失败/跳过表 + JSON 报告
YAML 用例矩阵 → 引擎 B 执行 ─┘
```

[对拍包](../internal/parity)把同一组输入分别送进两个引擎实现，用来验证从 yzma 迁移到自持 `llamart` 绑定时行为不变。默认 [用例矩阵](../benchmark/parity.yaml) 的 A、B 都是 yzma；A 对 A 是冒烟检查，证明 harness、用例和比较逻辑本身可用。迁移时只改 `engines.b`。

## 引擎契约

[engine.go](../internal/parity/engine.go)定义内部最小接口，不进入公开 API，也不改动现有后端类型：

| 能力 | 方法 |
| --- | --- |
| 模型加载 | `Engine.Open(Options)`，含库目录、窗口、KV 类型、embedding 模式、投影器和 LoRA 适配器 |
| 分词 | `Model.Tokenize` / `Detokenize` / `IsEOG` |
| 对话 | `Model.Chat`，复用生产模板、工具语法、采样和流式输出路径 |
| 逐 token 解码 | `Session.Prefill` / `Decode` / `Logits` |
| KV 序列操作 | `Session.Truncate` / `Clear` / `Position` |
| KV 卸载 | 可选 `OffloadSession.Save` / `Restore`，对应 `llama_state_seq_get_data` / `set_data` 与 `llama_memory_seq_pos_max` |
| 向量 | `Model.Embed`，返回按 L2 归一化的向量 |
| 多模态 | 可选 `MediaModel.Answer`，提示中的 `{{media}}` 由引擎替换为模型实际标记。yzma 侧支持图像与 WAV 音频；无法读取的格式返回 `ErrUnsupported` 并记为 skip |
| 适配器 | `Options.Adapters`，每个会话创建时应用 |

yzma 侧的实现是 [llamacpp/parity.go](../internal/backend/llamacpp/parity.go)：复用 `initLlama`、`loadLlamaWeights`、生产 `generation.Model` 和 `decodeLlama`，只在缺少原生调用的地方补上 logits、embedding、mtmd 和 LoRA 的薄封装。没有任何现有路径被改写。

自持绑定侧的实现是 [engines/llamart.go](../internal/parity/engines/llamart.go)，只经公共 [llama](../llama/doc.go) 包调用原生接口，并复用同一份 `generation.Model` 模板、工具解析和采样器；不同的只有原生 eval 循环。它覆盖模型加载、分词、预填充/解码、logits、采样输入、原生 grammar 采样、KV 序列操作、池化 embedding、mtmd 图像/音频、LoRA 适配器与 llama.cpp 内建聊天模板渲染。内建渲染用 `Library.ChatBuiltinTemplates` 在 Open 时核对名字，文本提示经 `Library.ChatApplyTemplate` 渲染；`llama` 包把 `mtmd_*` 符号放在 `surface.yaml` 的 `library: mtmd` 分组，用第二个 dlopen 句柄绑定同目录的 `libmtmd`，因此文本路径不依赖投影库，媒体用例在 `Library.MTMD` 处一次性自检全部 mtmd 符号。

未来绑定只需提供 `parity.Engine` 的实现，并在 [engines 注册表](../internal/parity/engines/engines.go)加一行。用例文件通过名字选择实现，不需要改 harness。

## 用例格式

`schema` 必须为 `tingly-infer/parity-v1`。模型和用例名唯一；未知字段直接报错，避免拼写错误悄悄削弱比较。

```yaml
schema: tingly-infer/parity-v1
engines: {a: yzma, b: yzma}
tolerance:
  logit_abs: 0.01
  logit_rel: 0.01
  cosine: 0.9999
  embedding_abs: 0.001
  embedding_rel: 0.001
  embedding_cosine: 0.99999
models:
  qwen25:
    path: ${TINGLY_QWEN}
    context: 2048
cases:
  - name: qwen25-logits
    model: qwen25
    kind: completion
    prompt: "The capital of France is"
    max_tokens: 1
```

相对路径按用例文件所在目录解析，`${VAR}` 在运行时展开。`${VAR:-fallback}` 在变量未设置或为空时使用 fallback，因此清单可以默认指向本机已有的资产，同时仍允许显式 export 覆盖。`hf://<org>/<name>/<file>` 表示从本机 Hugging Face hub 缓存读取该文件（离线、只读，不触发下载）；可选的 `?sha256=<hex>` 校验内容摘要。模型、投影器、适配器、媒体文件或环境变量缺失时，相关用例标记为 skip 并给出具体原因，不记为失败。顶层 `required` 列出必须执行的用例名；其中的用例 skip 记为失败，供迁移门禁使用。`projector` 只为 `kind: media` 的用例解析和传入，视觉检查点上的纯文本用例不会因此被跳过。

| kind | 比较内容 | 主要字段 |
| --- | --- | --- |
| `completion` | 提示 token、首步 logits、贪心 token、文本 | `prompt`, `max_tokens`, `add_bos`, `kv_type` |
| `chat` | 生产路径的可见文本、token 数、停止原因 | `messages`, `tools`, `thinking` |
| `prefix` | 同引擎 KV 截断复用与全量预填一致，再跨引擎比较 | `prompt`, `reuse_prefix` |
| `offload` | 前缀 KV 拷出后关闭源上下文，再恢复进新会话并重放尾部；同引擎恢复与全量预填一致，跨引擎恢复 logits 逐位相同 | `prompt`, `reuse_prefix` |
| `embed` | 每个文本的向量 | `texts` |
| `media` | 多模态回答文本完全一致 | `prompt`, `media` |
| LoRA | 在 `completion` 上加 `adapters`；可选 `verify_scale_zero`、`require_effect` | `adapters` |

`reuse_prefix` 只决定回退的 token 数：harness 取提示自身的前 N 个 token 作为缓存前缀，避免 BPE 边界导致的字符串前缀与 token 前缀不一致。

## 容差

两个实现调用同一份 GGUF 和同一个 libllama 时，基线应当逐位相同（当前 yzma A/A 的 `max_abs` 为 0）。容差是为未来绑定在 float16 累加、线程切分或批量形状不同时保留的余量：

- 逐元素 `|a-b| <= abs + rel * max(|a|,|b|)`。
- 同时要求余弦相似度不低于阈值，防止整体分布偏移被逐元素阈值掩盖。
- 默认 logits `abs=1e-2, rel=1e-2, cosine=0.9999`；embedding `abs=1e-3, rel=1e-3, cosine=0.99999`。可在顶层或单个用例覆盖。
- 文本、贪心 token、媒体回答、适配器效果按精确相等比较。

## 运行

```sh
task llama:fetch
export TINGLY_QWEN=/path/to/qwen2.5-0.5b-q8_0.gguf
export TINGLY_QWEN3=/path/to/qwen3-0.6b-q8_0.gguf
export TINGLY_EMBED=/path/to/bge-small-en-v1.5-q8_0.gguf
export TINGLY_VLM=/path/to/SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_MMPROJ=/path/to/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_LORA=/path/to/qwen2.5-0.5b-lora-f32.gguf

task parity
# 自定义清单或报告位置
task parity SUITE=benchmark/parity.yaml REPORT=.local/parity-report.json
# 迁移门禁：yzma 对自持 llamart，用例与默认清单相同，只改 engines.b
task parity:llamart
```

`go test ./internal/parity` 会加载两份清单，断言模型与用例一致、门禁容差严格紧于基线（相等视为漏字段），并检查 `required` 覆盖全部用例。`task docs:check` 检查文档链接。

完整跑一遍矩阵需要六份文本/多模态资产和音频资产：

| 变量 | 用途 |
| --- | --- |
| `TINGLY_QWEN` / `TINGLY_QWEN3` | Qwen2.5-0.5B Q8_0、Qwen3-0.6B Q8_0 |
| `TINGLY_EMBED` | bge-small-en-v1.5 Q8_0 |
| `TINGLY_VLM` / `TINGLY_MMPROJ` | SmolVLM-256M Q8_0 与视觉 mmproj |
| `TINGLY_LORA` | astrotrust Qwen2.5 LoRA |
| `TINGLY_AUDIO` / `TINGLY_AUDIO_MMPROJ` | LFM2-Audio-1.5B Q8_0 权重与音频 mmproj；未导出时从本机 Hugging Face 缓存按固定摘要解析 |
| `TINGLY_AUDIO_FILE` | 音频用例的 WAV；未导出时使用仓库内 `benchmark/media/audio-quick-brown-fox.wav` |

音频资产已固定：`ggml-org/LFM2-Audio-1.5B-GGUF` 的 Q8_0 权重（`adbe4997…e214`）与 mmproj（`e6f0d0c7…af65f`）写在清单里，缺失时用 `task fetch` 拉进本机缓存即可，对拍本身只读缓存、不下载。WAV 是 94,958 B 的合成语音（"the quick brown fox jumps over the lazy dog"，16 kHz 单声道 PCM16），随仓库提交，无外部依赖；LFM2-Audio 的转写结果为 "The quick brown fox jumps over the lazy dog."。

表格写到 stderr，JSON 报告默认写到 `.local/parity-report.json`（门禁清单写到 `.local/parity-llamart-report.json`）。任一执行用例失败时进程非零退出；普通 skip 不改变退出码，但 `required` 列表中的用例 skip 记为失败，避免门禁因用例悄悄不执行而变绿。

## 迁移门禁基线（2026-12-16）

[迁移清单](../benchmark/parity-llamart.yaml)与默认清单逐用例相同，`engines.a` 为 yzma、`engines.b` 为 `llamart`。它把 `required` 固定为全部十二个用例（skip 即失败），并把 logits/embedding 容差从基线的 `1e-2`/`1e-3` 收紧到 `1e-6`；两个实现调用同一份 libllama 与 libmtmd，当前 logits 与向量 `max_abs` 为 0。在 Linux amd64 CPU、Go 1.27.3、llama.cpp b13171、Qwen2.5-0.5B Q8_0、Qwen3-0.6B Q8_0、bge-small-en-v1.5 Q8_0、SmolVLM-256M Q8_0、astrotrust LoRA 与 LFM2-Audio-1.5B Q8_0 上执行 `task parity:llamart`，结果如下：

| 用例 | 结果 | 数值 |
| --- | --- | --- |
| qwen25-logits | pass | 首步 logits `max_abs=0`，cosine 1 |
| qwen25-chat | pass | 可见文本、token 数、停止原因一致 |
| qwen25-tools | pass | 工具调用与文本一致，原生 grammar 路径与 yzma 一致 |
| qwen25-prefix | pass | 全量预填与 KV 截断复用均与 yzma 逐位一致，`max_abs=0` |
| qwen25-offload | pass | 前缀 KV 拷出、关闭源上下文、恢复后重放尾部；恢复 logits 与 yzma 逐位相同（`compareExact`），`max_abs=0` |
| qwen25-kv-q8 | pass | q8_0 KV 与 yzma q8_0 一致，`max_abs=0` |
| qwen3-thinking-on / qwen3-thinking-off | pass | 文本与 token 数一致 |
| bge-embed | pass | 三条文本的 L2 归一化向量逐位一致，`max_abs=0`，cosine 1 |
| smolvlm-vision | pass | 图像分块 token 数与贪心回答一致 |
| qwen25-lora | pass | scale 1 生效，scale 0 与基座 logits 逐位一致，`max_abs=0` |
| lfm2-audio | pass | 音频分块、helper eval 与贪心回答一致，两侧均为 "The quick brown fox jumps over the lazy dog." |

`qwen25-tools` 的 auto 工具调用在两侧都走 llama.cpp 的原生 lazy grammar sampler：yzma 侧的 parity 适配器现在与生产加载器一样打开 `NativeGrammar`，llamart 侧绑定 `llama_sampler_init_grammar_lazy_patterns`、`llama_sampler_apply` 和 `llama_token_data(_array)`。没有这层绑定，同一提示会得到 17 对 19 个 token，因此 grammar 是工具用例的必要表面，而不是可延后的增强。

## 剩余表面

[surface.yaml](../llama/surface.yaml) 的 `followups` 已清空。最后一项 `chat-template` 已绑定：

1. `chat-template`：`llama_chat_builtin_templates`、`llama_chat_apply_template`、`llama_model_chat_template`，覆盖声明 llama.cpp 内建 renderer 的检查点。当前矩阵中的模型都内嵌 Jinja 或使用纯 prompt，没有触发这一项的检查点，因此矩阵不增加用例；[llama/chat_test.go](../llama/chat_test.go) 用合成 GGUF 和全名单逐字节对拍 yzma，并在缺失环境变量时 skip。

embedding、适配器、mtmd、chat-template 与 KV 卸载已完成；`bge-embed`、`qwen25-lora`、`smolvlm-vision`、`qwen25-offload` 与 `lfm2-audio` 现为 required 用例。音频复用同一条 mtmd 路径；LFM2-Audio 权重与 mmproj 按摘要从本机缓存解析，WAV 随仓库提交，因此用例在完整资产上稳定执行。媒体提示现在按特殊 token 解析（与生产环境一致），`<|im_start|>` 等聊天标记是一个 token 而不是字面文本。绑定侧的独立验证在 [llama/surface_live_test.go](../llama/surface_live_test.go) 与 [llama/chat_test.go](../llama/chat_test.go)：前者只经公共包检查向量、metadata、scale 0 与 mtmd eval，后者检查内建名单、渲染字节与默认模板读取，环境缺失时 skip；生产加载器的 A/B 在 [own_surfaces_live_test.go](../internal/backend/llamacpp/own_surfaces_live_test.go)。

## 基线

2026-12-16，Linux amd64 CPU，Go 1.27.0，yzma v1.35.0，llama.cpp b13171。完整记录见 [HISTORY](../HISTORY.md#2026-12-16--后端对拍基线)。

| 用例 | 结果 |
| --- | --- |
| qwen25-logits / qwen25-prefix / qwen25-offload / qwen25-kv-q8 / qwen25-lora | pass，logits 与复用/恢复路径逐位一致 |
| qwen25-chat / qwen25-tools / qwen3-thinking-on / qwen3-thinking-off | pass，文本与 token 数一致 |
| bge-embed | pass，三组向量逐位一致 |
| smolvlm-vision | pass，mtmd 图像回答一致 |
| lfm2-audio | pass，音频回答一致 |

LFM2-Audio 用例已写入矩阵并列入门禁。yzma 侧复用生产路径的 WAV 解码、重采样与 `mtmd.BitmapInitFromAudio`；权重、mmproj 与 WAV 现在都有固定来源，用例在完整资产上执行而不是 skip。

`go test ./internal/parity` 使用内存假引擎验证：相同实现全部通过；故意偏移 logits、生成 token、文本、向量或工具调用会被报告为失败；忽略适配器的实现会在 `adapter_effect` 阶段失败；缺失权重和环境变量会 skip。这保证 harness 不是恒真。

## 验证

```sh
CGO_ENABLED=0 go test ./...
CGO_ENABLED=0 go vet ./...
task parity
```

对拍只覆盖 CPU、单序列、短输出，不测量吞吐、GPU 放置或并发调度。原生库 ABI 与进程级崩溃风险仍由 [执行边界](execution.md)约束。
