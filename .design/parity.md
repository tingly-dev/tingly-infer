# 后端基线与回归检查

```text
YAML 用例矩阵 → 自持 llamart 引擎 ─┐
                                  ├→ 逐用例比较 → 通过/失败/跳过表 + JSON 报告
已提交基线 JSON ──────────────────┘
```

[对拍包](../internal/parity)现在做两件事：运行同一组用例，并把结果与提交在仓库里的参考输出比较。仓库里只有一个 llama.cpp 实现（自持 [llama](../llama/doc.go) 包），没有第二个可执行引擎；基线承担原来"引擎 A"的角色，仍然是真实的行为变更检测器。

`task parity` 运行 [benchmark/parity.yaml](../benchmark/parity.yaml)；`task parity:record` 显式重录 [benchmark/baseline/parity.json](../benchmark/baseline/parity.json)。`script/llamaupgrade` 复用同一个 Runner、同一份用例和同一份基线来检查候选 llama.cpp 库。

## 引擎契约

[engine.go](../internal/parity/engine.go)定义内部最小接口，不进入公开 API：

| 能力 | 方法 |
| --- | --- |
| 模型加载 | `Engine.Open(Options)`，含库目录、窗口、KV 类型、embedding 模式、投影器和 LoRA 适配器 |
| 分词 | `Model.Tokenize` / `Detokenize` / `IsEOG` |
| 对话 | `Model.Chat`，复用生产模板、工具语法、采样和流式输出路径 |
| 逐 token 解码 | `Session.Prefill` / `Decode` / `Logits` |
| KV 序列操作 | `Session.Truncate` / `Clear` / `Position` |
| KV 卸载 | 可选 `OffloadSession.Save` / `Restore`，对应 `llama_state_seq_get_data` / `set_data` 与 `llama_memory_seq_pos_max` |
| 向量 | `Model.Embed`，返回按 L2 归一化的向量 |
| 多模态 | 可选 `MediaModel.Answer`，提示中的 `{{media}}` 由引擎替换为模型实际标记；无法读取的格式返回 `ErrUnsupported` 并记为 skip |
| 适配器 | `Options.Adapters`，每个会话创建时应用 |

唯一的实现是 [engines/llamart.go](../internal/parity/engines/llamart.go)：只经公共 `llama` 包调用原生接口，并复用生产的 `generation.Model` 模板、工具解析和采样器；不同的只有原生 eval 循环。它覆盖加载、分词、预填充/解码、logits、原生 grammar、KV 序列、池化 embedding、mtmd 图像/音频、LoRA 与 llama.cpp 内建聊天模板。

`baseline` 是保留的引擎名，不对应 Go 实现：Runner 识别到它后直接回放基线记录，不再打开模型。另一个引擎名（当前 `llamart`）必须存在于 [engines 注册表](../internal/parity/engines/engines.go)。

## 基线格式

基线 schema 为 `tingly-infer/parity-baseline-v1`，按用例名索引。每个用例记录：

- 提示 token、生成 token、文本、停止原因、token 数、工具调用；
- logits 摘要：argmax、top-16 token 与值、和、L2、32 个等距采样值（不提交完整词表）；
- 完整 embedding 向量（float64）；
- 媒体回答文本；
- 前缀复用与卸载恢复的 token 和 logits 摘要；
- 模型与投影文件的 SHA-256；比较时摘要不一致直接失败。

基线文件不包含权重，只包含输出。重录基线是一次代码变更，必须像测试代码一样审查。

## 用例格式

`schema` 必须为 `tingly-infer/parity-v1`。模型和用例名唯一；未知字段直接报错。

```yaml
schema: tingly-infer/parity-v1
engines: {a: baseline, b: llamart}
tolerance:
  logit_abs: 0.000001
  logit_rel: 0.000001
  embedding_abs: 0.000001
  embedding_rel: 0.000001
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

相对路径按用例文件所在目录解析，`${VAR}` 在运行时展开。`${VAR:-fallback}` 在变量未设置或为空时使用 fallback，因此清单可以默认指向本机已有的资产，同时仍允许显式 export 覆盖。`hf://<org>/<name>/<file>` 表示从本机 Hugging Face hub 缓存读取该文件（离线、只读，不触发下载）；可选的 `?sha256=<hex>` 校验内容摘要。模型、投影器、适配器、媒体文件或环境变量缺失时，相关用例标记为 skip 并给出具体原因。顶层 `required` 列出必须执行的用例名；其中用例 skip 记为失败。缺少基线记录的用例是失败，不是 skip：新用例必须先记录。`projector` 只为 `kind: media` 的用例解析和传入，视觉检查点上的纯文本用例不会因此被跳过。

| kind | 比较内容 | 主要字段 |
| --- | --- | --- |
| `completion` | 提示 token、首步 logits 摘要、贪心 token、文本 | `prompt`, `max_tokens`, `add_bos`, `kv_type` |
| `chat` | 生产路径的可见文本、token 数、停止原因、工具调用 | `messages`, `tools`, `thinking` |
| `prefix` | 同引擎 KV 截断复用与全量预填一致，再与基线比较 | `prompt`, `reuse_prefix` |
| `offload` | 前缀 KV 拷出后关闭源上下文，再恢复进新会话并重放尾部；同引擎恢复与全量预填一致，再与基线比较 | `prompt`, `reuse_prefix` |
| `embed` | 每个文本的向量（绝对值/相对误差 + cosine） | `texts` |
| `media` | 多模态回答文本完全一致 | `prompt`, `media` |
| LoRA | 在 `completion` 上加 `adapters`；可选 `verify_scale_zero`、`require_effect` | `adapters` |

`reuse_prefix` 只决定回退的 token 数：harness 取提示自身的前 N 个 token 作为缓存前缀，避免 BPE 边界导致的字符串前缀与 token 前缀不一致。

## 容差

同一份 GGUF、同一份库、同一线程数时，基线与现场运行应当非常接近；提交的容差为 logits `1e-6`、embedding `1e-6`、cosine `0.999999`。算法：

- logits 摘要要求 argmax 与 top token id 完全一致，数值满足 `|a-b| <= abs + rel*max(|a|,|b|)`；sum/L2 用同一容差。
- embedding 逐元素使用同样公式，并要求余弦相似度不低于 `embedding_cosine`。
- 文本、贪心 token、媒体回答、适配器效果按精确相等比较。

升级 llama.cpp 导致数值变化时，先确认变化可解释，再重录基线。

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
# 自定义清单、报告或基线位置
task parity SUITE=benchmark/parity.yaml REPORT=.local/parity-report.json BASELINE=benchmark/baseline/parity.json
# 重录基线（需要真实模型和固定库）
task parity:record
```

`go test ./internal/parity` 覆盖路径解析（`${VAR:-fallback}` 与 `hf://` 缓存查找）、基线的记录/比较/摘要漂移与 required 规则；`task docs:check` 检查文档链接与任务名。

完整跑一遍矩阵需要六份文本/多模态资产和音频资产：

| 变量 | 用途 |
| --- | --- |
| `TINGLY_QWEN` / `TINGLY_QWEN3` | Qwen2.5-0.5B Q8_0、Qwen3-0.6B Q8_0 |
| `TINGLY_EMBED` | bge-small-en-v1.5 Q8_0 |
| `TINGLY_VLM` / `TINGLY_MMPROJ` | SmolVLM-256M Q8_0 与视觉 mmproj |
| `TINGLY_LORA` | astrotrust Qwen2.5 LoRA |
| `TINGLY_AUDIO` / `TINGLY_AUDIO_MMPROJ` | LFM2-Audio-1.5B Q8_0 权重与音频 mmproj；未导出时从本机 Hugging Face 缓存按固定摘要解析 |
| `TINGLY_AUDIO_FILE` | 音频用例的 WAV；未导出时使用仓库内 `benchmark/media/audio-quick-brown-fox.wav` |

音频资产已固定：`ggml-org/LFM2-Audio-1.5B-GGUF` 的 Q8_0 权重（`adbe4997…e214`）与 mmproj（`e6f0d0c7…af65f`）写在清单里，缺失时用 `task fetch` 拉进本机缓存即可；对拍只读缓存、不下载。WAV 是随仓库提交的合成语音，LFM2-Audio 的转写结果为 "The quick brown fox jumps over the lazy dog."。

表格写到 stderr，JSON 报告默认写到 `.local/parity-report.json`。任一执行用例失败时进程非零退出；`required` 中的用例 skip 记为失败。

`go test ./internal/parity` 使用内存假引擎/假观察覆盖：比较逻辑能发现 logits、token、文本、向量与工具调用的偏移；缺失资产 skip；required skip 失败。`task docs:check` 检查文档链接与任务名。

## 当前基线（2027-01-02）

[benchmark/parity.yaml](../benchmark/parity.yaml) 的 `engines` 为 `{a: baseline, b: llamart}`，`required` 固定全部十二个用例（含 `lfm2-audio`），容差为 logits/embedding `1e-6`。基线由 `task parity:record` 在 Linux amd64 CPU、Go 1.26.12、llama.cpp b13865（v1.3.0，2027-01-02 重录）上录制，模型为 Qwen2.5-0.5B/Qwen3-0.6B Q8_0、bge-small-en-v1.5 Q8_0、SmolVLM-256M Q8_0、astrotrust LoRA 与 LFM2-Audio-1.5B Q8_0；12 个用例全部 pass。相对 b13368 基线，重录后除 `pin` 与 `created` 外所有用例的 token、logits 与向量逐值相同（b13368 相对 b13171 亦如此）。随后 `task parity` 12 pass、0 fail。

| 用例 | 覆盖 |
| --- | --- |
| qwen25-logits | 首步 logits 摘要与贪心 token |
| qwen25-chat / qwen25-tools | 生产模板、采样、原生 grammar 工具调用 |
| qwen25-prefix / qwen25-offload | KV 截断复用与序列状态恢复 |
| qwen25-kv-q8 | q8_0 KV 缓存 |
| qwen3-thinking-on / qwen3-thinking-off | thinking 渲染与采样 |
| bge-embed | 池化 embedding 向量 |
| smolvlm-vision | mtmd 图像路径 |
| qwen25-lora | 适配器效果与 scale 0 |
| lfm2-audio | mtmd 音频投影、WAV 解码/重采样与转写 |

对拍只覆盖 CPU、单序列、短输出，不测量吞吐、GPU 放置或并发调度。它验证的是公共 `llama` 包的表面与数值；生产加载器 `internal/backend/llamacpp` 的完整路径由 `task e2e`（`-llama` 让文本步骤也走 llama.cpp）、`task soak` 和 `internal/runtime` 的真实模型测试覆盖。GPU 路径的首次真机验收命令见 [yzma 退役记录](yzma-retirement.md#剩余风险必须真机验收)。
