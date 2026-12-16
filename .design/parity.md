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
| 向量 | `Model.Embed`，返回按 L2 归一化的向量 |
| 多模态 | 可选 `MediaModel.Answer`，提示中的 `{{media}}` 由引擎替换为模型实际标记。支持图像；音频等未接通的格式返回 `ErrUnsupported` 并记为 skip |
| 适配器 | `Options.Adapters`，每个会话创建时应用 |

yzma 侧的实现是 [llamacpp/parity.go](../internal/backend/llamacpp/parity.go)：复用 `initLlama`、`loadLlamaWeights`、生产 `generation.Model` 和 `decodeLlama`，只在缺少原生调用的地方补上 logits、embedding、mtmd 和 LoRA 的薄封装。没有任何现有路径被改写。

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

相对路径按用例文件所在目录解析，`${VAR}` 在运行时展开。模型、投影器、适配器、媒体文件或环境变量缺失时，相关用例标记为 skip 并给出具体原因，不记为失败。

| kind | 比较内容 | 主要字段 |
| --- | --- | --- |
| `completion` | 提示 token、首步 logits、贪心 token、文本 | `prompt`, `max_tokens`, `add_bos`, `kv_type` |
| `chat` | 生产路径的可见文本、token 数、停止原因 | `messages`, `tools`, `thinking` |
| `prefix` | 同引擎 KV 截断复用与全量预填一致，再跨引擎比较 | `prompt`, `reuse_prefix` |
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
# 迁移候选：把用例文件里的 engines.b 改成 llamart，然后重跑同一命令
```

表格写到 stderr，JSON 报告默认写到 `.local/parity-report.json`。任一执行用例失败时进程非零退出；skip 不改变退出码，但会在表格末尾列出原因。

## 基线

2026-12-16，Linux amd64 CPU，Go 1.27.0，yzma v1.35.0，llama.cpp b13171。完整记录见 [HISTORY](../HISTORY.md#2026-12-16--后端对拍基线)。

| 用例 | 结果 |
| --- | --- |
| qwen25-logits / qwen25-prefix / qwen25-kv-q8 / qwen25-lora | pass，logits 与复用路径逐位一致 |
| qwen25-chat / qwen25-tools / qwen3-thinking-on / qwen3-thinking-off | pass，文本与 token 数一致 |
| bge-embed | pass，三组向量逐位一致 |
| smolvlm-vision | pass，mtmd 图像回答一致 |
| lfm2-audio | skip，本机未固定 LFM2-Audio 权重和投影器；yzma 引擎也尚未接通音频 |

LFM2-Audio 用例已写入矩阵，audio 媒体目前返回 `ErrUnsupported`，所以即使补齐权重也只会 skip。接通音频（WAV 解码与 `mtmd.BitmapInitFromAudio`）是后续工作，届时该用例无需改 harness。

`go test ./internal/parity` 使用内存假引擎验证：相同实现全部通过；故意偏移 logits、生成 token、文本、向量或工具调用会被报告为失败；忽略适配器的实现会在 `adapter_effect` 阶段失败；缺失权重和环境变量会 skip。这保证 harness 不是恒真。

## 验证

```sh
CGO_ENABLED=0 go test ./...
CGO_ENABLED=0 go vet ./...
task parity
```

对拍只覆盖 CPU、单序列、短输出，不测量吞吐、GPU 放置或并发调度。原生库 ABI 与进程级崩溃风险仍由 [执行边界](execution.md)约束。
