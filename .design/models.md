# GGUF 识别与模型适配

模型选择集中在 [internal/model](../internal/model/inspect.go)。TB 决定身份、别名和协议，Infer 决定如何解释权重、渲染对话、开放能力，计算后端负责加载并运行模型图。

GGUF 头统一由公共包 [gguf](../gguf/doc.go) 读取（2026-12-27 取代 aikit `gguf`）：Resolve/Describe/投影/LoRA 适配器检查解析已读入的 32 MiB 有界头部，放置用的 `TensorSizes` 用 `gguf.Open` 只读文件头并跳过元数据值（不再 mmap 整个文件）。与 aikit v2.2.1 的对拍（已随工作流 G 删除；张量首尾相接的检查保留为 `gguf/real_files_test.go`，`TINGLY_GGUF_FILES` 指向文件或目录）覆盖本机 15 个真实 GGUF（Qwen2.5 0.5B Q8_0/Q4_K_M、Qwen3 0.6B、SmolLM2 Q8_0/Q4_K_M、bge-small、Qwen2.5 LoRA、SmolVLM 与 mmproj、Qwen2.5-VL-3B 与 mmproj、LFM2-Audio 与 mmproj、SD-Turbo、SDXL-Turbo）：元数据键与值、张量名、形状和存储字节全部一致，且各文件张量按对齐首尾相接、正好结束于文件末尾；`Describe`、`Resolve`（Info、KV 几何、Weights、分词器）、`ResolveProjector` 与 `TensorSizes` 在替换前后输出逐字相同。分卷 GGUF 仍按 `split.count` 拒绝。新读取器比旧路径严格，只拒绝 llama.cpp b13368 `gguf_init` 同样拒绝的文件：重复键或张量名、非 u32 或非 2 的幂的 `general.alignment`、超过 4 维、元素数超过 int64；已知类型的最内维不是整块时不计算字节（旧 `ReadWeights` 只要求总元素数整块）。

```mermaid
flowchart LR
  F[可信 GGUF] --> H[完整 SHA-256 与有界头部]
  H --> I[内置 ID 或内容派生 ID]
  H --> T[分词器与通用模板模块]
  I --> M[model.Spec]
  T --> A[适配器] --> M
  M --> P[infer.Inspect 返回 ModelInfo]
  M --> R[runtime 检查设备与预算]
  M --> G[generation 渲染与解析]
  R --> B[llama.cpp]
  G --> B
  TB[TB 原生调用] --> R
```

## 文件身份与信任

- `Open` 和目录入口默认允许部署方提供的清单外文件。旧版本依赖固定摘要控制准入的部署应使用 `OpenPinned`、`OpenPinnedDirectory` 或 worker 的 `-pinned-only`。严格模式在解析前查权重完整摘要；设置 mmproj 时还要求投影摘要与该权重在清单中的条目一致，未知投影会被拒绝，错误包含投影文件路径。目录每次重载都执行同样检查。
- [内置清单](../internal/model/catalog.go)保留原六个 API ID 和已知后端限制，每条可附带一个投影摘要；两个模型可共用同一投影，投影按文件摘要识别，不因引用它的模型而复制身份。仅固定投影的条目可留空 ID，权重继续使用内容派生 ID，因此新增投影不会改变既有路由。SmolVLM-256M 的视觉权重与 mmproj、LFM2-Audio-1.5B 的音频权重与 mmproj 均已入清单，音频投影记录为 `audio-projector` 角色。新文件使用 `gguf-<名称或架构>-<SHA-256 前 24 位十六进制>`，名称转为小写 ASCII，连续非字母数字折叠成连字符，最长 32 字符。改名不改变路由，重新量化或修改元数据会产生新 ID。TB 对外别名可保持 `local-chat`。
- 描述中的 `Identity` 对权重与投影的 `role:digest` 行取 SHA-256，与图像模型的多文件组合摘要一致；`SHA256` 仍只是权重摘要，公开 ID 只在权重变化时改变。mmproj 是 `RoleProjector` 组件，记录摘要与大小；只含音频编码器的投影使用 `RoleAudioProjector`（`audio-projector`），同时含视觉编码器时沿用 `projector`。重命名投影不改变身份，替换内容则改变。
- [目录](../internal/runtime/directory.go)每次扫描重新解析权重与投影；默认摘要缓存会复用未变化文件的摘要，`-strict-digest` 时才重新计算完整摘要。仅当权重、模板与投影摘要均相同时复用实例、分词器、缓存与准入槽；权重相同但投影内容改变时拒绝整次更新，避免同一 ID 静默换用新投影。配置的投影文件即使位于扫描目录内也不作为模型。拒绝重复 ID、与旧快照 ID 冲突的新摘要，以及解析或加载失败的整次更新。文件应只读，发布时原子重命名。后端会按路径重新打开文件，检查到加载期间禁止并发替换。
- **并行扫描**　目录扫描用[有界池](../internal/parallel/parallel.go)同时解析检查点与投影，合计最多 4 个任务（受 `GOMAXPROCS` 限制）。每个解析只持有一个 32 MiB 有界头部、1 MiB 读缓冲和分词器临时内存，峰值约 `workers × 33 MiB`，与文件大小无关，因此不按文件大小调整并发；完整权重不会同时驻留。解析结果仍按目录顺序逐项校验（投影声明、ID 冲突、重复、模板变化），错误与串行版本一致：投影错误优先，其余由第一个失败的文件决定。解析失败会停止派发新的哈希任务，但已启动的任务会先完成并回收，不在调用返回后留下 goroutine。新实例的加载（映射权重、预留设备与准入预算）仍串行执行，避免多份权重同时驻留和准入计数交错；整次更新要么全部发布，要么保持旧快照。基准与逐文件测量见 [directory_bench_test.go](../internal/runtime/directory_bench_test.go) 和 [实验记录](../HISTORY.md#2026-12-16--目录模型并行摘要与解析)。
- **冷启动阶段**　[ResolveConfigured](../internal/model/inspect.go) 先读取 32 MiB 有界头部，然后一边用独立 goroutine 流式计算整文件 SHA-256，一边用已读头部解析 GGUF、构建 Go 分词器并选择模板与适配器；摘要仍覆盖每个字节，严格模式没有放宽。`resolveOptions` 的 `Trace` 按 `stat`、`header`、`gguf`、`tokenizer`、`template`、`digest` 上报耗时，`-timing` 把它们从 debug 提升为 info。目录扫描的每条阶段记录另带 `model`（检查点文件名）与 `workers`（并发上限），每次扫描结束写一条 `model_scan`，含 `models`、`workers`、总 `duration_ms`（含串行加载）与 `ok`。独占打开期间头部只读一次，摘要直接使用已读前缀，不再 seek 重读。
- **摘要缓存**　服务进程默认复用未变化文件的整文件摘要：解析层收到的路径来自运营方配置（权重、投影、LoRA 与生图组件）或 `-model-dir` 扫描（包括指向共享 HF 缓存的硬链接），都在运营方文件系统的信任边界内，所以默认覆盖这些路径；如果有下载器或其他进程可能原地改写它们，应使用 `-strict-digest`。`-digest-cache` 把范围收窄到显式目录，`-strict-digest` 关闭复用、每次读取全部字节，两者互斥。进程内按绝对路径记录，键为大小、mtime、设备号与 inode（inode 为 0 的挂载不使用缓存）；任一项变化就删除条目并重新计算；rename 替换会改变 inode，因此原子发布的文件不会复用旧摘要。缓存的假设是运营方只做原子替换：原地改写并恢复大小与 mtime 会命中旧摘要，所以模型目录必须由运营方控制。`-pinned`/`pinnedOnly` 准入始终忽略缓存并读取全部字节；未启用 `-digest-cache-file` 时，新进程首次打开、隔离 worker 与 `-inspect` 也重算。图像模型的每个组件按同一规则缓存，`VerifyImageSpec` 在 worker 侧始终重算。摘要值不变：缓存复用同一个 SHA-256，严格与缓存路径的 ID、模板摘要和组合身份由测试逐项比较。
- **持久摘要缓存（opt-in）**　`-digest-cache-file PATH` 或 YAML `spec.runtime.digestCacheFile` 把受信目录内的摘要写入一个跨进程文件；默认关闭，目录相对配置文件解析。`-strict-digest`、显式空 `-digest-cache` 与 pinned 准入忽略它，strict 模式既不读取也不写入。文件是 JSON，含 `schema` 与条目数组；条目键为解析后的绝对路径、设备号、inode、大小与 mtime（纳秒），值为完整 SHA-256。每次查找都重新 stat 打开的文件路径并要求所有键字段完全一致，任一不符就删除条目、重新摘要并在写入时覆盖；绝不接受部分匹配。缓存文件用同目录临时文件加 rename 原子替换，权限 0600；父目录必须已存在且是目录，缓存路径本身必须是普通文件而非符号链接。条目上限 4096，文件上限 1 MiB； oversized、截断、损坏或未知 schema 的文件会被丢弃并重建。多个进程通过 `PATH.lock` 上的 flock（Windows 为 LockFileEx）以短超时串行化读改写；拿不到锁或锁不可用时降级为进程内缓存与重新摘要，不会让打开失败。状态与 `/metrics` 暴露是否启用以及持久命中和未命中计数（`digest_cache_persistent`、`digest_cache_persistent_hits_total`、`digest_cache_persistent_misses_total` 等）。
  **信任边界**：缓存文件只能证明写入时的字节摘要。能写该文件、又能保持某个文件的设备号、inode、大小与 mtime 的人，可以影响该文件的准入判断。因此它必须放在只有部署运营方能写的目录（推荐与模型目录同级），绝不要放在 `/tmp` 等全局可写位置；需要以“读取全部字节”作为准入凭证时使用 `-strict-digest` 或 `-pinned-only`。新进程首次打开在缓存命中时只读一个小文件，实测见 [HISTORY](../HISTORY.md)。
- **SHA-256 吞吐与依赖**　严格模式的成本是单流 SHA-256：分块压缩链无法并行，必须读取全部字节。标准库在 amd64 上按 SHA-NI、AVX2、通用实现依次分派，在 arm64 上使用 Armv8 SHA2 指令。本机（Xeon E5-2698 v4，AVX2、无 SHA-NI、无 AVX-512）实测内存缓冲约 290 MB/s、645 MiB 文件流式约 280 MB/s，645 MiB 约需 2.3–2.4 s；`GODEBUG=cpu.avx2=off` 后降到 143 MB/s，确认走的是 AVX2。对照 `github.com/minio/sha256-simd` v1.0.1：同一机器同缓冲 292–293 MB/s（文件 283 MB/s），arm64（qemu 模拟）两者也在 5% 内，摘要逐字节一致。因此不新增依赖——标准库已经是同类向量实现，第三方库只会增加 go.sum 与升级负担，不能降低每字节成本。可降低的是“重复读取不变文件”，即缓存；这也是默认开启缓存、同时保留 `-strict-digest` 的原因。
- **并行组件与惰性分词器**　权重与投影在不同 goroutine 中同时计算摘要；目录扫描的多个检查点经 `parallel.IndexedFailFast` 以最多 4 个 goroutine 并行解析，失败后不再派发新任务但仍回收在途任务；图像模型的 diffusion、text encoder、vision、VAE 与多个 LoRA 适配器通过 [parallel.Indexed](../internal/parallel/parallel.go) 以最多 4 个 goroutine 并行校验，结果与错误顺序同串行一致。选择 llama.cpp 内置 renderer 的检查点（`-llama-template` 或 GGUF 声明的内置名）在解析时不需要 Go 词表，`Spec.Tokens` 暂时为空，`AttachTokens` 在加载前后端入口补齐；生成仍用该词表解码输出。嵌入-only 模型保持原有的空词表语义。

- `Inspect` 无需动态库，顺序读取全文件计算摘要，解析窗口最多 32 MiB，另有分词器与元数据内存开销。检查包括单文件模型类型、架构、上下文、嵌入矩阵、首层归一化和词表行数，允许嵌入矩阵填充。内嵌分词器由自持 `tokenizer` 包读取。M17 起使用[模板模块](templates.md)解析来源，通用 Jinja 在生成时执行。检查不验证所有张量数据，也不保证后端支持该量化、图或硬件。

## 本地模型目录与内存指引

[`catalog/models.yaml`](../catalog/models.yaml) 随二进制嵌入，供 `setup`、`plan`、`doctor` 与 `eval` 共用。每个条目固定仓库、40 位提交、文件路径、字节数、SHA-256（取自 Hugging Face LFS oid）、许可证与硬件类别，并给出 `min_ram_gib` 和 `recommended_ram_gib`：默认上下文（文本 2048 token，嵌入 512）下的权重、KV 缓存与工作区开销向上取整，最低值是单个实例健康运行的下限，推荐值给操作系统与其他程序留出余量。

加载器继续拒绝会移动或越界的条目：`revision` 必须是完整 40 位小写提交，`sha256` 必须是 64 位小写十六进制，名字唯一且只能是小写字母、数字、`.`、`_`、`-`，目标文件名不得含路径分隔符；RAM 指引必须为正且推荐值不低于最低值。测试覆盖这些规则、新条目的固定元数据以及 RAM 判定（未知、低于最低、偏紧、充足）。

| 短名 | 模型 / 量化 | 权重文件 | RAM 最低 / 推荐 |
|---|---|---|---|
| `smollm2-135m` | SmolLM2 135M Instruct Q8_0 | 138 MiB | 1 / 2 GiB |
| `bge-small` | BGE Small English v1.5 Q8_0（嵌入） | 35 MiB | 1 / 2 GiB |
| `qwen2.5-0.5b` | Qwen2.5 0.5B Instruct Q8_0（默认） | 644 MiB | 2 / 4 GiB |
| `qwen3-0.6b` | Qwen3 0.6B Q8_0 | 610 MiB | 2 / 4 GiB |
| `smolvlm-256m` | SmolVLM 256M Q8_0 + 投影 | 266 MiB | 2 / 4 GiB |
| `qwen2.5-vl-3b` | Qwen2.5-VL 3B Instruct Q4_K_M + Q8_0 投影（OCR 备选） | 2.6 GiB | 6 / 12 GiB |
| `qwen3-vl-2b` | Qwen3-VL 2B Instruct Q8_0 + Q8_0 投影（通用视觉/OCR 备选） | 2.1 GiB | 4 / 8 GiB |
| `glm-ocr` | GLM-OCR Q8_0 + Q8_0 投影（OCR 推荐） | 1.3 GiB | 4 / 8 GiB |
| `llama-3.2-3b` | Llama 3.2 3B Instruct Q4_K_M | 1.9 GiB | 4 / 8 GiB |
| `gemma-3-4b` | Gemma 3 4B Instruct Q4_K_M | 2.3 GiB | 4 / 8 GiB |
| `phi-4-mini` | Phi-4-mini Instruct Q4_K_M | 2.3 GiB | 4 / 8 GiB |
| `qwen3-4b` | Qwen3 4B Q4_K_M | 2.3 GiB | 4 / 8 GiB |
| `sd-turbo` | SD-Turbo Q8_0 单文件（图像） | 1.9 GiB | 4 / 8 GiB |
| `lfm2-audio` | LFM2-Audio 1.5B Q8_0 + 投影 | 1.5 GiB | 4 / 8 GiB |
| `whisper-base` | Whisper Base ggml（语音转文字） | 141 MiB | 1 / 2 GiB |
| `whisper-small` | Whisper Small ggml（语音转文字） | 465 MiB | 2 / 4 GiB |
| `whisper-large-v3-turbo` | Whisper Large-v3 Turbo Q5_0 ggml（语音转文字） | 547 MiB | 2 / 4 GiB |
| `qwen3-8b` | Qwen3 8B Q4_K_M | 4.7 GiB | 8 / 16 GiB |

`hardware: speech` 与 `audio` 不同：`audio` 是经 mtmd 投影在聊天端点"听懂"音频的模型，`speech` 只做语音转文字。`setup --model whisper-*` 下载并校验权重、安装或校验固定版本 whisper.cpp 运行时（`--no-lib` 时跳过并警告），不写 `service.yaml`、不运行 `plan`，改为打印带 `TINGLY_INFER_DIR` 与 `WHISPER_LIB` 的 `task whisper:transcribe` 命令，见[语音转文字](audio.md)与[首次运行](setup.md)。

托管服务用 `speech:` 块声明 speech 模型（`path`、`library`、`threads`、语言、`maxBytes`/`maxSeconds`），而不是文本的 `path` 或 `image:` 块；该模型只出现在 `/v1/audio/transcriptions`，`/v1/models` 标记 `capabilities.transcriptions=true`。speech 实例总是运行在受监管子进程里，详见[服务集成](audio.md#服务集成第二阶段)与[故障隔离](isolation.md)。

`setup` 头部打印该指引（如“needs about 4 GiB RAM (8 GiB recommended); you have 16 total, 8 available”），不足时追加警告；公共 `setup.Plan` 返回同一份 `RAMFit` 与警告；`setup --dry-run` 只显示模型、文件、运行时与 RAM 指引，不下载、不写文件、不建目录。`plan` 在配置条目（或模型所在 `models/<短名>/` 目录）匹配目录条目时输出 `memory:` 行与 JSON `ram` 字段；`doctor` 以 `ram` 检查分级：未知为主机信息、低于最低为错误、低于推荐或可用内存低于最低为警告。刷新条目仍按 `models.yaml` 顶部注释从 Hugging Face API 读取提交、LFS 大小与 oid，再运行 `go test ./catalog`。

## 适配规则

[适配器](../internal/model/adapter.go)按架构、预分词器、模板共同选择，忽略文件名和展示名。以下为当前策略上限，实际能力由 Runtime.Capabilities 和部署策略进一步限制。

| 适配器 | 输入编码与后端 | 工具与思考 | 序列回退 |
|---|---|---|---|
| qwen2、qwen3、qwen35 | ChatML，优先 Go 分词，内置 Q8_0 与 Q4_K_M 均走 llama.cpp | 根据模板开放工具，后两者按模板开放思考 | 前两者允许 |
| smollm2 | llama 架构、smollm 预分词、ChatML；自持分词器支持 `smollm` 预分词，适配器仍保持 libllama 原生编码 | 仅文本 | 允许 |
| llama3 | llama 架构和 llama3 模板；自持分词器支持 `llama-bpe`，适配器仍保持 libllama 原生编码 | 仅文本 | 允许，尚待真机权重验证 |
| inkling2 | inkling2_loop、专用预分词与模板，单序列，窗口至多 512 | 适配器生成通道头和调用语法参数 | 关闭 |
| generic | 可使用 Jinja、llama.cpp 内置名或显式 raw | 仅文本 | 通用文本路径允许 llama、qwen2、qwen3、hunyuan-dense |
| embedding | 编码器嵌入模型：读取 `<arch>.pooling_type`（mean/cls/last）与 `<arch>.embedding_length`，无需聊天模板，libllama 分词与池化 | 仅嵌入 | 关闭 |

嵌入适配器只在 llama 后端开放。编码器架构（BERT 系列等）或没有 `blk.0.attn_norm.weight` 解码器张量时，识别阶段要求池化元数据，`Spec.Tokens` 保持为空，避免加载仅支持 llama/gpt2 的 Go 分词器；`Runtime.Capabilities` 报告 `embedding` 与 `embedding_only`。带池化元数据的解码器聊天模型保留原适配器并额外开放 Embed。声明 embedding 宽度与 `token_embd.weight` 第一维（或加载后的 `llama_model_n_embd_out`）不一致时拒绝该文件。

自持分词器对不支持的预分词声明 `PreTokenizerDecline` 并拒绝编码时，适配器将该模型交给 llama.cpp。llama.cpp 原生编码只对受信的模板段识别特殊 token。输出仍由自持分词器和模板解释。模板来源耗尽、无法渲染、结构化 Inkling 元数据冲突时报错。无序列回退时 TB 启动传 `PREFIX_SLOTS=0`。模型的 context 和 max_context 分别反映声明窗口和适配器上限，运行时仍有 8192 个 token 位置的总预算。

新增模型先运行 `task inspect MODEL=...`。现有规则匹配时无需新增摘要。新增行为应在 model 中补判定、模板策略和反例测试，再用真实权重验证生成、流式、工具和允许的缓存路径。仅需稳定短 ID 或严格准入时才扩充清单。

## 多模态输入（mtmd）

llama.cpp 的 mtmd 负责视觉与音频投影，不需要逐架构的模型代码。文本模型与 mmproj 投影文件分开存放，由部署方在描述中声明：

- 单模型：`-mmproj /path/mmproj.gguf`
- 托管模型：YAML 的 `spec.models[].mmproj` 或 JSON 清单的 `mmproj`，相对路径按配置文件目录解析
- Go：`CPUOptions.MMProj`

只有 llama 后端接受该选项，设置后自动选择 llama 后端。加载前校验投影文件是多模态 GGUF 并按 b13865 的 `clip.has_vision_encoder`、`clip.has_audio_encoder` 读出编码器；旧投影没有这两个键时回退到 `general.type`/`clip.vision.projection_dim`。随后计算完整 SHA-256。加载成功后 `ModelInfo.Vision`/`ModelInfo.Audio` 与 `Capabilities.Vision`/`Capabilities.Audio` 按投影实际包含的编码器为真，`/v1/models` 分别上报 `capabilities.vision`/`capabilities.audio`。`ModelInfo.Projector` 记录投影组件的角色、摘要与大小。`Inspect` 不读取投影文件，因此只检查文本权重时两者均为假。

图像与音频都只允许出现在 user 消息，且同一请求只能使用其中一种；每个请求至多 4 张图或 4 段音频，每段编码后至多 8 MiB（音频解码另受 1670 万采样上限约束）。媒体按内容块顺序渲染，见[图像输入](generation.md#图像输入)与[音频输入](generation.md#音频输入)。媒体请求不使用前缀池，也不复用显式会话的 KV，每次重新预填充。投影文件与权重一样属于部署方信任的输入。严格模式（`-pinned-only`、`OpenPinned`、`OpenPinnedDirectory`）要求投影摘要出现在该权重的清单条目中，未声明投影的条目不能搭配投影；只带文本权重的条目仍可按权重固定。目录模式把一个 `-mmproj` 应用于目录内每个模型，严格模式下每个权重都必须声明同一投影。清单固定 SmolVLM-256M 与 LFM2-Audio-1.5B 的权重和各自 mmproj，测试覆盖共享投影、未知投影、音频投影、目录换投影与重命名。音频解码在 no-CGO 构建中支持 WAV 与纯 Go MP3；AAC 等其它压缩格式没有解码器，请求会被拒绝而不是转码，见[音频输入](generation.md#音频输入)。

## OCR 入口（GLM-OCR / Qwen3-VL / Qwen2.5-VL）

每个领域接入一个可直接使用的经典模型；OCR/文档理解推荐 [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR)（MIT），保留 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)（Apache-2.0，通用视觉/OCR 备选）与 [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)（Apache-2.0，3B 备选）。三者都复用已有 llama.cpp mtmd 视觉路径，不新增引擎、ONNX 或逐架构模型代码：

- **固定条目**　`catalog/models.yaml` 的 `glm-ocr` 来自 `ggml-org/GLM-OCR-GGUF` 提交 `65a42de1`，Q8_0 权重 `950,433,408` B（SHA-256 `45bc244a…50b1`）加 Q8_0 投影 `484,403,648` B（SHA-256 `9c4b58e3…141f`）；`qwen3-vl-2b` 来自 `ggml-org/Qwen3-VL-2B-Instruct-GGUF` 提交 `ea6a1105`，权重 `1,834,427,296` B（SHA-256 `b7802e29…3c39`）加投影 `445,053,056` B（SHA-256 `69066c8f…9e7b`）；`qwen2.5-vl-3b` 仍是 `ggml-org/Qwen2.5-VL-3B-Instruct-GGUF` 提交 `5037fcf1`，Q4_K_M 权重 `1,929,901,056` B（SHA-256 `d02fe9b6…6c12`）加 Q8_0 投影 `844,757,728` B（SHA-256 `980c9b2f…b904`）。`setup`/`doctor` 按同一组摘要安装与校验；`task ocr:fetch` 经 `hfcache` 拉取并校验（默认 GLM-OCR，`CATALOG=qwen3-vl-2b` 或 `qwen2.5-vl-3b` 拉取备选）。
- **入口**　`task ocr IMAGE=...` 调用 [script/example/ocr](../script/example/ocr/main.go)：用 `CPUOptions.MMProj` 打开权重与投影，把图片和提示词作为一条 user 消息交给 `Runtime.Chat`，打印识别文本。长期服务仍是 `task start -- -mmproj ...`，与 SmolVLM 相同，`/v1/models` 报告 `capabilities.vision`。
- **模板**　GLM-OCR 的 GGUF 模板以字面量 `[gMASK]<sop>` 开头，并用 `visible_text` 宏渲染消息内容。Jinja 沙箱现在支持 `macro`（所有宏调用共享 64 层深度预算，递归会变成渲染错误而不是栈溢出），字面量前缀原样保留；这是通用模板处理，不按模型名特判，见[模板](templates.md)。
- **评测**　`eval/suites/ocr.yaml` 用三张 640×360 提交图片（英文发票、中文收据、表格）断言编号、金额、商品与表格数值；图片由 [script/ocr/gen-fixtures.py](../script/ocr/gen-fixtures.py) 离线生成，字体与生成方法记录在脚本与 [套件说明](../eval/suites/README.md)。`task eval SUITE=ocr` 自动解析模型、投影与 llama.cpp；三个模型的 CPU 基线分别保留在 `eval/baselines/ocr.glm-ocr.llama-b13368.json`、`ocr.qwen3-vl-2b.llama-b13368.json` 与 `ocr.qwen2.5-vl-3b.llama-b13368.json`；b13865 已重录 GLM-OCR 与 Qwen3-VL-2B 的同名 `llama-b13865` 文件（输出一致），Qwen2.5-VL-3B 保留 b13368。
- **候选对比**　下表是同一套 8 用例在固定主机（80 线程 Xeon E5-2698 v4、无 GPU、共享 loadavg≈4–16）上的实测；时间与内存来自 `tingly-infer eval --suite ocr` 的用例耗时之和与 `/usr/bin/time -v` 峰值 RSS。
- **取舍与限制**　GLM-OCR 是专用 OCR/文档解析模型：在同一套件上 8/8，比 Qwen3-VL-2B 小 37%、峰值 RSS 低 42%，速度相当，因此作为以 OCR 为主的默认。它不像 Qwen3-VL 那样兼顾非 OCR 的图片问答；需要通用视觉问答时用 `qwen3-vl-2b`。三者都会归一化标点或在模糊扫描上补出看似合理的字段，票据/表单抽取仍应人工复核低置信字段。腾讯 HunyuanOCR 同样 8/8、1.8 GiB，但 Tencent Hunyuan Community License 把 EU、UK、韩国排除在 Territory 之外并附加 AUP 与分发义务，不能作为面向所有用户的默认；因此只记录为“许可证可接受时最轻的 8/8 选项”，不进入 catalog。LightOnOCR-2 总是返回整页 markdown/HTML，4/8（字段问答与短答案用例失败）；PaddleOCR-VL 的 GGUF 只是识别子模型，完整文档流程还要 PP-DocLayoutV4；dots.ocr、DeepSeek-OCR、Qianfan-OCR 都比基线更重。GOT-OCR2.0 没有 llama.cpp 架构/投影，GGUF 只供 CrispEmbed，且解码器继承 Qwen1.5-0.5B 的非商业研究许可，因此不采用。PP-OCRv5 是 Paddle/ONNX 流水线，引入它等于新增 ONNX 运行时；这类经典 OCR 管线应由 Tingly Box 的外部 API 承担，Infer 只保留[生成](generation.md#图像输入)里的 mtmd 能力。
- **验证**　`task eval SUITE=ocr`（CPU 基线见上述三个基线文件）；`CGO_ENABLED=0 go run ./script/check all` 覆盖目录条目、套件加载与文档链接。

候选对比（同一套 8 用例，`task eval SUITE=ocr`；时间为用例耗时之和，模型加载不计）：

| 候选 | 规模（权重 + 投影） | 许可 | llama.cpp 路径 | 准确率 / 时间 / 峰值 RSS |
|---|---:|---|---|---|
| `glm-ocr`（推荐） | 0.95 + 0.48 GB Q8_0 | MIT | `glm4` + `PROJECTOR_TYPE_GLM4V` | 8/8，63 s，1.6 GiB |
| `qwen3-vl-2b`（通用视觉/备选） | 1.83 + 0.45 GB Q8_0 | Apache-2.0 | `qwen3vl` + `PROJECTOR_TYPE_QWEN3VL` | 8/8，64 s，2.7 GiB |
| `qwen2.5-vl-3b`（备选） | 1.93 GB Q4_K_M + 0.84 GB | Apache-2.0 | `qwen2vl` + `QWEN25VL` | 8/8，131 s，4.4 GiB |
| HunyuanOCR（腾讯） | 0.58 + 0.73 GB Q8_0 | Tencent Hunyuan Community（Territory 排除 EU/UK/韩国，AUP） | `hunyuan_vl`（llama.cpp PR #21395） | 8/8，65 s，1.8 GiB |
| LightOnOCR-2-1B | 0.64 + 0.45 GB Q8_0 | Apache-2.0 | `PROJECTOR_TYPE_LIGHTONOCR` | 4/8（字段问答返回整页 markdown/HTML） |
| PaddleOCR-VL-1.8（百度） | 0.94 + 0.88 GB | Apache-2.0 | `paddleocr` + `PADDLEOCR` | 未跑套件：GGUF 是识别子模型，整页流程需 PP-DocLayoutV4（Paddle 运行时） |
| dots.ocr | 1.89 + 1.34 GB | MIT | `dots1`（PR #17575） | 未跑：总大小 3.2 GB，不比基线轻 |
| DeepSeek-OCR | 3.13 + 0.45 GB | MIT | `deepseek2-ocr` | 未跑：3.6 GB，不比基线轻 |
| Qianfan-OCR（百度） | 4.70 + 0.35 GB | Apache-2.0 | ggml-org GGUF | 未跑：5.0 GB，不比基线轻 |
| GOT-OCR2.0 | 0.45–1.44 GB，无 mmproj | Tongyi Qianwen 研究许可（非商业） | 无 arch/projector | 不在 llama.cpp 路径内 |
| PP-OCRv5 mobile | ONNX/Paddle | Apache-2.0 | 无 | 需要 ONNX/Paddle 运行时，违反无 ONNX 约束 |

## LoRA 适配器

[加载器](../internal/backend/llamacpp/helpers.go) 通过自持 `llama` 包已绑定的 `llama_adapter_lora_init`、`llama_set_adapters_lora` 和 `llama_adapter_lora_free` 使用 llama.cpp 原生适配器。不需要新增内核或启用 CGO；适配器只对 llama 后端开放。

一个模型实例可配置多个适配器，它们随实例加载、被所有请求共享、随实例释放：

```yaml
models:
  - id: qwen
    path: ../.local/qwen.gguf
    adapters:
      - name: astro
        path: ../.local/astro-lora.gguf
        sha256: f3a2f7bf...  # 完整 64 位十六进制
```

- 描述符只有名称、路径和完整 SHA-256。路径相对 YAML/JSON 清单解析；名称限 1–64 个 `[A-Za-z0-9._:-]` 字符且每组唯一。摘要必填，加载时对整文件重新计算，缺失或不符的适配器记为失败。JSON 清单使用同名 `adapters` 数组。图像模型不接受适配器。
- 加载前读取有界 GGUF 头，要求 `general.type=adapter`、`adapter.type=lora`、`general.architecture` 与已加载模型一致，且所有 `blk.N` 不超过模型层数。llama.cpp 随后核对张量名和形状；任一失败只影响该适配器，模型继续提供基座服务。适配器失败在 Status 中保留原因和文件字节数，命名它的请求得到明确错误。
- 请求通过 `ChatOptions.Adapter`（名称）和 `ChatOptions.AdapterScale`（0–16）选择。HTTP 字段为 `adapter` 和 `adapter_scale`，省略 scale 时默认 1；Go 调用方必须显式设置 scale。scale 为 0 等价于基座模型（KV 与基座共用分区），负数或非有限值被拒绝。
- 适配器请求使用私有 KV context，不加入共享批处理：一个 context 只能有一组适配器，混批会串扰。代价是批处理模式下适配器请求少一层合并；显存预算和容量上限需要容纳额外的 context。
- KV 与适配器和 scale 相关。[前缀缓存与显式会话](prefix.md#缓存隔离) 把适配器名称和 scale 作为缓存条目的变体参与匹配；基座、不同适配器和非零 scale 永不共享 KV，scale 0 与基座等价并共用分区。跨适配器继续使用旧会话句柄返回 ErrStale；ForgetSession、ForgetPrefixes 和 ForgetIdentity 仍按所有者/范围/身份清除全部变体。
- Status 的 `lora_adapters` 按名称报告 `state`（loaded/failed）、`error`、`bytes`、`requests`、`failures` 和 `load_failed`。自动 Metal 规划、手动显存权重估算和隔离 worker 预留都把适配器文件字节计入，并为批处理模式多预留一组并行 context。
- 空闲卸载、LRU 淘汰或重载会释放适配器缓冲区；下次加载按清单重新读取并校验摘要。替换文件内容需要新的清单和重启；摘要不符时该适配器失败而模型仍可用。摘要校验和 llama.cpp 的再次打开之间存在替换窗口，运营方只应用原子重命名发布完整文件，不要在加载期间原地修改。

**背景**　llama.cpp 的上下文级适配器接口能让一份基座权重服务多个租户或用途，但适配器与基座不匹配时会产生无意义输出，KV 也会随适配器变化。

**决策**　适配器作为模型实例的一部分管理：清单按模型声明、摘要固定、随实例加载和释放；基座元数据在原生加载前校验；坏适配器只拒绝指名请求。不把适配器并入共享批处理，KV 缓存按适配器与 scale 分区。

**影响**　同一设备可共享一份基座并快速切换适配器，代价是批处理模式下每个适配器请求占用独立 context，且清单变更后需要重载实例或重启。一个请求只能选择一个适配器。

**验证**　假后端覆盖选择、未知名称、失败适配器和 KV 分区；真实 Qwen2.5-0.5B 与 2 MiB LoRA 验证输出变化、scale=0 等价基座、前缀/会话隔离、坏基座元数据和实例重载。设置 TINGLY_QWEN、TINGLY_LORA 和 YZMA_LIB 后运行 `go test -count=1 -run '^TestLoRA' ./internal/runtime`。实测记录见 [HISTORY](../HISTORY.md)。

## 清单外回归

使用 [SmolLM2 135M Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf)，SHA-256 为 `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`。设置 TINGLY_SMOL_Q4 和 YZMA_LIB 后执行：

```sh
CGO_ENABLED=0 go test -count=1 -run '^Test(UnpinnedSmol|UnpinnedReload)$' . ./internal/runtime
task tb:start MODEL="$TINGLY_SMOL_Q4" LIB="$YZMA_LIB" TB_CONFIG=.local/tb-smol
```

按 [原生调用](../NATIVE.md#一键启动) 使用对应配置目录取得测试令牌，运行 TestBoxCacheUsage。未设置环境变量时真实模型测试跳过，普通测试使用内存构造的 GGUF 头。

## 分词一致性

公共根包 [tokenizer](../tokenizer/doc.go) 是自持的纯 Go 分词器，不引用 `internal/...`，只依赖标准库、`golang.org/x/text/unicode/norm` 与公共 [gguf](../gguf/doc.go) 包（GGUF 词表经 `gguf.Read` 的 `MetadataOnly` 只读元数据段、只解码分词器键，其他值跳过；`LoadGGUF` 读取上限 512 MiB，`LoadGGUFBytes` 以传入切片为界）。它从 GGUF 内嵌元数据、Hugging Face `tokenizer.json` 或 `tokenizer.model`（SentencePiece ModelProto 或 GLM-4 tiktoken rank 文件）读取词表、合并表、归一化与预分词设置，查询特殊 token，并用 `Encode`/`EncodeSegments`/`Decode`/`DecodePiece`/`TokenText`/`NewStream` 完成编码、解码和流式解码。入口包括 `Load`（按目录、`tokenizer.json`、`tokenizer.model`、GGUF 魔数自动分派）、`LoadGGUF`、`LoadGGUFBytes`、`LoadJSON`、`LoadJSONBytes`、`LoadModel`、`LoadSentencePiece` 与 `LoadTiktoken`。模型层（`Spec.Tokens`）、模板选择、生成层、MLX 脚本与评测工具都使用该包；llama.cpp 后端继续使用其原生编码。

- 流水线：byte-level BPE（GPT-2、Qwen、SmolLM2/SmolLM3、Llama-3/3.2、Phi-4、StarCoder2、OLMo、Falcon、DeepSeek-V2/V3/R1）与 SentencePiece byte-fallback BPE（llama/SPM，含 `<0xNN>` 字节回退与分数优先合并；Llama-2/Phi-3 的 `Prepend ▁` + `Replace` 空格、Mistral/Mixtral 的 `Metaspace`、Yi 的 `Replace` 无 `Prepend` + decoder `Strip`、Gemma 2/3 的 `Split{" "}` `MergedWithPrevious`）。预分词器由注册表选择：`qwen2`/`qwen2.5`/`qwen`（cl100k，1 位数字上限，NFC）、`qwen35`（Qwen3.5 的 cl100k 变体：`[\p{L}\p{M}]+` 允许组合记号留在字母段内，排除于标点段；1 位数字上限，NFC）、`llama-bpe`/`llama3`/`llama-v3`（cl100k，3 位数字上限，ignore_merges，无归一化）、`smollm`（GPT-2 原始正则 + 逐数字切分，无归一化）、`gpt-2`/`gpt2`/`default`、`gpt-4o`（o200k）、`inkling2`（o200k + ignore_merges）、`flint`、`mellum2`、`dbrx`、`tekken`（`mellum2` 已按 llama.cpp 修正为 GPT-2 原始正则 + 逐数字，而非 cl100k），以及本轮新增的 `starcoder`、`olmo`、`falcon`、`deepseek-coder`、`deepseek-llm`、`deepseek-v3` 与别名 `deepseek-r1-qwen`、`qwen4`、`falcon3`、`mpt`、`phi-2`。`tokenizer.model` 另有两类加载器：SentencePiece ModelProto（BPE、identity 归一化、允许 dummy prefix；非特殊 piece 全为 USER_DEFINED 时按 SentencePiece 的贪婪最长匹配编码，如 InternLM3）与 GLM-4 的 tiktoken `<base64 token> <rank>` 文件（cl100k + byte-level BPE，按 rank 合并）。`tokenizer.json` 的 `Split` 正则按形状分类；多阶段 `Sequence` 按完整阶段表识别（DeepSeek 五段 Split + 逐数字、DeepSeek 3 的数字/CJK/带 `(?!\S)` 的分段交替、Falcon 的标点/GPT-2/数字段/三位分组），改变任一阶段即拒绝；支持 `Digits{individual_digits}`、纯 `ByteLevel{use_regex}` 与 Phi-4 的 `Removed`+`invert`（等价 `Isolated`，因为已注册交替覆盖全部字符）。Hugging Face 正则的 `\s`/`\S` 是 Unicode White_Space，编译前只在字符类外翻译成 Go 的等价字符类（类内出现即拒绝）。GGUF preset 沿用 llama.cpp b13865 的行为：`olmo` 不做 NFC（与带 NFC 归一化器的 `tokenizer.json` 路径不同），`deepseek-llm` 自 b13865 起与 HF DeepSeek-V2 一样逐数字切分（b13368 曾用 `\p{N}+` 分组）。
- 显式拒绝：未知 `tokenizer.ggml.pre`、无法识别的 `Split` 正则/节点形状（含不支持的 SPM 预分词节点与未知多阶段组合）、不支持的归一化器（含 SentencePiece 非 identity/nmt_nfkc 的普通化、`remove_extra_whitespaces=true`、`escape_whitespaces=false`、非 BPE 模型）、带 `single_word` 的新增 token，以及 `normalized` 与 `lstrip`/`rstrip` 同时出现的组合不会被静默猜测；`normalized:true` 本身按 HF 两阶段语义支持。词表仍可加载与解码（供原生后端解码输出与词表查询），但 `PreTokenizerDecline()` 给出原因，`Encode`/`EncodeSegments` 返回 `ErrUnsupportedPreTokenizer`；适配器据此路由到 llama.cpp。
- 特殊与新增 token：从 GGUF `token_type`、`tokenizer.json` 的 `added_tokens` 或 `tokenizer_config.json` 的 `added_tokens_decoder` 构建最长匹配 trie（`.model` 路径按 HF 慢速分词器的方式在原文中匹配这些 token）。`normalized:true` 的 token 在归一化后的文本中匹配（先按 `normalized:false` 切分原文，再逐块归一化，再匹配其独立归一化后的表面，例如 `Prepend ▁` 下 `<s>` 匹配 `▁<s>`）；Llama-2、DeepSeek、OLMo 依赖该语义。`Segment{Text, Special}` 区分可信模板标记与用户内容：`SetContentMarkers` 让内容段匹配非特殊新增 token，同时把模板结构标记保留为字面文本，防止用户输入伪造 `<|im_end|>` 等控制 token。支持 `lstrip`/`rstrip`（含跨 segment 边界）、NFC/NFKC/NFD/NFKD 归一化、GPT-2 bytes-to-unicode 映射、SPM `▁` 前缀/空格规则、decoder `Strip` 的前导空格数量，以及 GGUF/配置文件中的 BOS/EOS/PAD/UNK 与 turn 标记。
- 集成方式：`internal/model.Spec.Tokens` 是 `*tokenizer.Tokenizer`；解析与 `AttachTokens` 构建自持分词器，模板选择用它的 `ChatTemplate`/`Has`/`TokenText` 恢复 BOS/EOS 与模板标记，生成层用 `EncodeSegments` 编码控制段和内容段、用 `NewStream` 解码输出、用 `TokenText` 生成语法掩码。当时的 GoInfer decoder 接收预编码的 id（该后端已于 2026-12-27 删除）。llama.cpp 原生编码（`NativeTokenizer`）与后端路由保持不变：SmolLM2 与 llama3 虽已在自持分词器中通过参考验证，仍由 libllama 编码以维持对拍零回归。
- 与 goinfer 分词器的边界（2026-12-27）：生成、模板、模型与基准代码都不再 import `goinfer/tokenizer`。原先残留的 `goinfer/chat` 已由 [internal/chat](../internal/chat/doc.go) 取代，其 `Segment` 就是自持 `tokenizer.Segment`，转换层已删除；GoInfer 后端也已移除，`go list -deps` 中不再出现 `goinfer/tokenizer`。
- 语料与参考数据在 [internal/model/testdata/tokenizer](../internal/model/testdata/tokenizer)。`corpus.json` 由生成器和 Go 测试共读；`<模型>.json` 记录参考文本、id、HF 解码文本与逐用例的聊天模板拒绝原因，每份约 15–23 KiB；`assets.json` 固定大模型 tokenizer-only 文件（`tokenizer.json` 或 `tokenizer.model`）的 HF 仓库、revision、文件 SHA-256 与同文件变体列表，由 `script/tokenizer/fetch` 与测试共用。大模型的 `tokenizer.json`/`tokenizer.model` 不入库，只从共享 HF 缓存读取。
- 语料类别：中文、英文、混合、代码、emoji、组合记号（`unicode/combining`，NFC 后仍残留的 Devanagari/泰文/非组合记号，用于固定 Qwen3.5 的 `\p{L}\p{M}` 切分）、空白边界（前后空格、制表符、CRLF、零宽字符、Unicode 空格、NFC 分解）、长重复、特殊标记，以及受支持适配器的聊天模板渲染（system、多轮 user/assistant、两个 assistant 历史轮、末轮 assistant、中文、代码、工具调用重放）；共 32 个文本 + 11 个聊天用例。
- 参考数据由 [script/tokenizer/regen_reference.py](../script/tokenizer/regen_reference.py) 生成：用模型的 `tokenizer.json`（Hugging Face `tokenizers`）、`tokenizer.model`（SentencePiece `sentencepiece` 或 GLM-4 `tiktoken`，`--format` 可覆盖自动检测）编码并记录对应解码文本（SentencePiece 路径按 piece 列表解码并保留 control token 字面，tiktoken 路径用 `Encoding.decode`），用 `tokenizer_config.json` 的 Jinja 模板（缺失时回退到同目录 `chat_template.jinja`）渲染聊天用例（`add_generation_prompt=true`、`enable_thinking=false`）；工具重放沿用系统轮之后历史的约定，系统轮结束标记按家族识别（`<|im_end|>\n`、`<|eot_id|>`、`<end_of_turn>\n`、`</s>`、`<|end|>\n`、`<|endoftext|>`）。`bos_token`/`eos_token` 为 `{"content": ...}` 形式时先解包为字符串；`--allow-chat-decline` 也接受完全没有聊天模板的检查点（Llama-2、Falcon、OLMo、StarCoder2），此时全部聊天用例记入 `chat_declined`，文本 id 与 decode 仍照常校验。模板无法渲染的聊天用例（如 Gemma-3 不支持 `tool` 角色、Llama-3.1 仅支持单工具调用、Mistral v13 模板的 `{% generation %}` 块）在 `--allow-chat-decline` 下记入 `chat_declined` 并在测试中按 decline 统计，而不是伪装成 tokenizer 失败。生成器记录 `--repo`/`--revision`、`format`、对应参考库（`tokenizers`/`sentencepiece`/`tiktoken`）、Jinja2、Python 版本、语料摘要以及 tokenizer/config/chat-template 的 SHA-256；只生成测试数据，运行时不需要 Python 或 CGO。
- Llama-3 另有 [tokenizer/testdata/llama3-bpe](../tokenizer/testdata/llama3-bpe) 小型合成 Llama-3 风格 BPE 夹具（cl100k 正则 3 位数字上限、无归一化、`ignore_merges: true`、特殊 token）及 `tokenizers` 生成的参考 id，由 [script/tokenizer/llama3_fixture.py](../script/tokenizer/llama3_fixture.py) 复现。Go 测试同时验证 `tokenizer.json` 与由同一词表构造的 GGUF（`tokenizer.ggml.pre="llama-bpe"`）两条加载路径；完整 Llama-3.1-8B-Instruct 文件则由 tokenizer-only 参考 `llama-3.1-8b-instruct.json` 覆盖（Llama-3.3-70B-Instruct 共用同一 `tokenizer.json` 与模板）。
- Go 测试分两层：[tokenizer](../tokenizer/tokenizer_test.go) 包内的单元测试覆盖 Unicode/NFC、组合记号切分（Qwen3.5）、空白边界、新增 token 的 lstrip/rstrip、分段编码与控制标记隔离、byte-level 流式解码（跨 token 的不完整 UTF-8）、SentencePiece 字节回退/分数合并与 Gemma Split 预分词器、Llama-2 式 `normalized:true` 两阶段新增 token、Gemma 2 缺少单个 `<0xNN>` 字节片的回退、Yi 的 decoder `Strip`、phi-4 `Removed`+`invert`、DeepSeek/Falcon 多阶段切分与 GGUF preset、SentencePiece ModelProto（BPE/identity/USER_DEFINED 贪婪匹配及拒绝情形）与 tiktoken rank 文件、Mellum2 GGUF 映射、decode-only 拒绝、llama3 合成夹具与错误输入；[internal/model/conformance_test.go](../internal/model/conformance_test.go) 的 `TestTokenizerConformance` 在设置 `TINGLY_QWEN`、`TINGLY_QWEN3`、`TINGLY_SMOL_Q4`（或 `TINGLY_SMOL_Q8`/`TINGLY_SMOL`）时加载本地 GGUF 与 HF 参考逐 id 及解码文本比较，未设置时跳过；[internal/model/conformance_test.go](../internal/model/conformance_test.go) 的 `TestTokenizerJSONConformance` 不需要权重，离线解析缓存中的 tokenizer-only 文件（校验固定 SHA-256）并直接用 `tokenizer.Load(dir)` 与参考比较 id 与解码文本，未缓存的目标按提示跳过。默认 `go test ./...` 不加载权重，缺少大模型文件时只产生跳过；`TestTokenizerGGUFReference` 在设置 `TINGLY_MELLUM2` 时用真实 Mellum2 GGUF 头部的 tokenizer 元数据与参考对拍（跳过 `Resolve`，因为该头部内嵌的模板含 Go 渲染器未实现的 Jinja macro）；`TestLlamaCPPEncodingFamilies` 始终运行，用合成 GGUF 断言 llama3 与 smollm 仍保持 `NativeTokenizer`/`LlamaOnly` 路由。
- 比较方式：文本用例调用 `Encode(text, false)`；聊天用例先用参考渲染文本验证分词器，再用我们的适配器渲染并比较 id；仅文本适配器（SmolLM2）跳过工具重放提示的 Go 渲染对比，但仍逐 id 比较参考渲染文本。每个用例同时比较 `Decode(参考 ids)` 与 HF 解码文本；不一致时报告首个差异位置、两侧 id 窗口及其解码文本，并按类别汇总 exact/mismatch/decline 与 decode 计数；模板拒绝的聊天用例显式列为 decline。
- 结果（`tokenizers` 0.23.2、`sentencepiece` 0.2.3、`tiktoken` 0.14.0，2026-12-22）：43 个语料用例（32 文本 + 11 聊天）在自持分词器下，GGUF 路径的 Qwen2.5-0.5B-Instruct Q8_0、Qwen3-0.6B Q8_0、SmolLM2-135M-Instruct Q8_0 均为 43/43 id 与 decode 一致；tokenizer-only 路径 25 个目标全部通过：Qwen2.5-7B（覆盖 14B/32B/72B 与 Qwen2.5-Coder-7B/32B）、Qwen3-8B（覆盖 4B/14B/32B/30B-A3B/235B-A22B）、Qwen3.5-27B（覆盖 9B/35B-A3B）均 43/43；Llama-3.1-8B 42/42 + 1 个聊天模板 decline（覆盖 Llama-3.3-70B 与 Llama-3.2-1B/3B）；Gemma-3-27B 38/38 + 5 个 decline；Mistral-Small-3.1-24B 32/32 + 11 个 decline；Llama-2-7B 32/32 文本 + 11 个无模板 decline；Mistral-7B-Instruct-v0.2（覆盖 Mixtral-8x7B）32/32 + 11 个 decline；Mistral-Nemo 38/38；Phi-3-mini-4k 43/43；Phi-4 38/38；DeepSeek-V2-Lite、DeepSeek-V3、DeepSeek-R1 各 38/38；Falcon-7B、StarCoder2-3B、OLMo-7B、SmolLM3-3B、Gemma-2-9B（覆盖 2B/27B）各 32/32 文本；Yi-1.5-6B 43/43；Mellum2.1-12B-Instruct 32/32 文本 + 11 个无模板 decline（真实 Q8_0 GGUF 头部 `pre=mellum2` 同样 32/32）；ChatGLM3-6B 38/38 + 5 个 decline；InternLM2.5-7B-Chat 43/43；InternLM3-8B-Instruct 43/43（全 USER_DEFINED 贪婪匹配）；GLM-4-9B-Chat 38/38 + 5 个 decline（tiktoken）。Qwen2.5 思考用例断言适配器拒绝。llama3 合成夹具 15/15 与 HF 参考一致（`tokenizer.json` 与 GGUF `pre=llama-bpe` 两条路径）。Qwen2.5 Q8_0 上 100 KiB 中英混合提示（约 2.6 万 token）本机编码约 25 ms。SmolLM2 与 llama3 的适配器路由保持 libllama 编码，因此对拍与评测输出不变。`assets.json` 固定的仓库/revision 与文件摘要见 [tokenizer/README.md](../tokenizer/README.md) 与 [script/tokenizer/README.md](../script/tokenizer/README.md)；`task tokenizer:fetch` 只下载 tokenizer 文件（经 `hfcache`，支持 `HF_ENDPOINT`/`HF_HUB_OFFLINE`），`task tokenizer:conformance` 运行无权重测试。
- 性能基线与横向对比（2026-12-20）：[tokenizer/README.md](../tokenizer/README.md) 给出家族 × 自持 / llama.cpp b13368 / HF 参考的覆盖与支持表（哪些有已提交参考、哪些仅能解析或拒绝），以及固定语料 [benchmark/tokenizer/corpus.json](../benchmark/tokenizer/corpus.json)（23 用例：CJK、英文、代码、emoji、空白边界、聊天分段、约 1k/4k/8k token 长提示）上的基准方法、重录/对比命令和本机基线表；实现位于 [internal/tokenizerbench](../internal/tokenizerbench) 与 [script/tokenizer/bench](../script/tokenizer/bench/main.go)（`task tokenizer:bench`），报告 schema 为 `tingly-infer/tokenizer-bench-v1`，基线与设计见[自描述产物](benchmarks.md#自描述产物统一元数据)与[分词器基准](benchmarks.md#分词器基准)。Qwen2.5 与 SmolLM2 上自持分词器与 HF 参考均 23/23 一致，llama.cpp 在 Qwen2.5 的 NFC 分解组合字符用例上有 1 个差异（其余一致）。`tokenizer.Version = "v1"` 记录在报告与文件名中，编码/解码行为变化时递增。2026-12-27 起基准不再测量旧 `goinfer/tokenizer`（随 GoInfer 依赖一并移除）；移除前在 Qwen2.5-0.5B、Qwen3-0.6B Q8_0 上它与自持分词器 23/23 用例的编码 id 与解码文本摘要完全一致，SmolLM2 上按预期拒绝（未知 `smollm` 预分词器）。已提交的 2026-12-20 基线 JSON 仍保留历史 `goinfer` 行。
- Qwen3 关闭思考时的历史骨架：上游 `goinfer/chat` 在每条 assistant 历史消息前写空 `<think>` 骨架，而模型的 HF 模板只在生成提示（及末轮 assistant）写入。适配器现在按 HF 模板渲染历史，见[模板的 Qwen3 多轮历史](templates.md#qwen3-多轮历史与思考骨架)。该差异不再被测试跳过：新增 `chat/multi-turn-history` 用例逐 id 比较。上游行为记录为候选报告，未提交 issue（需用户同意）。
- 维护流程：语料、模型分词文件或 `tokenizers` 版本变化时重跑生成器，审阅参考文件差异后提交。参考文件变化本身就是需要解释的信号。生成器命令与合成夹具说明见 [script/tokenizer/README.md](../script/tokenizer/README.md)。
