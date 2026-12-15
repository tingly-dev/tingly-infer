# MLX 接入的重新评估

2026-12-15 的调研，回答“MLX 已支持不少模型，Infer 能否接上 MLX”。2026-12-14 的结论是[不采用 MLX 后端](execution.md#不采用-mlx-后端)：mlx-c 只提供数组与算子，模型图在 mlx-lm（Python）和 mlx-swift-lm（Swift）里，用 Go 接 mlx-c 就要逐架构重写模型图。此后 [#20](https://github.com/tingly-dev/tingly-infer/pull/20) 增加了[受监管子进程](isolation.md)，于是有了另一种可能：不在 Go 里写模型图，而是把 MLX 现成的服务端当作外部引擎进程来管理。用户确认（2026-12-15）每次重写模型图的代价过大，因此本文的重点是复用 MLX 现有模型代码的几种方案。

标注约定：**[事实]** 表示调研时（2026-12-15）在给出链接的源码、发行页或文档中核实过；**[估计]** 是推断或量级判断，尚未测量。本机是 Linux，以下内容都没有在 Mac 上运行过。

## 结论

| 方案 | 结论 |
|---|---|
| (a) mlx-c + Go 模型图 | 不做，与[不做逐架构引擎工作](execution.md#纯-go-路径的定位)的原则冲突，用户已确认 |
| (b) 监管 `mlx_lm.server_v2` 子进程 | 有条件采用：先由真机测量证明值得做，并等 server_v2 进入正式发行版 |
| (c) 预编译 Swift 辅助程序 | 暂不做，第三方实现缺 Anthropic 接口和批处理；自研需要 Swift 与 Xcode 构建链 |
| (d) TB 把 MLX 服务（如 oMLX）当作外部 provider | **现在推荐**，不需要改代码，TB 已支持自定义端点 |

先做的事是 Metal 真机验收，同时用同一负载对比 llama.cpp Metal 与 MLX，见[验证方法](#验证方法)。图像生成仍走 stable-diffusion.cpp，见[与图像生成目标的关系](#与图像生成目标的关系)。

## MLX 生态现状

### 版本与许可

| 项目 | 内容 | 最新版本（日期） | 许可 |
|---|---|---|---|
| [ml-explore/mlx](https://github.com/ml-explore/mlx) | 数组框架（C++/Python） | v0.32.5（2026-11-25） | MIT |
| [ml-explore/mlx-c](https://github.com/ml-explore/mlx-c) | MLX 的 C API | 标签 v0.8.0，无 GitHub Release | MIT |
| [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) | Python 文本模型、生成与服务端 | v0.32.2（2026-10-16） | MIT |
| [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift) | Swift 绑定 | 0.33.1（2026-12-07） | MIT |
| [ml-explore/mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm) | Swift 的 LLM/VLM 模型库 | 3.33.0（2026-11-17） | MIT |
| [Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm) | Python 视觉语言模型 | v0.8.4（2026-12-07） | MIT |
| [mflux-community/mflux](https://github.com/mflux-community/mflux) | MLX 图像生成 | v.0.24.0（2026-10-27，标签原文如此） | MIT |

[事实] 版本与许可取自 GitHub API 的 release 与 license 字段。MLX 的 PyPI 轮子只有 Apple Silicon（macOS 14、15、26、27）、Linux 和 Windows 的构建，`mlx-metal` 轮子约 46–80 MB；mlx-lm 要求 Python ≥ 3.11，并依赖 transformers ≥ 5.7、numpy、sentencepiece、jinja2（见 [PyPI mlx](https://pypi.org/project/mlx/)、[PyPI mlx-lm](https://pypi.org/project/mlx-lm/)）。

### 模型覆盖

- **[事实] mlx-lm**：[`mlx_lm/models`](https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models) 下约 120 个架构，包括 llama、qwen2/qwen3/qwen3_5/qwen3_moe/qwen3_next/qwen3_vl、gemma3/gemma4、deepseek_v3/v32、gpt_oss、glm4_moe、kimi_k25、minimax、nemotron_h、mamba2、rwkv7 等。
- **[事实] mlx-swift-lm**：[`Libraries/MLXLLM/Models`](https://github.com/ml-explore/mlx-swift-lm/tree/main/Libraries/MLXLLM/Models) 约 60 个文本架构，[`MLXVLM/Models`](https://github.com/ml-explore/mlx-swift-lm/tree/main/Libraries/MLXVLM/Models) 约 20 个视觉架构，包括 Qwen2.5-VL、Qwen3-VL、Gemma 3/4。另有嵌入、重排序与约束生成库。覆盖范围是 mlx-lm 的子集。
- **[事实] mlx-vlm**：Python VLM 库，自带 `server/` 目录，其中有 `openai.py` 和 `anthropic.py`。
- **[事实] 图像生成**：mflux [README](https://github.com/mflux-community/mflux#readme) 的模型表列出 Qwen Image（20B，2025-08 起，含编辑）和 Qwen Image 2.1（7.1B + 8B 文本编码器，2026-09 起），另有 FLUX.1/2、Z-Image、FIBO 2 等。mflux 本身没有 HTTP 服务，README 指向第三方的 [mfluxible](https://github.com/wesbiggs/mfluxible)。

### 权重格式

- **[事实]** mlx-community 发布的是 MLX 格式的 safetensors 量化权重（4/8 bit 分组量化，加上 config.json 与 tokenizer）。mlx-lm 加载器只查找 `model*.safetensors`，找不到就报错（[utils.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/utils.py)）。mlx-lm 的 `gguf.py` 只用于导出 F16 GGUF，不用于加载。
- **[事实]** MLX core 的 `mx.load` 和 mlx-c 的 `mlx_load_gguf` 可以读取 GGUF 张量，但只有 Q4_0、Q4_1、Q8_0 映射为原生量化，其余类型（包括 K-quants）会解量化为 float16（[mlx/io/gguf.cpp](https://github.com/ml-explore/mlx/blob/main/mlx/io/gguf.cpp)）。读到的是 llama.cpp 的张量名，没有对应的模型图。
- **结论**：接入 MLX 就要在 GGUF 之外维护第二种权重格式和第二份模型目录（HF 仓库目录结构）。这一点对方案 (b)(c)(d) 都成立，与 2026-12-14 的判断一致。

### 服务端

**[事实] `mlx_lm.server`**（已发行，[SERVER.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md)）

- OpenAI 风格的 `/v1/chat/completions`、`/v1/completions` 和 `/v1/models`。文档明确写着“不建议用于生产，只做了基本安全检查”。
- 没有 API key 或任何鉴权，[server.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server.py) 中搜不到 Authorization。
- 支持连续批处理（`BatchGenerator`，`--decode-concurrency`、`--prompt-concurrency`），不能批的模型或请求改为串行。
- 自动前缀缓存 `LRUPromptCache`（`--prompt-cache-size`、`--prompt-cache-bytes`），按“模型 + token 序列”取最长前缀。
- 量化 KV（`--kv-bits`）时退化为逐个处理请求。

**[事实] `mlx_lm.server_v2`**（实验性，只在 main 分支上，首次提交 2026-11-24，v0.32.2 中没有；[SERVER_V2.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER_V2.md)）

- 同时提供 OpenAI 与 **Anthropic Messages**（`/v1/messages`、`/v1/messages/count_tokens`），`thinking` 与 `output_config.effort` 传给模板。不支持图像、文档、服务端工具、`tool_choice` 为 any 或 tool、结构化输出和末尾 assistant 预填充。文档写明“接口可能随版本变化”。
- `/health` 正常时返回 200，卡住时返回 503 `"stalled"`。客户端断开时取消生成（[api/http.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server_v2/api/http.py)）。
- 解码批默认 32 行，按最长请求填充（没有分页注意力）。默认只监听 127.0.0.1，也没有鉴权。
- 前缀缓存的键只有 token 序列（`fetch_nearest_cache(model=None, tokens=...)`，见 [engine/core.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server_v2/engine/core.py)），不区分调用方。
- 请求中的 `cache_control` 被忽略（[anthropic/schema.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server_v2/api/anthropic/schema.py)）。用量中 `cache_read_input_tokens` 等于自动命中的 token 数，`cache_creation_input_tokens` 恒为 0（[anthropic/outputs.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server_v2/api/anthropic/outputs.py)）。

**[事实] Swift 服务端**

- 官方 mlx-swift-lm 只是库，不带服务端。
- 第三方 [SharpAI/SwiftLM](https://github.com/SharpAI/SwiftLM)（MIT，release b1011，2026-12-14）发布 `SwiftLM-b1011-macos-arm64.tar.gz`，内含 `mlx.metallib`。它只有 OpenAI `/v1/chat/completions`、`/v1/models` 和 `/health`，没有 Anthropic 接口；前缀缓存默认只有 1 个条目；依赖 SharpAI 自己 fork 的 mlx-swift-lm。
- [tijs/mei](https://github.com/tijs/mei)（v1.0.0，2026-12-13）同样提供预编译 tar 包，但 star 很少，且不基于 mlx-swift-lm。

**[事实] oMLX**　[jundot/omlx](https://github.com/jundot/omlx)（Apache-2.0，约 2.6 万 star，最新 v0.8.6rc2，2026-12-13）是目前最有名的 MLX 服务端，同样用 Python 实现（基于 mlx-lm 的 `BatchGenerator` 与 mlx-vlm）。它发布 DMG（内置 Python 运行时，macOS 15+）、Homebrew 包和 Python 轮子。按 [README](https://github.com/jundot/omlx#readme)：

- 同时提供 OpenAI 与 Anthropic `/v1/messages`，支持 API key；绑定非回环地址时，没有 key 就拒绝启动。
- 多模型服务：内存不足时按 LRU 淘汰，可钉住常用模型，支持按模型设置空闲 TTL；还能服务嵌入与重排序模型。
- 分块 KV 缓存支持前缀共享与写时复制，热层在内存，冷层写入 SSD（safetensors），重启后仍可复用。
- 带管理面板和 Admin API。

它在 Mac 上已经实现了 Infer 管理层的大部分功能（冷热加载、LRU、分层 KV 卸载、前缀复用）。[未核实] README 没有说明前缀缓存是否按 API key 或调用方隔离，也没有提到 `cache_control`。

**[事实] 其他**：[vllm-mlx](https://github.com/waybarrios/vllm-mlx)（Apache-2.0，Python），[lmstudio-ai/mlx-engine](https://github.com/lmstudio-ai/mlx-engine)（MIT，Python，没有 Release）。

### 有没有“加载模型并生成”的 C 级 API

**[事实] 没有。** mlx-c 的头文件只覆盖 array、ops、fast、fft、linalg、io、transforms、compile、device、stream、memory、distributed 和 export（[mlx/c](https://github.com/ml-explore/mlx-c/tree/main/mlx/c)），没有模型、分词器或生成循环。稳定的高层 API 只有 Python 的 `mlx_lm.load/generate` 和 Swift 的 `MLXLMCommon`/`ModelContainer`，两者都要求宿主语言的运行时。因此不经 Python 或 Swift、只靠 purego 调用 MLX 模型的路径不存在。

### 性能

公开数据来源杂、配置不一，只能作为量级参考。

- **[转述，未核对原文]** Ollama 0.19（2026-03-30）在 Mac 上把 llama.cpp Metal 换成 MLX。Qwen3.5-35B-A3B 预填充从 1154 升到 1810 tok/s，解码从 58 升到 112 tok/s。但对比的两边量化不同（Q4_K_M 对 NVFP4），且只对内存大于 32 GB 的 Mac 开启（据 [AI Beat 的转述](https://ai-beat.github.io/news/2026/03/ollama-mlx-apple-silicon/)，原文未能直接取到）。
- **[事实，论文]** [arXiv:2601.19139](https://arxiv.org/abs/2601.19139)（vllm-mlx，2026-01，M4 Max）报告 0.6B–30B 模型的吞吐比 llama.cpp 高 21%–87%，16 并发时连续批处理的总吞吐为单请求的 4.3 倍。
- **[事实，博客]** 有测试在 M4 Max 上用 Llama 3 8B Q4_K_M 得到 llama.cpp Metal 领先（1420/71.3 对 1180/65.8 tok/s，预填充/解码），而大模型和 32K 预填充时 MLX 领先（[Contra Collective](https://contracollective.com/blog/mlx-vs-llama-cpp-apple-silicon-local-ai)）。
- **[估计]** 在 M3 及以后的芯片、8B–35B 模型、尤其 MoE 上，MLX 解码通常快 1.2–1.8 倍；小型稠密模型和 M1 上差距很小甚至反转。Infer 目标模型上的实际差距只能靠真机测量确定。

## 接入方案

### (a) mlx-c + Go 模型图：不做

用户已确认不做，这里只给出成本量级。[事实] Ollama 就走了这条路（[ollama/mlx](https://github.com/ollama/ollama/tree/main/mlx) 经 CGO 动态加载 mlx-c，[`mlxrunner/model`](https://github.com/ollama/ollama/tree/main/mlxrunner/model) 下大约 30 个用 Go 写的架构目录）。[估计] 按源码字节数估算，每个架构约 200–4000 行 Go，例如 llama 约 230 行、qwen3_5 约 2800 行、qwen4_exp 约 4200 行，此外还要自己做 KV、批处理和采样。作为对照，mlx-lm 中 qwen3 约 290 行、deepseek_v3 约 610 行 Python。新架构每发布一次都要跟进移植和数值对齐，还需要 CGO 或同等规模的 purego 绑定。Ollama 是专职团队，这个成本不适合 Infer。

### (b) 监管外部引擎子进程

**工作方式**　Manager 为每个副本启动一个 `mlx_lm.server_v2 --model <dir> --port <随机> --decode-concurrency N --prompt-cache-bytes B`。[事实] 这些参数以及 `--cache-limit`、`--prompt-cache-size` 都在 main 分支的 [server_v2/cli.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server_v2/cli.py) 中定义，未发行前可能改名。宿主等待 `/health` 返回 200 才发布实例，用 Anthropic `/v1/messages` 转发原生调用，流式 SSE 再映射回块回调。可复用 [#20](https://github.com/tingly-dev/tingly-infer/pull/20) 的这些部分：

- 子进程启动、退避重启、崩溃计数、`Status.Worker`、`/metrics` 中的 worker 指标，以及 Manager 的 LRU、空闲卸载和热重载。这些按进程而不是按协议工作。
- 静态预留：启动前按“权重大小 + `--prompt-cache-bytes` + `--cache-limit` + 解码批上限”从统一内存账本整块预留，与[隔离模式的预算方式](isolation.md#决策每个副本一个子进程匿名管道加令牌复用内部类型)相同。
- 看门狗：既可以轮询 `/health`（503 stalled 直接判为卡死），也可以看在途请求的 SSE 是否超过 `HangTimeout` 没有事件。

不能复用的是通道与协议：isolation 采用继承的匿名管道和 gob 帧，外部引擎只会 HTTP。需要新增一个 HTTP 客户端适配层，形态是一个新 backend `mlx-server`，与 `llama` 并列。

**留在 Infer 的**：生命周期（冷启动、空闲卸载、LRU、热重载）、准入与优先级（宿主把在途数限制在 `decode-concurrency` 以内，排队在宿主进行）、统一内存账本、请求计时与指标、崩溃重启、身份进入日志而不进入标签、模板之外的协议校验（`max_tokens` 默认值、停止序列等）。

**失去或降级的**

| Infer 能力 | MLX 子进程下 | 依据 |
|---|---|---|
| 显式会话（`ChatSession` KV 句柄） | 不支持。退化为每轮重放完整历史，依赖自动前缀缓存 | [事实] server_v2 没有会话 API |
| 前缀缓存身份隔离 | **默认不成立**：缓存键只有 token，不同身份的相同前缀会互相命中，`cache_read_input_tokens` 与首 token 时延构成跨身份侧信道 | [事实] `fetch_nearest_cache(model=None, …)` |
| `cache_control` 断点、5m/1h TTL、钉住 | 不支持。请求字段被忽略，用量只反映自动命中 | [事实] anthropic/schema.py |
| 分层 KV 卸载、按步组批的批内优先级、逐序列取消 | 卸载与批内优先级不支持；取消只能通过断开 HTTP 连接（server_v2 会取消生成） | [事实] api/http.py |
| 自研模板与工具解析 | 交给 mlx-lm 的模板与 tool parser，输出差异需要单独测试 | [估计] |
| GGUF 目录 | 不适用，需要第二份 safetensors 模型目录与识别规则 | [事实] |
| 图像、文档输入 | server_v2 不支持 | [事实] SERVER_V2.md |

**cache_control 与身份隔离还能成立吗**　照原样不能。可选的做法有三种：

1. **每个身份或租户一个进程**：隔离成立，但每个进程各加载一份权重，统一内存很快耗尽。[估计] 只适合租户很少的场景。
2. **关闭前缀缓存**（`--prompt-cache-size 0`）：隔离成立，代价是多轮对话每轮都要完整预填充。
3. **单租户部署**：声明该实例只服务一个 Identity Scope，宿主拒绝其他身份的请求。

三种做法都要求 Infer 的能力表把该 backend 标成“前缀隔离：无 / cache_control：忽略”，并在策略层对带断点的请求明确拒绝或报告，不能假装支持。在保留 Anthropic 语义的前提下，Infer 能保证的只有：不把跨身份命中算作某个身份的 `cache_read`，以及在多身份实例上拒绝或关闭缓存。

**通道安全**　[事实] server_v2 没有鉴权，只能监听 TCP（127.0.0.1）。本机任何进程都能访问这个端口，这违背了 isolation 选择匿名管道的理由。可选的缓解办法：

- [估计，未验证] 由 Infer 生成一段极小的 Python 启动脚本，用 uvicorn 的 Unix 套接字模式或继承的 fd 启动 server_v2 的 app 对象，套接字放在 0700 目录中。这依赖 server_v2 的内部模块结构，而该结构不保证稳定。
- 在 macOS 上用单独的低权限用户运行。

[估计] 第一种可行，但每次升级 mlx-lm 都要重新验证。

**依赖与部署成本**　需要 Python ≥ 3.11、mlx、mlx-metal 和 transformers 等。[估计] 一个 venv 约 0.5–1 GB。部署可以由 Infer 调用 `uv` 创建固定版本、带哈希锁定的 venv，类似 `task llama:fetch` 的离线复用；但这是第一个 Python 运行时依赖，与“单个 Go 二进制”的部署形态不同。CGO_ENABLED=0 不受影响。

**风险**

- server_v2 是实验接口，必须固定版本或提交。在它进入正式发行版之前不宜依赖。
- 填充式解码批在长短混合请求下浪费显存和算力（[事实] 文档已说明）。
- 每 token 一次 SSE 的开销与 isolation 的 gob 帧相当。[估计] 低于 1%。
- 两套模板与工具解析会带来行为差异。
- 只有 Mac 可以测试，CI 需要 macOS arm64 runner。

**[估计] 工作量**：HTTP backend 适配、能力声明、生命周期接入与假服务端测试约 1500–2500 行 Go；另外还有 venv 安装器和 Mac 真机验收。

### (c) 预编译 Swift 辅助程序

**工作方式**　与 (b) 相同，只是子进程换成 macOS arm64 的原生二进制，以 tar 包加 SHA-256 的形式分发，和 llama.cpp 动态库共用[安装与复用](execution.md#动态库复用)流程，部署时不需要 Python。

**两种来源**

1. **直接使用 [SwiftLM](https://github.com/SharpAI/SwiftLM)**：[事实] 有 MIT 许可的预编译包和 OpenAI 接口；没有 Anthropic 接口，前缀缓存默认 1 个条目（LRU），依赖第三方 fork。[估计] 并发与批处理能力没有文档说明。身份隔离和 cache_control 的问题与 (b) 相同，而且更差，因为只能走 OpenAI 协议，用量拆分更少。
2. **自研一个小型 Swift helper**：在 mlx-swift-lm 的 `ModelContainer` 之上实现 Infer 自己的帧协议（gob 是 Go 专用格式，需改用 JSON 帧），通过继承的匿名管道和令牌握手通信。这样可以复用 isolation 的通道设计，避开开放端口，并能按 Identity 管理 Swift 侧的前缀缓存，因为前缀管理代码由我们编写，而模型图来自 mlx-swift-lm。[估计] 约 1500–3000 行 Swift，外加 Go 侧适配。[事实] SwiftPM 命令行编译不了 Metal 着色器，必须用 Xcode 或 xcodebuild 构建（[mlx-swift README](https://github.com/ml-explore/mlx-swift#swiftpm)），所以发布需要 macOS CI 和签名或公证。

**风险**　mlx-swift-lm 的架构覆盖约为 mlx-lm 的一半，新模型往往先进 Python；Swift 版本跟进需要人力；团队要维护第二种语言和第二条构建链。自研 helper 可以拿回会话与隔离语义，但它实质上是在 Swift 中重做一遍 Infer 的 KV 管理层。

### (d) 不接入，由 TB 把 MLX 服务作为外部 provider

**工作方式**　用户在 Mac 上自己运行 oMLX、`mlx_lm.server`、server_v2、LM Studio（其 MLX 引擎）或 Ollama 0.19+（MLX 路径），在 TB 中添加自定义端点。[事实] TB README 的 Self-hosted 一节已列出 vLLM、SGLang、Ollama、LM Studio、LocalAI 和 Jan，其他服务只要兼容 OpenAI 或 Anthropic，都可以走 Custom endpoint（[tingly-box README](https://github.com/tingly-dev/tingly-box#readme)）。

**留下与失去**　Infer 不参与。鉴权、路由、按用户策略由 TB 负责，这与[协议方向](gateway-usage.md#协议与身份)一致。失去的是 Infer 的冷启动管理、准入、统一账本、身份隔离前缀与指标，但 MLX 服务本来就不提供这些语义，(b) 也只能补回其中的生命周期部分。

**成本**　零代码。风险由用户自己的服务承担。

**安全前提**　[事实] `mlx_lm.server` 与 server_v2 都没有鉴权，默认只监听 127.0.0.1。MLX 服务必须与 TB 在同一台机器上，并保持只监听回环地址，由 TB 负责鉴权。不要用 `--host 0.0.0.0` 让其他机器访问 MLX 端口，跨机器部署应在前面加带鉴权的反向代理。使用说明里须写明这一点。

### Python 实现意味着无法复用吗

不是。mlx-lm、server_v2 和 oMLX 都是 Python，无法链接进 Infer 的 Go 进程（MLX 没有 C 级的模型 API，见上文），所以不能在**库级别**复用。但它们可以在**进程级别**复用：作为子进程或外部服务，通过 HTTP 调用，模型图、权重加载和批处理都由它们完成，Infer 一行模型代码也不用写。(b) 和 (d) 都属于这种复用。代价是：

- 部署要带 Python 运行时。oMLX 的 DMG 和 Homebrew 包已经替用户解决了这一点。
- Infer 只能使用对方协议暴露的能力，会话、身份隔离和 `cache_control` 取决于对方实现。

oMLX 让这个取舍更清楚：它本身就是一个 Mac 上的多模型管理服务。在它外面再套一层 Infer 的 (b) 监管，主要是重复功能，例如两层 LRU 和两本内存账本会互相冲突。因此在 Mac 上用 MLX，最合适的方式是 (d)：TB 把 oMLX（或 mlx_lm.server）当作 provider 来路由。(b) 只在需要“Infer 统一管理 GGUF 与 MLX 两类实例、共用一本内存账本”时才有意义。

## 推荐

1. **现在：选 (d)。** 需要 MLX 速度的 Mac 用户自己运行 MLX 服务（首选 oMLX：有 DMG、API key、Anthropic 接口和多模型管理），由 TB 路由。可以在 [GUIDE.md](../GUIDE.md) 或 TB 文档中补一段说明，不改 Infer 代码。
2. **先补证据：Metal 真机验收**（[路线图](roadmap.md)中已有一行），同时对比 MLX，见下节。只有当 Infer 目标模型上 llama.cpp Metal 明显落后（建议阈值：解码或预填充差 1.3 倍以上，且影响主要场景）时，才进入第 3 步。
3. **有证据后：做 (b) 的最小版本。** 新增 `mlx-server` backend，复用 #20 的监管、预算和指标，固定一个包含 server_v2（或其后继）的正式发行版。第一版只支持单租户实例，前缀隔离与 cache_control 在能力表中声明为不支持，带断点或多身份的请求明确拒绝。Python 依赖由 `uv` 锁定安装。
4. **(c) 留作 (b) 之后的选项**：只有当 Python 部署成为实际阻碍，或需要在 MLX 上保留会话与身份隔离语义时，才评估自研 Swift helper。

## 验证方法

全部需要 Apple Silicon Mac（建议 M3 及以后、内存 ≥ 32 GB），本机 Linux 做不了。

1. 运行 [Metal 真机验收](metal.md#真机验收)，得到 llama.cpp Metal 基线。
2. 选同一模型的两种量化：Qwen2.5-7B-Instruct Q4_K_M（GGUF）与 mlx-community 的 4bit 版本，另加一个 MoE（例如 Qwen3-30B-A3B）。分别启动 `tingly-infer`（llama.cpp Metal）和 `mlx_lm.server_v2`，用同一个 `loadgen` 测并发 1/4/16 下的预填充 tok/s、解码 tok/s、首 token 时延与峰值统一内存，结果写入 [HISTORY.md](../HISTORY.md)。
3. 质量对照：贪心解码下用同一组提示比较输出，并跑[评测套件](benchmarks.md)的一个子集，避免只比速度。
4. 如果进入 (b)，再在假 HTTP 引擎上验证崩溃重启、`/health` stalled 判卡、断开取消、预算预留和多身份拒绝，最后在真机上复测 (b) 相对直连 server_v2 的开销。

## 与图像生成目标的关系

[事实] stable-diffusion.cpp 的文档已有 [qwen_image](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/qwen_image.md)、qwen_image_2.1 和 qwen_image_edit；mflux 也支持 Qwen Image 与 Qwen Image 2.1。两条路线在 Mac 上都能跑 Qwen-Image。

建议不变：图像生成先走 stable-diffusion.cpp + purego。它与 llama.cpp 同属 ggml 体系，Linux、CUDA 和 Metal 是同一条路径，也符合不使用 CGO、由 Infer 提供管理层的方案。mflux 与 mlx-lm 的情况相同：是 Python 库，没有官方 HTTP 服务。如果将来 Mac 上的图像速度不够，可以沿 (b) 的外部引擎 backend 接入一个 mflux 服务进程，但前提同样是真机测量。[估计] 扩散模型的计算受算力约束，MLX 与 ggml Metal 的差距需要实测，不能套用 LLM 解码的数据。
