# MLX 接入的重新评估

2026-12-15 的调研，回答“MLX 已支持不少模型，Infer 能否接上 MLX”。2026-12-14 的结论是[早期的 MLX 决策](execution.md#mlx-后端重新评估-2026-12-15)：mlx-c 只提供数组与算子，模型图在 mlx-lm（Python）和 mlx-swift-lm（Swift）里，用 Go 接 mlx-c 就要逐架构重写模型图。此后 [#20](https://github.com/tingly-dev/tingly-infer/pull/20) 增加了[受监管子进程](isolation.md)，于是有了另一种可能：不在 Go 里写模型图，而是把 MLX 现成的服务端当作外部引擎进程来管理。用户一度确认每次重写模型图的代价过大，因此本文先评估复用 MLX 现有模型代码的几种方案；随后改为 Go 侧模型图 + mlx-c，见[Go 图构建](#go-图构建mlxgo2026-12-15)。

标注约定：**[事实]** 表示调研时（2026-12-15）在给出链接的源码、发行页或文档中核实过；**[估计]** 是推断或量级判断，尚未测量。本机是 Linux，以下内容都没有在 Mac 上运行过。

## 结论

| 方案 | 结论 |
|---|---|
| (a) mlx-c + Go 模型图 | 最初不做；2026-12-15 改为采用，见 [Go 图构建](#go-图构建mlxgo2026-12-15) |
| (b) 监管 `mlx_lm.server_v2` 子进程 | 有条件采用：先由真机测量证明值得做，并等 server_v2 进入正式发行版 |
| (c) 预编译 Swift 辅助程序 | 暂不做，第三方实现缺 Anthropic 接口和批处理；自研需要 Swift 与 Xcode 构建链 |
| (d) TB 把 MLX 服务（如 oMLX）当作外部 provider | **现在推荐**，不需要改代码，TB 已支持自定义端点 |

2026-12-15 又核实了“不依赖 Python、复用 MLX 模型图”的三条路径，离线导出计算图（路径 A）在本机已端到端跑通，作为 Infer 自己接入 MLX 的推荐方向，见[不依赖 Python 复用 MLX 模型图](#不依赖-python-复用-mlx-模型图2026-12-15-验证)。用户随后确定采用路径 A；导出不需要下载权重，图按键在多个检查点间共用，见[导出流水线](#导出流水线2026-12-15)。

先做的事是 Metal 真机验收，同时用同一负载对比 llama.cpp Metal 与 MLX，见[验证方法](#验证方法)。图像生成仍走 stable-diffusion.cpp，见[与图像生成目标的关系](#与图像生成目标的关系)。

## MLX 生态现状

### 版本与许可

| 项目 | 内容 | 最新版本（日期） | 许可 |
|---|---|---|---|
| [ml-explore/mlx](https://github.com/ml-explore/mlx) | 数组框架（C++/Python） | v0.33.0（2026-12-18） | MIT |
| [ml-explore/mlx-c](https://github.com/ml-explore/mlx-c) | MLX 的 C API | 主干 `3a68346`（固定 MLX 0.32.5），MLX 0.33.0 适配见 PR #150 | MIT |
| [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) | Python 文本模型、生成与服务端 | v0.32.2（2026-10-16） | MIT |
| [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift) | Swift 绑定 | 0.33.1（2026-12-07） | MIT |
| [ml-explore/mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm) | Swift 的 LLM/VLM 模型库 | 3.33.0（2026-11-17） | MIT |
| [Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm) | Python 视觉语言模型 | v0.8.4（2026-12-07） | MIT |
| [mflux-community/mflux](https://github.com/mflux-community/mflux) | MLX 图像生成 | v.0.24.0（2026-10-27，标签原文如此） | MIT |

[事实] 版本与许可取自 GitHub API 的 release 与 license 字段。MLX 0.33.0 的 PyPI 轮子覆盖 Apple Silicon（macOS 15、26、27；macOS 14 已停止发布）、Linux（glibc ≥ 2.39）和 Windows，`mlx-metal` 轮子约 46–83 MB；mlx-lm 要求 Python ≥ 3.11，并依赖 transformers ≥ 5.7、numpy、sentencepiece、jinja2（见 [PyPI mlx](https://pypi.org/project/mlx/)、[PyPI mlx-lm](https://pypi.org/project/mlx-lm/)）。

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

**[事实] 没有。** mlx-c 的头文件只覆盖 array、ops、fast、fft、linalg、io、transforms、compile、device、stream、memory、distributed 和 export（[mlx/c](https://github.com/ml-explore/mlx-c/tree/main/mlx/c)），没有模型、分词器或生成循环。稳定的高层 API 只有 Python 的 `mlx_lm.load/generate` 和 Swift 的 `MLXLMCommon`/`ModelContainer`，两者都要求宿主语言的运行时。因此不存在“加载模型目录并生成”的现成 C 接口。但 mlx-c 可以导入 Python 离线导出的计算图（`.mlxfn`）并调用，运行时不需要 Python，见[路径 A](#路径-a离线导出计算图)。

### 性能

公开数据来源杂、配置不一，只能作为量级参考。

- **[转述，未核对原文]** Ollama 0.19（2026-03-30）在 Mac 上把 llama.cpp Metal 换成 MLX。Qwen3.5-35B-A3B 预填充从 1154 升到 1810 tok/s，解码从 58 升到 112 tok/s。但对比的两边量化不同（Q4_K_M 对 NVFP4），且只对内存大于 32 GB 的 Mac 开启（据 [AI Beat 的转述](https://ai-beat.github.io/news/2026/03/ollama-mlx-apple-silicon/)，原文未能直接取到）。
- **[事实，论文]** [arXiv:2601.19139](https://arxiv.org/abs/2601.19139)（vllm-mlx，2026-01，M4 Max）报告 0.6B–30B 模型的吞吐比 llama.cpp 高 21%–87%，16 并发时连续批处理的总吞吐为单请求的 4.3 倍。
- **[事实，博客]** 有测试在 M4 Max 上用 Llama 3 8B Q4_K_M 得到 llama.cpp Metal 领先（1420/71.3 对 1180/65.8 tok/s，预填充/解码），而大模型和 32K 预填充时 MLX 领先（[Contra Collective](https://contracollective.com/blog/mlx-vs-llama-cpp-apple-silicon-local-ai)）。
- **[估计]** 在 M3 及以后的芯片、8B–35B 模型、尤其 MoE 上，MLX 解码通常快 1.2–1.8 倍；小型稠密模型和 M1 上差距很小甚至反转。Infer 目标模型上的实际差距只能靠真机测量确定。

## 接入方案

### (a) mlx-c + Go 模型图：最初不做，2026-12-15 改为采用

用户最初确认不做；2026-12-15 改为采用 Go 侧模型图 + mlx-c，实现与对齐结果见 [Go 图构建](#go-图构建mlxgo2026-12-15)。下面保留当时的成本分析，便于理解为什么最初判断代价过高。[事实] Ollama 就走了这条路（[ollama/mlx](https://github.com/ollama/ollama/tree/main/mlx) 经 CGO 动态加载 mlx-c，[`mlxrunner/model`](https://github.com/ollama/ollama/tree/main/mlxrunner/model) 下大约 30 个用 Go 写的架构目录）。[估计] 按源码字节数估算，每个架构约 200–4000 行 Go，例如 llama 约 230 行、qwen3_5 约 2800 行、qwen4_exp 约 4200 行，此外还要自己做 KV、批处理和采样。作为对照，mlx-lm 中 qwen3 约 290 行、deepseek_v3 约 610 行 Python。新架构每发布一次都要跟进移植和数值对齐，还需要 CGO 或同等规模的 purego 绑定。Ollama 是专职团队，这个成本不适合 Infer。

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
5. **（2026-12-15 补充）Infer 内的 MLX 后端改走路径 A。** 离线导出计算图、运行时经 mlx-c 调用，既没有 Python 运行时，又让会话、身份隔离和 cache_control 留在 Infer，优于 (b) 的子进程转发。第 3 步的 (b) 只在路径 A 的 Mac 验证失败时再考虑，见[推荐与分阶段计划](#推荐与分阶段计划)。

## 验证方法

全部需要 Apple Silicon Mac（建议 M3 及以后、内存 ≥ 32 GB），本机 Linux 做不了。

1. 运行 [Metal 真机验收](metal.md#真机验收)，得到 llama.cpp Metal 基线。
2. 选同一模型的两种量化：Qwen2.5-7B-Instruct Q4_K_M（GGUF）与 mlx-community 的 4bit 版本，另加一个 MoE（例如 Qwen3-30B-A3B）。分别启动 `tingly-infer`（llama.cpp Metal）和 `mlx_lm.server_v2`，用同一个 `loadgen` 测并发 1/4/16 下的预填充 tok/s、解码 tok/s、首 token 时延与峰值统一内存，结果写入 [HISTORY.md](../HISTORY.md)。
3. 质量对照：贪心解码下用同一组提示比较输出，并跑[评测套件](benchmarks.md)的一个子集，避免只比速度。
4. 如果进入 (b)，再在假 HTTP 引擎上验证崩溃重启、`/health` stalled 判卡、断开取消、预算预留和多身份拒绝，最后在真机上复测 (b) 相对直连 server_v2 的开销。

## 不依赖 Python 复用 MLX 模型图（2026-12-15 验证）

用户的目标（2026-12-15）是：保留 Infer 的全部管理层，复用 MLX 的模型图、底层推理和算子，并在这一层集成；运行时不依赖 Python，也不依赖 oMLX 这类服务；Infer 自己具备服务和转换能力；不逐架构手写模型图。本节核实三条候选路径。标注沿用本文约定，另加 **[实测]**，表示本机（Linux x86-64，80 核，MLX CPU 后端）跑过，命令和代码在 [`script/mlxfn`](../script/mlxfn/README.md)。

### 结论速览

| 路径 | 结论 | 运行时依赖 | 逐架构代码 | 必须用 Mac 的部分 |
|---|---|---|---|---|
| A 离线导出计算图（`.mlxfn`），Go 经 mlx-c 调用 | **可行，推荐进入下一阶段**。本机端到端跑通：Go（`CGO_ENABLED=0`，purego）加载导出图与 safetensors 权重，KV 由 Go 持有，Go 里采样，logits 与 Python 参考逐位相同 | libmlx + libmlxc（+ Metal 上的 mlx.metallib），无 Python | 无；按缓存**种类**写导出外观（标准 KV 已验证） | 带 Metal 内核的导出、性能、打包 |
| B Swift 桥（mlx-swift-lm + `@_cdecl`） | 可行但不优先：只能在 macOS 构建（Xcode 编译 Metal），KV 句柄在 Swift 内部，要维护第二种语言和一条 API 变化频繁的依赖 | Swift 运行时 + 桥接 dylib | 无（用 mlx-swift-lm 的模型） | 全部（本机无法验证） |
| C 把 mlx-lm 模型文件转译成 Go | 兜底，不推荐：本质上是拥有逐架构代码，只是由工具生成 | libmlx + libmlxc | 有（生成后入库并逐架构对齐） | 性能 |

### 路径 A：离线导出计算图

**做法**　转换时在一次性的 Python 环境里用 mlx-lm 原样加载模型，传入一个实现了 mlx-lm 缓存协议（`offset`、`update_and_fetch`、`make_mask`）的“外观”缓存，用 `mx.exporter` 把整个前向一步导出成 `.mlxfn`。输入是 token、位置 offset（数组）、每层 K/V；输出是 logits 和新的 K/V。运行时 Go 用 mlx-c 的 `mlx_imported_function_new` / `mlx_imported_function_apply_kwargs` 调用它，不再需要 Python。模型图来自 mlx-lm 本身，没有任何逐架构代码。

**MLX 与 mlx-c 提供了什么**

- [事实] mlx-c 主干（提交 `3a68346`，2026-12-08）的 [`mlx/c/export.h`](https://github.com/ml-explore/mlx-c/blob/main/mlx/c/export.h) 提供导出（`mlx_export_function[_kwargs]`、`mlx_function_exporter_*`）与导入调用（`mlx_imported_function_new/apply/apply_kwargs/free`）。mlx-c 的 CMake 通过 FetchContent 固定 MLX `v0.32.5`。
- [事实] Python `mx.export_function` / `mx.exporter` / `mx.import_function`（mlx 0.32.5）的文档写明：这是实验接口，“旧版本 MLX 导出的函数可能与新版本不兼容”。[MLX v0.32.5 export.cpp](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/export.cpp) 在文件头写入 MLX 版本字符串，但导入时不检查。
- [事实] Python 端有 `metadata` 参数，mlx-c 的导出与导入接口都没有读写 metadata 的函数，所以需要一个旁路的清单文件。
- [事实] 每个原语连同它的 stream（设备类型和编号）一起序列化，导入时映射到同一设备上的 stream（export.cpp 的 `resolve_stream`）。fast 原语（RoPE、SDPA、RMSNorm 等）在追踪时按 stream 决定走融合内核还是回退分解（`use_fallback(Stream)`，见 `mlx/fast_primitives.h`）。所以在 CPU 上导出的图在 Mac 上仍跑 CPU，**要得到 Metal 内核，必须在 Apple Silicon 上以 GPU 为默认设备导出**。
- [事实] `CustomKernel`（`mx.fast.metal_kernel`）在导出注册表里，`state()` 包含内核源码，所以理论上可以导出；gated_delta、ssm、rwkv7 等用自定义 Metal 内核的模型依赖这一点。[估计] 未实测。
- [事实] mlx-c 有统一内存相关接口：`mlx_get_active_memory`、`mlx_get_peak_memory`、`mlx_get_cache_memory`、`mlx_set_memory_limit`、`mlx_set_cache_limit`、`mlx_set_wired_limit`、`mlx_clear_cache`，以及 `mlx_load_safetensors` / `mlx_save_safetensors`。

**LLM 解码需要的能力，逐项核对**

| 需求 | 结果 | 依据 |
|---|---|---|
| 预填充与解码分开 | 支持：同一 `.mlxfn` 内对不同输入形状各追踪一次（`mx.exporter`），按调用时的形状自动选；常量（权重）只存一份 | [实测] 预填充 L=37 与 15 个解码步来自同一文件；未追踪的形状被明确拒绝（“No imported function found which matches”） |
| 动态序列长度（`shapeless`） | **不可用于 LLM**。mlx-lm 模型里 `reshape(B, L, n_heads, -1)` 会把追踪时的 L 写死；`Slice` 原语不能推断输出形状；RoPE、SDPA 原语没有实现 `output_shapes` | [实测] `probe_shapeless.py`：`reshape` 写死、`Slice`、按数组 offset 的 rope、因果 SDPA 失败；`reshape(-1)`、转置、拼接、matmul、`quantized_matmul`、无掩码 SDPA 可用。[事实] `fast_primitives.h` 中 RoPE 与 ScaledDotProductAttention 未覆盖 `output_shapes`；Hugging Face transformers 的 [PR #51346](https://github.com/huggingface/transformers/pull/51346) 同样因 slice/pad/arange 放弃 shapeless，改为逐形状追踪 |
| KV 作为输入输出 | 支持，两种形式都已验证：(1) 拼接增长，每个历史长度一次追踪；(2) **固定容量缓冲区**：每层 `[1, H, CAP, D]`，图内用 `mx.slice_update` 在数组 offset 处写入，并用 `kpos <= offset + i` 掩码。后者只需按（块长 L，容量 CAP）分桶追踪，与上下文长度无关 | [实测] 两种都与 Python 参考逐位一致 |
| 位置 offset 作为图输入 | 支持：`mx.fast.rope` 接受数组 offset，也接受长度为 B 的向量（每行一个 offset，可用于批处理） | [事实] mlx 0.32.5 `rope` 文档；[实测] 标量数组 offset |
| 量化 matmul | 支持：8bit 的 SmolLM2 整图（`QuantizedLinear`、量化嵌入）导出后结果逐位一致 | [实测] |
| 采样在图外 | 支持：图只输出 logits，Go 里做 argmax；可以复用 Infer 现有采样器 | [实测] |
| 权重不放进图文件 | 支持：权重以关键字输入传入（`model.update` 包装），图文件只有 785 KB（2 次追踪，30 层），权重仍是模型自己的 safetensors | [实测] 内嵌权重时 17 次追踪的文件为 148.7 MB（权重 143 MB） |
| 分词与对话模板 | 不在图内。goinfer 分词器直接读 HF `tokenizer.json`，对该模型的渲染提示得到与 transformers 相同的 37 个 token；模板走 Infer 现有 Jinja 渲染 | [实测] `-tokenizer` 选项 |

**本机实测**（[实测]，`script/mlxfn/run.sh`，mlx 0.32.5 + mlx-lm 0.32.2 + mlx-c 主干，模型 [mlx-community/SmolLM2-135M-Instruct-8bit](https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-8bit)，约 143 MB，Python 只用于导出）

| 项 | 拼接增长（权重内嵌，17 次追踪） | 固定缓冲区（权重为输入，CAP=256，L∈{1,64}） |
|---|---|---|
| 图文件 | 148.7 MB | 0.79 MB（权重另存 143 MB safetensors） |
| Go 导入 | 1.1 s | 0.14 s（含加载权重） |
| 与 Python 参考的最大 logit 差（16 个位置） | 0 | 0 |
| 贪心 token | 与 Python 相同 | 与 Python 相同 |
| 解码一步 | 1.11 s | 1.12 s |

- 导出图在 Python 里调用与 mlx-lm 原生前向一样慢（原生 1.11 s/步，导入后 1.13 s/步）；小函数的导入调用开销约 0.04 ms。所以导出本身不增加可见开销。[实测]
- 绝对速度没有参考意义：pip 的 `mlx-cpu` 轮子在 Linux 上链接参考 BLAS（`libblas.so.3.10`），135M 模型每步约 1.1 秒。[实测] Linux 仍由 llama.cpp 承担。固定缓冲区在预填充时多算了填充位置和整个 CAP 的注意力（本机 70 s 对 40 s），Mac 上的代价需实测。[估计]
- **线程**：MLX 0.32 的 stream 按 OS 线程保存。Go 协程会换线程，不锁线程时 eval 报 “There is no Stream(cpu, 0) in current thread”。每个模型实例需要一个 `runtime.LockOSThread` 的专用执行协程，所有 mlx-c 调用经它进行。[实测]
- mlx-c 的输出句柄非空时按赋值写入（`mlx_array_set_`），复用 KV 句柄时不能先释放。[事实] `mlx/c/private/array.h`

**阻碍与风险**

1. **格式不稳定**：`.mlxfn` 是实验接口，跨 MLX 版本不保证兼容，文件中的版本号也不被检查。对策：转换器与运行时固定同一 MLX 版本，清单里记录版本，版本不一致时拒绝加载并提示重新转换。[事实 + 对策为估计]
2. **只能固定形状**：shapeless 不可用，需要按（批大小 B，块长 L，容量 CAP）分桶追踪。按本机数据每次追踪约 0.4 MB（30 层），4×3×5 = 60 次约 24 MB。[估计] 容量分桶后，跨桶时要把 KV 拷到更大的缓冲区。
3. **按缓存种类写外观**：mlx-lm 0.32.2 的 137 个模型文件中，84 个没有自定义 `make_cache`，即使用标准 `KVCache`。其余 53 个里，`KVCache` 出现 46 次、`RotatingKVCache`（滑动窗口）23 次、`ArraysCache`（SSM 与线性注意力，如 qwen3_next、qwen3_5）15 次，另有 `ChunkedKVCache` 等。[事实，按源码计数] 每种缓存需要一个导出外观和一组对齐测试。这是按种类计，不是按架构计。目前只验证了标准 KV。
4. **数据相关的控制流**：调用 `.item()` / `tolist()` 的模型无法追踪（dbrx、prism_hadamard_qwen35 及 cache.py 本身）。MoE 的 `gather_qmm` 路由在固定形状下应可追踪。[事实为计数，MoE 为估计]
5. **批处理未验证**：RoPE 支持每行一个 offset，外观可以按行构造掩码。但 mlx-lm 的 `BatchGenerator` 使用左填充，需要自己的批外观。[估计]
6. **Metal 必须真机**：融合内核、性能、`mlx.metallib` 的加载路径（`mlx_metal_get_metallib_path`）和打包都只能在 Apple Silicon 上做。mlx-c 没有预编译发行，需要我们自己构建 `libmlx.dylib` + `libmlxc.dylib` + `mlx.metallib`。[事实为无发行，其余估计]
7. **数值**：只在一个 135M 模型上做了逐位比较；大模型、bf16、4bit 与 Metal 内核下的误差需要重新对齐。[估计]

### 路径 B：Swift 桥

**做法**　写一个与架构无关的 Swift 动态库，基于 mlx-swift-lm 的 `MLXLLM` / `MLXLMCommon`，用 `@_cdecl` 导出 C ABI：加载、分词、prefill/step（显式 KV 句柄）、缓存保存与恢复、内存统计。Go 经 purego 调用。

**核实的事实**

- [事实] mlx-swift-lm 最新为 3.33.0（2026-11-17），`swift-tools-version: 6.2`，`platforms` 只列 macOS 14、iOS 17、tvOS 17、visionOS 1，没有 Linux（[Package.swift](https://github.com/ml-explore/mlx-swift-lm/blob/main/Package.swift)）。仓库里有 `Libraries/MLXLMCommon/Linux` 目录，[未核实] Linux 支持程度。
- [事实] mlx-swift 0.33.1（2026-12-07）有 Linux 的 CMake 构建（CPU，可选 CUDA）。README 写明 “SwiftPM (command line) cannot build the Metal shaders so the ultimate build has to be done via Xcode”（[mlx-swift](https://github.com/ml-explore/mlx-swift)）。
- [事实] 桥所需的 API 都在 `MLXLMCommon` 中（[源码](https://github.com/ml-explore/mlx-swift-lm/tree/main/Libraries/MLXLMCommon)）：
  - `LanguageModel.callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray`，可以每步显式传入缓存数组。
  - `KVCache` 协议（`offset`、`update`、`state`/`metaState`、`trim`、`copy`），实现有 `KVCacheSimple`、`RotatingKVCache`、`QuantizedKVCache`、`ChunkedKVCache`、`ArraysCache`、`MambaCache`。
  - `savePromptCache(url:cache:metadata:)` / `loadPromptCache(url:)` 以 safetensors 保存与恢复缓存。
  - `ModelContainer`。
  - `MLX.Memory.activeMemory/cacheMemory/peakMemory/memoryLimit/cacheLimit/clearCache()`（[Memory.swift](https://github.com/ml-explore/mlx-swift/blob/main/Source/MLX/Memory.swift)）。
- [事实] 覆盖：`MLXLLM/Models` 有 68 个文件（含少量辅助文件），`MLXVLM/Models` 有 33 个；mlx-lm 主干有 124 个模型目录（0.32.2 发行版为 137 个平铺文件）。qwen3_next、qwen3_5、gpt_oss、nemotron_h、gemma4 都已在 Swift 中。按文件名比对，Swift 缺 deepseek_v32、kimi_linear/k25/k3、glm_moe_dsa、longcat_flash、rwkv7、plamo 系列、seed_oss 等（只按名称比对，[未逐一核实]）。
- [事实] API 稳定性：3.31.3（2026-04-15）是破坏性的 3.0（与分词器、下载器解耦），3.33.0 又有源码级破坏（删除 `compile(shapeless:)` 重载，`sanitize(weights:)` 改为 throws，公开枚举加了 case）（[releases](https://github.com/ml-explore/mlx-swift-lm/releases)）。仓库约在 2025-11 从 mlx-swift-examples 拆出。
- [事实] `@_cdecl` 是带下划线的非正式属性；[SE-0495](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0495-cdecl.md) 引入正式的 `@c`，已接受；[未核实] 是否已随 Swift 6.3 发布。

**[估计] 规模**：C ABI 约 15–25 个函数，Swift 侧 800–1500 行（句柄表、错误转换、流式回调、批处理不在内），Go 侧 purego 绑定 500–800 行。每次 mlx-swift-lm 小版本都可能要改桥。

**本机无法验证**：没有 Swift 工具链，且 Metal 构建需要 Xcode。Linux CPU 上的 Swift 构建也只能证明 ABI 可用，不能说明 Mac 上的行为。

### 路径 C：把 mlx-lm 模型文件转译成 Go

[事实] mlx-lm 0.32.2 的模型文件中位数 238 行，P90 为 584 行（llama 274、qwen3 234、qwen3_next 525、deepseek_v3 555）。写法很规整：`ModelArgs` 数据类、`Attention`/`MLP`/`Block`/`Model` 四个 `nn.Module`，加上 `sanitize` 与 `make_cache`。6 个文件带自定义 Metal 内核（gated_delta、ssm、rwkv7、bitlinear_layers、deepseek_v41、kimi_k3）。

[估计] 转译器需要覆盖 Python 语法子集、`mlx.nn` 层和 mlx-lm 工具函数（rope_utils、switch_layers、cache），生成基于 mlx-c 绑定的 Go 代码。生成的代码要入库，每个架构都要用 Python 参考做 logits 对齐测试，mlx-lm 每次更新后重新生成并审查差异。这与“不逐架构维护模型代码”的原则冲突，与 Ollama 手写 Go 的差别只在于代码由工具生成。路径 A 已经可行，所以 C 只作为 A 在某类模型上无法导出时的兜底。

### Infer 管理层如何套用

| 管理层能力 | 路径 A（导出图 + mlx-c） | 路径 B（Swift 桥） |
|---|---|---|
| Manager 生命周期、LRU、空闲卸载、热重载 | 直接适用：新增一个 backend，加载等于导入图、加载 safetensors、预分配 KV；释放即释放数组并 `mlx_clear_cache` | 直接适用，卸载经桥释放 `ModelContainer` |
| 准入、优先级、按步组批 | 全部在 Infer：调度器按步调用 step。批处理要 B 分桶追踪与批外观（[估计]） | 准入和优先级在 Infer；批处理取决于桥能否一次传入多序列（[未核实]） |
| KV 前缀缓存、身份隔离、cache_control | **完全由 Infer 拥有**：KV 是 Go 持有的数组句柄，`cache.State` 就是一组 KV 缓冲区加 offset。前缀池、Scope/Identity 键、断点钉住都沿用 [prefix.md](prefix.md) | KV 是 Swift 内部对象，Go 只拿句柄；隔离键由 Infer 管，但匹配、裁剪要经桥 |
| 分层 KV 卸载 | `mlx_save_safetensors` / `mlx_load_safetensors` 直接对应 [分层 KV 卸载](prefix.md#分层-kv-卸载) 的负载；指纹加上图与 MLX 版本 | `savePromptCache`/`loadPromptCache`，格式由 Swift 决定 |
| 内存预算（统一内存） | 很合适：权重大小已知，KV 是固定容量缓冲区（`2 × 层数 × H × CAP × D × 字节数`），可以整块预留；`mlx_set_memory_limit`、`mlx_set_cache_limit` 设上限，`mlx_get_active/peak_memory` 做核对 | `MLX.Memory` 同样可用，但 KV 增长在 Swift 内部 |
| [#20](https://github.com/tingly-dev/tingly-infer/pull/20) 的受监管子进程 | 直接适用：worker 进程加载 libmlx，gob 帧、看门狗、重启都不变；MLX 的 abort 只杀 worker | 同 A |
| 指标 | Infer 自己计时；另加 MLX active/peak/cache 内存 gauge | 同 A，内存经桥读取 |
| Anthropic 原生 API | 不变：模板、工具解析、停止序列、用量都在 Infer 生成层，分词用 goinfer 读 `tokenizer.json`（[实测] 与 Python 相同） | 模板与分词可以继续在 Infer，也可以用 Swift 的；两套并存会带来差异 |

### 转换作为 Infer 的工具

> 2026-12-15 更新：用户决定权重直接用 mlx-community 的 safetensors，Python 只留在转换流水线与 CI。下面的“模型包”设想已由[导出流水线](#导出流水线2026-12-15)取代：图与权重分开存放，图按键共享，不再复制权重。

[估计] 设想 `tingly-infer convert mlx <HF repo 或目录>`，产物是一个模型包目录：

- `weights/*.safetensors`：优先使用 mlx-community 已量化的权重（经公共包 [`hfcache`](../hfcache) 查本地缓存并按 LFS SHA-256 校验，未命中才下载），否则调用 `mlx_lm.convert -q` 量化。
- `graph.mlxfn`：按清单中的分桶追踪，不含权重。
- `tokenizer.json`、`tokenizer_config.json`（对话模板）、`config.json`。
- `manifest.json`：MLX 版本、mlx-lm 版本、转换器版本、导出设备（gpu/cpu）、缓存种类、输入输出签名（层数、H、D、dtype、分桶）、各文件 SHA-256。

模型身份取清单的摘要（覆盖权重、图、MLX 版本和设备），作为 KV 指纹与前缀缓存键的一部分，并写入日志而不是指标标签。转换只在离线时使用 Python：Infer 用 `uv` 创建固定版本、带哈希锁定的临时环境，转换完即可删除；运行时只读模型包。图要在目标设备类型上导出，所以 Metal 模型包必须在 Mac 上转换（或由 CI 的 macOS runner 产出）。

### 推荐与分阶段计划

**推荐路径 A。** 它满足用户的全部条件：模型图和内核来自 MLX，运行时没有 Python，不手写模型图，KV、会话、身份隔离、cache_control、分层卸载和预算都留在 Infer。B 作为 A 在 Mac 上性能或覆盖不达标时的备选。C 只做兜底。在 A 的阶段 1 有结论之前，(d)（TB 路由到外部 MLX 服务）仍是 Mac 用户的临时方案。

2026-12-15 稍后用户把方向改为在 Go 里按 `config.json` 与权重头直接构建模型图，运行时同样没有 Python；导出流水线与 `mlx/graph` 保留为 Python 侧的对照（parity oracle）和回退路径，不再是运行时方案。见[模型计划](#模型计划2026-12-15)。

| 阶段 | 内容 | 环境 | 退出条件 |
|---|---|---|---|
| 0（[#26](https://github.com/tingly-dev/tingly-infer/pull/26)） | 核实接口，Linux CPU 上端到端验证 | 本机 | 已完成：逐位一致 |
| 0.5 | 轻量导出流水线：最小工具链、不下载权重导出、图键与共享、分桶、清单与 Go 端匹配，见[导出流水线](#导出流水线2026-12-15) | 本机 | 已完成：仅凭头信息或 config 导出的图，Go 加载真实权重后与 mlx-lm 逐位一致；两个检查点共用一张图 |
| 0.6 | 纯 Go 模型计划 `mlx/plan`：从 `config.json` 与 safetensors 头归一化家族、维度、注意力（RoPE 缩放、滑窗、softcap）、MoE、量化与分词期望，见[模型计划](#模型计划2026-12-15) | 本机 | 已完成：六个家族的真实 config 与头信息通过，未知字段与不支持特性全部报错，golden 与边界用例通过 |
| 1 | 在 Mac 上用 GPU 设备导出 Qwen2.5-7B 4bit、Qwen3-30B-A3B（MoE）、一个滑动窗口模型（gemma3），用同一 Go 程序测预填充/解码 tok/s 与峰值内存，对比 mlx-lm 原生与 llama.cpp Metal（与[验证方法](#验证方法)合并） | **Apple Silicon，≥ 32 GB** | 导出图与 mlx-lm 原生相差 ≤ 5%，且相对 llama.cpp Metal 达到 1.3 倍阈值 |
| 2 | 转换工具已由阶段 0.5 完成；build tag 下的 `internal/backend/mlx`（purego 绑定、锁线程执行器、固定缓冲区 KV 作为 `cache.State`、前缀池、safetensors 卸载、预算）；Linux CPU 上用小模型做正确性测试 | 本机即可（正确性），Mac（性能） | 假库与真实小模型测试通过，接入 Manager 与隔离 worker |
| 3 | 批外观与 B 分桶；`RotatingKVCache`、`ArraysCache` 外观；Metal 打包（dylib + metallib + SHA-256 安装器）；macOS CI | Apple Silicon | 覆盖 3 种缓存种类，并发 1/4/16 达标 |

**需要 Apple Silicon Mac 的部分**：阶段 1 全部；阶段 2 的性能部分；阶段 3 的 Metal 打包与 CI；路径 B 的任何验证。

## 导出流水线（2026-12-15）

**决定**（用户，2026-12-15）：MLX 走路径 A。图由 Python mlx-lm 离线导出成 `.mlxfn`，运行时 Go 经 purego 调 mlx-c，不需要 Python；权重直接读 mlx-community 的 safetensors；Python 只存在于转换流水线和 CI。本节记录如何让导出既轻又快。实现在 [`script/mlxexport`](../script/mlxexport/README.md)（Python，转换期）和 [`mlx/graph`](../mlx/graph)（Go，读清单、匹配、校验）。以下 **[实测]** 均在本机（Linux x86-64，80 核，MLX 0.32.5 CPU 轮子，mlx-lm 0.32.2）。

### 结论

| 问题 | 答案 |
|---|---|
| 最小工具链 | uv + 锁文件，`--no-deps` 只装 mlx、mlx-cpu/mlx-metal、mlx-lm、numpy、tqdm：89 MB，冷装 3–15 s，热装 0.13 s。导出器绕开 `mlx_lm/__init__.py`，不需要 torch、transformers、huggingface_hub |
| 不下载权重能否导出 | **能**。只取 `config.json` 和 safetensors 头（每个模型约 0.1 MB），用占位数组走 mlx-lm 自己的 `load_model` 构建模型并追踪。Go 加载真实权重后，logits 与 mlx-lm 原生前向**逐位一致（差 0）** |
| 何时共用一张图 | 图键相同时：架构、ModelArgs 全部字段、量化、参数签名、缓存种类、MLX 与 mlx-lm 版本、设备、导出格式。Qwen2.5-0.5B-Instruct 与 Qwen2.5-Coder-0.5B-Instruct（4bit）共用一张图，两者都与 Python 逐位一致 |
| 分桶 | 每次追踪约 0.1–0.2 s、每层约 13 KB，与容量和块长无关。导出代价可以忽略，桶数由运行时代价决定：只导出解码（L=1）和一个预填充块（L=128），容量按 4 倍阶梯 |
| 设备 | CPU 导出的图**不能**在导入时改到 GPU。设备随每个原语序列化，且融合内核（RoPE、SDPA、RMSNorm）在追踪时就按设备决定是否分解。Metal 图必须在 Mac 上导出；因为不需要权重，小内存的 macOS CI runner 就够 |

### 1. 最小工具链

[实测] 三种装法（同一台机器，冷缓存，Python 3.14）：

| 装法 | 包数 | 体积 | 冷装耗时 |
|---|---|---|---|
| `pip install mlx[cpu] mlx-lm`（含全部依赖） | 43 | 324 MB | 81 s |
| `uv pip install mlx[cpu] mlx-lm`（含全部依赖） | — | 209 MB | 30 s |
| **`uv pip install --no-deps --require-hashes -r requirements.lock`** | 6 | **89 MB** | 3–15 s（网络波动），热缓存 0.13 s |

- mlx-lm 声明的依赖（transformers、sentencepiece、protobuf、jinja2、pyyaml）只服务分词与生成。导出器不导入 `mlx_lm` 包本身，而是把包目录注册进 `sys.modules`，跳过 `__init__.py`，再直接导入 `mlx_lm.utils` 和 `mlx_lm.models.*`。`mlx_lm.utils` 在模块级引用的 `huggingface_hub.snapshot_download` 和 `tokenizer_utils` 在缺包时用桩代替（调用即报错）。[事实] `mlx_lm/__init__.py` 导入 convert、generate；`utils.py` 第 36、44 行导入上述两个模块。
- 锁文件用 `uv pip compile --no-deps --universal --generate-hashes` 生成，同时含 Linux 的 mlx-cpu 和 macOS 的 mlx-metal 轮子哈希。uv 本身单文件，CI 里可用官方安装脚本或 `pip install uv`。
- 代价：mlx-lm 升级时需要确认它在模块级没有新增依赖，否则补桩或加入锁文件。这是一处 mlx-lm 内部结构依赖。

### 2. 不下载权重导出

**做法**　追踪只需要参数的名字、形状和 dtype，不需要数值。三种来源（`--source`）：

| 来源 | 需要的数据 | 准确性 | [实测] SmolLM2-135M 8bit |
|---|---|---|---|
| `header`（默认） | `config.json` + 分片索引 + 每个分片的 safetensors 头（HTTP Range） | 精确：mlx-lm 的 `load_model` 原样执行（架构映射、`sanitize`、逐层量化推断），只是 `mx.load` 返回占位数组 | 远程取 125 KB，含导出 2.3 s；HF 缓存命中 0.45 s；峰值 RSS 约 55 MB |
| `config` | 只有 `config.json` | 统一量化与 config 中逐层覆盖的量化可还原；浮点 dtype **不能**从 config 得知 | 须加 `--dtype float16`：三个 mlx-community 模型的 config 写 `torch_dtype: bfloat16`，实际张量全是 F16 |
| `weights` | 本地真实权重 | 对照用 | — |

- 占位数组用 `mx.broadcast_to(mx.zeros((), dtype), shape)`，只分配一个元素，追踪期间不求值，所以内存与模型大小无关。[实测] 135M 与 0.5B 的导出峰值 RSS 都约 48–58 MB。[估计] 7B、30B-A3B 也应在同一量级；本线程对大仓库的“只取头信息”运行被本机权限策略拦下，未测。
- 三种来源对 SmolLM2 算出同一个图键，说明构建出的参数签名完全相同。[实测]
- `.mlxfn` 的字节**不可复现**：数组 id 按堆地址写入文件，同一输入两次导出的文件大小相同、SHA-256 不同（785229 字节中约 11.8 万字节不同）。[实测] 所以图的身份是图键，摘要只用于完整性校验，不能用内容寻址去重。

**Parity**（[实测]，`script/mlxexport/parity.sh`）：Go 程序（`CGO_ENABLED=0`，purego 调 mlx-c）经清单匹配找到图，直接用 `mlx_load_safetensors` 读模型仓库自己的 `model.safetensors`（不经 Python 重存），用块长 16、容量 256 的图做分块预填充（26 个 token，两次调用，尾块填充）和 15 步贪心解码，与 `reference.py`（mlx-lm 原生 `load_model` + 原生 `KVCache`，整段预填充）比较 16 个位置的 logits：

| 模型 | 图来源 | 最大 logit 差 | 贪心 token |
|---|---|---|---|
| mlx-community/SmolLM2-135M-Instruct-8bit | header | 0 | 相同 |
| 同上 | config（`--dtype float16`） | 0 | 相同 |
| mlx-community/Qwen2.5-0.5B-Instruct-4bit | header | 0 | 相同 |
| 同上 | config | 0 | 相同 |
| mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit（**与上一行共用同一图文件**） | header | 0 | 相同 |
| 同上 | config | 0 | 相同 |

分块预填充（块长 16）与原生整段预填充的 logits 也逐位相同。

### 3. 图键与共用

图键是下面字段规范化 JSON 的 SHA-256 前 20 位十六进制：

| 字段 | 内容 | 为什么 |
|---|---|---|
| `format` | 导出格式版本（输入输出签名、清单结构） | 签名变化时旧图作废 |
| `arch`、`model_type` | 映射后的 mlx-lm 模块名和原始 `model_type` | 决定模型代码 |
| `model_args` | `ModelArgs.from_dict(config)` 后的**全部字段**（含默认值） | 维度、层数、头数、RoPE、归一化、词表等都在这里。用 ModelArgs 而不是整个 config，`transformers_version`、`eos_token_id`、`max_window_layers` 这类模型代码不读的字段就不会拆分图 |
| `quantization` | 合并后的量化配置（bits、group_size、mode、逐层覆盖） | 决定量化算子 |
| `params_digest` | 所有参数的（名字、dtype、形状）排序后的摘要 | 兜底：捕捉 config 看不出的差异，如实际浮点 dtype、`lm_head` 是否存在 |
| `cache` | 缓存种类（目前只有 `kv`） | 决定导出外观 |
| `mlx`、`mlx_lm` | 版本 | `.mlxfn` 跨版本不兼容，模型代码随 mlx-lm 变化 |
| `device` | `cpu` 或 `gpu` | 见第 5 节 |

分桶不进图键：同一键下每个（容量，块长）一个文件（`<key>-cap<CAP>-c<L>.mlxfn`，内含 L=1 与 L 两次追踪），新增容量只补导出缺的文件。

**Go 端匹配**（`graph.Manifest.Find`）不重算哈希，避免 Go 与 Python 的 JSON 数字格式差异。清单为每个图记录一组“写法”（`matches`）：ModelArgs 读取且 config 中出现的原始字段、config 省略字段的默认值，以及原始 `quantization`。同键的检查点若写法不同（如把默认值显式写出），各自追加一条。Go 解码模型的 `config.json` 后逐字段按值比较（`1e-05` 与 `0.00001` 相等），省略字段允许缺省或等于默认值；再要求 MLX 版本与设备一致；最后读模型 safetensors 头，要求每个图参数的名字、dtype、形状都存在且一致（多余张量和未知 dtype 的非参数张量不影响）。打开图文件前校验 SHA-256。批量导出先写入键、写法和模型映射再开始追踪，中断后重跑只补缺失文件。

清单与 config 都来自模型目录，按不可信输入处理：`manifest.json`、`config.json` 与 `mlx/plan` 读取的 tokenizer 文件经共享的 `limitread` 做字节上限（清单 32 MiB，config 8 MiB，tokenizer 文件 16 MiB）；safetensors 头由 `mlx/graph` 自己的 `maxHeader`（100 MiB）限制，并逐条流式解码；两者都拒绝超出上限的图、层、参数、文件、匹配、分片和张量条目数，模糊测试见[输入解析模糊测试](fuzzing.md)。

[实测] 批量模式对 4 个仓库只算出 2 个键：Qwen2.5-0.5B-Instruct、Qwen2.5-Coder-0.5B-Instruct、Qwen2.5-0.5B（基座）三者同键。它们的 config 在 `eos_token_id`、`max_window_layers`、`use_mrope`、`quantization_config` 上不同，这些都不是 qwen2 ModelArgs 的字段。gemma-3-270m 因含 `RotatingKVCache` 被明确跳过并报告。

### 4. 分桶

[实测]（`bench_buckets.py`，只用头信息）每次追踪的导出耗时和文件大小：

| 模型 | 层数 | 单次追踪 | 每文件（L∈{1,128}） | 与容量（512–32768）、块长（1–512）的关系 |
|---|---|---|---|---|
| SmolLM2-135M 8bit | 30 | 0.10 s，384 KB | 0.20 s，767 KB | 无关 |
| Qwen2.5-0.5B 4bit | 24 | 0.09 s，329 KB | 0.17 s，659 KB | 无关 |

所以导出不制约桶数，制约来自运行时：

- **容量**：固定缓冲区的注意力总是覆盖整个 CAP。[实测] SmolLM2 解码一步（真实权重，CPU 参考 BLAS）：CAP 256 为 1.26 s，4096 为 1.73 s，32768 为 5.77 s。[估计] Metal 上解码受带宽限制，KV 读量随 CAP 线性增长（该模型 CAP 32768 每步约 755 MB，权重 143 MB），比例相近。因此容量用阶梯：**1024、4096、16384、65536**（截到模型最大上下文），序列写满时 Go 把 KV 拷到下一档缓冲区。
- **块长**：只导出解码 L=1 和一个预填充块 **L=128**，Go 循环送块；最后一块填充到 128，`last` 选真实最后一行，填充位置写入的 K/V 被掩码且随后被覆盖；剩余容量不足一块时改为逐 token。预填充浪费不超过 127 个 token 的计算。[估计] 128 在 Metal 上足以让矩阵乘饱和，阶段 1 在 Mac 上再定。
- 合计每个键 4 个文件、8 次追踪，约 0.8 s、3 MB（30 层）。[估计，按上表线性推算]
- 批大小 B 与滑动窗口、SSM 缓存的外观不在本阶段。

### 5. 设备

[事实] MLX 0.32.5 的 [export.cpp](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/export.cpp) 对每个原语序列化其 stream（stream 编号、设备类型、设备编号），导入时 `resolve_stream` 只在**同一设备**上找或新建 stream；`import_function` 没有设备参数。所以导入时无法改设备。

更根本的是追踪期的决定：[事实] `fast.cpp` 中 RMSNorm、LayerNorm、RoPE、SDPA 都先问 `use_fallback(stream)`。CPU-only 构建（`backend/no_gpu`）一律返回 true；Metal 与 CUDA 构建中 RoPE、RMSNorm、LayerNorm 对 CPU stream 也返回 true，于是追踪时就把它们展开成基本算子。[实测] 本机导出的 SmolLM2 图里 `RoPE`、`ScaledDotProductAttention`、`RMSNorm` 原语为 0 个，取而代之的是 120 个 `Cos`/`Sin`、60 个 `Softmax`。即使改写文件里的设备字节让它跑在 GPU 上，也拿不到融合内核。[实测] CPU 轮子上 `mx.set_default_device(mx.gpu)` 直接报 “Cannot set gpu device without gpu backend”。

Linux + CUDA 也不能替代 Mac：[事实] Metal 的 SDPA `use_fallback` 取决于是否有 NAX（`metal::is_nax_available()`）、查询长度和头维，CUDA 的判断条件不同，且 CUDA 不支持布尔掩码（`supports_bool_mask` 返回 false）。同一模型在 CUDA 与 Metal 上追踪出的图不同。

**决定**：Linux CI 产出 CPU 图（用于正确性测试），Metal 图由 macOS runner 导出。导出不需要权重、峰值内存约 50 MB，GitHub 托管的 Apple Silicon runner 即可，不需要大内存 Mac。[估计] Metal 内核选择与芯片代际有关（NAX），M1 上导出的图在 M5 上可能走不同的（较慢的）路径。阶段 1 需要验证跨芯片使用，必要时把芯片架构加入图键。

### 运行与复查

```sh
script/mlxexport/setup.sh $S/venv --oracle
script/mlxexport/parity.sh $S/venv <libmlxc.so> $S/parity <模型目录>...
script/mlxexport/oracle.sh $S/venv <libmlxc.so> $S/oracle [--dry-run]
$S/venv/bin/python -I script/mlxexport/bench_buckets.py --out $S/b.json <repo>... [--runtime]
CGO_ENABLED=0 go test ./mlx/graph/...
CGO_ENABLED=0 go test -tags mlxspike ./script/mlxexport/runner -run TestOracle -v
```

## mlx-c 算子绑定（mlxrt，2026-12-15）

2026-12-16：绑定已从 `internal/backend/mlxrt` 移到仓库根部的公共包 `mlx`，可被外部程序直接 import；接口与规则不变。`mlxgraph` 与 `mlxplan` 也分别移到公共包 `mlx/graph`、`mlx/plan`，`internal/backend/mlxgo` 保留为内部适配层。

用户确定模型图改在 Go 侧从 `config.json` 与权重头构建（2026-12-15），不再依赖离线导出的 `.mlxfn`。图由谁构建都需要一层类型化的 MLX 算子接口；本节记录 `mlx`：用 purego 在运行时加载 mlx-c，保持 `CGO_ENABLED=0`，运行时没有 Python。

### 范围与版本

- **固定版本**：MLX `0.33.0`（2026-12-18 发行，2027-01-02 升级），mlx-c 提交 `3a68346`（`MlxCCommit`）加 [`script/mlxrt/patches/mlx-c-0.33.0.patch`](../script/mlxrt/patches/mlx-c-0.33.0.patch)；补丁来自 mlx-c 上游 PR #150（尚未合并），只补 MLX 0.33.0 新增的参数（`quantized_matmul` 的 `global_scale`、`fast::gated_delta_update` 的 `state_at`/`intermediate_states`）并把 mlx-c 的 CMake 固定到 `v0.33.0`，C API 不变。上游合并后删除补丁、只升 `MlxCCommit`。绑定与参考值都以 MLX 0.33.0 为准；测试核对 `mlx_version` 的前缀，不一致直接失败。
- **构建**：[`script/mlxrt/build.sh`](../script/mlxrt/build.sh) 用 venv 里 MLX 轮子自带的 CMake 包构建 `libmlxc`，不重新编译 MLX。Linux 用 `mlx[cpu]==0.33.0`，macOS 用 `mlx==0.33.0`。Metal 与 CPU 的差异在 MLX 内部，绑定不区分。
- **无 build tag**：purego 只在运行时解析符号，所以包在没有 MLX 库的主机上照常编译、`go test ./...` 通过；设置 `MLX_LIB` 时算子测试才运行，未设置则跳过。这比编译期 tag 更严：不仅编译，进程启动与其余测试也不需要库。
- **进程内单实例**：MLX 有全局状态（默认设备、分配器、错误处理），`Open` 只允许一个库；第二次用不同路径打开会报错。

### 对外接口

| 组 | Go API | 对应 mlx-c |
|---|---|---|
| 类型 | `Array`、`Dtype`、`Dims`、`Stream`、`Device`、`Memory` | 句柄不导出 |
| 创建 | `NewFloat32/Float16/BFloat16/Int32/Uint32/Bool`、`NewScalarInt/Float32`、`Zeros`、`Arange` | `mlx_array_new_data`、`mlx_zeros`、`mlx_arange` |
| 形状与类型 | `Astype`、`Reshape`、`Transpose`、`Slice`、`BroadcastTo`、`Concatenate`、`Contiguous` | `mlx_astype`、`mlx_reshape`、`mlx_transpose_axes`、`mlx_slice`、`mlx_broadcast_to`、`mlx_concatenate_axis`、`mlx_contiguous` |
| 量化 | `Quantize`、`(*Array).Dequantize`、`(*Array).QuantizedMatmul`（group size、bits、mode） | `mlx_quantize`、`mlx_dequantize`、`mlx_quantized_matmul` |
| 注意力 | `ScaledDotProductAttention`（causal、bool 掩码、加性掩码、窗口、sinks）、`MaskedSoftmaxMatmul` | `mlx_fast_scaled_dot_product_attention`；显式路径用 add/softmax/matmul |
| RoPE | `FastRope`（标量 offset 或逐行 offset、可选 freqs）；手工路径的原语 `Cos`、`Sin`、`Mul`、`Concatenate`、`Slice`、`Negative` | `mlx_fast_rope`、`mlx_fast_rope_dynamic` |
| 归一化与激活 | `RMSNorm`、`LayerNorm`、`Softmax`、`(*Array).Silu/Gelu/GeluApprox/GeluFastApprox` | `mlx_fast_rms_norm`、`mlx_fast_layer_norm`、`mlx_softmax_axis`；激活由原语组合 |
| 采样 | `Argmax`、`ArgPartition`、`TopK`、`TakeAxis`、`PutAlongAxis`、`Where` | 同名算子 |
| KV | `SliceUpdate`（静态区间）、`SliceUpdateDynamic`（数组 offset，KV 写入）、`Contiguous` | `mlx_slice_update`、`mlx_slice_update_dynamic` |
| 执行与设备 | `Eval`、`AsyncEval`、`DefaultDevice`、`SetDefaultDevice`、`Stream`、`NewStream`、`SetDefaultStream` | `mlx_eval`、`mlx_async_eval`、`mlx_get/set_default_device`、`mlx_get_default_stream` |
| 内存 | `Memory.Active/Peak/Cached/Limit/SetLimit/SetCacheLimit/ClearCache/ResetPeak` | `mlx_get_active_memory` 等 |

### 使用规则

- **错误**：MLX 只有一个进程级错误回调。绑定把所有原生调用放在同一把锁内，回调里立即把错误串复制成 Go 字符串（MLX 在回调返回后释放该缓冲），调用返回非零时构造 `*mlx.Error{Op, Detail}`。异步求值在工作线程报错时无法归属到某次调用，需要错误时用 `Eval`。
- **线程**：MLX 的流按 OS 线程保存（0.32 与 0.33 相同）。执行协程必须 `runtime.LockOSThread`，并在该协程创建 `Stream`；换线程求值会得到 “There is no Stream(cpu, 0) in current thread”。
- **所有权**：每个 `*Array` 独占一个原生句柄，`Release` 显式释放，`runtime.AddCleanup` 兜底；不可在 `Release` 后使用，也不要跨协程并发使用。KV 更新是函数式的：`SliceUpdate*` 返回新数组，调用方替换自己的句柄（这与 C 的输出句柄赋值语义一致，但避免了共享句柄）。
- **读取数据**：`Float32s/Int32s/Uint32s/Bools` 先 `contiguous` 再 `eval` 再拷贝。转置或切片结果是带 stride 的视图，`mlx_array_data_*` 直接返回底层缓冲，不按逻辑顺序，必须连续化。

### 验证

[`script/mlxrt/gen_testdata.py`](../script/mlxrt/gen_testdata.py) 用 Python MLX 0.33.0 生成 [`mlx/testdata/ops.json`](../mlx/testdata/ops.json)（85 个张量、46 个用例），提交后 Go 测试不再运行 Python。0.33.0 修正了 CPU float32 exp 的范围约简等内核，重新生成后仅 5 个 float32 张量与旧值有末位差异（最大 6e-8，远小于 1e-5 容差）：`gelu_fast_out`、`softmax_out`、`sdpa_causal_out`、`rope_out`、`rope_dyn_out`；f16/bf16 位模式、索引与所有用例定义不变。覆盖创建与 f16/bf16 位模式、reshape/transpose/slice/concat、逐元素与 matmul、silu/gelu 三种形式（含 f16 输入，验证常量不被提升为 f32）、sin/cos、softmax、RMSNorm/LayerNorm、argmax/top-k/argpartition/take/sum、put_along_axis、SDPA 的 causal/bool/加性掩码、masked softmax matmul、RoPE 标量与动态 offset、4bit/8bit 量化与量化 matmul、静态与动态 KV 写入、流/求值/内存统计与错误路径。Linux CPU 上全部通过；float32 结果按绝对误差 1e-5 比较，算子输出或参考值为 float16/bfloat16 时按该 dtype 的 2 ULP 比较（ops.json 把半精度结果放宽成 float32 存储，所以精度取两者中较窄者，#235 只看参考 dtype 而漏掉了 silu16_out）；astype/创建类转换仍逐位比较。M2 Max 的 CPU 流上 f16 silu 有两个元素差 1 ULP：测试用的是 CPU 流（`lib.Stream(CPU)`），不是 Metal；参考值等于先升为 f32 计算再舍入到 f16，而按 f16 逐步计算 sigmoid 与乘法（numpy 复算）恰好得到 Mac 第 2 个元素的 -0.109375，因此判断为 arm64 CPU 半精度内核的中间舍入差异（设备差异，非错误），未在 MLX 源码层面逐行确认。`TestActivations` 会报告所有未通过的用例而不是停在第一个；`CGO_ENABLED=0 go test ./...`、`go vet ./...` 不设 `MLX_LIB` 时通过。

### mlx-c 上不可用或不顺手的算子

| 需求 | 情况 | 处理 |
|---|---|---|
| silu / gelu 的常量 dtype | Python 标量按弱类型跟随输入 dtype，f32 常量会把 f16/bf16 提升为 f32 | 绑定把常量转成输入 dtype；测试含 f16 用例并断言输出 dtype |
| silu / gelu | 不是 MLX 核心算子，只存在于 Python `mlx.nn` | 用 `sigmoid`、`erf`、`tanh`、`clip`、`pow` 组合，公式与 `mlx.nn` 相同，参考值逐元素对齐 |
| f16 / bf16 读数据 | 本构建没有 `mlx_array_data_float16/bfloat16` 与 `mlx_array_item_float16/bfloat16`（`HAS_FLOAT16`/`HAS_BFLOAT16` 未定义） | 写入用原始 uint16 位模式；读取先 `astype(float32)` |
| SDPA 掩码 | `mask_mode` 只接受 `""`、`"causal"`、`"array"`；数组掩码可以 bool（true 保留）或加性（0 / -inf）。CUDA 不支持 bool 掩码，MLX 内部转成加性 | 绑定两种都接受；CPU 与 Metal 走 MLX 自己的选择 |
| top-k 采样 | `mlx_topk_axis` 只返回值，不返回索引 | 用 `ArgPartition` + `TakeAxis` 取候选集，或 `PutAlongAxis` 置零后采样 |
| argmax 返回类型 | MLX 0.33.0 的 `argmax` 返回 uint32，不是 int32 | 绑定如实暴露，用 `Uint32s` 读取 |
| KV 原地写 | MLX 数组不可变；C 的 `mlx_array_set_` 会替换句柄内容，跨 Go 共享同一句柄容易双释放 | 函数式 `SliceUpdate*`，调用方替换句柄 |
| 连续化 | `mlx_contiguous` 是 4 参（多一个 `allow_col_major`），与其它一元算子不同，容易漏参导致段错误 | 固定传 `false`，数据读取统一走它 |
| 跨平台加载 | purego 只在 darwin/BSD/Linux 提供 `Dlopen`/`Dlsym` | 按平台拆分加载器：Unix 用 purego，Windows 用 `LoadLibraryEx`/`GetProcAddress`，其它平台返回不支持 |
| 空句柄 | `mlx_string_new`、`mlx_array_new` 成功时 `ctx` 为 NULL，句柄值就是 0 | 构造器不能把 0 一律当失败，只有报错回调有内容时才判失败 |
| 可选参数 | `mlx_optional_int/float` 是 8 字节结构体按值传递 | 绑定用同布局的 Go 结构体，量化与 RoPE 测试验证 ABI |

## 模型计划（2026-12-15）

**决定**（用户，2026-12-15）：MLX 的模型图改由 Go 按 `config.json` 与 safetensors 头直接构建，运行时不依赖 Python，也不预先导出计算图。图构建之前先有一个归一化的**模型计划**：它把不同家族的 config 与权重布局翻译成同一套结构，图构建器只读计划，不再各自解释 config。导出流水线（`script/mlxexport`）与 `mlx/graph` 继续作为 Python 侧的对照与回退，不属于运行时路径。

实现在 [`mlx/plan`](../mlx/plan)：纯 Go、`CGO_ENABLED=0`，只读 `config.json` 与 safetensors 头，不读张量数据、不链接 MLX。`Load(dir)` 读取模型目录，`Parse(config, headers)` 供测试或远程头信息使用。

### 计划内容

| 类别 | 字段 |
|---|---|
| 架构 | `family`（qwen2、qwen3、qwen3_moe、llama、mistral、gemma3）、原始 `model_type`、mlx-lm 模块名（mistral 映射为 llama）、期望的 `architectures` 类 |
| 维度 | hidden、层数、注意力头、KV 头、head_dim（缺失时按家族规则推导）、intermediate、vocab、最大位置、是否共享词嵌入 |
| 注意力 | 缩放系数、RoPE theta / traditional / 缩放类型与全部参数、partial rotary factor、逐层 full/sliding、滑窗大小与 gemma3 的 pattern、qkv/o bias、QK norm、gemma3 的 query_pre_attn_scalar、softcap |
| 归一化 | 类型（`rmsnorm` 或 gemma3 的 `rmsnorm_offset`，后者权重为 1+w）与 epsilon；gemma3 的 pre/post-feedforward norm |
| MLP | 激活（silu / gemma3 的 gelu_approx）、是否 gated、bias；MoE 的专家数、top-k、专家 intermediate、router 设置、逐层 dense/moe |
| 量化 | 默认 bits / group_size / mode；embedding、lm_head 与其它偏离默认值的模块覆盖；由 packed uint32 权重、scales、biases 反推并与 config 中的量化配置核对 |
| 分词 | 期望的 tokenizer.json 模型类型、byte-level 预分词器 id（qwen2；llama 家族同时包含 Llama 2 与 Llama 3，故留空由 tokenizer.json 决定）、对话模板查找顺序与实际来源 |
| 审计 | 已消费的 config 键、作为元数据忽略的键、归一化警告 |

### 失败要响亮

计划绝不返回“尽力而为”的结果。以下情况一次性返回 `UnsupportedError`，逐条列出键名与原始 JSON 值：

- 未知架构，或某家族不读取的结构性 config 键；
- 不支持的 RoPE 类型（longrope、mrope、deepseek_yarn、telechat3-yarn）、softcap、共享专家、`use_sliding_window: true`、mxfp4/nvfp4 量化；
- 权重与 config 不一致：模块缺失、dtype/形状不符、量化参数不符、config 声明了不存在的模块覆盖、共享词嵌入与 `lm_head.weight` 的有无矛盾、逐专家 MoE 布局，以及缺失或多余的 `.weight` / `.scales` / `.biases` / `.bias` 张量。

这样图构建器不会在“看起来合理但算错”的模型上继续。计划格式带 `format` 版本号，字段含义变化时递增。

### 家族与特性覆盖

“支持”表示计划中已归一化并与 config 核对；“拒绝”表示该配置键或启用值会明确报错。RoPE 缩放对除 qwen3_moe 外的五个家族支持 default、linear、dynamic、yarn、llama3、proportional；qwen3_moe 的参考实现直接构造普通 RoPE、不读 rope_scaling，因此非空值被拒绝。

| 家族 | mlx-lm 模块 | RoPE 缩放 | QK norm | MoE | 滑动窗口 |
|---|---|---|---|---|---|
| qwen2 | qwen2 | 支持 | 无 | 拒绝 | 拒绝（`use_sliding_window: true` 报错） |
| qwen3 | qwen3 | 支持 | 支持 | 拒绝 | 拒绝 |
| qwen3_moe | qwen3_moe | 仅 null（非空拒绝） | 支持 | 支持（无共享专家） | 拒绝 |
| llama | llama | 支持 | 无 | 拒绝 | 支持（`layer_types`） |
| mistral | llama | 支持 | 无 | 拒绝 | 仅 `layer_types` 生效；普通 Mistral config 的窗口不生效并给出警告 |
| gemma3 | gemma3_text | 支持 | 支持 | 拒绝 | 支持（`sliding_window_pattern`） |

与 mlx-lm 参考实现对齐的几处细节：

- qwen2 固定对 q/k/v 加 bias、o 不加，并且总是用 `hidden_size / num_attention_heads` 推导 `head_dim`；config 写了不同的 `head_dim` 会报错。
- mistral 在 mlx-lm 里走 llama 模块，普通 Mistral config 没有 `layer_types`，因此默认全为 full attention，`sliding_window` 不生效；计划显式给出这条警告，而不是静默忽略。
- gemma3 是否共享词嵌入只能由 `lm_head.weight` 是否存在判断，因此 gemma3 必须有头信息；gemma3 的非空 softcap 会被拒绝，因为 mlx-lm 的参考实现没有实现。
- 只支持 affine 量化（packed uint32 权重加 F16/BF16/F32 的 scales 与 biases）；逐专家 MoE 布局被拒绝，mlx-community 存的是融合后的 `switch_mlp`。计划声明的 bias 必须与权重头一致：缺失或多出的 `.bias` 张量都会报错。
- gemma3 省略 `head_dim` / `rms_norm_eps` 时采用 dataclass 默认值（256 / 1e-6），随后由权重形状校验；未知或过大的层数、字段在分配切片前就被拒绝，`config.json` 与 `tokenizer_config.json` 的读取有大小上限。
- 权重头与计划必须逐张量对应：缺失的权重、bias、scales，以及计划中没有的额外 `.weight` / `.scales` / `.biases` / `.bias` 都会报错；llama/mistral 的 `layer_types` 若没有任何 full attention 层也被拒绝（mlx-lm 构造时会失败）。

### 验证

- 真实 config：`testdata/configs` 与 `testdata/headers` 取自六个 mlx-community 仓库（版本记录在 `testdata/README.md`），头信息由 safetensors 头的 HTTP Range 读取生成，不含张量数据；`testdata/golden` 是稳定的计划 JSON。
- 合成用例：缺失 head_dim、partial rope、逐层滑窗、MoE、embedding/lm_head 不同量化位数。
- 失败用例：未知架构/字段、超出家族的键、longrope、共享专家、softcap、量化与权重不一致、逐专家布局、共享词嵌入矛盾。

```sh
CGO_ENABLED=0 go test ./mlx/plan
CGO_ENABLED=0 go vet ./mlx/plan
```

## 对齐 Oracle（2026-12-15）

目的：路径 A 的下一步是在 Go 里按 `config.json` 与权重头构建模型图（见[结论](#结论)的 2026-12-15 更新）。每加一个架构，必须证明 Go 图的 logits 与 mlx-lm 完全一致。Oracle 把这件事变成一个命令：Python 只在生成测试数据时运行，测试时不需要 Python。

**参考文件**　[`script/mlxexport/oracle.py`](../script/mlxexport/README.md) 对每个模型用 mlx-lm 原样加载真实权重，跑固定提示，记录：

- 提示 token id（由模型目录的 `tokenizer.json` 经 `tokenizers` 生成并写入文件；运行时直接喂这些 id）；
- 每个位置的 logits：词表 ≤ 1024 时存全部，否则存 top-64 的值与下标，另有 argmax 与贪心 token；
- 模型（HF 仓库名与 revision）、MLX、mlx-lm、Python 版本、运行设备（`cpu`/`gpu`）和量化配置。

logits 以 base64 小端 float32 存放，下标为 uint32；16 个位置、top-64 的参考文件约 11–12 KB。[实测] 默认微型模型见 [`oracle-models.txt`](../script/mlxexport/oracle-models.txt)：SmolLM2-135M-Instruct-8bit（llama）、Qwen2.5-0.5B-Instruct-4bit（qwen2）、Qwen3-0.6B-4bit（qwen3），权重都在 1 GB 以下。权重先查 HF 缓存，缺失时才下载到 HF 缓存布局；`--dry-run` 只打印计划，不下载。

**Go 端**　[`mlx/graph/oracle`](../mlx/graph/oracle) 定义 `Step` 接口（`Prefill(tokens)` 与 `Step(token)`），读参考文件并逐位置比较，输出每一步的 max |Δlogit|、argmax 是否一致、贪心 token 是否一致；不一致时打印原因并返回失败。`script/mlxexport/runner` 的 `-oracle` 模式把导出的 `.mlxfn` 包装成 `Step`，`-perturb` 把所有位置 offset 加一，模拟 rope 位置或掩码写错，用来证明检查器真的会报错。

**容差**　贪心 token 必须**完全一致**：图只要改了某个排名就是错的，与数值差多小无关。logits 默认允许绝对误差 5e-2（参考文件记录，`-tol` 可覆盖）。理由：float16 logits 最大约 30，一个 ULP 是 2^-6 ≈ 0.0156，不同但正确的内核顺序可能差几个 ULP；5e-2 约为该量级下的三个 ULP，仍远小于错误图的差异（本机扰动实验为 2.2–6.1，且贪心分叉）。导出的 `.mlxfn` 是 mlx-lm 自己追踪的同一张图，测试按**差 0** 断言，比这个容差更严格。

**bfloat16 logits（2026-12-29）**　上面的 5e-2 按 float16 logits 推出。Qwen3-0.6B-4bit 的 logits 是 bfloat16：参考文件里 1024 个 top 值全部可由 bfloat16 精确表示（Qwen2.5 只有 131 个、SmolLM2 136 个，三者都可由 float16 精确表示）。bfloat16 只有 8 位有效位，16–32 之间一个 ULP 是 0.125，默认容差不到一个 ULP。Linux/amd64 CPU 上 Go 图与参考差 0；用户的 M2 Max CPU（mlx 0.32.5）上 argmax 与贪心 16/16 一致，最大差 0.375，恰为三个 bfloat16 ULP，是另一套 CPU 内核的累加顺序所致，不是我们的代码：`TestParity` 直接驱动模型图，不经过 padding 行掩码、logit processor 或采样器，而这些在 v0.2.0 之后才改过；Go 图本身自 v0.2.0 起没有改动。v0.2.0 时 `MLX_GO_MODELS` 需要手动设置，验证流程里没有 `mlx-test` 步骤（#228/#230 之后才默认从 HF 缓存找到模型），所以这很可能是这项测试第一次在 Mac 上跑。处理：参考文件新增 `logit_dtype`（`oracle.py` 记录模型输出转换为 float32 之前的 dtype，已有的三份按上面的证据手工补上）；`logit_dtype` 为 `bfloat16` 时每一步的容差放宽为该步最大参考 logit 处的 4 个 bfloat16 ULP（`oracle.BFloat16ULPs`，16–32 为 0.5，8–16 为 0.25），仍远小于错误图的 2.2–6.1；float16 参考不变。贪心与 argmax 仍要求完全一致。

**工作流（新增一个架构）**

1. 在 `oracle-models.txt` 或命令行加入该架构的一个小模型，运行 `script/mlxexport/oracle.sh`（或分步运行 `oracle.py`、`mlxexport.py`）。
2. 在 Go 里实现该架构的图构建器，接到 `oracle.Step`。
3. 反复运行 oracle，直到 logits 差 0、贪心 token 全同；报告会指出第一个不一致的位置。
4. 通过后再把该架构加入运行时的允许列表。

**自测**（[实测]，本机 Linux x86-64，MLX 0.32.5 CPU 轮子，mlx-lm 0.32.2）

- 导出图路径：SmolLM2-135M 8bit 的 16 个位置 max |Δlogit| 为 **0**，16/16 argmax 与贪心 token 相同；`go test -tags mlxspike ./script/mlxexport/runner` 对导出图断言差 0。
- 扰动路径：同一张图把所有位置 offset 加一（等价于 rope 位置或掩码错误），max |Δlogit| 达到 2.8，15/16 argmax 一致，第 5 步起贪心 token 分叉；harness 以非零退出并列出每一步的差异。
- 参考文件大小：SmolLM2 11.5 KB；[实测] mlx-lm 生成 16 个位置约 47 s（CPU 参考 BLAS）。
- Qwen2.5-0.5B 4bit 与 Qwen3-0.6B 4bit 的导出图同样通过差 0 自测；三个模型的扰动运行都被拒绝（max |Δlogit| 分别为 2.22、6.13、2.81，见 `refs/` 与测试日志）。

**局限**　参考只覆盖固定提示的 16 个位置与贪心解码；不做采样、批处理或长上下文。top-64 之外的 logits 不逐值比较，但会按秩比较最大的 64 个值并逐位置比较 argmax，足以发现改变排名的错误。参考文件按模型与 MLX/mlx-lm 版本生成；升级 MLX 后应重新生成，报告会列出参考的 MLX 与 mlx-lm 版本，便于判断结果是否可比。oracle 本身与架构无关（直接跑 mlx-lm），但当前 Go 自测用的导出图仍只覆盖标准 `KVCache`；滑动窗口、SSM 等缓存种类要等导出支持后才能自测，见[图键与共用](#3-图键与共用)。

## Go 图构建（mlxgo，2026-12-15）

**决定**（用户，2026-12-15）：不再依赖离线导出的计算图。`internal/backend/mlxgo` 直接读 `mlx/plan` 给出的计划与模型目录里的 safetensors 权重，用 `mlx` 在 Go 里建图并执行；运行时没有 Python，测试也不需要 Python（参考文件已提交）。导出流水线（`script/mlxexport` + `mlx/graph` 清单）保留为对照，不属于运行时路径。

### 接口与所有权

- `Open(dir, Options{Library, Plan, Device})`：`Plan` 为空时用 `plan.Load(dir)`；先 `checkPlan`，再由模型自己的执行 goroutine 建流、加载权重。权重加载失败在 `Open` 返回，不留下半加载实例。
- `Prefill(tokens) []float32` 与 `Step(token) []float32` 满足 `graph/oracle.Step`。`Prefill` 重置 KV 并返回最后一个位置的 logits；`Step` 追加一个 token。采样继续用现有的 Go 采样器，图只输出 logits。
- **线程**：MLX 的流按 OS 线程保存。`Model` 启动一个 `runtime.LockOSThread` 的 goroutine，在该线程创建流、加载权重并执行所有算子；`Prefill`/`Step` 通过 channel 把请求交给它，调用方无需自己锁线程。KV 是模型状态，因此**一个 Model 同时只服务一个序列**；Manager 应为每个并发解码序列（或隔离 worker）各持一个 Model，卸载时 `Close` 释放全部数组、流与线程。
- **权重**：`graph.ReadTensors` 现在保留 safetensors 的 `data_offsets`，`mlxgo` 据此用 `ReadAt` 只读需要的张量。支持 f16、bf16、f32 与 affine 量化（packed uint32 权重 + f16/bf16/f32 的 scales/biases；2/4/6/8 bit，packed 宽度须能整除输入列）；逐模块的量化参数从 `Plan.Quantization` 的默认值、embedding/lm_head 覆盖与路径覆盖解析。每个模块的名称、形状、dtype 都与计划的几何核对后才建数组。
- **KV**：每层 `[1, KVHeads, capacity, headDim]` 固定缓冲区，容量以 256 为块增长（与 mlx-lm 的 `KVCache.step` 同量级）；增长时把有效前缀 `slice_update` 进更大的零缓冲区，解码步写入后把有效区间交给 SDPA。MLX 数组不可变，所以每次更新都是函数式替换。

### 家族与特性矩阵

三个家族共用同一张 dense 图（embedding → 逐层 RMSNorm/GQA/RoPE/SDPA/gated MLP → final norm → lm_head），差异全部来自计划里的标志：

| 家族 | 计划模块 | 图上的差异 | 参考模型 | 结果 |
|---|---|---|---|---|
| qwen2 | qwen2 | q/k/v 带 bias、o 不带；head_dim 由 hidden/heads 推导；tied 量化 embedding 兼作 lm_head | Qwen2.5-0.5B-Instruct-4bit | 16/16 位置 max\|Δlogit\|=0，argmax 与贪心全同 |
| llama | llama | 无 attention/mlp bias；head_dim 来自 config | SmolLM2-135M-Instruct-8bit | 同上 |
| qwen3 | qwen3 | q_norm/k_norm（对 head_dim 做 RMSNorm）；bf16 scales 使激活全程 bf16 | Qwen3-0.6B-4bit | 同上 |
| mistral | llama | 与 llama 同一模块；普通 Mistral config 全 full attention | 无 | 未启用（无参考，`Open` 拒绝） |
| qwen3_moe | qwen3_moe | 稀疏 MLP 与 router | 无 | 未实现（`Open` 拒绝） |
| gemma3 | gemma3_text | 1+w RMSNorm、pre/post-FFN norm、gelu_approx、sliding pattern | 无 | 未实现（`Open` 拒绝） |

已启用的特性：tied/独立 lm_head（含量化 embedding 的 `as_linear`）、qkv/o/mlp bias、QK norm、RoPE 的 default 与 linear 缩放（theta、traditional）、GQA（KV heads < heads）、f16/bf16/f32 权重、affine 2/4/6/8 bit（三个参考模型分别是 4bit 与 8bit）。明确拒绝：滑动窗口、RoPE 的 dynamic/llama3/yarn/proportional、逐专家 MoE、gemma3 专属结构——这些路径没有参考，宁可 `Open` 报错。

### 难点记录

- **预填充的因果掩码**：mlx-lm 在空缓存时把 `"causal"` 交给融合 SDPA，在已有缓存且 `L>1` 时构造 `j <= offset+i` 的布尔掩码；`L==1` 且无窗口时根本不传掩码。Go 端照抄这三条分支：`L==1` 无掩码，`offset==0` 用 causal 模式（避免 O(L²) 的布尔数组），`offset>0` 才构造 `[1,1,L,S]` 布尔掩码。关键是查询位置用**绝对位置** `offset+i`。
- **RoPE 的 offset**：`mlx_fast_rope` 的标量 offset 是该行的起始位置，所以预填充传入缓存长度即可让 L 行依次得到 `offset..offset+L-1`，不需要逐位置数组（逐行 offset 只在左填充批处理时需要）。
- **SDPA 的 KV 布局**：键值必须是 `[1, KVHeads, S, headDim]`，GQA 由 SDPA 自己广播查询头。KV 缓冲保留容量，但交给 SDPA 的必须是 `[0:offset]` 视图；容量只影响内存与拷贝，不能进注意力。`mlx_slice_update` 要求显式的逐维 stride 向量（传 nil 会报 “Invalid number of indices or strides”），这是第一次跑通前唯一的接口坑。
- **量化分组**：packed 权重的最后一维是 `in*bits/32`，scales/biases 是 `[out, in/group_size]`；两者由计划从权重头反推，`Open` 再用同一参数建数组。量化 embedding 不能直接查表：要按行 `take` packed 权重、scales、biases 后 `mlx_dequantize`，输出 dtype 由 scales 决定；tied lm_head 则直接对 embedding 的 packed 权重做 `quantized_matmul(transpose=true)`。`mlx` 为此新增了 `mlx_dequantize` 绑定。
- **bf16**：Qwen3 的 scales 是 bf16，量化 matmul 的输出与后续激活因此都是 bf16；不能把常量或权重提升为 f32，否则参考会按 f16/bf16 的心算路径产生不同舍入。
- **取最后位置再算 lm_head**：mlx-lm 先对整段算 lm_head 再取最后一行；按行独立的矩阵乘可以先切最后一行，数值相同且省掉 `L-1` 行的大词表投影。

### 验证与吞吐

提交的参考文件（`script/mlxexport/refs`）在测试时直接读取，不运行 Python。设置 `MLX_LIB` 与 `MLX_GO_MODELS`（HF 缓存根，含 `models--mlx-community--<name>/snapshots/<sha>`）后：

```sh
MLX_LIB=/path/libmlxc.so MLX_GO_MODELS=/path/hf-hub \
  CGO_ENABLED=0 go test ./internal/backend/mlxgo -run TestParity -v
CGO_ENABLED=0 go test ./internal/backend/mlxgo     # 无 MLX 时图测试跳过，纯 Go 掩码/计划测试照跑
```

Mac 上直接运行 `task eval ENGINE=mlx`（或 `task eval ENGINE=mlx MLX_MODEL=<模型目录或 HF 仓库名>`）：统一入口会定位/自动安装固定运行时（见[运行时库供给](#运行时库供给mlxfetch2026-12-15)），默认模型是参考锁定的 `mlx-community/Qwen2.5-0.5B-Instruct-4bit`，`MLX_DEVICE` 默认 `gpu`（Metal），`MLX_DEVICE=cpu` 可切 CPU；`OUT`/`MLX_OUT` 未设置时沿用 `artifact.PerfOutputPath` 的 `eval/perf/<model>.<hardware>-mlx-<version>-<threads>t.json`，`MLX_LIB` 仍可显式覆盖运行时。`task bench:mlx` 保留为一行兼容别名；`REVISION=<commit>` 可运行其他固定提交，未锁定提交的仓库在开启拉取时会被拒绝下载。模型解析由仓库根部的公共包 [`hfcache/`](../hfcache) 统一提供（外部代码可直接 import，纯标准库、无 cgo），`serve:mlx` 之后复用同一实现：

- **本地优先**：直接目录，然后 `HF_HUB_CACHE`、`HF_HOME/hub`、`~/.cache/huggingface/hub` 的 `models--org--name/snapshots/<sha>`；命中时打印 source、路径与 revision。
- **缺失时下载**：从 HF API 解析 revision 与文件树，下载 config/tokenizer/模板/`model*.safetensors` 到标准 hub 布局，逐个打印进度；校验文件大小，HF 发布 LFS oid 时校验 SHA-256，最后打印总下载字节与最终路径。非 main 的 revision 只写 `refs/<revision>`，不会改动 `refs/main`。429/5xx 与网络错误按 200/400 ms 重试 3 次，响应带 `Retry-After` 时以它为准（上限 60 s）。失败信息包含完整 URL、host、HTTP 状态、最多 200 字节的响应体、耗时、endpoint 与（脱敏后的）代理；代理存在时提示镜像、代理与 `huggingface-cli` 三种常见修复。超过 1 小时的残留 `.tmp-*` snapshot 会在下次下载前清理。
- **镜像是一等路径**：endpoint 来自 `Options.Endpoint`、`MLX_PERF_ENDPOINT` 或 `HF_ENDPOINT`，默认 `https://huggingface.co`；允许并保留路径前缀（如 `https://mirror.example/huggingface`），元数据、文件树分页、`resolve/` 与 blob 重定向全部走该前缀。分页 `Link` 或重定向指回 `huggingface.co` 时改写到 endpoint 并以 `Options.Logger` 记录；CDN 主机不改写。缺失 LFS 元数据时从 `X-Linked-Size`/`X-Linked-Etag`、`ETag` 或 `Content-Length` 恢复大小与 blob 名；服务器不支持 Range（对 Range 返回 200）时从头写；302 链由 Go 跟随并受 10 跳与自环检测约束。请求头与官方 client 对齐（`User-Agent: huggingface_hub/0.34.0; tingly-infer-hfcache`、`X-Client-Info`、blob 的 `Accept-Encoding: identity`，无 cookie）。
- **与官方 Python client 一致**：没有官方 Go client，社区 Go 库把 huggingface.co 写死、镜像不可用且缺 auth/resume，因此不引入依赖，而是复刻其可观察行为——token 顺序 `Options.Token` → `Options.TokenPath` → `HF_TOKEN` → `HF_TOKEN_PATH` → `~/.huggingface/token`（只在 endpoint 主机上使用，不写日志）；`User-Agent: huggingface_hub/0.34.0; tingly-infer-hfcache` 与 `X-Client-Info`；缓存布局 `models--org--name/{blobs,snapshots/<sha>,refs/<rev>}`，snapshot 是指向 `../../blobs/<etag>` 的符号链接（无权限时硬链接或复制兜底），`.locks/` 按文件加独占锁（持锁期间每分钟 touch，10 分钟未更新视为遗弃）让并发进程不重复下载同一分片；下载写入 `<blob>.incomplete`（非 LFS 文件名带 revision SHA，避免跨 revision 拼接），用 `Range` 续传，完成时校验 LFS SHA-256 后原子改名为 blob。公开 API 是 `New(Options)` 加 `Resolve(ctx, repo, revision)`、`Download(ctx, repo, revision, files)`、`DownloadFile(...)`；`ErrOffline`/`ErrNotFound`/`ErrDigestMismatch`/`ErrSizeMismatch` 用 `errors.Is` 判断，HTTP 细节用 `errors.As(*HTTPError)`。旧的“snapshot 里直接放文件”的缓存仍可读取。
- **离线**：`HF_HUB_OFFLINE=1` 或 `OFFLINE=1`（`MLX_PERF_OFFLINE`）禁止下载，错误里列出查找过的缓存根，并可用 `errors.Is(err, hfcache.ErrOffline)` 判断。

镜像用法（缓存布局与官方 client 相同，可与 `huggingface-cli` 互换）：

```sh
# bench（环境变量）
HF_ENDPOINT=https://hf-mirror.com task eval ENGINE=mlx MLX_MODEL=mlx-community/Qwen2.5-0.5B-Instruct-4bit

# bench（显式 flag，经 go test -args 传入）
task eval ENGINE=mlx ENDPOINT=https://hf-mirror.com

# 普通代码路径（同时适用于脚本与后续 serve:mlx）
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download mlx-community/Qwen2.5-0.5B-Instruct-4bit
```

路径前缀镜像写成 `Endpoint`/`HF_ENDPOINT=https://mirror.example/huggingface`；重定向回上游时 `hfcache` 会改写回该前缀。`HF_ENDPOINT` 为空时使用官方站，缓存根仍由 `HF_HUB_CACHE`/`HF_HOME` 决定。

它调用同一个 `TestPerformance` 用例，输出自描述 JSON（schema `tingly-infer/bench-mlx-v1`，内嵌共享 `artifact.Fingerprint` 与模型段）到 `eval/perf/<model>.<hardware>-mlx-<version>-<threads>t.json`（`MLX_OUT` 可覆盖，默认由 `artifact.PerfOutputPath` 生成，例如 `eval/perf/qwen2.5-0.5b-instruct-4bit.apple-m2-max-mlx-0.32.5-12t.json`），包含 128/1024 token 的 TTFT、预填充/解码吞吐、MLX 与 RSS 峰值，以及完整的机器（CPU 型号、逻辑核、内存、GPU、OS 版本与 build、起止 loadavg）、模型（repo/revision/家族/量化/目录字节）与引擎配置（device、prompts、steps、线程、BLAS 环境、mlx-c 提交）元数据。旧的无 schema `.local/bench-mlx.json` 仍可被 `benchmlx.ParseReport` 与 `eval-report` 读取并转换为同一结构（标记 legacy）。实现见 [`internal/benchmlx`](../internal/benchmlx/report.go) 与 [`internal/backend/mlxgo/perf_report.go`](../internal/backend/mlxgo/perf_report.go)。

[实测] Linux x86-64，MLX 0.32.5 CPU 参考构建，Qwen2.5-0.5B-Instruct-4bit、SmolLM2-135M-Instruct-8bit、Qwen3-0.6B-4bit 三个模型各 26 token 提示、16 个位置：max\|Δlogit\| 全为 **0**，16/16 argmax 与贪心 token 相同。重复运行 `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；不设 `MLX_LIB` 时 `mlxgo` 的图测试跳过。

[实测] 另有一个合成单层模型的自测（`TestSyntheticGrowth`）：测试自己写 safetensors，使用 f32 非量化权重、独立 lm_head、q/k/v/o 与 MLP bias、linear RoPE；先预填充 200 token 再解码 120 token，跨过 256 的 KV 容量增长边界，最后位置的 logits 与一次性预填充 320 token 相同（f32，差 0）。它覆盖三个参考模型没有触发的路径（非量化、非共享词嵌入、bias、KV 增长），但不是 mlx-lm 对齐。

[实测] 吞吐（只作量级参考，不作性能声明）：Qwen2.5-0.5B-4bit 在共享的 80 核 CPU 主机（load1 在 6–125 间波动）上预填充 26 token 约 76.6 s，解码 32 步约 129.0 s，约 0.2 token/s；8 token 冒烟用例的 MLX 峰值为 269 MiB、进程 RSS 峰值 302 MiB。这与本项目此前记录的 MLX CPU 参考 BLAS 量级一致（0.5B 预填充 131 s、解码 4.1 s/步）；瓶颈是 MLX 的 CPU 参考后端，不是 Go 调度或拷贝。

`TestPerformance` 是手动用例，记录 128/1024 token 的 TTFT（预填充加首个解码步）、预填充与解码吞吐、MLX 与 RSS 峰值、逐用例 load1、CPU/线程与 BLAS 环境，供 Apple Silicon 上运行；macOS 的 CPU 型号、总内存、系统版本、loadavg、进程 RSS 与峰值 RSS 现由共享主机探针（无 CGO：sysctl、ps、getrusage）采集，不再为空或 0。Linux CPU 参考构建的 1024 token 预填充预计需数十分钟，测量在用户要求下停止，改由 Mac 验证；本文档不给出 128/1024 的数字。

### serve:mlx 方案（提议，未实现）

> 2026-12-25：第 1–5 步已按下文的 [Manager 接入](#manager-接入mlx-后端2026-12-25) 实现（每实例一个 `mlxgo.Model`，没有实例池；目录由 `CPUOptions.Backend="mlx"` 显式声明）。`serve:mlx` Taskfile 与服务配置字段仍未做。

目标：`task serve:mlx MODEL=<mlx 模型目录> MLX_LIB=<libmlxc.so>` 启动与现有 OpenAI/Anthropic 端点相同的服务，只把引擎换成 `mlxgo`。建议作为独立线程实现，步骤如下：

1. **引擎适配**：在 `internal/backend` 增加 MLX engine，实现现有 Engine 接口（加载、生成、取消、Close）。每个并发序列持有一个 `mlxgo.Model`（KV 是模型状态），用实例池按并发数创建；Model 自己锁定执行线程，Manager 不需要再锁线程。
2. **模型识别**：在服务配置里显式声明 `engine: mlx`，避免把 GGUF 误判为 MLX。目录必须含 `config.json`、`model*.safetensors`、`tokenizer.json` 与对话模板；`mlx/plan` 已给出期望的模型类型、预分词器与模板候选。
3. **分词与模板**：复用现有 Go 的 `tokenizer.json` 加载与 Jinja 模板；输出侧用同一分词器解码。先确认与 mlx-community 仓库的 tokenizer 配置一致。
4. **生成循环**：`Prefill(prompt ids)` → 现有 Go 采样器 → `Step(token)` 循环；图只输出 logits，采样、停止、用量与流式都在现有生成层。
5. **设备与内存**：Mac 默认 GPU（Metal），其他平台 CPU；`mlx.Memory.SetLimit` 可接入现有预算。0.5B 4bit 的权重驻留约 0.28 GB，0.6B 约 0.34 GB，按模型估算并可校准。
6. **前缀缓存（后续）**：KV 已有固定容量与 offset，可暴露快照/复用；首版不做，文档声明与前缀池、cache_control 不兼容。
7. **Taskfile**：`serve:mlx` 检查 `MLX_LIB` 与模型目录后复用 `serve` 的配置路径；另加 `curl:mlx` 冒烟。先在 Mac 真机通过后再作为默认可用路径。

风险：分词/模板与仓库的差异、Metal 首次编译开销、每并发实例的权重内存（共享权重需要跨 Model 复用只读数组，当前每个 Model 各加载一份）。

### 新家族的成本

- **映射到 dense 路径的家族**（llama 类、qwen 类）：约半天到一天。多数工作只在计划里加键与默认值；图、权重加载、KV 与线程复用。实际观察：llama 只需把 SmolLM2 的两个 transformers.js 元数据键（`is_llama_config`、`rope_interleaved`）加入 `mlx/plan` 的忽略列表，图无改动；qwen3 的 q/k norm 已在通用路径中，图代码没有为它单独改一行。
- **需要新 block 的家族**（MoE、gemma3）：约 2–4 天，主要是计划字段、权重布局（融合 `switch_mlp`）、块实现与一份新的 oracle 参考；MoE 还要处理 router 的 top-k 与权重归一化。
- **需要新 RoPE 缩放的家族**：每种缩放约半天，用 Go 计算 freqs 后交给 `FastRope`，并且必须有对应参考模型。当前只有 default/linear；其余在 `Open` 报错。

## Manager 接入（mlx 后端，2026-12-25）

TB 内置的 `tingly-infer-mlx` provider 需要经公开 API 服务 MLX 模型。此前 `internal/backend/mlxgo` 只被 `internal/evalrun` 的性能测试使用，Manager/ModelConfig 无法选择它，目录里也没有 MLX 条目。

### 选择

- **入口**：`CPUOptions.Backend = infer.BackendMLX`（`"mlx"`），`ModelConfig.Path` 指向模型目录，`CPUOptions.Library` 指向 mlx-c 运行时（文件或目录，setup 安装的 `lib/mlx/0.33.0/darwin-arm64`），`CPUOptions.MLXDevice` 取 `gpu`（默认）或 `cpu`。没有新增 ModelConfig 种类（像 `Image`/`Speech` 那样）：MLX 是文本聊天模型，复用 Manager 的冷启动、空闲卸载、LRU、副本与状态报告，只换引擎。显式声明后端而不是按目录内容猜测，避免把任意目录误判为 MLX。
- **描述符**：`model.ResolveMLX` 从目录生成与 GGUF 相同的 `model.Spec`：`mlx/plan` 推导计划；Go `tokenizer.json` 分词器（预分词器被拒绝时直接报错，不回退 llama.cpp）；模板按 GGUF 的规则选择（Qwen/SmolLM 的 chatml 走 GoInfer 结构化模板，因而支持工具与 Qwen3 思考；其他走沙箱 Jinja，只支持文本）；身份是 `config.json`、`tokenizer.json`、`tokenizer_config.json`、可选 `chat_template.jinja`/`generation_config.json` 与全部 `model*.safetensors` 的逐文件 SHA-256 再合成的摘要，可用 DigestCache 复用。任何一个文件变化都会让冷启动拒绝已注册的模型。ID 形如 `mlx-<名字>-<摘要前 24 位>`；HF 快照目录取仓库名。`Spec.MLX` 携带计划与 EOG id（分词器 EOS 加 `eos_token_id`），供 Jinja 渲染的模型结束生成。
- **引擎**：`mlxgo.LoadEngine` 打开进程唯一的 mlx-c 库（macOS 先 dlopen 同目录 `libmlx.dylib`），在选定设备上加载权重，`Decode` 为 `Prefill` → goinfer 采样器 → `Step` 循环。强制工具调用、结构化输出与思考预算以 `LogitProcessor` 掩码进入，与 llama 路径相同；没有原生 GBNF，`auto` 工具调用走提示解析。嵌入矩阵比分词器多出的填充行（Qwen2.5 为 151936 对 151665）在采样前置为 −∞，否则会采到无法解码的 id。
- **拒绝**：注册时 `mlxgo.CheckPlan` 拒绝 Go 图未实现的家族；选项校验要求 darwin/arm64（其余平台返回包装 `ErrUnsupported` 的错误，交叉构建不受影响）、`Library` 非空、`Parallel=1`、`Sessions=0`、`PrefixSlots=0`、无批处理、无 KV 量化、无 `Quant`、无 mmproj/LoRA/GPU 层/隔离 worker、无 `PinnedOnly`（内置摘要表只固定 GGUF；MLX 目录由 setup 逐文件固定）。引擎内部再用忙标记拒绝并发解码（`ErrBusy`），保护唯一的 KV。

### 代价与未做

- 每个副本各加载一份权重；共享只读权重需要跨 Model 复用数组，未做。
- 无前缀/会话复用、无 cache_control 收益；无内存预算接入（`mlx.Memory.SetLimit` 未接）。
- 服务配置（InferenceService YAML）与 CLI `setup` 不生成 mlx 配置；`serve:mlx` Taskfile 未做。
- Metal 路径已由用户在 Mac 上验证通过（见下）；Metal 下的吞吐与内存尚无记录。

### 验证

- `go test ./internal/model -run MLX`：合成目录（`internal/model/mlxfixture`，单层 qwen2、f32 权重、byte-level BPE 与 Jinja 模板）的描述符、身份变化与拒绝路径。
- `go test ./internal/backend/mlxgo -run Engine`：脚本化假序列经完整生成层测试 EOS 停止、长度截断、预填充失败、并发忙、取消与填充行掩码；设置 `MLX_GO_MODELS` 时再用真实 Qwen2.5 MLX 分词器与模板驱动 `required`/`auto` 工具调用。
- `go test ./internal/runtime -run MLX`：平台拒绝与选项矩阵（假平台钩子）；设置 `MLX_LIB` 时 Manager 加载合成目录并流式出词，再设置 `MLX_GO_MODELS` 时用 SmolLM2-135M-8bit 真实权重回答“What is the capital of France?”。
- [实测] Linux x86-64、MLX 0.32.5 CPU 参考构建：合成目录 0.04 s；SmolLM2-135M 冷启动 1.06 s，37 token 提示首 token 42.6 s，7 个 token 共 54 s，输出 “The capital of France is Paris.”。数字只说明 CPU 参考后端很慢，不作性能结论。
- [用户实测] 2026-12-25，用户在自己的 Apple Silicon Mac（darwin/arm64，Metal）上按验证脚本跑完：`task mlx:fetch`/`mlx:check`、三个 MLX 目录条目经 `setup.Plan` → `Ensure` → `Doctor` → `ModelConfig` → `infer.Open` 在 GPU 上对话（Qwen 条目含强制工具调用），以及 `go test ./internal/runtime -run MLX`（`MLX_DEVICE=gpu`）、`./internal/backend/mlxgo`、`./catalog ./setup ./internal/model`，结果为全部通过。Metal 路径因此视为已验证，随 v0.2.0 发布；用户未回传具体吞吐数字，Metal 性能仍无记录。验证命令见 [setup](setup.md#mlxtingly-infer-mlx) 与 PR #184。

## 运行时库供给（mlx:fetch，2026-12-15）

[事实] 截至 2026-12-15，MLX 运行时没有可直接下载的 macOS 二进制发行包。macOS 的 `mlx` PyPI wheel 只有 Python 代码和 `mlx/core.cpython-XXX-darwin.so`，**不含** `libmlx.dylib`；原生库放在它声明的依赖 [`mlx-metal`](https://pypi.org/project/mlx-metal/0.33.0/) wheel 里。`mlx-c` 只发布源码标签，没有 GitHub Release 或预编译库。因此一次安装要凑齐两半：

| 组成 | 来源 | 为什么必须成对 |
|---|---|---|
| `libmlx.dylib`、`mlx.metallib` | `mlx_metal-0.33.0-py3-none-macosx_15_0_arm64.whl` 的 `mlx/lib/` | Metal 内核在 `mlx.metallib` 里，由 `libmlx.dylib` 从同目录加载；换版本必须同时换 |
| `libmlxc.dylib` | 从 [mlx-c](https://github.com/ml-explore/mlx-c) 提交 `3a68346` 加 `patches/mlx-c-0.33.0.patch` 源码构建 | mlx-c 把 MLX 版本编进 `mlx_version`，并对 MLX 的 ABI 有要求；与 MLX 0.33.0 编译在一起 |

`mlx` 固定 `MLXVersion = 0.33.0`、`MlxCCommit = 3a68346...`，补丁文件是 `script/mlxrt/patches/mlx-c-0.33.0.patch`（`mlx/lib.go`）。安装器清单与版本在 `internal/mlxpack`（`assets.go` 与 `pack.go`）；`script/mlx` 只剩参数解析并调用 `setup`/`mlxpack` 的同一实现，`go test ./internal/mlxpack` 交叉核对三处一致，避免只改一处。

### 固定清单

`internal/mlxpack/assets.go` 只登记 `darwin-arm64`，Windows/Linux 暂不供给（用户决定先只支持 macOS）。清单按大小与 SHA-256 固定两个 wheel 和两个成员：

| 文件 | 大小（字节） | SHA-256 |
|---|---|---|
| `mlx-0.33.0-cp312-cp312-macosx_15_0_arm64.whl`（建 venv 用） | 688576 | `974ab0b9e187299e15bae3d12faf7978d6980e062e4df0bceb66fdb7981144ce` |
| `mlx_metal-0.33.0-py3-none-macosx_15_0_arm64.whl` | 46719870 | `fa23fed91f314ab5582aafc3aef731d16b4f0ac311322363fa604817cdbaa193` |
| ↳ `mlx/lib/libmlx.dylib` → 安装为 `libmlx.dylib` | 22898336 | `c3ac705ffb7eb2a7bd0c916e860447ff55bd1db732117b030a6f53f61f2f4d6e` |
| ↳ `mlx/lib/mlx.metallib` → 安装为 `mlx.metallib` | 154877232 | `159f137974a8b02b409cc89e2e01936f9f31271d844c80cfefde75acc8f50ec2` |

libmlxc 的构建参数也记录在清单里：`-DCMAKE_BUILD_TYPE=Release`、`-DBUILD_SHARED_LIBS=ON`、`-DMLX_C_BUILD_EXAMPLES=OFF`、`-DMLX_C_USE_SYSTEM_MLX=ON`、`-DMLX_DIR=<venv>/.../mlx/share/cmake/MLX`，由 `script/mlxrt/build.sh` 执行（Ninja 存在时用 Ninja，否则用默认生成器）。选 `cp312` 是因为构建 venv 固定用 Python 3.12；`mlx-metal` 是 `py3-none`，与 Python 版本无关。MLX 0.33.0 不再发布 macOS 14 与 Ubuntu 22.04 的预编译轮子：macOS 轮子按 `macosx_15_0`/`26_0`/`27_0` 分三份（后两份的 `mlx.metallib` 更大，约 230 MB），清单固定最保守的 `macosx_15_0`，因此安装需要 macOS 15 及以上。

### 安装、校验与布局

```sh
task mlx:fetch      # 首次安装；已安装且校验通过时直接跳过（status = mlx:check）
task mlx:check      # 校验文件集与摘要，加载两个 dylib，解析绑定用到的全部符号并报告版本
```

默认目录是 `lib/mlx/0.33.0/darwin-arm64/`，里面只有 `libmlxc.dylib`、`libmlx.dylib`、`mlx.metallib` 和两个小文件：

- `.sha256.json`：文件集与逐文件 SHA-256；校验时重算，任何改动都报错。
- `install.json`：`{"mlx":"0.33.0","mlxc_commit":"3a68346...","mlxc_source":"build|archive:...|local:...","mlxc_sha256":"..."}`。它本身也计入 receipt，不能单独篡改。

安装流程与 llama.cpp 相同：先检查 `lib/mlx/0.33.0/.archives/` 里已有的 wheel（大小与 SHA-256 都匹配才复用，可离线），缺的才下载；在临时目录解压、补齐 libmlxc、写 receipt，最后 `rename` 到最终目录。已存在的目录只校验不改写，被改动或版本过期时须手工删除后重新 `fetch`。

`MLX_LIB` 仍是显式覆盖。未设置时，统一入口 `task eval ENGINE=mlx`（以及兼容别名 `bench:mlx`）从 `internal/mlxpack` 的固定目录解析安装路径（`internal/mlxpack` 是版本的唯一来源，Taskfile 不再单独写版本号），并在允许拉取时自动运行 `script/mlx` 安装；因此 Mac 上不再需要手传 `MLX_LIB`。`serve:mlx` 将来可以复用同一套解析。路径必须是绝对的，因为 `go test` 以包目录为工作目录。非 macOS 主机仍可用 `MLX_LIB` 指向自己构建的 `libmlxc.so`。

### libmlxc 的构建回退与发布

清单里的 `mlxc.archive` 目前是 `nil`，所以首次 `task mlx:fetch` 会在本机构建 libmlxc。它需要 macOS arm64、CMake、Xcode command line tools（clang、`install_name_tool`、`codesign`）、git，以及 uv（用固定 wheel 建 Python 3.12 venv）；缺哪个会一次列全。已有 venv 或已有 dylib 时可以跳过对应步骤：

```sh
go run ./script/mlx -venv /path/to/venv          # venv 里已装 mlx==0.33.0
go run ./script/mlx -mlxc /path/libmlxc.dylib    # 用已有构建产物
```

构建产物用 `@rpath/libmlx.dylib` 链接 MLX。安装器把它改成 `@loader_path/libmlx.dylib` 并做 ad-hoc 重签名，这样两个 dylib 放在同一目录即可加载，不需要 `DYLD_LIBRARY_PATH`。修改 Mach-O 会破坏原签名，所以 `codesign --force --sign -` 是必须的。

为了以后免去本机构建，在 Apple Silicon Mac（或 CI）上运行：

```sh
script/mlxrt/package.sh dist
```

它会重新校验 wheel、构建/重签名 libmlxc、加载校验版本，产出 `dist/libmlxc-0.33.0-darwin-arm64.tar.gz` 并打印归档与成员的 SHA-256。把归档上传到发布位置后，把 `size`/`sha256`/`member` 等填进 `internal/mlxpack/assets.go` 的 `mlxc.archive`，安装器就会优先下载固定归档，不再要求 CMake/uv。归档只含 libmlxc，因为另外两半已经由固定 wheel 提供且体量更大（`mlx.metallib` 约 148 MiB）。

### 版本一致性

`task mlx:check` 在 macOS 上先用 purego 加载 `libmlx.dylib`，再通过 `mlx.Open` 加载 `libmlxc.dylib` 并解析绑定用到的全部符号，最后读 `mlx_version`。如果 libmlxc 报告的版本与 `install.json`/清单记录的 libmlx 版本不一致（例如手工换了 wheel 里的 dylib），检查失败并提示删除目录后重新 `fetch`，不会带着错配的库继续跑模型。

### MLX 0.32.5 → 0.33.0（2027-01-02）

把固定版本从 MLX 0.32.5（2026-11-25）升到 0.33.0（2026-12-18）。0.33.0 是当前最新发行版；mlx-c 上游主干 `3a68346` 仍固定 0.32.5，MLX 0.33.0 的适配 PR #150 尚未合并，因此固定提交不变，另加 [`script/mlxrt/patches/mlx-c-0.33.0.patch`](../script/mlxrt/patches/mlx-c-0.33.0.patch)（PR #150 的全部三处改动：`quantized_matmul` 的 `global_scale` 传默认值、`gated_delta_update` 的 `state_at`/`intermediate_states` 传默认值、mlx-c 的 CMake 固定 `v0.33.0`）。C API 头文件与导出函数签名不变，Go 绑定无需改调用。

对 Go 图与运行时的影响：

- **签名变化**只涉及 mlx-c 内部对 `mlx::core::quantized_matmul` 与 `mlx::fast::gated_delta_update` 的 C++ 调用；后者绑定未使用，前者新增参数取默认值，量化行为不变（4bit/8bit 量化用例通过）。
- **数值**：0.33.0 修正 CPU float32 `exp` 的范围约简，并调整 SDPA 全屏蔽行的处理。ops 参考重新生成后只有 5 个 float32 张量末位变化（最大 6e-8），f16/bf16 位模式与索引不变；三个模型的 Python oracle 参考用 0.33.0 重新采集后，贪心序列与 argmax 全部与 0.32.5 相同，但 float16/bf16 logits 在 CPU 上有最多 0.047（float16）与 0.3125（bf16，仍在 4 ULP 内）的差异，top-64 候选的排序/边缘成员随之变化。同一版本下 Go 图与 Python 参考逐值一致（max|Δlogit| = 0，见下），所以参考按固定版本重新采集，容差与判定规则均未放宽：ops 比较中 float32 用绝对误差 1e-5，半精度（f16/bf16，按输出与参考中较窄的 dtype）用 2 ULP；oracle 比较中 float16 logits 用 0.05 绝对容差，bf16 logits 放宽到 4 ULP；贪心与 argmax 始终要求精确一致。
- **发行包**：0.33.0 移除 macOS 14 与 Ubuntu 22.04 预编译轮子，新增 Python 3.11–3.15 轮子；Linux 轮子要求 glibc ≥ 2.39。macOS 轮子按 `macosx_15_0`/`26_0`/`27_0` 提供，清单固定 `macosx_15_0`（最低要求 macOS 15）。
- **`.mlxfn` 导入**：0.33.0 改为使用当前线程的 stream（#5094）；运行时已不导入 `.mlxfn`，`script/mlxexport` 的导出流水线保留作对照/回退，跨版本文件本来就不兼容。

Linux 验证（本机 x86-64，glibc 2.43，Python 3.14.7，mlx[cpu]==0.33.0 CPU 轮子，mlx-c `3a68346` + 补丁构建的 `libmlxc.so`）：

- `go test ./mlx`：46 个参考用例全部通过（使用 0.33.0 重新生成的 `ops.json`）。
- `go test ./internal/backend/mlxgo -run TestParity -v`：对照 0.33.0 重新采集的参考，三个模型（Qwen2.5-0.5B-4bit、Qwen3-0.6B-4bit、SmolLM2-135M-8bit）16/16 argmax、16/16 贪心一致，max\|Δlogit\| 全为 **0**；用旧的 0.32.5 参考跑时也通过（最大差 0.046875 / 0.3125，恰好解释了重新采集的原因）。
- `go test ./internal/backend/mlxgo` 其余用例（引擎、合成目录、tool call、plan/rope/quant 选择）与 `go test ./internal/runtime -run MLX`（含 SmolLM2 真实权重对话）全部通过。
- `go run ./script/mlx -verify-manifest` 核对 0.33.0 两个 wheel 与两个成员摘要通过；`go test ./internal/mlxpack ./setup ./internal/bundle ./cmd/tingly-infer` 通过。

### 验证状态

[实测] 在 Linux 上可验证的部分：`go test ./internal/mlxpack` 覆盖下载与缓存复用、wheel/成员/归档摘要不匹配、损坏安装、过期版本/提交、离线复用与构建回退调用；`go run ./script/mlx -verify-manifest` 从 PyPI 重新下载两个 wheel，逐一核对大小、wheel 摘要与成员摘要并通过。`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过。0.33.0 的 Linux 结果见上一节。

[未验证] 本机是 Linux：`task mlx:fetch` 的真实构建（含新补丁在 Apple clang 下编译）、`install_name_tool`/`codesign`、两个 dylib 的动态加载与 `mlx_version` 报告都只能在 Apple Silicon Mac 上验证。首次 Mac 运行应确认 `task mlx:fetch` 完成构建、`task mlx:check` 打印 `mlx 0.33.0`，然后跑一次 `task eval ENGINE=mlx`（或 `task eval ENGINE=mlx DRY_RUN=1` 先看解析计划）。旧的 `lib/mlx/0.32.5/` 目录不会被自动删除，确认 0.33.0 可用后可手工移除。`.mlxfn` 导出/导入回退路径（`script/mlxexport` 与 `-tags mlxspike` runner）没有在 0.33.0 下重跑：本次只重采了 ops 与 oracle 参考，运行时用的是 Go 构建的图。

## 与图像生成目标的关系

[事实] stable-diffusion.cpp 的文档已有 [qwen_image](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/qwen_image.md)、qwen_image_2.1 和 qwen_image_edit；mflux 也支持 Qwen Image 与 Qwen Image 2.1。两条路线在 Mac 上都能跑 Qwen-Image。

建议不变：图像生成先走 stable-diffusion.cpp + purego。它与 llama.cpp 同属 ggml 体系，Linux、CUDA 和 Metal 是同一条路径，也符合不使用 CGO、由 Infer 提供管理层的方案。mflux 与 mlx-lm 的情况相同：是 Python 库，没有官方 HTTP 服务。如果将来 Mac 上的图像速度不够，可以沿 (b) 的外部引擎 backend 接入一个 mflux 服务进程，但前提同样是真机测量。[估计] 扩散模型的计算受算力约束，MLX 与 ggml Metal 的差距需要实测，不能套用 LLM 解码的数据。
