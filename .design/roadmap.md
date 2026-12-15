# 路线图

全项目唯一的任务跟踪表，状态截至 2026-12-15。目标是完成以 CGO_ENABLED=0 构建的 Go 推理基础设施。

Infer 的价值在管理层：调度、准入、KV 与前缀缓存、用量计量和隔离。计算交给成熟引擎，llama.cpp 经 yzma 动态加载作为通用路径，GoInfer 纯 Go CPU 只作已支持模型的回退，见[纯 Go 路径的定位](execution.md#纯-go-路径的定位)。不做逐架构的引擎工作。

## 已有能力

实现与验证见各主题文档，此处不再重复。

| 能力 | 文档 |
|---|---|
| 模型预热、按需加载、空闲卸载与 LRU 淘汰 | [按需加载与空闲卸载](lifecycle.md#按需加载与空闲卸载) |
| 目录快照与重载 | [加载、发布、退出](lifecycle.md#加载发布退出) |
| YAML 服务配置与热重载 | [服务配置](lifecycle.md#服务配置)、[热重载](lifecycle.md#热重载) |
| 优雅排空、就绪探针与进程退出 | [排空、就绪与进程退出](lifecycle.md#排空就绪与进程退出) |
| 显式会话与准入 | [生命周期](lifecycle.md#kv-所有权)、[准入](lifecycle.md#准入) |
| 前缀复用与缓存隔离 | [前缀复用](prefix.md)、[缓存隔离](prefix.md#缓存隔离) |
| 显存预留、按步组批、批内优先级、多卡分层、自动选卡与多副本 | [资源管理](resources.md)、[批内优先级与取消](resources.md#批内优先级与取消) |
| 多副本缓存局部性路由 | [多副本缓存局部性路由](prefix.md#多副本缓存局部性路由) |
| llama.cpp 故障隔离（受监管子进程：对话、生图、嵌入） | [故障隔离](isolation.md) |
| 嵌入模型与 `/v1/embeddings` | [计算后端](execution.md)、[嵌入请求](generation.md#嵌入请求) |
| Anthropic Messages 原生映射（内容块、思考、cache_control、用量） | [协议与身份](gateway-usage.md#协议与身份)、[Anthropic Messages 对齐](gateway-usage.md#anthropic-messages-对齐) |
| 视觉与音频输入（mtmd mmproj） | [图像输入](generation.md#图像输入)、[音频输入](generation.md#音频输入)、[多模态输入](models.md#多模态输入mtmd) |
| 批量推理（`BatchChat` 与 `/v1/batches`） | [批量推理](control.md#批量推理) |
| LoRA 适配器 | [模型适配](models.md#lora-适配器)、[实例生命周期](lifecycle.md#lora-适配器生命周期) |
| 图像生成与编辑（文生图、img2img、局部重绘） | [图像生成](image.md)、[图像编辑](image.md#图像编辑img2img-与局部重绘2026-12-15) |
| 部署前校验与模型拉取（`validate`、`pull`） | [部署前校验与拉取](lifecycle.md#部署前校验与拉取)、[GUIDE](../GUIDE.md#部署前校验与模型拉取) |
| MLX 运行时供给与 Go 图评测（`mlx:fetch`、`bench:mlx`） | [MLX](mlx.md)、[运行时库供给](mlx.md#运行时库供给mlxfetch2026-12-15) |
| Metal 自动规划与 KV 预算 | [Metal](metal.md) |
| KV 缓存量化 | [KV 量化](resources.md#kv-量化) |
| Prometheus 指标 | [Prometheus 指标](observability.md#prometheus-指标) |
| 请求级追踪与 `/debug/requests` | [请求追踪](observability.md#请求追踪与-debugrequests) |
| 图像生成请求追踪与生图阶段直方图 | [请求追踪](observability.md#请求追踪与-debugrequests) |

## 任务表

状态取值：已完成、进行中、已提议、待硬件、不做。

| 任务 | 范围 | 状态 | 负责 (线程/PR) | 验收条件 | 依赖/硬件 |
|---|---|---|---|---|---|
| TB 终端会话映射 | 可信租户、用户、会话标识隔离 KV 句柄与前缀缓存 | 已完成 | [#1](https://github.com/tingly-dev/tingly-infer/pull/1) | 同一提供商下不同终端用户无法共享句柄或前缀，见[终端会话映射](prefix.md#终端会话映射) | 无 |
| 纯 Go 路径调研（收窄） | 只记录纯 Go 覆盖范围与缺口，不写逐架构代码；同时记录当时的 MLX 决策 | 已完成 | [#2](https://github.com/tingly-dev/tingly-infer/pull/2) | 结论写入[纯 Go 路径的定位](execution.md#纯-go-路径的定位)与[早期的 MLX 决策](execution.md#mlx-后端重新评估-2026-12-15) | 无 |
| Qwen2.5 Q4_K_M 开放 GoInfer | 解除固定摘要沿用的 llama.cpp 限制，不新增执行代码 | 已完成 | [#4](https://github.com/tingly-dev/tingly-infer/pull/4) | 无动态库时 TestGoInferQwenQ4 严格模式加载并回答 Paris，有库时仍优先 llama.cpp | 无 |
| GoInfer 预分词上游问题 | smollm 预分词缺失；Sequence[Digits, ByteLevel] 被静默按 cl100k 切分。已起草 issue，未提交 | 已提议 | — | 用户批准后向上游提交；上游修复后 SmolLM2 可在[适配规则](models.md#适配规则)下评估开放 GoInfer | 用户批准对外发布 |
| 批处理优先级与逐序列取消 | 批内逐序列取消、准入优先级、CPU 混合长短请求测量 | 已完成 | [#7](https://github.com/tingly-dev/tingly-infer/pull/7) | 混合长短请求比较首段延迟与吞吐；取消一条不影响其他序列输出，槽位回收，见[批内优先级与取消](resources.md#批内优先级与取消) | 可控单步执行；CPU 即可测量 |
| 离线批处理 API | `Runtime.BatchChat`/`Manager.BatchChat`：逐项错误、总期限与单项超时、取消、进度与有序回调、按优先级和 `BatchTokens` 分块、后台优先级并发上限、`POST /v1/batches` 内联开发入口（1 MiB / 1024 项） | 已完成 | [#48](https://github.com/tingly-dev/tingly-infer/pull/48) | 假后端覆盖顺序、部分失败、期限、取消、优先级、分块、回调与 400 上限；Qwen2.5 0.5B Q8_0 上 8 条短提示批次与串行输出一致，耗时见[批量推理 API](../HISTORY.md#2026-12-15--批量推理-api)，设计见[批量推理](control.md#批量推理) | 无（CPU）；生产批处理面由 TB 负责 |
| 自动选卡与多副本调度 | 自动 GPU 放置、带会话亲和的副本路由、开放 llama.cpp row split 模式 | 已完成 | [#9](https://github.com/tingly-dev/tingly-infer/pull/9) | 虚拟设备上自动放置可复现，同一会话回到持有其 KV 的副本，row split 可配置，见[自动选卡](resources.md#自动选卡与实测校准)、[多实例调度](lifecycle.md#多实例调度)、[行切分](resources.md#行切分)。实卡验证并入下方校准行 | 设备分配量与空闲量；实测需多卡 |
| 多副本缓存局部性路由 | 每个副本的前缀池即索引；就绪副本按“租用数 − 前缀权重 − pin 权重”选，权重可调；卸载或淘汰后不再命中；按原因与预计复用位置出指标 | 已完成 | [#45](https://github.com/tingly-dev/tingly-infer/pull/45) | 两副本假后端交替流量下命中率由 0/24 升到 19/24；真实 Qwen2.5 0.5B Q8_0 两副本由 0/20 升到 15/20；会话仍固定，卸载/淘汰后不命中，见[多副本缓存局部性路由](prefix.md#多副本缓存局部性路由)、[HISTORY](../HISTORY.md) | 无；隔离副本用摘要提示近似，分层卸载中的 KV 不参与 |
| LoRA 适配器 | 每个模型实例随基座加载摘要固定的 llama.cpp LoRA；请求用 `adapter` 与 `adapter_scale` 选择；前缀、会话与批内 KV 按适配器分区；失败适配器只影响自身 | 已完成 | [#58](https://github.com/tingly-dev/tingly-infer/pull/58) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；Qwen2.5-0.5B + 2 MiB GGUF LoRA 验证输出变化、scale=0 等价基座、前缀/会话隔离、坏基座元数据与实例重载，见[LoRA 适配器生命周期](lifecycle.md#lora-适配器生命周期)、[缓存隔离](prefix.md#缓存隔离)与[模型适配](models.md#lora-适配器) | 无（CPU）；只对 llama 后端开放 |
| Prometheus 指标导出 | worker 与 Go API 的 `/metrics`：生命周期、准入、合批、前缀与会话、KV 卸载、放置、请求直方图 | 已完成 | [#10](https://github.com/tingly-dev/tingly-infer/pull/10) | 解析器校验输出格式，身份与会话值不进入标签，见[Prometheus 指标](observability.md#prometheus-指标) | 无 |
| 请求追踪与 `/debug/requests` | 每请求 id（受信任 `X-Request-Id` 或生成）、HTTP/排队/加载/副本/前缀/预填充/解码/TTFT/停止原因阶段记录；进程级有界 ring（`-request-ring`/`spec.server.requestRing`，默认关闭）；`/debug/requests` 与 `/metrics` 同级鉴权；日志、错误响应、SSE 最终 chunk 与 TB observer 钩子；新增阶段直方图 | 已完成 | [#50](https://github.com/tingly-dev/tingly-infer/pull/50) | `CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过；`-race` 覆盖新 observe 包与 runtime trace 测试；假后端覆盖缓存命中、冷加载、排队与取消，脱敏测试证明提示与身份不外泄，见[请求追踪](observability.md#请求追踪与-debugrequests) | 无 |
| 图像生成请求追踪 | `/v1/images/generations` 与原生 `GenerateImage` 写同一条 `Sample`：排队、冷加载、上下文构建、聚合采样、VAE、总耗时，以及尺寸/步数/CFG/张数（仅数字，不含提示词）；路由前拒绝、冷加载失败与排队取消也落 ring；`/metrics` 新增生图阶段直方图 | 已完成 | [#52](https://github.com/tingly-dev/tingly-infer/pull/52) | `CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过；假引擎覆盖成功、采样中取消、加载失败与准入拒绝，每种请求一条 ring 记录，脱敏测试证明提示与负向提示不外泄，见[请求追踪](observability.md#请求追踪与-debugrequests) | 无 |
| 分层 KV 卸载 | 被淘汰的前缀或会话 KV 存入内存（可选磁盘），命中时恢复；拷贝与写盘移出缓存锁，主机内存计入进程级账本 | 已完成 | [#8](https://github.com/tingly-dev/tingly-infer/pull/8)，锁外拷贝 [#12](https://github.com/tingly-dev/tingly-infer/pull/12) | 淘汰后再次命中能恢复且输出与未淘汰一致；恢复耗时低于重新预填充；慢写盘不阻塞同模型请求，见[分层 KV 卸载](prefix.md#分层-kv-卸载) | 后端支持状态导出与导入 |
| KV 缓存量化 | llama.cpp `type_k`/`type_v`：`kvType` 支持 f16/q8_0/q4_0，按 ggml 块大小估算并进入自动选卡、Metal 规划、设备账本、前缀槽与状态/指标；量化 V 需 flash attention，后端拒绝时给出明确错误 | 已完成 | [#56](https://github.com/tingly-dev/tingly-infer/pull/56) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；公式单测覆盖块大小、GQA 与多个窗口，假设备验证量化估算改变放置；Qwen2.5-0.5B Q8_0 同一 128-token 提示在 f16 与 q8_0 下各贪心解码 32 token，一致 21/32，估算 6291456→3342336 字节，见[KV 量化](resources.md#kv-量化)与 [HISTORY](../HISTORY.md#2026-12-15--kv-缓存量化) | 无（CPU）；Metal/CUDA 实卡与 q4_0 质量未验收 |
| Metal 真机验收 | [TestAutoMetalPrefix](metal.md#真机验收) 以及 CPU 与 Metal 的 `task bench` 对比 | 待硬件 | — | 设备选择、KV 估算、前缀命中、输出一致、额度归还均通过；记录两组 bench 结果 | Apple Silicon Mac |
| 显存实测校准与异构选卡验证 | 对比预估与实测峰值，验证异构设备上的自动放置 | 待硬件 | — | 在两种不同型号显卡上记录预估与实测峰值差异，并验证放置结果 | 两种不同型号 GPU；底层暴露设备分配量、可释放对象和上下文峰值；自动选卡已记录估算与加载前后空闲量（[#9](https://github.com/tingly-dev/tingly-infer/pull/9)），运行 TestAutoPlacementCheckpoint 采集 |
| CUDA / ROCm / Vulkan 实测 | 各后端真实加载、推理与多卡分层 | 待硬件 | — | 每个后端记录加载日志、输出一致性和 bench 结果 | 对应厂商的 GPU |
| YAML 服务配置热重载 | SIGHUP 与鉴权端点触发，按模型 ID 差异重载，先加载后切换，在途请求排空，拒绝时整体保留旧配置 | 已完成 | [#11](https://github.com/tingly-dev/tingly-infer/pull/11) | 假后端覆盖四类差异、原子拒绝、在途请求与会话保留，/healthz 给出 generation，见[热重载](lifecycle.md#热重载) | 无 |
| 优雅排空与就绪 | `/readyz` 与 `/healthz` 分工；`POST /admin/drain` 可选宽限与 `?abort=1`；SIGTERM/SIGINT 先排空后退出，超时强制退出并终止隔离子进程；排空、取消与强杀指标 | 已完成 | [#53](https://github.com/tingly-dev/tingly-infer/pull/53) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；假后端覆盖慢流完成、503 与 Retry-After、abort 取消与信号时序；Qwen2.5-0.5B Q4_K_M 流式生成中途 SIGTERM 后完整收到 `[DONE]` 且退出码 0，见[排空、就绪与进程退出](lifecycle.md#排空就绪与进程退出) | 无 |
| OpenAI 参数覆盖 | stop（含跨片段）、n 拒绝、seed 默认随机、response_format、include_usage、logprobs、惩罚与 logit_bias、text 片段与 developer 角色、统一错误对象、模型查询与 JSON 404 | 已完成 | [#13](https://github.com/tingly-dev/tingly-infer/pull/13) | 假后端逐字段 HTTP 测试与 Qwen2.5 实测通过，见[参数审计](generation.md#openai-参数审计) | 无 |
| Anthropic Messages 原生对齐 | 审计 Anthropic 请求、响应和流式事件，原生类型补充内容块、块级回调、stop_reason 与 stop_sequence、思考块与预算、top_k、System 字段和用量拆分；不加 HTTP 端点 | 已完成 | [#16](https://github.com/tingly-dev/tingly-infer/pull/16)，真实权重复验 [#60](https://github.com/tingly-dev/tingly-infer/pull/60) | 假后端覆盖工具往返、思考块、停止原因和块顺序；Qwen3-0.6B Q8_0 覆盖 thinking→text/tool_use、预算强制结束、停止序列、回放与 400 拒绝，见[Anthropic Messages 对齐](gateway-usage.md#anthropic-messages-对齐)与 [HISTORY](../HISTORY.md#2026-12-15--qwen3-真实权重上的思考块anthropic-对齐复验) | 无 |
| 工具调用语法约束 | `internal/gbnf` 把工具 schema 子集编译成 GBNF；llama.cpp 经 `llama_sampler_init_grammar` 原生约束强制调用，GoInfer 保留 masker 与提示解析；llama 上子集外 keyword 返回 400，采样器失败记日志并回退；grammar/parse/repaired 计数进入 Status 与 `/metrics` | 已完成 | [#51](https://github.com/tingly-dev/tingly-infer/pull/51) | 子集与拒绝路径、tool_choice、多调用块顺序有单元与假后端测试；Qwen2.5-0.5B Q8_0 上同一强制调用的 10 条提示约束 10/10 有效、提示解析 8/10，见[工具调用语法约束](generation.md#工具调用语法约束)与 [HISTORY](../HISTORY.md#2026-12-15--工具调用语法约束) | 无（CPU） |
| 自动调用惰性语法与更宽 schema 子集 | auto 在 llama.cpp 上用 `llama_sampler_init_grammar_lazy_patterns`，模板标记（`<tool_call>` 等）触发后才约束调用；未触发时输出不变；支持多调用与闭合边界。GBNF 子集新增 type 数组、局部 `$ref`/`$defs`、混合 enum、primitive `anyOf`、anchored `pattern`、integer `minimum`/`maximum` | 已完成 | [#54](https://github.com/tingly-dev/tingly-infer/pull/54) | 单元测试覆盖新子集与每个拒绝关键词；假后端覆盖惰性触发、普通回答不变、none、多调用与关闭开关；Qwen2.5-0.5B Q8_0 auto 10 条含冲突的提示惰性语法 10/10 有效、提示解析 4/10，普通回答逐字一致，见[工具调用语法约束](generation.md#工具调用语法约束)与 [HISTORY](../HISTORY.md#2026-12-15--自动工具调用惰性语法与更宽-schema-子集) | 无（CPU）；llama3 裸对象与原生 XML 模板无触发标记，auto 仍不约束 |
| Anthropic cache_control 映射 | 原生 Block、Tool、SystemBlocks 携带 cache_control；生成层用哨兵渲染求 token 边界；前缀池在 Scope 与 Identity 内钉住断点、按 5m/1h 延长寿命、淘汰让位并随分层卸载携带；用量按 Anthropic 口径并按 TTL 拆分；新增断点指标。is_error 维持前缀并写明原因；思考预算真实权重测试 | 已完成 | [#18](https://github.com/tingly-dev/tingly-infer/pull/18) | 假后端覆盖同身份命中、跨身份不命中、TTL 到期、预算压力与用量；Qwen2.5 实测断点写入与读取，见[缓存断点](prefix.md#缓存断点anthropic-cache_control)；思考预算已用 Qwen3-0.6B Q8_0 实测 | 无 |
| TB 原生 Anthropic 入口 | TB nativeClient 直接把 Messages 映射到块字段、SystemBlocks、cache_control 与 OnBlock，见[TB 后续改动](gateway-usage.md#tb-后续改动) | 已提议 | — | TB 双协议测试覆盖思考块、stop_sequence 与流式块顺序 | TB 仓库改动 |
| 图像输入（mtmd） | llama.cpp mtmd 视觉理解：mmproj 描述与摘要、image 内容块（base64/url）、OpenAI image_url data URI、`/v1/models` 与 ModelInfo 能力上报、请求与图片限额、图像请求绕过前缀/会话 KV；模型模板按 GGUF 渲染 | 已完成 | [#44](https://github.com/tingly-dev/tingly-infer/pull/44) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；假后端覆盖块顺序、非法位置、限额与能力上报；SmolVLM-256M + mmproj 在 CPU 上对红方块回答 red（原生与 OpenAI HTTP），见[图像输入实测](../HISTORY.md#2026-12-15--图像输入mtmd) | 无；WebP 不支持，图像请求无 KV 复用 |
| 音频输入（mtmd） | llama.cpp b13171 mtmd 音频理解：投影按 `clip.has_audio_encoder`/`clip.has_vision_encoder` 上报 Vision/Audio；Anthropic 形状的 audio 内容块扩展（base64 WAV）、OpenAI `input_audio`（wav）映射、纯 Go WAV 解码与重采样、4 段/8 MiB 限额、图像与音频互斥、`/v1/models` 的 `capabilities.audio`、媒体请求绕过前缀/会话 KV；复用图像的同一条 parts 管线 | 已完成 | [#61](https://github.com/tingly-dev/tingly-infer/pull/61) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；假后端覆盖块顺序、媒体互斥、非法位置、限额、能力上报与前缀绕过；LFM2-Audio-1.5B Q8_0 + mmproj 在 CPU 上对 10 秒新闻片段回答 `The New York Times`（原生与 OpenAI HTTP），见[音频输入实测](../HISTORY.md#2026-12-15--音频输入mtmd) | 无（CPU）；只接受 WAV（no-CGO 无 MP3/AAC 解码），音频请求无 KV 复用 |
| 纯 Go MP3/AAC 解码（后续） | 评估在 no-CGO 构建中解码 MP3 的纯 Go 路径（帧解析、Huffman 与 IMDCT），使 `input_audio` 的 format 从 wav 扩展；AAC 另行评估。现在不引入依赖 | 已提议 | — | 解码后的 PCM 与参考解码器一致（逐样本或约定容差），WAV 路径行为不变，`CGO_ENABLED=0 go build ./...` 通过 | 无（CPU）；需先决定是否引入纯 Go 编解码依赖 |
| 投影文件固定与准入 | mmproj 作为一等组件：描述记录角色、摘要与大小并纳入 Identity；音频投影以 `audio-projector` 角色区分；内置清单条目可携带投影摘要，严格模式校验权重＋投影；共享投影不复制身份；目录每次重载重算投影，权重不变而投影改变时拒绝更新；SmolVLM-256M 视觉与 LFM2-Audio-1.5B 音频的权重和 mmproj 入清单 | 已完成 | [#46](https://github.com/tingly-dev/tingly-infer/pull/46)、[#62](https://github.com/tingly-dev/tingly-infer/pull/62) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；单元测试覆盖固定/未固定投影、音频投影、摘要不匹配、两模型共享投影与目录换投影，见[文件身份与信任](models.md#文件身份与信任) | 无；自动放置的显存估算尚未计入投影大小 |
| 嵌入接口 | 独立的 `Embedder` 引擎路径（GGUF pooling、一次调用整批、L2 归一化）、`Runtime.Embed`/`Manager.Embed`、`/v1/embeddings`、`/v1/models` 能力标志、输入与批次上限、指标、GGUF 池化与宽度校验 | 已完成 | [#43](https://github.com/tingly-dev/tingly-infer/pull/43) | 假后端覆盖 HTTP 形状、字段拒绝、错误映射与能力标志；bge-small-en-v1.5 Q8_0 上相近句余弦 0.8823 > 无关句 0.3322，重复调用与单条/批次结果一致，见[嵌入请求](generation.md#嵌入请求) | 无（CPU） |
| 旧补全接口 | /v1/completions 的原始提示补全，绕过聊天模板 | 已提议 | — | 需要不经过模板的原始提示编码路径 | 无 |
| 投机解码（受阻） | 通用草稿模型：模型描述记录草稿文件与摘要，管理器随目标加载/卸载并按同设备放置，草稿失败退化为普通解码，配置与指标归 Infer；draft/verify/accept 由 llama.cpp 执行 | 已提议 | — | 贪心输出与非投机解码逐 token 一致，采样保持目标分布；接受率、草稿/接受 token、回退次数与 CPU 吞吐对照，见[投机解码](speculative.md) | 受阻：llama.cpp b13171 与 yzma v1.35.0 未暴露草稿模型绑定与 draft/accept 路径；`common_speculative_*` 仅在 `libllama-common`，C++ ABI。解阻条件见文档 |
| 默认输出长度 | 省略 max_tokens 时按剩余窗口取值，受 -default-max-tokens（默认 4096）与 -max-output-tokens 约束，原生 Go 调用语义不变 | 已完成 | [#15](https://github.com/tingly-dev/tingly-infer/pull/15) | 假后端覆盖短提示、接近满窗、显式值、超策略上限与流式 length，见[默认输出长度](generation.md#默认输出长度) | 无 |
| 满载热重载 | 预热有界等待并保留首个空闲实例，被替换模型的旧实例可排空后原地替换，新请求排队，失败时恢复旧实例；spec.reload 可配置 | 已完成 | [#19](https://github.com/tingly-dev/tingly-infer/pull/19) | 假后端覆盖满载等待、原地替换排队、失败恢复与截止时间；混沌套件 -race 下重载生效率由约 14% 升至 91%，剩余拒绝均为注入故障与非法清单，见[满载下的重载](lifecycle.md#满载下的重载) | 无 |
| 部署前校验与模型拉取 | `tingly-infer validate --config` 复用启动解析检查模型路径、GGUF/投影/LoRA/生图摘要、source 对照、设备与库、预算、副本、KV、路由与 reload，`--strict` 把宿主缺库等 warning 变成失败；`tingly-infer pull --config [--model] [--dry-run] [--offline]` 经 `hfcache`/`modelfetch` 按 `source` 拉取缺失文件并校验摘要，已有文件先验证且绝不覆盖；source 可出现在 weights、mmproj、adapters 与 image 各组件 | 已完成 | [#59](https://github.com/tingly-dev/tingly-infer/pull/59) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；假镜像覆盖下载、二次运行零请求、dry-run 计划、过滤与离线失败；真实 Qwen2.5-0.5B Q8_0 上 `validate` 通过且篡改摘要的副本返回 1，`pull --dry-run` 打印 644.4 MiB 计划，见[部署前校验与拉取](lifecycle.md#部署前校验与拉取)与 [GUIDE](../GUIDE.md#部署前校验与模型拉取) | 无（CPU）；validate 不探测 sd.cpp 设备，生图组件兼容性仍由启动探测 |
| 跨特性压力与混沌测试 | 并发客户端混合优先级、身份、会话、前缀、取消与 deadline，同时热重载、强制卸载、抓取指标；HTTP 负载生成器 loadgen | 已完成 | [#14](https://github.com/tingly-dev/tingly-infer/pull/14) | 设置 TINGLY_STRESS 后在 -race 下连续 10 次通过，覆盖隔离、会话、取消、泄漏、账本与 /metrics 不变量，见[跨特性压力与混沌测试](benchmarks.md#跨特性压力与混沌测试) | 无；竞态检测需 CGO_ENABLED=1 |
| 不可信输入模糊测试 | GGUF 头、Jinja 模板与消息内容、工具调用增量解析、HTTP 请求与身份头、YAML 服务配置、落盘 KV 文件、MLX 图清单 | 已完成 | [#17](https://github.com/tingly-dev/tingly-infer/pull/17) | 9 个 `FuzzXxx` 目标各自带种子语料，本地各跑 2–3 分钟；修复模板 OOM 与词法死循环、KV 文件与配置读取上限；后续补 `mlxgraph` 清单读取上限与第 10 个目标 `FuzzManifest`，见[输入解析模糊测试](fuzzing.md) | 无 |
| llama.cpp 故障隔离 | 可选的进程外后端：每个副本一个受监管子进程，匿名管道加令牌，gob 帧承载原生生成、块事件、取消、会话与用量；崩溃与卡死检测、退避重启、Status 与 /metrics 计数；Go 选项与 YAML 按模型或全局开启 | 已完成 | [#20](https://github.com/tingly-dev/tingly-infer/pull/20) | 假子进程覆盖流式中途崩溃（可重试错误、重启后成功）、卡死看门狗与取消；真实 Qwen2.5 下隔离与进程内贪心输出一致，逐 token 开销约 3–4%，见[故障隔离](isolation.md) | 无；Windows 句柄继承待真机 |
| 隔离 worker 承载嵌入 | `EmbedRequest`/`EmbedReply` 帧：文本、passthrough 前缀策略、pooling/dim 期望、float32 向量、输入 token 用量与子进程计时；隔离实例同时提供 Chat 与 Embed，编码器-only 模型可隔离并只提供 Embed；崩溃、卡死、取消、重启与负载上限沿用现有监管、看门狗与令牌 | 已完成 | [#47](https://github.com/tingly-dev/tingly-infer/pull/47) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；假子进程覆盖嵌入中途崩溃、卡死、取消、超限拒绝、同子进程 Chat+Embed 与 Manager 的 HTTP 429；bge-small-en-v1.5 Q8_0 上隔离与进程内向量在容差内一致，杀掉 worker 后重启向量一致，见[故障隔离](isolation.md) | 无（CPU） |
| MLX 后端（Go 模型图） | mlx-c + Go 逐架构模型图 | 进行中 | [#34](https://github.com/tingly-dev/tingly-infer/pull/34) | 用户确定改为在 Go 侧从 config/权重头建图，不再依赖预导出图；图构建已完成，见 [Go 图构建](mlx.md#go-图构建mlxgo2026-12-15)；接入 Manager 与服务入口仍待提议 | 无 |
| MLX 接入重新评估 | 调研 MLX 生态与四种接入方案，写入 mlx.md | 已完成 | [#25](https://github.com/tingly-dev/tingly-infer/pull/25) | 结论与推荐见 [MLX 接入的重新评估](mlx.md#结论) | 无 |
| MLX 经 TB 外部 provider | 用户自行运行 oMLX、mlx_lm.server 或 LM Studio、Ollama 的 MLX 路径，TB 以自定义端点路由；补充使用说明 | 已提议 | — | 文档写明配置步骤、MLX 端口只监听回环地址，以及 Infer 语义（会话、前缀隔离、cache_control）不适用 | Apple Silicon Mac |
| llama.cpp Metal 与 MLX 真机对比 | 同模型 GGUF Q4_K_M 与 MLX 4bit，loadgen 并发 1/4/16，预填充、解码、首 token、峰值内存与贪心输出对照 | 待硬件 | — | 结果写入 HISTORY.md，判断是否超过 1.3 倍阈值，见[验证方法](mlx.md#验证方法) | Apple Silicon Mac，建议 ≥ 32 GB |
| 监管外部 MLX 引擎（mlx-server backend） | 复用 #20 的监管、预算、指标，HTTP 转发到固定版本的 mlx_lm.server_v2；单租户，声明前缀隔离与 cache_control 不支持 | 已提议（有条件） | — | 假 HTTP 引擎覆盖崩溃重启、stalled 判卡、断开取消、预算与多身份拒绝；真机测开销，见[方案 (b)](mlx.md#b-监管外部引擎子进程) | 上一行真机对比显示明显差距；server_v2 进入正式发行版 |
| MLX 导出图验证（路径 A 阶段 0） | 核实 `.mlxfn` 导出与 mlx-c 导入能否满足 LLM 解码；Linux CPU 上导出 SmolLM2-135M 8bit 的前向一步，Go（purego，无 CGO）加载调用并对比 Python；评估 Swift 桥与转译路径 | 已完成 | [#26](https://github.com/tingly-dev/tingly-infer/pull/26) | logits 与 Python 逐位一致，贪心 token 相同，goinfer 分词一致；shapeless 不可用、需固定形状分桶，见[不依赖 Python 复用 MLX 模型图](mlx.md#不依赖-python-复用-mlx-模型图2026-12-15-验证) | 无 |
| MLX 轻量导出流水线（路径 A 阶段 0.5） | 最小 uv 工具链（锁定、`--no-deps`）；只用 config 与 safetensors 头导出、不下载权重；图键与多检查点共用；容量阶梯与单一预填充块；设备结论；`script/mlxexport` 与 Go 端 `internal/backend/mlxgraph` | 已完成 | [#27](https://github.com/tingly-dev/tingly-infer/pull/27) | 头信息与 config 两种导出的图，Go 加载真实权重后 logits 与 mlx-lm 差 0；Qwen2.5-0.5B-Instruct 与 Coder 共用一图，见[导出流水线](mlx.md#导出流水线2026-12-15) | 无 |
| MLX 算子绑定（mlxrt） | `internal/backend/mlxrt`：purego 加载 mlx-c（固定提交 3a68346、MLX 0.32.5），类型化 Array/Dtype/Dims/Stream，覆盖创建、形状、量化 matmul、注意力（causal/bool/加性掩码）、RoPE、归一化与激活、采样、KV 更新、eval/流/内存；Python 只在转换期生成参考值 | 已完成 | [#28](https://github.com/tingly-dev/tingly-infer/pull/28) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；无 `MLX_LIB` 时算子测试跳过，设置后 46 个参考用例在 Linux CPU 上通过，见[算子绑定](mlx.md#mlx-c-算子绑定mlxrt2026-12-15) | 无 |
| MLX 图对齐 Oracle（路径 A 前置） | mlx-lm 参考生成器（固定提示、top-64/全量 logits、版本记录、HF 缓存优先、批量与 `--dry-run`）；Go `Step` 接口与逐位置比较（logit 差、argmax、贪心）；扰动自测；llama/qwen2/qwen3 三个微型模型；新增架构流程与容差写入文档 | 已完成 | [#31](https://github.com/tingly-dev/tingly-infer/pull/31) | 导出图路径差 0、扰动路径必须报错；`refs/` 参考文件与 `go test -tags mlxspike`，见[对齐 Oracle](mlx.md#对齐-oracle2026-12-15) | 无 |
| MLX Go 图构建（mlxgo） | `internal/backend/mlxgo`：按 `mlxplan` 计划与 safetensors 权重在 Go 里建图（量化/全精度 embedding、GQA、RoPE、RMSNorm、gated silu MLP、tied/独立 lm_head）；固定容量 KV 按块增长；模型独占锁定的 OS 线程；`Prefill`/`Step` 满足 oracle.Step；`task bench:mlx` 供 Mac 评测 | 已完成 | [#34](https://github.com/tingly-dev/tingly-infer/pull/34) | Qwen2.5-0.5B-4bit（qwen2）、SmolLM2-135M-8bit（llama）、Qwen3-0.6B-4bit（qwen3）各 16/16 位置 max\|Δlogit\|=0、argmax 与贪心全同；`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过，无 `MLX_LIB` 时跳过，见[Go 图构建](mlx.md#go-图构建mlxgo2026-12-15) | 无；Metal、批处理、滑动窗口与 MoE/gemma3 未覆盖；Mac 性能待真机 |
| MLX 运行时库供给（mlx:fetch） | `script/mlx`（Go）与 `internal/mlxpack`：固定 macOS arm64 的 `mlx`/`mlx-metal` wheel 与成员摘要，从固定 mlx-c 提交构建 `libmlxc`，校验后原子安装到 `lib/mlx/0.32.5/darwin-arm64/`；`task mlx:fetch`/`mlx:check` 校验并加载两个 dylib；`bench:mlx` 默认找到安装目录，`MLX_LIB` 仍可覆盖；`script/mlxrt/package.sh` 产出可发布的 libmlxc 归档 | 已完成 | [#35](https://github.com/tingly-dev/tingly-infer/pull/35) | Linux 上 `go test ./script/mlx` 覆盖下载/缓存/摘要/离线/版本错配/构建回退；`go run ./script/mlx -verify-manifest` 从 PyPI 核对两个 wheel 与成员摘要通过；`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过，见[运行时库供给](mlx.md#运行时库供给mlxfetch2026-12-15) | 无；macOS 真机的构建、加载与 `mlx_version` 报告待验证 |
| 统一模型下载（hfcache） | 示例 fetch、serve/curl 与手动下载统一经公共 `hfcache`，新增 `internal/modelfetch`（固定摘要、下载前大小上限、硬链接发布）与 `task fetch`；`HF_ENDPOINT` 镜像、token、续传、离线与 huggingface-cli 缓存共享在各处一致；GUIDE 记录单一入口 | 已完成 | [#38](https://github.com/tingly-dev/tingly-infer/pull/38) | 假镜像覆盖下载、离线命中零请求、下载前大小拒绝、陈旧缓存恢复与嵌套文件；Qwen2.5 Q8_0 以 `HF_HUB_OFFLINE=1` 从缓存命中并硬链接，见[模型下载](../GUIDE.md#模型下载hfcache) | 无 |
| MLX 服务入口（serve:mlx） | 独立 MLX engine 接入现有生成层：每序列一个 mlxgo.Model、模型目录识别、tokenizer.json 与模板、Prefill/Step 循环、设备与内存预算、Taskfile `serve:mlx`/`curl:mlx` | 已提议 | — | 假引擎覆盖取消与错误；Mac 上 `task serve:mlx` 端到端出词并与 `bench:mlx` 数字对照 | Mac 真机；需先完成 mlxgo 后端与 Manager 的接入，见[serve:mlx 方案](mlx.md#servemlx-方案提议未实现) |
| MLX 导出图 Mac 验证（路径 A 阶段 1） | 在 Apple Silicon 上以 GPU 设备导出 Qwen2.5-7B 4bit、Qwen3-30B-A3B、gemma3，Go 程序测预填充/解码与峰值内存，对比 mlx-lm 原生与 llama.cpp Metal | 待硬件 | — | 导出图与 mlx-lm 原生相差 ≤ 5%，相对 llama.cpp Metal 达到 1.3 倍阈值，见[分阶段计划](mlx.md#推荐与分阶段计划)；另验证 Metal 图跨芯片代际（NAX）可用，见[设备](mlx.md#5-设备) | Apple Silicon Mac，≥ 32 GB（导出本身不需要大内存） |
| MLX 后端（路径 A 阶段 2–3） | 转换已由阶段 0.5 完成（图与清单，权重直接用 mlx-community safetensors）；build tag 下的 mlx backend：读 mlxgraph 清单、锁线程执行器、固定缓冲区 KV 作为 cache.State、前缀池、safetensors 卸载、预算；批处理与滑动窗口、SSM 缓存外观；Metal 打包 | 已提议（有条件） | — | 小模型在 Linux CPU 上正确性测试通过，接入 Manager 与隔离 worker；Mac 上覆盖 3 种缓存种类 | 阶段 1 通过；Metal 部分需 Apple Silicon |
| 图像生成设计与原型 | 调研 stable-diffusion.cpp 对 Qwen-Image 的支持、文件、内存、构建与 C API；决策与管理层设计；purego 绑定 sd.cpp，CPU 生成一张图 | 已完成 | [#24](https://github.com/tingly-dev/tingly-infer/pull/24) | `.design/image.md` 含决策记录与分阶段计划；假库测试通过；SD-Turbo 在 CPU 上经绑定出图并验证取消，见[原型实测](image.md#原型实测) | 无 |
| 图像模型供给（镜像优先） | `script/image` 与 `task image:fetch`/`image:check`/`image:list`：按固定清单把 SD-Turbo 与 Qwen-Image/Edit 的组件取到 `.local/image/<model>/`，复用 `hfcache`（HF 缓存优先、`HF_ENDPOINT` 镜像、token、续传、离线），逐文件记录仓库、提交、大小与 SHA-256；默认只取 CPU 可跑的 SD-Turbo | 已完成 | [#39](https://github.com/tingly-dev/tingly-infer/pull/39) | 离线复用并校验 SD-Turbo 摘要；`image:check` 对截断副本报 size 错误且不触网；`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过，见[模型供给](image.md#模型供给) | 无 |
| 图像生成管理层集成（进程内） | ImageModel 多文件描述与组合摘要、Manager 生命周期、显存估算与 max_vram、准入与取消、指标、GenerateImage 原生 API、/v1/images/generations、YAML/JSON image 配置 | 已完成 | [#41](https://github.com/tingly-dev/tingly-infer/pull/41) | 假引擎覆盖加载失败、取消、排队、预算淘汰与热重载；SD-Turbo 经 Manager 在 CPU 上端到端出图并证明空闲卸载；HTTP 字段与错误测试；估算 2198 MiB / 实测 2020 MiB，见[第二阶段实测](image.md#第二阶段实测manager-进程内接入2026-12-15) | 无（CPU） |
| 图像生成隔离与安装 | 生图隔离子进程、ImageRequest/ImageReply 帧与看门狗、崩溃重启；`script/sdcpp` 安装器（固定版本与摘要、保留符号链接）；SONAME 冲突检测；预热探测 | 已完成 | [#42](https://github.com/tingly-dev/tingly-infer/pull/42) | 假子进程覆盖崩溃重启、卡死、取消与探测失败；真实 SD-Turbo 经 worker 出图，杀掉子进程后下一请求成功（crashes=1 restarts=1）；安装器离线复用并校验摘要，探测 32 ms，见[第二阶段实测](image.md#第二阶段实测隔离安装器与预热2026-12-15) | 无 |
| 图像编辑（img2img 与局部重绘） | `InitImage`/`Strength`/`Mask` 绑定 sd.cpp 的 `init_image`/`strength`/`mask_image`；尺寸从 init image 派生；单图 16 MiB 上限；隔离帧；`/v1/images/edits` multipart；追踪字段 | 已完成 | [#55](https://github.com/tingly-dev/tingly-infer/pull/55) | 假库、运行层、隔离与 HTTP 测试覆盖参数、上限与错误；真实 SD-Turbo 256×256 基线、strength 0.5 的 img2img 与一次 mask 重绘，三张 PNG 在 `library/outputs/add-image-to-image-editing/`，见[图像编辑](image.md#图像编辑img2img-与局部重绘2026-12-15) | 无（CPU） |
| HTTP 面与原生边界安全审计 | 鉴权与端点门禁、请求体与超时、模型/KV/适配器/MLX 路径、远程媒体抓取、响应头与错误内容、隔离令牌与帧；修复内网 SSRF、适配器与冷启动错误的路径泄露、缺失的 nosniff、空指标源 panic 与批量文本预算 | 已完成 | [#63](https://github.com/tingly-dev/tingly-infer/pull/63) | `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；新增地址分类/重定向、本地抓取拒绝、响应头、404 不回显、批量预算、适配器与冷启动路径脱敏测试，审计表见[安全边界](security.md#审计表) | 无 |
| Qwen-Image GPU 验证 | Qwen-Image Q4_K_M/Q8_0 + Qwen2.5-VL-7B + VAE 在 CUDA 上出图，实测显存校准估算，Edit-2509 参考图，Vulkan 与 Metal 抽查 | 待硬件 | — | 1024×1024、20 步出图，显存实测与估算差异写入 HISTORY，取消与崩溃恢复成立 | 24 GB NVIDIA 卡（Q8_0 全驻留需 40/48 GB），主机内存 ≥ 64 GB，Linux CUDA 自建 sd.cpp；Metal 需 ≥ 32 GB Apple Silicon |
| 纯 Go 补模型架构 | — | 不做 | — | — | llama.cpp 已覆盖 |
| Python diffusers/ComfyUI 生图旁路 | — | 不做 | — | — | 违反部署无 Python，见[图像生成决策](image.md#决策经-purego-动态加载-stable-diffusioncpp) |
| 自研张量并行 | — | 不做 | — | — | 使用 llama.cpp row split |
| 拓扑感知优化 | — | 不做 | — | — | 本地一两张卡收益有限 |
| KV 跨实例转移（预填充与解码分离） | — | 不做 | — | — | 属于集群规模，超出范围 |

不做的任务若要重新评估，须先有实测证据。MLX 的重新评估见 [mlx.md](mlx.md)，后续是否推进取决于 Metal 与 MLX 的真机对比。

## 更新方式

- 线程开工时把对应行改为进行中，在负责列填写线程分支名。
- 线程的 PR 合并时，在同一 PR 内把该行改为已完成，负责列换成 PR 链接，验收条件链接到记录设计的章节。
- 新增候选工作先在本表加一行，状态为已提议。硬件验收另起一行，与功能实现分开记录。
- 上游支持、构建成功与本机实测分别记录，实测数据写入 [HISTORY.md](../HISTORY.md)。
- 表头日期随每次更新改写。其他文档不再维护独立的待办列表，只链接本表。
