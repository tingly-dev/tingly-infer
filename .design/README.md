# Tingly Infer 设计索引

[按主题查找决策](#实现与决策) · [路线图](roadmap.md) · [使用指南](../GUIDE.md) · [实验记录](../HISTORY.md)

每个主题在同一份文档里说明设计取舍、实现和验证方法。

TB 管理身份、路由和对外协议。Infer 决定模型何时可用、哪些请求能执行、使用哪个设备、缓存保留多久。计算引擎加载权重、执行模型图并管理物理缓冲区。文本模型由 llama.cpp 逐步解码，没有纯 Go 回退，见[计算后端](execution.md)。

```mermaid
flowchart TB
  A[OpenAI Chat / Anthropic Messages] --> TB[TB 鉴权与路由]
  TB -->|原生 provider| N[Runtime.Chat]
  TB -.独立部署.-> H[Infer HTTP / SSE]
  G[Go 应用] --> N
  G --> S[Runtime.ChatSession]
  subgraph I[Tingly Infer]
    N --> R[endpoint.run]
    H --> R
    S --> R
    D[目录快照 / 单模型 Open] --> M[model 识别与适配] --> E[模型实例与能力]
    E --> R
    P[资源配置与请求策略] --> R
    R --> Q[准入与 KV 租用]
    Q --> T[模板与输入编码]
    T -->|独立上下文| L[llama 绑定 / llama.cpp Decode]
    T --> B[Infer 动态批处理] --> L
    V[显存预算] --> E
    V --> L
    L --> O
  end
  O -->|Result 与回调| TB
  O -->|独立模式| H
```

## 实现与决策

| 主题 | 实现说明 | 设计决策 |
|---|---|---|
| 运行时与后端 | [包结构](packages.md)、[控制面](control.md)、[硬件与执行](execution.md)、[故障隔离](isolation.md) | [后端职责](execution.md#后端职责)、[受监管的 llama.cpp 子进程](isolation.md#决策每个副本一个子进程匿名管道加令牌复用内部类型)、[yzma 退役清单](yzma-retirement.md)、[GoInfer 退役计划](goinfer-retirement.md)、[使用清单](../.research/goinfer-usage.md) |
| 原生接入 | [生成与协议](generation.md)、[图像输入](generation.md#图像输入)、[音频输入](generation.md#音频输入)、[嵌入请求](generation.md#嵌入请求)、[TB 双协议用量](gateway-usage.md) | [协议与身份](gateway-usage.md#协议与身份)、[Anthropic 内容块](gateway-usage.md#决策在原生类型中采用-anthropic-内容块) |
| 宿主原生能力 | [macOS Vision OCR 与 AVSpeechSynthesizer TTS](apple-native.md) | [可行性与候选能力](apple-native.md#候选能力对比)、[与 VLM OCR 的分工](apple-native.md#与-vlm-ocr-的分工)、[与 llama.cpp TTS 的分工](apple-native.md#与-llamacpp-tts-的分工) |
| LoRA 适配器 | [实例生命周期](lifecycle.md#lora-适配器生命周期)、[请求与缓存分区](prefix.md#缓存隔离) | [清单、校验与选择](models.md#lora-适配器) |
| 模型管理 | [按需加载与空闲卸载](lifecycle.md#按需加载与空闲卸载)、[服务配置](lifecycle.md#服务配置)、[多实例调度](lifecycle.md#多实例调度)、[部署前校验与拉取](lifecycle.md#部署前校验与拉取)、[离线与内网部署](bundle.md) | [多卡分层与设备预算](resources.md#多卡分层的取舍)、[自动选卡](resources.md#自动选卡与实测校准)、[切分模式](resources.md#切分模式)、[专家下放](resources.md#专家下放moe)、[多设备与多机推理（讨论稿）](multi-gpu.md)、[模式调研](../.research/multi-device-modes.md) |
| 首次运行 | [模型目录、安装与体检](setup.md)、[公共 setup API](setup.md#公共-setup-api)、[`setup` 步骤](setup.md#setup)、[`doctor` 分级](setup.md#doctor)、[真实模型测试](setup.md#真实模型测试live-tests) | [模型目录与固定摘要](setup.md#模型目录)、[运行时解析与布局](setup.md#运行时解析与目录布局)、[TB 接入](setup.md#tb-接入) |
| KV 缓存 | [生命周期](lifecycle.md)、[前缀复用](prefix.md)、[终端身份](prefix.md#终端身份) | [缓存隔离](prefix.md#缓存隔离)、[终端会话映射](prefix.md#终端会话映射)、[多副本缓存局部性路由](prefix.md#多副本缓存局部性路由) |
| 资源管理 | [显存与批处理](resources.md)、[KV 量化](resources.md#kv-量化)、[Metal](metal.md) | [显存预留](resources.md#显存预留)、[按步组批](resources.md#按步组批)、[批内优先级与取消](resources.md#批内优先级与取消)、[KV 量化](resources.md#kv-量化) |
| 推理模拟 | [vdevice 虚拟设备（实验性）](vdevice.md)、[同类调研](../.research/vdevice-prior-art.md) | [目标与非目标](vdevice.md#2-目标与非目标)、[接入点](vdevice.md#4-接入点)、[决策](vdevice.md#121-决策2026-12-26)、[分阶段](vdevice.md#122-阶段) |
| 离线批处理 | [批量推理](control.md#批量推理) | [后台优先级、分块与开发入口](control.md#批量推理) |
| 投机解码 | [受阻的草稿模型调研](speculative.md) | [解阻后的设计](speculative.md#解阻后的设计整理自本次需求尚未实现) |
| 模型接入 | [模型识别](models.md)、[模板选择与渲染](templates.md) | [模板选择](templates.md#模板选择) |
| 观测与回归 | [平台验证 `task validate`](validation.md)、[请求指标与 Prometheus](observability.md)、[评测套件](benchmarks.md)、[本地性能评测](benchmarks.md#本地性能评测)、[压力与混沌测试](benchmarks.md#跨特性压力与混沌测试)、[输入解析模糊测试](fuzzing.md)、[后端对拍](parity.md) | [基准比较](benchmarks.md#基准比较)、[后端横向对比](benchmarks.md#后端横向对比)、[模板沙箱取舍](fuzzing.md#取舍与剩余风险) |
| 评测框架 | [评测套件与基线](eval.md) | [阈值](eval.md#阈值)、[留出规则](eval.md#留出规则) |
| 安全边界 | [HTTP 面与原生 API](security.md) | [信任边界](security.md#信任边界)、[审计表](security.md#审计表)、[接受项](security.md#接受项与剩余风险) |
| 外部引擎 | [MLX 接入的重新评估](mlx.md)、[Go 图构建](mlx.md#go-图构建mlxgo2026-12-15) | [方案比较与推荐](mlx.md#结论)、[运行时库供给](mlx.md#运行时库供给mlxfetch2026-12-15)、[不依赖 Python 复用 MLX 模型图](mlx.md#不依赖-python-复用-mlx-模型图2026-12-15-验证)、[导出流水线](mlx.md#导出流水线2026-12-15)、[算子绑定](mlx.md#mlx-c-算子绑定mlxrt2026-12-15)、[对齐 Oracle](mlx.md#对齐-oracle2026-12-15)、[MLX 后端重新评估](execution.md#mlx-后端重新评估-2026-12-15) |
| 图像生成 | [stable-diffusion.cpp 绑定](image.md)、[接入管理层](image.md#接入管理层第二阶段设计)、[模型供给](image.md#模型供给)、[图像编辑](image.md#图像编辑img2img-与局部重绘2026-12-15) | [经 purego 加载 sd.cpp](image.md#决策经-purego-动态加载-stable-diffusioncpp)、[进程内共存](image.md#进程内共存) |
| 语音转文字 | [whisper.cpp 绑定、CLI 与托管服务](audio.md)、[服务集成与 `/v1/audio/transcriptions`](audio.md#服务集成第二阶段)、[模型供给](audio.md#模型供给)、[ABI 与移植](audio.md#abi-与移植) | [经 purego 加载 whisper.cpp](audio.md#结论)、[amd64 SysV 跳板](audio.md#abi-与移植)、[worker 协议](isolation.md) |
| 语音与音乐生成 | [TTS](tts.md)、[音乐生成](music.md) | [TTS 引擎选型](tts.md#结论)、[音乐引擎选型](music.md#结论) |
| 动态库分发 | [安装与发现](execution.md#动态库安装与发现)、[发行包与容器](execution.md#发行包与容器)、[平台操作](../LLAMA.md) | [动态库复用](execution.md#动态库复用) |
| 第三方许可 | [组件声明、数据来源与生成流程](licensing.md) | [单一声明数据](licensing.md#决策)、[分发边界](licensing.md#分发边界) |

模式原理、外部系统与引擎能力的调研记录在[调研索引](../.research/README.md)。

历史资料包括[早期方案与验收计划](decisions.md)、[独立仓库迁移](migration.md)和[原提交对照](commits.md)。

## 路线图

待做、进行中、待硬件和不做的工作统一记录在[路线图](roadmap.md)，本索引不另列待办。

新能力须同时记录后端支持范围、策略拒绝路径、状态字段和验收证据。上游支持、构建成功与本机实测分别记录。

## 如何记录设计

按主题命名文件，使用简短的英文小写词组，单词之间用连字符分隔。已有主题直接补充相应章节，例如 [KV 缓存隔离](prefix.md#缓存隔离)。新主题在上表登记。

记录决策时说明遇到的问题、考虑过的方案、选择理由、代价和验证方法。结构可以随主题调整。方案改变时写明原因，链接到接替它的设计和相关提交。日期、里程碑和实测数据可在[实验记录](../HISTORY.md)中追溯。
