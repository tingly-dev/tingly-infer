# Tingly Infer 设计索引

[按主题查找决策](#实现与决策) · [使用指南](../GUIDE.md) · [实验记录](../HISTORY.md)

每个主题在同一份文档里说明设计取舍、实现和验证方法。

TB 管理身份、路由和对外协议。Infer 决定模型何时可用、哪些请求能执行、使用哪个设备、缓存保留多久。计算引擎加载权重、执行模型图并管理物理缓冲区。GoInfer 的生成循环与 llama.cpp 的逐步解码分工不同，见[计算后端](execution.md)。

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
    T --> C[GoInfer Generate]
    T -->|独立上下文| L[yzma / llama.cpp Decode]
    T --> B[Infer 动态批处理] --> L
    V[显存预算] --> E
    V --> L
    C --> O[增量解码与工具校验]
    L --> O
  end
  O -->|Result 与回调| TB
  O -->|独立模式| H
```

## 实现与决策

| 主题 | 实现说明 | 设计决策 |
|---|---|---|
| 运行时与后端 | [包结构](packages.md)、[控制面](control.md)、[硬件与执行](execution.md) | [后端职责](execution.md#后端职责) |
| 原生接入 | [生成与协议](generation.md)、[TB 双协议用量](gateway-usage.md) | [协议与身份](gateway-usage.md#协议与身份) |
| 模型管理 | [按需加载与空闲卸载](lifecycle.md#按需加载与空闲卸载)、[服务配置](lifecycle.md#服务配置)、[多实例调度](lifecycle.md#多实例调度) | [多卡分层与设备预算](resources.md#多卡分层的取舍)、[自动选卡](resources.md#自动选卡与实测校准) |
| KV 缓存 | [生命周期](lifecycle.md)、[前缀复用](prefix.md) | [缓存隔离](prefix.md#缓存隔离) |
| 资源管理 | [显存与批处理](resources.md)、[Metal](metal.md) | [显存预留](resources.md#显存预留)、[按步组批](resources.md#按步组批) |
| 模型接入 | [模型识别](models.md)、[模板选择与渲染](templates.md) | [模板选择](templates.md#模板选择) |
| 观测与回归 | [请求指标](observability.md)、[评测套件](benchmarks.md) | [基准比较](benchmarks.md#基准比较) |
| 动态库分发 | [安装与发现](execution.md#动态库安装与发现)、[平台操作](../LLAMA.md) | [动态库复用](execution.md#动态库复用) |

历史资料包括[早期方案与验收计划](decisions.md)、[独立仓库迁移](migration.md)和[原提交对照](commits.md)。

## 尚未实施的管理能力

| 候选工作 | 需要底层暴露什么 | 最低验收条件 |
|---|---|---|
| 实测显存校准 | 设备分配量、可释放对象、上下文峰值 | [自动选卡](resources.md#自动选卡与实测校准)已记录估算与加载前后空闲量。尚需在异构显卡上对比估算与实测峰值，据此调整工作区和余量参数 |
| 拓扑感知放置与张量并行 | 设备互联拓扑、带宽、引擎级张量并行 | 目前只透传 llama.cpp 的[行切分](resources.md#行切分)。需按互联选卡并实测吞吐 |
| KV 卸载与跨实例迁移 | 可序列化、可迁移的 KV 状态 | 副本卸载后会话失效。迁移后输出须与原实例一致 |
| 批处理调优与优先级 | 可控单步执行、逐序列取消 | 混合长短请求比较首段延迟及吞吐，取消一个请求不影响其他序列 |
| TB 终端会话映射 | 可信租户、用户和会话标识 | 同一提供商下不同终端用户无法共享句柄 |

新能力须同时记录后端支持范围、策略拒绝路径、状态字段和验收证据。上游支持、构建成功与本机实测分别记录。

## 如何记录设计

按主题命名文件，使用简短的英文小写词组，单词之间用连字符分隔。已有主题直接补充相应章节，例如 [KV 缓存隔离](prefix.md#缓存隔离)。新主题在上表登记。

记录决策时说明遇到的问题、考虑过的方案、选择理由、代价和验证方法。结构可以随主题调整。方案改变时写明原因，链接到接替它的设计和相关提交。日期、里程碑和实测数据可在[实验记录](../HISTORY.md)中追溯。
