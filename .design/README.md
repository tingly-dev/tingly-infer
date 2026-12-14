# Tingly Infer 设计索引

[架构决策记录（ADR）](adr/README.md) · [使用指南](../GUIDE.md) · [实验记录](../HISTORY.md)

ADR 解释方案取舍，以下主题文档描述当前实现。M 编号用于追溯历史里程碑。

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

| 主题 | 实现说明 | 相关 ADR |
|---|---|---|
| 运行时与后端 | [包结构](packages.md)、[控制面](control.md)、[硬件与执行](execution.md) | [0001 后端边界](adr/0001-runtime.md) |
| 原生接入 | [生成与协议](generation.md)、[TB 双协议用量](gateway-usage.md) | [0002 网关职责](adr/0002-gateway.md) |
| KV 缓存 | [生命周期](lifecycle.md)、[前缀复用](prefix.md) | [0003 复用范围](adr/0003-kv-scope.md) |
| 资源管理 | [显存与批处理](resources.md)、[Metal](metal.md) | [0004 设备预算](adr/0004-memory.md)、[0005 动态批处理](adr/0005-batch.md) |
| 模型接入 | [模型识别](models.md)、[模板选择与渲染](templates.md) | [0006 模板来源](adr/0006-templates.md) |
| 观测与回归 | [请求指标](observability.md)、[评测套件](benchmarks.md) | [0007 基准比较](adr/0007-benchmarks.md) |
| 动态库分发 | [安装与发现](execution.md#动态库安装与发现)、[平台操作](../LLAMA.md) | [0008 本地复用](adr/0008-llama-cache.md) |

历史资料包括[早期方案与验收计划](decisions.md)、[独立仓库迁移](migration.md)和[原提交对照](commits.md)。

## 尚未实施的管理能力

| 候选工作 | 需要底层暴露什么 | 最低验收条件 |
|---|---|---|
| 实测显存校准与模型淘汰 | 设备分配量、可释放对象、上下文峰值 | 两个模型争用资源时不驱逐在途请求，退让后可以恢复 |
| 批处理调优与优先级 | 可控单步执行、逐序列取消 | 混合长短请求比较首段延迟及吞吐，取消一个请求不影响其他序列 |
| TB 终端会话映射 | 可信租户、用户和会话标识 | 同一提供商下不同终端用户无法共享句柄 |

新能力须同时记录后端支持范围、策略拒绝路径、状态字段和验收证据。上游支持、构建成功与本机实测分别记录。
