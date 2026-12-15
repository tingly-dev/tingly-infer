# 模板来源、渲染与输出解析

```mermaid
flowchart LR
  F[可信 GGUF 与本地文件] --> T[template.Discover]
  O[显式覆盖] --> T
  T --> S[template.Select]
  S --> G[GoInfer 结构化模板]
  S --> J[纯 Go Jinja]
  S --> L[llama.cpp 内置模板]
  S --> R[显式 raw]
  G --> P[模板控制段和消息内容段]
  J --> P
  L --> P
  R --> P
  P --> E[分词与解码]
  E --> A[文本流或工具及思考解析]
```

[模型模块](../internal/model/inspect.go)读取元数据、决定后端资格和序列回退能力。[模板模块](../internal/template/source.go)选择输入格式。[生成层](../internal/generation/chat.go)校验消息和工具、构造 token、增量解析和计量。计算后端不负责 TB 身份、协议或缓存共享范围。

## 选择顺序

1. 显式覆盖只选一项。-chat-template 读取受信 Jinja 文件，-llama-template 选择一个 libllama 已注册的内置名，-raw 仅接受单条 user 输入，保持原有聊天接口。
2. 默认优先使用 GGUF 中的 tokenizer.chat_template。Qwen、SmolLM 和 Inkling 已有结构化路径优先采用 GoInfer 模板识别。无法识别的 Jinja 转入通用渲染。其他架构的内嵌消息模板直接按 Jinja 解析，避免从单个控制符猜测完整格式。
3. 无内嵌模板时依次查找模型同目录的 chat_template.jinja 和 tokenizer_config.json。后者支持 chat_template 字符串和带 default 条目的命名数组。目录共用文件时，相同文件适用于其中所有缺模板的模型。
4. 仍无来源时由 GoInfer 根据词表中的特殊标记识别内置格式。无匹配则报错。已选文件损坏、编译失败或渲染不能保持内容边界时拒绝，不自动降级到裸提示。

CLI 和 Go 分别使用 `task inspect MODEL=... -- -chat-template ./chat.jinja` 与 `infer.InspectWithTemplate(path, opts.Template)`。返回 template_source、renderer、template_sha256。检查阶段不加载动态库，llama.cpp 内置名称在 Open 时核对，具体消息分支在生成时执行。

```go
opts := infer.CPUOptions{
    Library: lib,
    Template: infer.TemplateOptions{File: "./chat.jinja"},
}
r, err := infer.Open(path, opts)
```

省略 Template 使用默认发现。可选 LlamaBuiltin 和 Raw 对应另两项覆盖。原生 TB 直接使用自动路径。worker 参数不透传给 TB。固定权重摘要策略只约束 GGUF，额外模板文件的可信性由部署方负责。

## 渲染契约

- [Jinja](../internal/template/render.go)使用 Gonja v2.10.0，无需 Python 和 CGO。上下文包含 messages、bos_token、eos_token、add_generation_prompt、tools 和 enable_thinking。启用严格变量解析、trim_blocks 和 lstrip_blocks。使用内存加载器与有限控制语句，支持 if、for、set、with、raw、filter、break、continue。不能跨文件导入或继承模板。模板源上限 1 MiB，外部文件上限 4 MiB，渲染结果上限 4 MiB。模板必须是合法 UTF-8。[沙箱](../internal/template/sandbox.go)拒绝 `*`、`**` 和超过 256 个拼接运算符。过滤器和字符串方法按白名单开放，填充宽度和数量有上限。每个 `set` 赋值后检查变量大小。`range` 每次渲染最多产生 262144 项。这些措施挡住了由模板指定倍数的放大，单个表达式内的线性拼接仍然存在，所以只应加载可信来源，详见[模糊测试](fuzzing.md#取舍与剩余风险)。
- [llama.cpp](../internal/backend/llamacpp/engine.go)通过 yzma 调用 ChatBuiltinTemplates 和 ChatApplyTemplate。仅在显式选择内置名称时使用。通用 Jinja 不依赖该接口。
- 两种文本渲染器各执行一次占位符渲染与一次真实渲染。将占位符按消息顺序替换为非控制段，只有模板字面内容可解析特殊标记。校验重组字节与真实结果一致，允许统一去除消息首尾空白。拒绝丢弃、重排、重复或任意改写消息。带工具定义、思考通道等特殊功能仍由支持这些语义的结构化模板处理。
- 通用文本路径依然需要 GoInfer 能读出分词器和词表。兼容的 Qwen 可走 Go 分词，其他通用模型由 libllama 编码，使用后端 EOS/EOG 停止。动态库支持模型图不保证模板、分词和输出解释全部可用。

## 缓存与重载

权重 ID 不随模板变化。模板摘要覆盖来源类别和源内容，目录扫描即使权重不变也重新检查模板。摘要变化时加载新实例，旧实例随快照排空，不沿用旧 KV。解析或加载失败时保留旧快照。基线比较同时核对模板摘要与渲染器。

llama.cpp 对持久 KV 请求将最后一个输入位置单独解码，使首次填充与热命中采用相同的末位 logits 计算方式。此选择可能增加冷请求的一次解码调用。HY-MT 量化模型在原路径中出现“今天的天气真好”和“今天天气真好”的差别，调整后本次冷、热测试逐字一致。跨设备、量化和库版本仍可能有数值差异。

## HY-MT 验收

见[翻译示例](../script/example/README.md)和[翻译用例](../benchmark/translation.json)。HY-MT1.5 1.8B Q4_K_M 使用 generic、gguf、jinja，不增加专用模板或注册固定模型 ID。hunyuan-dense 允许 llama.cpp 序列回退。用例检查关键词、贪心输出一致性和前缀命中，用于接入回归，不代表翻译质量评分。

## 模板选择

按模型元数据选择模板和渲染器。

**背景**　同一模型家族的不同 GGUF 可能自带不同提示格式。仅凭模型名注册专用适配器会遗漏模板差异。

**决策**　显式配置优先。自动模式依次查找 GGUF、同目录模板文件、分词器配置和已知词表格式。保留结构化 GoInfer 路径，为文本提供 Go Jinja 渲染，允许显式选择 llama.cpp 内置模板或 raw。

**影响**　新文本模型可复用已有渲染器。模板不能保证分词、工具或思考能力。无法安全渲染时拒绝请求，模板变更后重新加载实例并隔离旧 KV。

**验证**　用 HY-MT 双向翻译检查内嵌模板和冷热输出。用 TestTemplateReload 验证更新和损坏文件的重载行为。
