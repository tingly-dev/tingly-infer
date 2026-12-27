# 模板来源、渲染与输出解析

```mermaid
flowchart LR
  F[可信 GGUF 与本地文件] --> T[template.Discover]
  O[显式覆盖] --> T
  T --> S[template.Select]
  S --> G[internal/chat 结构化模板]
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
2. 默认优先使用 GGUF 中的 tokenizer.chat_template。若该值本身是 llama.cpp 已注册的内置 renderer 名（如 `chatml`），整条请求交给原生渲染器，不再尝试 Jinja 或 Go 结构化模板；标识符形状（小写字母、数字、`.`、`-`、`_`）但未注册的值按未支持的内置名在识别阶段直接报错，不回退到 Jinja/Go。其余情况中，Qwen、SmolLM 和 Inkling 已有结构化路径优先采用 [internal/chat](../internal/chat/doc.go) 的模板识别。无法识别的 Jinja 转入通用渲染。其他架构的内嵌消息模板直接按 Jinja 解析，避免从单个控制符猜测完整格式。
3. 无内嵌模板时依次查找模型同目录的 chat_template.jinja 和 tokenizer_config.json。后者支持 chat_template 字符串和带 default 条目的命名数组。目录共用文件时，相同文件适用于其中所有缺模板的模型。
4. 仍无来源时由 internal/chat 根据词表中的特殊标记识别内置格式。无匹配则报错。已选文件损坏、编译失败或渲染不能保持内容边界时拒绝，不自动降级到裸提示。

CLI 和 Go 分别使用 `task inspect MODEL=... -- -chat-template ./chat.jinja` 与 `infer.InspectWithTemplate(path, opts.Template)`。返回 template_source、renderer、template_sha256。检查阶段不加载动态库，内置名称先对照固定 b13368 名单核对；Open 时再用实际库的 `llama_chat_builtin_templates` 复核，具体消息分支在生成时执行。

```go
opts := infer.CPUOptions{
    Library: lib,
    Template: infer.TemplateOptions{File: "./chat.jinja"},
}
r, err := infer.Open(path, opts)
```

省略 Template 使用默认发现。可选 LlamaBuiltin 和 Raw 对应另两项覆盖。原生 TB 直接使用自动路径。worker 参数不透传给 TB。固定权重摘要策略只约束 GGUF，额外模板文件的可信性由部署方负责。

## 渲染契约

- [Jinja](../internal/template/render.go)使用 Gonja v2.10.0，无需 Python 和 CGO。上下文包含 messages、bos_token、eos_token、add_generation_prompt、tools 和 enable_thinking。启用严格变量解析、trim_blocks 和 lstrip_blocks。使用内存加载器与有限控制语句，支持 if、for、set、with、raw、break、continue、macro（宏调用共享 64 层深度预算，递归会变成渲染错误而不是栈溢出；深度计数器不可被模板覆盖）；块形式 `{% set x %}…{% endset %}` 与 `{% filter %}` 先在无界缓冲生成内容，现已拒绝。；模板开头的字面量哨兵（例如 GLM-OCR 的 `[gMASK]<sop>`）原样保留。不能跨文件导入或继承模板。模板源上限 1 MiB，外部文件上限 4 MiB，渲染结果上限 4 MiB。模板必须是合法 UTF-8。[沙箱](../internal/template/sandbox.go)拒绝 `*`、`**` 和超过 256 个拼接运算符。过滤器和字符串方法按白名单开放，填充宽度和数量有上限。每个 `set` 赋值后检查变量大小。`range` 每次渲染最多产生 16384 项（gonja 每轮约分配 1.8 KiB）。这些措施挡住了由模板指定倍数的放大，单个表达式内的线性拼接仍然存在，所以只应加载可信来源，详见[模糊测试](fuzzing.md#取舍与剩余风险)。
- [llama.cpp](../internal/backend/llamacpp/own.go)在显式选择或 GGUF 声明内置名称时调用 `llama_chat_builtin_templates` 核对名字，再用 `llama_chat_apply_template` 渲染整段提示。自持绑定把这组符号与 `llama_model_chat_template` 一起暴露在 [llama](../llama/chat.go)；`own` 生产适配器和 `llamart` 对拍引擎直接使用它。通用 Jinja 不依赖该接口。
- 每个请求只使用一个渲染器，不拼接两种输出：Go 结构化模板、Jinja、llama.cpp 内置 renderer 或 raw 四选一。trace sample 的 `renderer` 记录实际选择；隔离 worker 的值随 Remote 回传。媒体提示按模型自带模板走原生 renderer，文本提示仍按适配器选择。
- 两种文本渲染器各执行一次占位符渲染与一次真实渲染。将占位符按消息顺序替换为非控制段，只有模板字面内容可解析特殊标记。校验重组结果与真实结果一致：模板字面文本逐字节相同，消息内容只允许逐条去除首尾空白；拒绝丢弃、重排、重复或任意改写消息。逐条而不是全局允许空白差异，是因为 llama.cpp 内置 renderer 会按角色处理：mistral-v3 只裁剪 assistant 内容，gemma 会把 system 提示移入首个 user 轮。若模板在消息为空时改变结构（例如 gemma 对纯空白 system 提示不再输出分隔符），占位符无法重建，请求以明确错误拒绝。带工具定义、思考通道等特殊功能仍由支持这些语义的结构化模板处理。
- 通用文本路径依然需要自持 `tokenizer` 包读出分词器和词表（`ChatTemplate`、`Has` 与 BOS/EOS 文本）。兼容的 Qwen 可走 Go 分词，其他通用模型由 libllama 编码，使用后端 EOS/EOG 停止；模板标记通过 `tokenizer.SetContentMarkers` 固定为内容段的字面文本。动态库支持模型图不保证模板、分词和输出解释全部可用。

### 内置 renderer 的验证范围

仓库固定的 Qwen2.5-0.5B、Qwen3-0.6B、SmolLM2-135M 与 SmolVLM-256M 的 GGUF 都在 tokenizer.chat_template 内嵌 Jinja，文本请求因此走 internal/chat 结构化模板或 Jinja；SmolVLM 的媒体提示由 llama.cpp 按内嵌文本的标记识别为 smolvlm 内置 renderer。为了让“声明内置名”的检查点也进入验证，`llama/chat_test.go` 构造一个只含元数据的最小 GGUF，把 tokenizer.chat_template 写成 `chatml`，经 `model.Resolve` 断言 renderer 为 llama，并用占位符校验后的 `Program.Segments` 输出与自持绑定的 `ChatApplyTemplate` 逐字节比较。同一测试还对全部注册名（含长提示的缓冲区增长）检查确定性与内容并按字面固定默认 chatml 布局，同时检查固定名单与 `llama_chat_builtin_templates` 一致。未注册的名字在识别阶段返回 `unsupported llama.cpp chat template`，不会静默降级。

## Qwen3 多轮历史与思考骨架

Qwen3 的 HF 模板在关闭思考时，assistant 历史消息按原文渲染；`<think>\n\n</think>\n\n` 只出现在生成提示末尾（末轮 assistant 的 `loop.last` 情况除外）。上游 `goinfer/chat` 为保持逐轮 KV 复用，`HistQwen3` 在关闭思考时给每条 assistant 历史消息都写空骨架。两者文本与 id 都不同，多轮提示会多出一组 `[151667, 271, 151668, 271]`，可能降低回答质量。

适配器在 [Spec.RenderPrompt](../internal/model/adapter.go) 里补偿：仅 qwen3、pre-tokenizer 为 `qwen2`、仅关闭思考、且末轮不是 assistant 时，用模板的 thinking-on 历史规则（`HistQwen3Think`）渲染消息，再追加模板在关闭思考时自带的生成提示后缀。该后缀在加载时从模板取得（标准 Qwen3 为 `<think>`、`\n\n`、`</think>`、`\n\n` 四个 segment，两个控制标记按特殊 token 编码），并且只在 thinking-on 生成提示本身不带后缀时才启用；带 `<think>\n` 后缀的变体保持原结构化规则。选择 thinking-on 历史规则而不是通用 ChatML，是因为它保留模板在空 content 时对重放工具调用的条件换行（`assistant\n<tool_call>`，通用规则会多一个换行），并在工具循环的 assistant 轮重放 reasoning 时写出骨架。`qwen35` 预分词（Qwen3.5 可能以 qwen3 架构导出）不进入该分支，其模板两种模式都写骨架。返回给调用方的模板仍是 `ThinkOff`，所以回复解析、停止 id、工具语法与思考预算不变；显式 Jinja 覆盖与末轮 assistant 保持原行为。

残余差异：HF 模板对最后一条 user 查询之前的 assistant 轮一律按原文渲染；上面的 thinking-on 历史规则会对这些轮去掉 content 前导换行，并在带 reasoning 或内嵌 `<think>` 时重放推理。正常 API 历史（无 reasoning、内容不以换行开头）与语料用例逐 id 一致，这类重放属于边缘路径。若要完全逐轮复刻，需要在上游把“历史轮”和“生成提示”拆开。

分词一致性测试新增 `chat/multi-turn-history`（两个 assistant 历史轮）。Qwen2.5-0.5B 与 Qwen3-0.6B 的 37/37 用例（31 文本 + 6 聊天）逐 id 一致。真实 Qwen3-0.6B 两轮聊天与缓存复用见 [HISTORY](../HISTORY.md#2026-12-15--qwen3-多轮模板对齐)。

模板变化会改变 token id，旧前缀因此不再命中。缓存仍按 id 比较（`ReusablePrefix`），新提示在旧骨架出现的位置即停止复用，不会把旧 KV 当作新前缀；两轮实测复用 21 个 token，正好停在第一轮生成提示骨架之前。若要在修正模板的同时恢复上游的整轮复用，应在上游修正 `HistQwen3` 的关闭思考分支，而不是在本仓库放宽比较。

**后续修正**：此规则已随移植进入 [internal/chat](../internal/chat/history.go)，不再需要上游报告。`goinfer/chat` v0.27.0 的 `historyKind` 让 Qwen3 关闭思考使用 `HistQwen3`，后者对任意 assistant 轮（reasoning 为空时）输出空骨架；模型的 HF 模板只在 `loop.index0 > last_query_index` 时写骨架，且无 reasoning 的历史轮保持原文。可在 internal/chat 中区分“生成提示”与“历史轮”（或在 `ThinkOff` 下采用 `histQwen3Think`），同时更新 census 金样并删除适配层补丁。

## 工具调用重放的一致性验证

分词一致性语料新增 5 个工具重放用例（`chat/tool-call*`），覆盖空 content 与非空 content 的 assistant `tool_calls`、单个与两个连续 tool 结果、`is_error` 结果，以及 Qwen3 开启与关闭思考（`thinking` 字段）。语料消息使用 OpenAI 形状；`regen_reference.py` 用模型自身的 HF 模板渲染并把结果写入提交的参考文件，测试时不需要 Python 和网络。

参考文件的 `rendered` 对工具用例只包含系统轮之后的历史与生成提示，而 `replay` 字段列出这些用例。原因是 Go 工具路径自己渲染工具声明块（`chatcore.FuncDefJSON` 的 JSON 键序与分隔符不同于 Jinja `tojson`），该块按结构验证（工具名、参数字段与 required 必须出现）而非逐字节；重放历史与生成提示则逐字节、逐 id 比较。语料中的工具实参写成 Python `json.dumps` 的空格形式（`, ` 与 `: `），生成器再解析为对象交给模板，使模板的 `tojson` 与适配器原样重放的实参文本一致。

实参按客户端回传的原文重放，以保持工具循环的 KV 前缀（重新序列化会让重放历史偏离模型实际生成的调用文本）；Qwen2.5 模板会用 `tojson` 重新序列化实参，因此参考采用它的规范空格形式。若客户端给出紧凑文本，重放文本与 HF 参考只在空格上不同，`TestReplayedToolCallArgumentsVerbatim` 固定这一行为。

`is_error` 没有对应的模板字段：`chat.Turn` 也没有该字段，`contracts.ToolResultContent` 把结果文本改为 `Error: ...`（空内容为 `Error`）。生成器应用同一规则，参考即我们的管线应产生的文本。

覆盖矩阵（32 文本 + 11 聊天 = 43 用例）：自持 `tokenizer` 包下 Qwen2.5-0.5B、Qwen3-0.6B 与 SmolLM2-135M 的分词参考均逐 id 与解码文本一致 43/43；大模型的 tokenizer-only 参考（Qwen2.5-7B、Qwen3-8B、Qwen3.5-27B、Llama-3.1-8B、Gemma-3-27B、Mistral-Small-3.1-24B）由 `TestTokenizerJSONConformance` 无权重验证，聊天模板不支持的用例记为 decline；Qwen2.5 遇到开启思考的工具用例时断言适配器拒绝（`thinking unavailable for this template`）；SmolLM2 适配器仅文本，工具重放跳过 Go 渲染对比，但参考渲染文本仍逐 id 比较，且其路由仍由 llama.cpp 原生编码。修复的真实差异：goInfer v0.27 的通用 ChatML 工具渲染在 assistant 空 content 时于角色后多写一个换行（`assistant\n\n<tool_call>`），与 HF 模板及 llama.cpp 的 `assistant\n<tool_call>` 不同；[Spec.RenderPrompt](../internal/model/adapter.go) 在 `chatml`/`mellum2` 家族上去掉这个多余换行。Qwen2.5 的 `chat/tool-call`、`chat/tool-call-parallel`、`chat/tool-call-error` 因此由 271（`\n\n`）变为 198（`\n`），逐 id 一致，见 [HISTORY](../HISTORY.md#2026-12-16--工具调用重放的分词一致性)。

## 缓存与重载

权重 ID 不随模板变化。模板摘要覆盖来源类别和源内容，目录扫描即使权重不变也重新检查模板。摘要变化时加载新实例，旧实例随快照排空，不沿用旧 KV。解析或加载失败时保留旧快照。基线比较同时核对模板摘要与渲染器。

llama.cpp 对持久 KV 请求将最后一个输入位置单独解码，使首次填充与热命中采用相同的末位 logits 计算方式。此选择可能增加冷请求的一次解码调用。HY-MT 量化模型在原路径中出现“今天的天气真好”和“今天天气真好”的差别，调整后本次冷、热测试逐字一致。跨设备、量化和库版本仍可能有数值差异。

## HY-MT 验收

见[翻译示例](../script/example/README.md)和[翻译用例](../benchmark/translation.json)。HY-MT1.5 1.8B Q4_K_M 使用 generic、gguf、jinja，不增加专用模板或注册固定模型 ID。hunyuan-dense 允许 llama.cpp 序列回退。用例检查关键词、贪心输出一致性和前缀命中，用于接入回归，不代表翻译质量评分。

## 自研 chat 包

**背景**　结构化模板、工具调用方言和思考拆分原先来自 `goinfer/chat` v0.27.0。按[移除 GoInfer 的决定](decisions.md)，这部分改为仓库内的 [internal/chat](../internal/chat/doc.go)，template、model 与 generation 只引用它，`go list -deps` 中不再出现 `goinfer/chat`。

**决策**　按家族移植上游逻辑并按 Infer 的结构重写：单包、`Segment` 直接用 [tokenizer.Segment](../tokenizer/tokenizer.go)、模板值不可变（`With*` 返回副本）、渲染函数显式接收 `*Template`。只保留 Infer 用到的接口：`Detect`、各家族构造函数、`RenderSegments`/`RenderToolsSegments`、`Stops`、`Reasoning`、`WithThinking`/`WithToolFormat`/`WithReasoningEffort`、`ToolCallWrapper`/`ToolCallOpener`、`ParseToolCallsFor`、`NewReplySplitter`、`NewReasoningBudgetFor`、`NewBareAwareProseStreamer`/`StreamableLen`。不移植宽松（fenced）工具调用、`ToolGrammar`、`GenerationTail`、`StopIDs` 与 `PrepareTokenizer`，Infer 已有各自实现或从不启用。上游是 MIT 许可，署名见 [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md)。

**验证**　等价性以上游的 codec census 金样为准，复制在 [testdata/codec](../internal/chat/testdata/codec/README.md)：62 个模板来源（构造函数、仓库固定模板、分词器、本地模型的模板与词表探测结果）× 思考模式 × 工具格式 × 推理强度，逐段比较固定对话的渲染结果、停止符、工具起始符、思考标记与回复拆分，并逐行比较各家族的工具调用解析。[census_test.go](../internal/chat/census_test.go) 不依赖 goinfer，删除依赖后继续作为回归。图像用例（需多模态块构造）与 token id（需分词器文件）不重放。当前全部 62 个来源、185 个变体、1665 次文本渲染、1008 次回复拆分与 1260 行解析一致；Harmony、Gemma 4 工具与 Inkling 2 另有移植的流式拆分测试与 Inkling 2 金样 [inkling2_chat_goldens.json](../internal/chat/testdata/inkling2_chat_goldens.json)。

## 模板选择

按模型元数据选择模板和渲染器。

**背景**　同一模型家族的不同 GGUF 可能自带不同提示格式。仅凭模型名注册专用适配器会遗漏模板差异。

**决策**　显式配置优先。自动模式依次查找 GGUF、同目录模板文件、分词器配置和已知词表格式。保留结构化 internal/chat 路径，为文本提供 Go Jinja 渲染，允许显式选择 llama.cpp 内置模板或 raw。

**影响**　新文本模型可复用已有渲染器。模板不能保证分词、工具或思考能力。无法安全渲染时拒绝请求，模板变更后重新加载实例并隔离旧 KV。

**验证**　用 HY-MT 双向翻译检查内嵌模板和冷热输出。用 TestTemplateReload 验证更新和损坏文件的重载行为。
