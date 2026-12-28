# GoInfer 与 aikit 退役计划

2026-12-27：用户决定把 `github.com/townsendmerino/goinfer` 和 `github.com/townsendmerino/aikit/v2` 全部换成自研代码，完成后 infer 降到 Go 1.26（原话："我们其实已经有大量内容都是自研的了，反而进一步证明，没必要依赖 goinfer 和 aikit。规划，并行多个 pr 全部转移为自研。等全部完毕后，降级为 1.26"）。使用清单和证据见[调研](../.research/goinfer-usage.md)。

## 背景与旧决定

[早期决策](decisions.md)把 GoInfer 作为默认纯 Go CPU 后端，"锁版本，暂不 Fork"，chat、tokenizer、decoder 也直接复用上游的公开包。之后出现了三点变化：

- 默认推理路径已经换成 llama.cpp（自持 `llama` 绑定）和 mlx，GoInfer 后端不在 TB 的 MVP 路径上。
- 上游从 goinfer v0.15 / aikit v2.0 起要求 Go 1.27，而 TB 的 CI 固定在 1.26。infer 自己的代码在 1.26 下就能构建。
- 生产主路径（llamacpp、generation、model）也 import 了 `decoder`、`chat`、`constrain`、`tokenizer` 和 aikit `gguf`，所以只删掉后端摆脱不了 1.27。

## 考虑过的方案

| 方案 | 结论 |
|---|---|
| 只把后端放进 build tag 或单独模块 | 不行：主路径仍然 import 上游包 |
| tingly-dev 下改名 fork 并修成 1.26 | 最快（3 处一行改动），但长期要同步上游，也违背"不 fork" |
| 给上游提 PR 降低 go 行 | 要依赖上游，用户不接受 |
| vendor 需要的小块 | 可行，但维护的仍是别人的代码 |
| **全部自研（选定）** | 工作量最大；之后依赖面和 Go 版本都由我们自己控制 |

## 工作流

A–F 并行，各自开 PR；G 放在最后。

| 编号 | 工作流 | 范围 | 完成标志 |
|---|---|---|---|
| A | 移除 GoInfer 后端 | `internal/backend/goinfer`、cuda/metal 子模块、`infer.OpenCPU*`/`runtime.CPU`/`CompiledBackends`、bench/limit/eval 里的 `goinfer-cpu`、`engineversion.GoInfer`、相关文档 | 仓库内没有任何地方 import `goinfer/backend/*`，也不再用 `decoder.Load`/`Session` |
| B | 自研采样类型 | `SampleInfo`/`SamplingParams`/`NewSampler`/`TokenLogprob` 移到 infer 内部包；llamacpp、generation、sim、mlxgo、parity 全部改用新包 | 生产代码不再 import `goinfer/decoder` |
| C | 自研 GGUF reader | 替换 aikit `gguf`（model、runtime/image、eval/imagemodel、llamacpp/helpers）。goinfer `pull` 目前未被 import | 不再 import `aikit` |
| D | 改用自研 `tokenizer/` | 把 `goinfer/tokenizer` 换成仓库根的 `tokenizer/`；tokenizer bench 去掉 goinfer 对照 | 不再 import `goinfer/tokenizer` |
| E | 自研 chat | 模板识别、Turn/Tool/ToolCall、按家族的 tool-call 解析、思考模式、流式解析；复用 `internal/template` | 不再 import `goinfer/chat`；conformance 和 fuzz 测试全部通过 |
| F | 自研 constrain | GBNF、JSON Schema、tool-call 语法 masker（llama.cpp 路径可交给原生 grammar） | 不再 import `goinfer/constrain` |
| G（最后） | 删依赖、降到 1.26 | go.mod/go.sum 删掉 goinfer/aikit，go 行改为 1.26；更新 CI、AGENTS.md、README、许可声明、[早期决策](decisions.md) | `GOTOOLCHAIN=go1.26.12 CGO_ENABLED=0 go test ./...` 和 `go vet ./...` 通过 |

A 和 B 都改 `internal/backend/{sim,mlxgo}` 和 `internal/generation`，E 和 F 都改 `internal/generation`，合并时需要协调顺序。

**D 进展（2026-12-27）**：已完成。生产路径（model、generation、template、sim、llamacpp）此前已改用自持 `tokenizer`（编码、`EncodeSegments` 控制段隔离、`NewStream` 流式解码、特殊/新增 token），最后一个直接 import 是 tokenizer bench 的 `goinfer` 对照后端，已删除。删除前在 Qwen2.5-0.5B 与 Qwen3-0.6B Q8_0 上，goinfer 与自持分词器 23/23 语料用例的编码 id 与解码文本摘要一致（SmolLM2 goinfer 拒绝）。剩下的传递依赖只有 `goinfer/chat` 的 `chat.Segment` 类型别名，随 E 一起消失，见[模型分词一致性](models.md#分词一致性)。

**C 进展（2026-12-27）**：生产代码已不再 import aikit。新增公共包 [gguf](../gguf/doc.go)（只依赖标准库）：全部元数据类型含嵌套数组、张量表与 b13368 全部 ggml 类型的存储字节、有界的只读头部解析、`FuzzParse`；model、runtime/image、eval/imagemodel、llamacpp LoRA 检查和放置用的 `TensorSizes` 都已改用它，`model.ReadWeights` 删掉了私有读取器。与 aikit 的对拍覆盖本机 15 个真实 GGUF，元数据与张量表全部一致，见[模型](models.md)。`gguf/aikit_equiv_test.go` 是仓库里最后一个 aikit import，G 删依赖时一并删除。goinfer `pull` 确认未被 import，无需替换。随后 `tokenizer/gguf.go` 的私有流式读取也改用 `gguf.Read`（只解码分词器键），仓库内只剩一个 GGUF 解析器；替换前后在同一批 15 个真实 GGUF 上分词器大小、词表摘要、模板、编码 id 与解码文本逐字相同，模型以外的文件报相同错误。

**B 进展（2026-12-27）**：已完成。自研 [internal/sampling](../internal/sampling/sampling.go)（`Params`/`Result`/`TokenLogprob`/`New`）取代 `decoder` 的采样类型与采样器；llamacpp、generation、sim、mlxgo、parity 已全部改用，`go list -deps` 不再含 `goinfer/decoder`、cpuengine 或 blockdraft。切换前的等价测试在同一 seed 下与 GoInfer 逐位一致（两处有意差异见[采样器](generation.md#采样器2026-12-27)）。剩下 import `decoder` 的只有 GoInfer 后端本身与 `runtime/sessions_test.go`（随 A 删除），以及 `internal/sampling/equivalence_test.go`（随 G 删除）；GoInfer 后端在此之前把 `sampling.Params` 直接转换为 `decoder.SamplingParams`（两者字段一致）。

**E 进展（2026-12-27）**：已完成。[internal/chat](../internal/chat/doc.go) 取代 `goinfer/chat`：家族识别与渲染、ChatML/Qwen3.5 XML/Mistral/Llama 3/Flint/Gemma 4/Harmony/Inkling 2 的工具调用方言、思考协议与预算、回复拆分与散文流。等价性以上游 codec census 金样为准（62 个来源、185 个变体、1665 次文本渲染、1008 次回复拆分、1260 行解析全部一致），另有 `FuzzReplies` 要求任意输出在任意分块下拆分一致（修正了几处继承自上游的流式边界问题，census 不变）。切换后（工作流 A 合并前）Qwen2.5-0.5B 与 Qwen3-0.6B 在 GoInfer CPU 上的 smoke/json/tools/thinking/text 五个套件对基线输出变化均为 0，HF 分词参考 43/43×3 一致。见[自研 chat 包](templates.md#自研-chat-包)。

**F 进展（2026-12-27）**：已完成。自研 [internal/grammar](../internal/grammar/engine.go)（GBNF 解析与按字节的增量识别器、惰性 DFA、词表 trie 掩码）执行 [internal/gbnf](../internal/gbnf/gbnf.go) 编译出的语法，llama.cpp 原生采样器与 Go masker 共用一个 schema 编译器；gbnf 子集扩大到覆盖 GoInfer 能编译的 schema（等价语料 141 个中 126 个两边都能编译，余下 5 个是故意非法的用例或 GoInfer 忽略同级 type 的情况）。response_format、无原生语法后端的强制工具调用与 strict 参数校验已切换，生产代码不再 import `goinfer/constrain`；切换后 json/tools 套件在 GoInfer CPU 上与基线、在 llama.cpp 上与切换前逐字一致。`internal/grammar/goinfer_equiv_test.go` 随 G 删除。详见[Go 侧语法引擎](generation.md#go-侧语法引擎替换-goinfer-constrain)。

**G 进展（2026-12-28）**：已完成，退役计划全部结束。go.mod/go.sum/go.work 删除 `github.com/townsendmerino/goinfer` 与 `github.com/townsendmerino/aikit/v2`，`go list -deps ./...` 不再包含二者；go 行降为 `go 1.26.0`（go.mod 与 go.work，不加 `toolchain` 行，仓库没有子模块），CI 的 `go-version-file`、Dockerfile `GO_VERSION`、AGENTS/GUIDE/README（两种语言）/NATIVE 与 `script/check`、`script/tb` 夹具随之改为 1.26。仍 import 上游的三个对拍测试删除前，把上游行为录成普通 testdata 保留覆盖：采样 2760 条流（53280 行）的逐流哈希与 NaN 行选择（[internal/sampling/testdata](../internal/sampling/testdata/README.md)）；141 个 schema 的可编译性与 GoInfer 生成文档、200 条 json_object 游走的逐步 ASCII 字节集（[internal/grammar/testdata](../internal/grammar/testdata/README.md)）；aikit 对拍删除，真实文件的张量布局检查保留为 `gguf/real_files_test.go`。录制不了的两项：GoInfer 接受自研每个前缀（退化为自研文档必须是合法 JSON）、真实词表 token 掩码对比。chat 的 census 金样本来就是 testdata，不受影响。改写自 GoInfer 的 `internal/chat`、`internal/sampling`、`internal/gbnf` 在许可声明的“改写进 Infer 的代码”分组保留 MIT 署名；传递依赖（logrus、json-iterator 等）全部来自 gonja，二进制链接的模块集合不变（13 个）。降级时发现两处自家测试用了 1.27 才允许的“复合字面量给提升字段赋值”（`model.Spec{ID: …}`），已改为显式 `Info: model.Info{…}`。

验证（Linux amd64，Go 1.26.12 为本机默认工具链）：`CGO_ENABLED=0 go run ./script/check all` 8/8 通过（含 eval smoke 4/4）；`script/check build`（linux/darwin arm64、windows amd64）与 windows/arm64 交叉构建通过；`script/check race` 及 generation、scheduler、sampling、grammar、chat、server、gguf、tokenizer 的 `-race` 通过；llama.cpp b13368 + Qwen2.5-0.5B Q8_0 真机冒烟：普通对话、SSE 流、强制工具调用（普通与流式，finish `tool_calls`）、json_schema 与 json_object 输出均可解析；eval tools 20/20，json 11/12（`json-bool` 在 main 上同样失败，模型答案问题，与本改动无关）；`script/limit` 默认 6/6、`--vdevice 2x-rtx4090-pcie4` 10/10 通过。`GOTOOLCHAIN=go1.27.5 go build ./... && go vet ./...` 也通过。

TB 跟进：重新固定到包含本改动的 infer 版本后，TB 根 `go.mod`、`go.work` 与 `gui/wails3` 可以退回 `go 1.26.0`。

## 代价与验证

- 去掉后端后，"不装原生库也能推理"的路径不再存在；没有原生库时只剩 `sim` 测试替身。
- 主要回归风险在 tool-call 解析和模板识别（工作流 E），靠 `internal/model` 的 conformance 测试、`internal/generation` 的 fuzz 测试和真实模型对拍兜底。
- 二进制体积：GoInfer 与 aikit 在 G 之前已不链接进 `cmd/tingly-infer`（`THIRD_PARTY_LICENSES.txt` 的模块集合在 G 前后都是 13 个），删依赖不改变链接的模块；工具链从 1.27 换到 1.26 后的体积未单独测量。
