# GoInfer 与 aikit 使用清单

2026-12-27 · main `0ab5c8e` · 结论见 [GoInfer 退役计划](../.design/goinfer-retirement.md)

证据标注沿用[调研索引](README.md)：**[已核]**、**[文档]**、**[推断]**。

## Go 版本门槛

- **[已核]** `goinfer` ≥ v0.15（包括 cuda/metal 子模块）和 `aikit/v2` 全部版本都声明 `go 1.27.0`。在 go.mod 中改成 `go 1.26.0` 后执行 `GOTOOLCHAIN=go1.26.12 go build ./...`，报错 `github.com/townsendmerino/goinfer@v0.27.0 requires go >= 1.27.0`。
- **[已核]** 我们的构建会经过两处 Go 1.27 写法（composite literal 中给提升的嵌入字段赋值）：aikit `gguf/gguf.go:113`；goinfer `internal/runtime/blockdraft` 的 `dflash.go:416` 和 `dspark.go:154`（经 `decoder` 引入）。另一处 `pull/pull.go:702` 不在我们的依赖图里，没有包 import `pull`。
- **[已核]** 仓库 100 个包中有 35 个传递依赖 goinfer/aikit，包括根包 `infer`、`cmd/tingly-infer`、`setup`、`profile` 和大部分 `script/*`。另外 65 个包（例如 `tokenizer/`、`internal/contracts`）已能在 go1.26.12 下单独构建。

## 直接 import

| 上游包 | 文件数 | 使用位置 | 用到的 API |
|---|---|---|---|
| `goinfer/decoder` | 19 | `internal/backend/goinfer`、`internal/backend/llamacpp/own*.go`、`internal/generation`、`internal/backend/{sim,mlxgo}`、`internal/parity/engines` | 后端：`Load`、`LoadSession`、`Session`、`Model`、`Options`、`Knobs`、`CompiledBackends`、`CPUBatch*`；所有后端共用：`SampleInfo`、`SamplingParams`、`NewSampler`、`TokenLogprob` |
| `goinfer/chat` | 17 | `internal/generation`、`internal/model`、`internal/template`、`internal/runtime` 测试 | `Turn`、`Template`、`Tool`、`ToolCall`、`Detect`、`ChatML`/`Llama`/`Gemma`/`Mistral`/`Inkling`、`ThinkOn`/`ThinkOff`、`NewBareAwareProseStreamer`、`Segment`、`Meta` |
| `goinfer/constrain` | 2 | `internal/generation` | `Grammar`、`JSONSchema`、`JSON`、`ToolSpec`、`ToolCallsGrammar`、`NewMasker`、`TokenBytes` |
| `goinfer/tokenizer` | 1 | `internal/model`，以及 `script/tokenizer/bench` 的对照 | `LoadGGUF`、`Tokenizer`、`Segment`、`Version` |
| `aikit/v2/gguf` | 7 | `internal/model`（describe/inspect/projector/experts）、`internal/runtime/image.go`、`internal/eval/imagemodel.go`、`internal/backend/llamacpp/helpers.go` | `OpenGGUFBytes`、`OpenGGUFMmap`、`GGUFFile` |
| `goinfer/backend/{cuda,metal}` | 各 1 | `internal/backend/goinfer` | GoInfer 自带的 GPU 后端 |

- **[已核]** `go list -deps ./internal/backend/llamacpp` 包含整套 `goinfer/internal/runtime/*`（cpuengine、blockdraft、specdecode 等）。原因是 llamacpp 只为了用 `decoder` 里的采样类型就 import 了整个 `decoder`。因此只删掉 GoInfer 后端还不够，摆脱不了 1.27。
- **[已核]** GoInfer 后端对外的入口只有 `infer.OpenCPU`/`OpenCPUWithOptions`（`internal/runtime/cpu.go`）和 `infer.CompiledBackends`。tingly-box 里没有调用这两个入口。
- **[已核]** 名称 `goinfer-cpu` 出现在 `internal/bench/{run,backends}.go`、`script/limit`、`internal/engineversion` 和 eval 基线中。

## 上游代码量（不含测试，**[已核]** 按 v0.27.0 / v2.2.1 模块缓存统计）

| 上游目录 | 行数 |
|---|---|
| goinfer `chat` + `internal/chat` | 1729 + 3908 |
| goinfer `constrain` | 5478 |
| goinfer `tokenizer` | 4171 |
| goinfer `internal/runtime/sampling` | 1470 |
| goinfer `decoder`（全量） | 26485 |
| aikit `gguf` | 2027 |

## 自研替代的现状

| 能力 | 已有实现 | 缺口 |
|---|---|---|
| 无原生库推理 | llama.cpp CPU 构建由 setup 安装；测试替身用 `internal/backend/sim` | sim 也 import 了 `decoder` 的类型 |
| 分词 | 仓库根 `tokenizer/`（go1.26 下可构建） | 要核对能否覆盖 `LoadGGUF`/`Segment` 的用法 |
| 模板渲染 | `internal/template`（gonja Jinja） | 按家族的 tool-call 解析、思考模式、模板识别 |
| GGUF 元数据 | 无 | 需要一个只读元数据的 reader **[推断]**，约 300–500 行 |
| 语法约束 | llama.cpp 原生支持 grammar **[文档]** | mlx 路径需要自己的 masker |
