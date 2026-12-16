# yzma 退役清单

2026-12-16，KV 分层卸载迁到自持 `own` 绑定后，yzma 不再独占任何调用面。它仍是默认绑定和回退路径，删除前需要一次独立 PR。本文件记录当前引用、必须保留的部分和移除顺序；[路线图](roadmap.md)跟踪状态。

## 现状

- `CPUOptions.LlamaBinding` 默认是 yzma。选择 `own` 已覆盖文本聊天、会话/前缀 KV、动态批处理、原生 grammar、设备放置与 GPU 卸载、池化嵌入、LoRA、mtmd 媒体、内建模板渲染和分层 KV 卸载。
- 两条绑定可在同一进程 A/B，共享一次 llama.cpp 后端初始化（`initNative` 的 `ready` 标志与 `llama.Options.SkipBackendInit`）。
- 对拍门禁 `task parity:llamart` 以 yzma 为引擎 A、`llamart` 为引擎 B。yzma 在这里同时是生产默认实现和独立参考实现。
- 自持绑定的 surface 清单已包含卸载所需的 `llama_state_seq_*`、`llama_memory_seq_pos_max` 与 `llama_memory_clear`；`followups` 为空。

## 仍引用 yzma 的代码

| 位置 | 角色 | 退役处理 |
| --- | --- | --- |
| `internal/backend/llamacpp/engine.go` | 默认 llama 引擎：加载、context、`decodeLlama`、会话 KV、嵌入、生命周期 | 删除；`loadOwn` 成为唯一入口 |
| `internal/backend/llamacpp/batch.go` | yzma 动态批处理（共享 batch lane） | 删除；`own_batch.go` 已实现同一 batcher |
| `internal/backend/llamacpp/gpu.go` | 设备选择、切分、显存账本（yzma 句柄） | 删除；`own.go` 的 `selectOwnDevices`/`applyOwnPlacement` 已覆盖，账本代码保留在 `memory`/`runtime` |
| `internal/backend/llamacpp/kv.go` | yzma `llamaKV`：会话状态、分层卸载 | 删除；`own_kv.go` 已实现 `cache.State` 与 `cache.Offloader`（`errEmptyKV` 随之移到 `own_kv.go` 或独立文件） |
| `internal/backend/llamacpp/lora.go`、`media.go` | yzma 适配器与 mtmd | 删除；`own_lora.go`、`own_media.go` 已有 |
| `internal/backend/llamacpp/parity.go` | 对拍引擎 `yzma`（参考实现） | 保留到下一步（见下）；退役 PR 中删除注册表项与文件 |
| `internal/backend/llamacpp/binding.go` | `ValidateBinding`、`BindingYZMA`、共享库初始化 | 收敛为单一绑定；`LlamaBinding` 选择器可保留为兼容旧配置的“只接受 own/空”校验，或按发布说明移除 |
| `internal/backend/engine.go`、`internal/runtime/options.go`、`internal/runtime/control.go`、`infer.go` | 绑定选择、选项、状态字段 | 保留选择器一个发布周期；默认改为 own，`"yzma"` 返回明确的“已移除”错误 |
| `cmd/tingly-infer/{main,config,reload,deploy}.go` | `-llama-binding`、YAML `llamaBinding`、校验提示 | 保留解析，默认改 own；部署打印去掉“只有 KV offload 需要 yzma”的旧文案（已改） |
| `script/e2e/main.go`、`script/soak/main.go` | `-llama-binding` 参数 | 保留；默认路径改为 own |
| `script/llamaupgrade/*` | 升级工具用 yzma 的符号表与行为基线检查新 pin | 必须改；见“必须保留” |
| `llama/parity_test.go`、`llama/chat_test.go`、`internal/backend/llamacpp/*_live_test.go`、`internal/runtime/*_live_test.go` | 与 yzma 的 A/B 测试 | 退役 PR 中删除 yzma 半边，保留 `llamart`/`own` 自检与黄金输出 |
| `go.mod` 的 `github.com/hybridgroup/yzma` | 依赖 | 删除 |

## 必须保留

- 公共 [llama 包](../llama/doc.go)：生成器、surface 清单、结构布局自检、加载时符号校验、布局/对拍测试。它是唯一的原生接口。
- 运行时层的池、指纹、隔离、预算、LRU、指标、隔离 worker 协议和文档；这些从未依赖 yzma。
- 对拍思路与 `internal/parity` 契约，但引擎 A 需要替代参考。可选方案，按代价从低到高：
  1. 用 `llamart` 对 `llamart`（A/A）保留 harness 冒烟与黄金 logits，真实比较改由 `llama/surface_live_test.go` 的数值基线承担；
  2. 保留一个只读的 yzma 测试依赖（`_test.go` only）一个发布周期，作为独立参考；
  3. 用 C 参考程序或固定哈希基线做长期 oracle。
  退役 PR 需要写明选择。
- `script/llamaupgrade` 的升级检查：它当前同时读取 yzma 与自持绑定的符号/结构，用来在升级 llama.cpp 时发现缺口。移除 yzma 后改为对 `surface.yaml`、头文件与生成器做 diff，并跑黄金输出；不能直接删除该工具。
- `ggml` 构建守卫（`ggml.Guard`）与动态库安装/发现流程：与绑定无关，继续使用。
- 音频资产（LFM2-Audio 权重、投影、WAV）与真实 GPU 路径的验收证据；在这些补齐前不要删除 yzma 回退。

## 退役前置条件

1. `task parity:llamart` 的 `qwen25-offload` 在目标平台全绿；`TestOffloadRestore` 的 `llama-own-*` 子测试通过（CPU 已完成）。
2. 一次真实 GPU 运行：`-llama-binding=own -gpu-layers -1` 的加载、输出与 `Status().placement` 与 yzma 一致；至少一张卡一个模型。
3. 音频实测：`TINGLY_AUDIO`、`TINGLY_AUDIO_MMPROJ`、`TINGLY_AUDIO_FILE` 下 `task e2e -- -only audio -llama-binding=own` 通过。
4. 1 分钟混合 soak 与一次完整 `task e2e` 在 own 默认下通过；隔离 worker 路径覆盖 offload。
5. 发布说明：默认绑定改为 own，`-llama-binding=yzma` 在下一个版本移除。

## 移除顺序（单独 PR）

1. 把默认绑定改为 `own`，保留 `"yzma"` 解析，返回 `yzma binding has been removed`；更新 YAML schema 文档与 `validate`。
2. 删除 `parity.go` 的 `yzma` 引擎注册，保留 A/A 冒烟与黄金数值；调整 `benchmark/parity*.yaml` 的 `engines` 与 `required`（少于用例时同步更新 `internal/parity` 的清单一致性测试）。
3. 删除 `engine.go`、`batch.go`、`gpu.go`、`kv.go`、`lora.go`、`media.go` 及其测试；把 `errEmptyKV` 等共享符号迁到 `own_*`。
4. 删除 `go.mod` 的 yzma 依赖与 `go.sum` 条目；`CGO_ENABLED=0 go mod tidy`。
5. 改写 `script/llamaupgrade` 去掉 yzma 列，保留头文件/清单/生成器 diff 与黄金输出。
6. 清理文档：本文件归档为“已完成”，[execution](execution.md) 的迁移章节标注最终状态，[GUIDE](../GUIDE.md) 去掉回退开关说明，[LLAMA](../LLAMA.md)/[NATIVE](../NATIVE.md) 叙述以自持绑定为准。
7. 验收：`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task build:matrix`、`task docs:check`、`task parity:llamart`（新形态）、真实 Qwen 运行与 soak。

本 PR 不删除 yzma；上面的顺序是后续独立 PR 的计划。
