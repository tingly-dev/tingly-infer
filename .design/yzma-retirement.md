# yzma 退役记录

2026-12-16：按用户指示一步切换（"我建议一步到位切换，SSOT"），自持 [llama 包](../llama/doc.go) 成为 **唯一** llama.cpp 绑定。本文件记录删除范围、替代方案、验收证据和唯一未真机验证的风险。

原计划是"默认 auto → GPU 真机验收 → 删除 yzma"的渐进方案；用户在实施过程中要求改成一步到位，因此分阶段计划作废。开头的 auto/默认选择逻辑没有落地，仓库中也不存在绑定选择器。

## 完成状态

- `github.com/hybridgroup/yzma` 已从 `go.mod`/`go.sum` 删除；`CGO_ENABLED=0 go mod tidy` 后没有任何 Go 文件导入它。
- `-llama-binding`、`spec.runtime.llamaBinding` 和 `CPUOptions.LlamaBinding` 全部移除。仍带旧配置的调用会以 `removed: the self-owned llama binding is the only implementation` 失败：
  - CLI 保留一个拒收的 `-llama-binding` 标志，错误信息由 `internal/backend/llamacpp/binding.go` 的 `ErrBindingRemoved` 提供；
  - YAML 仍解析 `runtime.llamaBinding`，但 `readServiceConfig` 立即返回同一个错误；
  - `infer.ErrBindingRemoved` 是公开的哨兵错误，便于调用方识别。
- 生产 llama.cpp 路径只剩一条：`internal/backend/llamacpp` 的 `Load` → `loadOwn`。公共 `llama` 包是唯一原生接口。

## 删除清单

| 位置 | 原角色 | 处理 |
| --- | --- | --- |
| `internal/backend/llamacpp/engine.go` | yzma 加载、`decodeLlama`、嵌入、mtmd、模板 | 删除；`own.go`/`own_embed.go`/`own_media.go` 是唯一实现 |
| `internal/backend/llamacpp/batch.go` | yzma 动态批处理 | 删除；`own_batch.go` |
| `internal/backend/llamacpp/gpu.go` | yzma 设备句柄与加载 | 删除；`devices.go` 用公共绑定枚举设备，`own.go` 做放置与显存账本 |
| `internal/backend/llamacpp/kv.go` | yzma 会话状态与卸载 | 删除；`own_kv.go`；`errEmptyKV` 移到 `helpers.go` |
| `internal/backend/llamacpp/lora.go`、`media.go` | yzma 适配器与 mtmd | 删除；`own_lora.go`、`own_media.go`；纯 GGUF 校验函数移到 `helpers.go` |
| `internal/backend/llamacpp/parity.go` | `yzma` 对拍引擎 | 删除；对拍改为"自持绑定 vs 已提交基线"，见下 |
| `llama/parity_test.go`、`llama/chat_test.go` 的 yzma 半边 | A/B 测试 | 删除/改写；`chat_test.go` 现在断言固定 golden 与自身一致性 |
| `script/llamaupgrade/behavior.go` | yzma 原生行为探针 | 改写为复跑同一份 parity 基线；`-emit-manifest` 随 yzma 模块定位一起删除 |
| `script/e2e`、`script/soak` | `-llama-binding` 参数 | 删除；`-lib` 存在即走 llama.cpp，`e2e -llama` 可把文本步骤切到 llama.cpp |

共享但从不属于 yzma 的代码保留：运行时池、指纹、隔离、预算、LRU、指标、worker 协议、采样（GoInfer `decoder`）、模板、媒体解码/重采样、`ggml.Guard`、动态库安装与 `llama/surface.yaml`。

`script/llamaupgrade/manifest/symbols.json` 是候选库的 C 符号清单，不依赖 yzma；它继续与 `surface.yaml` 一起用于升级检查。

## 基线对拍（替代两个引擎）

- 基线文件：[benchmark/baseline/parity.json](../benchmark/baseline/parity.json)，schema `tingly-infer/parity-baseline-v1`。
- 用例：[benchmark/parity.yaml](../benchmark/parity.yaml)，`engines: {a: baseline, b: llamart}`。`llamart` 引擎只经公共 `llama` 包实现。
- 记录内容：贪心 token、文本/工具调用、logits 摘要（argmax、top-16、和、L2、32 个等距采样值）、完整 embedding 向量、媒体回答、前缀复用与卸载恢复结果，以及模型/投影 SHA-256。模型摘要不一致会直接失败，防止拿错权重复跑。
- 运行：

  ```sh
  task parity          # 自持绑定 vs 已提交基线
  task parity:record   # 显式重录基线；必须审查文件差异
  ```

- `script/llamaupgrade` 的行为段复用同一个 `internal/parity` Runner 和同一份基线：`-write-baseline` 调 `parity:record` 的等价逻辑，升级检查则用候选库运行同一组用例。升级导致数值变化时，报告给出 `FAIL`，需人工确认后重录基线。

## 单一口径

- 加载：`llamacpp.OpenLibrary` 是进程内唯一的库加载入口（`ggml.Guard` 只允许一个构建）；`Load` 是唯一的模型入口。
- 选项：`backend.Config`/`runtime.CPUOptions` 不再带绑定字段；设备、GPU 层数、投影、适配器、KV 类型只在 `CPUOptions` 定义一次。
- 错误：`ErrBindingRemoved`、`ErrUnsupported`、`ErrBackend` 分别对应"已移除的选择"、"不支持的能力"和"原生调用失败"。

## 剩余风险（必须真机验收）

自持绑定的 GPU 卸载（设备放置、分层/行切分、KQ/V 与算子卸载、显存账本）只在 CPU 主机上验证过。第一次有 GPU 的机器必须执行并记录：

```sh
# 1. 设备枚举与放置
task llama:check -- -offload-layers -1

# 2. 单元/对拍门禁（CPU 与 GPU 同一套用例）
CGO_ENABLED=0 go test ./...
task parity

# 3. 真实生成与放置状态
task start MODEL="$TINGLY_QWEN" -- -offload-layers -1
curl -s localhost:18191/healthz | jq '.models[] | {devices, offload_layers_requested, placement}'

# 4. 完整端到端与 1 分钟 soak
task e2e -- -llama
task soak -- -lib "$YZMA_LIB" -duration 1m
```

目标：`-offload-layers -1` 的加载、输出与 `Status().placement` 在 GPU 上无回归；若失败，先修自持绑定，不要恢复 yzma。

## 保留的 yzma 名称

- 环境变量 `YZMA_LIB` 是运维接口，暂时保留（`llama/chat_test.go` 同时接受 `LLAMA_LIB`）。它只是目录路径，不引入 yzma 代码。
- `HISTORY.md` 与 `.design/execution.md` 的历史章节保留当时的 yzma 叙述；它们是记录，不是当前选型。
