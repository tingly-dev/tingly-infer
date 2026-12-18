# 投机解码（受阻）

目标是把“目标模型 + 同族小草稿模型”的投机解码做成受管特性：模型描述、生命周期、配置、正确性和指标都由 Infer 管理，计算仍交给 llama.cpp，不写新算子，保持 `CGO_ENABLED=0`。本文件记录 2026-12-15 对固定版本的核查结果：当前公开接口不足以承载该特性，因此只记录结论与解阻后的设计，不实现 Go 侧草稿循环。

> **历史记录**　本文核查于 2026-12-15，当时的绑定是 yzma v1.35.0。yzma 已于 2026-12-16 退役（见 [yzma 退役记录](yzma-retirement.md)），当前唯一实现是自持 `llama` 包；以下 API 结论只作历史依据，若重启该特性，需按当前绑定重新核查符号与能力。

> **2026-12-18 复核（llama.cpp v1.2.0 / b13368）**　升级到 b13368 时按本文件末尾要求重查了公开头文件与 `libllama.so` / `libllama-common.so` 导出。`llama.h` 仍只提供 NextN / DFlash 草稿上下文的隐藏状态原语（`llama_set_embeddings_nextn*`、`llama_get_embeddings_nextn*`、`llama_set_nextn_layer_offset`、`llama_get_ctx_other`、`llama_set_ctx_state_src`、`llama_model_target_layer_ids(_n)`、`llama_model_dflash_variant`、`llama_model_dflash_selector_top_k`），**没有** `llama_set_draft_model`、`llama_speculative_*`、`llama_draft_*` 或 `llama_load_draft_model`；公开头文件本次只新增 `LLAMA_FTYPE_MOSTLY_PTQ1_0` 枚举值。`common_speculative_*`（含 `draft_simple`、`draft_mtp`、`draft_dflash`、`draft_dspark`、`draft_eagle`、`draft_lilicorr` 等）仍在 `libllama-common.so` 中以 C++ 修饰名导出。v1.2.0 发行说明中的草稿上下文共享计算缓冲区、DSpark/MTP 草稿改动都在 C++ common/server 内部，没有变为 C ABI。结论不变：投机解码仍受阻，不实现 Infer 侧草稿循环；路线图该行保持“受阻”。复核产物 `llama-b13368-bin-ubuntu-x64.tar.gz`，SHA-256 `20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83`，与 [安装清单](../internal/llamapack/assets.go) 一致。

## 结论

固定的 yzma v1.35.0 与 llama.cpp b13171 没有暴露“设置草稿模型并执行投机解码”的接口。

- `libllama` 没有 `llama_set_draft_model`，也没有 `llama_speculative_*` 或 `llama_draft_*`。公开头文件只提供 NextN / MTP 草稿上下文的隐藏状态原语，要求草稿模型本身带 NextN 层，且调用方自己组织 draft 与 accept。
- 真正的 `common_speculative_*`（含 `draft-simple`）在 `libllama-common.so` 中，头文件是 C++（`std::string`、`std::vector`、`common_params`），符号为 Itanium ABI 名字修饰。它不在 `llama.h`，yzma 没有绑定，purego 无法以稳定方式构造这些参数。
- yzma v1.35.0 的 `pkg/llama.DraftGenerate` 只是 Go 写的草稿生成循环（逐 token `Decode` + `Sample`），没有配套的目标模型验证、接受和回滚路径。
- 因此通用草稿模型的投机解码只能由 Infer 自己写 draft→verify→accept 循环，属于任务明确排除的“在 Go 中模拟投机解码”。按现有边界停止实现。

NextN / MTP 是另一条路径：b13171 暴露了它的底层原语，yzma 的 `exp/speculative` 也绑定了这些原语，但仍要求目标模型有对应的 NextN 草稿权重，并且 draft/accept 编排仍未绑定。它不满足“Qwen2.5 目标 + 同词表小模型草稿”的验收范围，需要单独立项。

## 核查依据

版本与产物：

- yzma v1.35.0（`go.mod` 固定，也是当时 Go 代理上的最新版本）。
- llama.cpp b13171，Linux amd64 CPU 发行包 `llama-b13171-bin-ubuntu-x64.tar.gz`，SHA-256 `9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b`，与 [安装清单](../internal/llamapack/assets.go)一致。
- 同时检查了 2026-12-15 的 llama.cpp `master` `include/llama.h`，仍没有 `llama_set_draft_model`。

核查命令：

```sh
sha256sum llama-b13171-bin-ubuntu-x64.tar.gz
tar -xzf llama-b13171-bin-ubuntu-x64.tar.gz
nm -D --defined-only llama-b13171/libllama.so | grep -iE 'draft|speculat|nextn|ctx_other'
nm -D --defined-only llama-b13171/libllama-common.so | grep -i 'common_speculative'
```

### `libllama.so` 中存在的相关符号

| 类别 | 符号 |
|---|---|
| NextN 嵌入 | `llama_set_embeddings_nextn`、`llama_set_embeddings_nextn_dev`、`llama_set_embeddings_nextn_rows`、`llama_get_embeddings_nextn`、`llama_get_embeddings_nextn_ith`、`llama_get_embeddings_nextn_rows` |
| NextN 层选择 | `llama_set_nextn_layer_offset`、`llama_model_n_layer_nextn` |
| 目标层输入 | `llama_set_embeddings_layer_inp`、`llama_set_embeddings_layer_inp_dev`、`llama_get_embeddings_layer_inp`、`llama_supports_embd_row`、`llama_batch_ext_*` |
| 上下文配对 | `llama_get_ctx_other`、`llama_set_ctx_state_src`、`llama_context_params.ctx_other`、`llama_context_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP` |
| 草稿模型查询 | `llama_model_target_layer_ids(_n)`、`llama_model_dflash_variant`、`llama_model_dflash_selector_top_k` |

不存在：`llama_set_draft_model`、`llama_speculative_*`、`llama_draft_*`、`llama_load_draft_model`。

### `libllama-common.so` 中的相关符号

`common_speculative_init`、`common_speculative_init_from_params`、`common_speculative_free`、`common_speculative_begin`、`common_speculative_process`、`common_speculative_draft`、`common_speculative_accept`、`common_speculative_n_max`、`common_speculative_are_compatible`、`common_speculative_get_state`、`common_speculative_set_state`、`common_speculative_print_stats`，以及 `common_speculative_type_*`。

实现类型包括 `draft_simple`、`draft_mtp`、`draft_dflash`、`draft_dspark`、`draft_eagle`、`draft_lilicorr`、`ngram_simple`、`ngram_map`、`ngram_cache`。这些符号全部是 C++ 修饰名（例如 `_Z23common_speculative_initR25common_params_speculativej`），头文件为 `common/speculative.h`，参数含 C++ 引用和容器。

### yzma v1.35.0 中存在的相关 API

| 位置 | API |
|---|---|
| `pkg/llama` | `DraftGenerate`、`DraftCandidate`、`DraftResult`；`ContextParams.CtxType` / `CtxOther`、`ContextTypeMTP`、`GetCtxOther`；`ModelNLayerNextN`、`ModelTargetLayerIDs`、`ModelDFlashVariant`、`ModelDFlashSelectorTopK`；`BatchExt*` |
| `exp/speculative` | `Load`、`Available`、`DeviceRowsAvailable`、`SetEmbeddingsNextN`、`GetEmbeddingsNextN`、`GetEmbeddingsNextNIth`、`SetNextNLayerOffset`、`SetEmbeddingsNextNDev`、`GetEmbeddingsNextNRows`、`SetEmbeddingsNextNRows`、`SetCtxStateSrc`、`BatchExtSetEmbdStateRow` |

`DraftGenerate` 的注释说明它在单个函数内完成草稿模型的自回归循环，但没有目标模型验证或接受函数。yzma 没有绑定任何 `common_speculative_*`。

## 为什么不在 Infer 侧补齐

- **不是“零新算子”能覆盖的**：draft 采样、目标模型批量验证、接受前缀、KV 回滚、与批处理/会话/语法约束的交互都要由 Infer 重新实现。这既是任务禁止的 Go 模拟，也会让贪心一致性、采样分布保持和 KV 状态正确性变成自研责任。
- **C++ 公共库不可直接调用**：`common_speculative_*` 使用 C++ ABI、`std::vector` 和 `common_params` 引用。用 purego 按修饰名调用需要猜测并按版本维护 C++ 对象布局，不可接受。写 C 包装层需要为目标平台构建并分发新的本机产物，并把版本与 ABI 维护责任转移到本仓库；Go 侧虽可用 purego 加载，构建期仍需要 C/C++ 工具链，同样越过当前边界。
- **NextN 不能替代通用草稿模型**：NextN 草稿需要目标模型对应的 NextN 权重，且 `ctx_other` 传递隐藏状态的编排仍要调用方完成；Qwen2.5 没有这样的草稿权重，无法用于既定验收。

## 解除阻塞的条件

满足任一条件后重新评估：

1. `llama.h` / `libllama` 增加草稿模型绑定与完整的 draft/accept 接口，例如 `llama_set_draft_model` 加投机解码调用；或把 `common_speculative_*` 以 C ABI 导出。
2. 自持 `llama` 绑定完整的投机解码 API，包括草稿加载、draft、accept 和统计，且参数可用 purego 构造。
3. 只做 NextN 路径时，提供目标模型对应的 NextN 草稿权重，并由自持 `llama` 绑定 `common_speculative_draft` / `common_speculative_accept` 的 MTP 实现；作为独立特性重新立项，不沿用本任务的通用草稿模型验收。

升级 llama.cpp 或扩展自持绑定时先重复本文件的符号核查，再决定是否解除。

## 解阻后的设计（整理自本次需求，尚未实现）

- **模型描述**：聊天模型可声明 `draft`（文件、摘要、无 projector）。模型身份同时覆盖目标与草稿摘要；严格模式同时固定两者。加载前校验词表兼容性。
- **管理器**：草稿随目标加载和卸载，容量估算包含草稿，放置保持两者在同一设备；热重载作为整体替换。草稿加载失败不影响目标，退化为普通解码并记录警告和指标。
- **配置**：YAML/JSON `draft` 字段、命令行参数和 Go 选项；每模型 `draftTokens` 上限。
- **正确性**：贪心输出必须与非投机解码逐 token 一致，这是验收底线；采样必须保持目标分布，并在文档中说明引擎的草稿采样与拒绝接受方式。
- **指标**：接受率、草稿 token 数、接受 token 数、回退次数。
- **测试**：Qwen2.5-0.5B-Instruct Q8_0 为目标，同词表的小模型为草稿；没有更小权重时用同一文件作为占位草稿，仅验证代码路径。记录有无草稿的 CPU 解码 tok/s，并注明 CPU 数字只作参考。
- **验收**：`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过；更新设计文档、路线图和 [HISTORY](../HISTORY.md)。

## 相关文档

- [路线图：投机解码（受阻）](roadmap.md)
- [计算后端与执行边界](execution.md)
- [模型生命周期与资源管理](lifecycle.md)、[资源管理](resources.md)
- [模型识别与适配](models.md)
- [实验记录](../HISTORY.md)
