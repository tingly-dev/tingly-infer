# 投机解码（受阻）

目标是把“目标模型 + 同族小草稿模型”的投机解码做成受管特性：模型描述、生命周期、配置、正确性和指标都由 Infer 管理，计算仍交给 llama.cpp，不写新算子，保持 `CGO_ENABLED=0`。本文件记录 2026-12-15（yzma v1.35.0 / b13171，历史）、2026-12-19（自持 `llama` / b13368）与 2027-01-02（自持 `llama` / b13865，当前）的核查结果：公开 C 接口仍不足以承载该特性，因此只记录结论与解阻后的设计，不实现 Go 侧草稿循环。

> **历史记录**　本文首次核查于 2026-12-15，当时的绑定是 yzma v1.35.0。yzma 已于 2026-12-16 退役（见 [yzma 退役记录](yzma-retirement.md)），当前唯一实现是自持 `llama` 包；以下 API 结论只作历史依据，若重启该特性，需按当前绑定重新核查符号与能力。

> **2027-01-02 复核（llama.cpp v1.3.0 / b13865）**　升级到 b13865 时重查：`include/` 仍只有 `llama.h` 与仅限 C++ 的 `llama-cpp.h`；b13368→b13865 的 `llama.h` 新增 `llama_model_probe_data`、`llama_model_n_embd_nextn` 以及 `type_act`/`moe_cache_host_size`/`kv_offload_dir` 等上下文参数，仍**没有** `llama_set_draft_model`、`llama_load_draft_model`、`llama_speculative_*` 或 `llama_draft_*`。`libllama.so` 的未修饰 `llama_*` 导出只新增 `llama_model_n_embd_nextn`；`libllama-common.so` 的 `common_speculative` 修饰导出为 202 个，未修饰 C ABI 仍为 0。结论不变：投机解码仍受阻，路线图该行保持“受阻”；证据见下文[「b13865（v1.3.0）复核」](#b13865v130复核2027-01-02)。

> **2026-12-19 复核（llama.cpp v1.2.0 / b13368）**　升级到 b13368 时（2026-12-18 初查）与本次逐项复核（2026-12-19）结论一致：`include/` 下仍只有 `llama.h` 与仅限 C++ 的 `llama-cpp.h`；b13171→b13368 的 `llama.h` 只新增 `LLAMA_FTYPE_MOSTLY_PTQ1_0`，`libllama.so` 的未修饰导出集合与 b13171 完全相同；投机相关 C API 仍只有 NextN / DFlash 隐藏状态与配对上下文原语，**没有** `llama_set_draft_model`、`llama_load_draft_model`、`llama_speculative_*` 或 `llama_draft_*`。`common_speculative_*` 仍在 `libllama-common.so` 中以 C++ 修饰名导出（176 个，无 C ABI）。结论不变：投机解码仍受阻，不实现 Infer 侧草稿循环；路线图该行保持“受阻”。复核产物 `llama-b13368-bin-ubuntu-x64.tar.gz`，SHA-256 `20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83`，与 [安装清单](../internal/llamapack/assets.go) 一致；完整证据见下文[「b13368（v1.2.0）复核」](#b13368v120复核2026-12-19)。

## 结论

固定的 llama.cpp b13865（v1.3.0）与自持 `llama` 绑定仍没有通过稳定 C ABI 暴露“绑定草稿模型并执行投机解码”的接口；2026-12-15 对 yzma v1.35.0 / b13171 的历史结论相同。

- `llama.h` 与 `libllama.so` 没有 `llama_set_draft_model`、`llama_load_draft_model`、`llama_speculative_*` 或 `llama_draft_*`。公开 C 头文件只提供 NextN / DFlash 草稿上下文的隐藏状态与配对上下文原语，要求草稿模型本身带对应草稿头，且调用方自己组织 draft 与 accept。
- 真正的 `common_speculative_*`（含 `draft-simple`、`draft-mtp`、`draft-eagle3`、`draft-dflash*`、`ngram_*` 等）仍在 `libllama-common.so` 中，头文件是 C++（`std::string`、`std::vector`、`common_params_speculative`、`common_batch`），符号全部为 Itanium ABI 名字修饰，没有 C ABI。它不在 `llama.h`，自持 `llama` 绑定不绑定它们，purego 无法以稳定方式构造这些参数。
- 自持 `llama` 绑定中与投机相关的表面只有 `load_mtp`、`ctx_other` 和 `LLAMA_CONTEXT_TYPE_MTP`；即使补齐 NextN 原语，也没有目标模型验证、接受前缀、KV 回滚的调用入口。
- 因此通用草稿模型的投机解码只能由 Infer 自己写 draft→verify→accept 循环，属于任务明确排除的“在 Go 中模拟投机解码”。按现有边界停止实现，不改绑定与运行时。

NextN / MTP / DFlash 是另一条路径：b13368 与 b13865 暴露了它们的底层原语（`llama_set_embeddings_nextn*`、`llama_get_ctx_other`、`llama_model_dflash_variant` 等），但要求目标/草稿模型带对应权重或草稿头，并且 draft/accept 编排仍未绑定。它不满足“Qwen2.5 目标 + 同词表小模型草稿”的验收范围，需要单独立项。

## 核查依据

版本与产物：

- yzma v1.35.0（`go.mod` 固定，也是当时 Go 代理上的最新版本）。
- llama.cpp b13171（历史记录），Linux amd64 CPU 发行包 `llama-b13171-bin-ubuntu-x64.tar.gz`，SHA-256 `9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b`；该归档当时与安装清单一致，b13368 升级时已从清单移除。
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

### b13368（v1.2.0）复核（2026-12-19）

版本与产物：

- llama.cpp `b13368`（v1.2.0 发行标签，标签目标提交 `7b923e60af99239b876f33c192b736623ab573cf`）；Linux amd64 CPU 发行包 `llama-b13368-bin-ubuntu-x64.tar.gz`，SHA-256 `20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83`，与 [安装清单](../internal/llamapack/assets.go) 一致。
- 上游 `include/` 在该提交下只有 `llama.h` 与 `llama-cpp.h`；后者带 `#ifndef __cplusplus #error "This header is for C++ only"`，只是 C++ RAII 包装，没有新 C API。`llama/headers/` 固定的 5 个头文件与上游同提交逐字节一致（SHA-256 见 [headers/README](../llama/headers/README.md) 与 [`surface.yaml`](../llama/surface.yaml)）。
- 绑定自检：用本地 b13368 CPU 库运行 `LLAMA_LIB=<b13368>/linux-amd64-cpu CGO_ENABLED=0 go test -count=1 ./llama -run 'TestCheck|TestSurfaceTables|TestGeneratedLayouts'` 通过，`llama_version()` 报告 `1.2.0-dev`，与 `surface.yaml` 的 `library_version` 一致。

核查命令：

```sh
U=7b923e60af99239b876f33c192b736623ab573cf
for p in include/llama.h include/llama-cpp.h ggml/include/ggml.h \
         ggml/include/ggml-backend.h tools/mtmd/mtmd.h tools/mtmd/mtmd-helper.h; do
  curl -sL "https://raw.githubusercontent.com/ggml-org/llama.cpp/$U/$p" | sha256sum
done
curl -sL "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13171/include/llama.h" \
  | diff -u - llama/headers/llama.h
nm -D --defined-only libllama.so | awk '$3 !~ /^_Z/ {print $3}' \
  | grep -iE 'draft|speculat|nextn|ctx_other|ctx_state|target_layer|dflash|layer_inp|embd_row|embd_state|mtp'
nm -D --defined-only libllama-common.so | grep 'common_speculative' | wc -l
nm -D --defined-only libllama-common.so \
  | awk '$3 !~ /^_Z/ {print $3}' | grep -iE 'speculat|draft'
diff <(nm -D --defined-only b13171/libllama.so | grep ' T llama_' | awk '{print $3}' | sort) \
     <(nm -D --defined-only libllama.so | grep ' T llama_' | awk '{print $3}' | sort)
```

核查结果：

- **公开头文件无新增投机/草稿 API**：`diff` 显示 b13171→b13368 的 `include/llama.h` 只新增一行枚举值 `LLAMA_FTYPE_MOSTLY_PTQ1_0 = 143`（[llama.h#L162](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/include/llama.h#L162)）。投机相关声明仍只有 NextN / DFlash / LiliCorr 原语：
  - 模型查询（[llama.h#L699-L712](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/include/llama.h#L699-L712)）：`llama_model_dflash_variant`、`llama_model_dflash_selector_top_k`、`llama_model_target_layer_ids(_n)`、`llama_model_n_layer_nextn`（[#L605](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/include/llama.h#L605)）。
  - NextN / 隐藏状态（[llama.h#L1184-L1232](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/include/llama.h#L1184-L1232)）：`llama_set_embeddings_nextn`、`llama_set_nextn_layer_offset`、`llama_get_embeddings_nextn(_ith)`、`llama_set_embeddings_layer_inp(_dev)`、`llama_get_embeddings_layer_inp`、`llama_supports_embd_row`、`llama_set_embeddings_nextn_dev`、`llama_get/set_embeddings_nextn_rows`、`llama_set_ctx_state_src`、`llama_get_ctx_other`。
  - 结构体字段：`llama_model_params.load_mtp`（[#L368](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/include/llama.h#L368)）、`llama_context_params.ctx_type`（[#L389](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/include/llama.h#L389)）、`LLAMA_CONTEXT_TYPE_MTP`（[#L229](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/include/llama.h#L229)）、`llama_context_params.ctx_other`（[#L439](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/include/llama.h#L439)）；扩展批处理有 `llama_batch_ext_add_embd_row`、`llama_batch_ext_set_embd_state(_row)`（[#L1072-L1084](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/include/llama.h#L1072-L1084)）。
  - 全部 `llama.h` 声明中不存在 `llama_set_draft_model`、`llama_load_draft_model`、`llama_speculative_*`、`llama_draft_*` 或接收草稿模型指针/返回接受 token 数的函数。`llama_sampler_accept` 只是采样器链通知回调，与投机接受无关。
- **`libllama.so` 导出**：未修饰的相关导出共 21 个，全部是上列 NextN / DFlash / 配对上下文原语（`llama_batch_ext_add_embd_row`、`llama_batch_ext_set_embd_state(_row)`、`llama_get_ctx_other`、`llama_get_embeddings_layer_inp`、`llama_get_embeddings_nextn(_ith/_rows)`、`llama_model_dflash_selector_top_k`、`llama_model_dflash_variant`、`llama_model_n_layer_nextn`、`llama_model_target_layer_ids(_n)`、`llama_set_ctx_state_src`、`llama_set_embeddings_layer_inp(_dev)`、`llama_set_embeddings_nextn(_dev/_rows)`、`llama_set_nextn_layer_offset`、`llama_supports_embd_row`）；没有 `llama_set_draft_model`、`llama_speculative_*`、`llama_draft_*`、`llama_load_draft_model`。与 b13171 的 `libllama.so` 未修饰 `llama_*` 导出集合比较为空差异。
- **`libllama-common.so` 导出**：`common_speculative` 相关导出共 176 个，全部是 C++ 修饰名（例如 `_Z23common_speculative_initR25common_params_speculativej`），未修饰的 `common_speculative_*`/`speculat*`/`draft*` 为 0；与 b13171 的符号集合完全相同。入口包括 `common_speculative_init_from_params`（[speculative.cpp#L3345](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/speculative.cpp#L3345)）、`common_speculative_process`（[#L3592](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/speculative.cpp#L3592)）、`common_speculative_draft`（[#L3606](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/speculative.cpp#L3606)）、`common_speculative_accept`（[#L3696](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/speculative.cpp#L3696)）、`common_speculative_begin`、`common_speculative_are_compatible`、`common_speculative_get_state/set_state`、`common_speculative_print_stats` 等。
  - 实现类型见 `enum common_speculative_type`（[common.h#L181-L196](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/common.h#L181-L196)）：`DRAFT_SIMPLE`、`DRAFT_EAGLE3`、`DRAFT_MTP`、`DRAFT_DFLASH`、`DRAFT_DSPARK`、`DRAFT_DFLASH2`、`DRAFT_LILICORR`、`NGRAM_SIMPLE`、`NGRAM_MAP_K`、`NGRAM_MAP_K4V`、`NGRAM_MOD`、`NGRAM_CACHE`。
  - [common/speculative.h](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/speculative.h) 的参数含 `common_params_speculative &`、`std::vector`、`common_batch`、`llama_tokens` 等 C++ 类型。上游 `examples/speculative-simple/speculative-simple.cpp` 的完整流程是目标与草稿模型都经 C++ `common_init_from_params` 加载（[#L47](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/examples/speculative-simple/speculative-simple.cpp#L47)），再调用 `common_speculative_init_from_params`（[#L60](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/examples/speculative-simple/speculative-simple.cpp#L60)）、`common_speculative_process`（[#L140](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/examples/speculative-simple/speculative-simple.cpp#L140) / [#L241](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/examples/speculative-simple/speculative-simple.cpp#L241)）、`common_speculative_get_draft_params` + `common_speculative_draft`（[#L193-L201](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/examples/speculative-simple/speculative-simple.cpp#L193-L201)）和 `common_speculative_accept`（[#L296](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/examples/speculative-simple/speculative-simple.cpp#L296)）；这些编排不在 `llama.h`，也不在 `libllama.so`。上游说明见 [docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/docs/speculative.md)。
- **自持绑定现状**：`llama/surface.yaml` 中与投机相关的表面只有 `load_mtp`、`ctx_other` 和 `LLAMA_CONTEXT_TYPE_MTP`；没有绑定 `common_speculative_*`，也没有绑定 NextN 原语。补充 NextN 原语仍不构成通用草稿模型的加载/验证/接受路径，且当前验收目标是普通草稿模型，因此本次不扩展 `llama/surface.yaml`、不重新生成绑定。`go run ./script/llamagen -check -manifest llama/surface.yaml` 通过。

### b13865（v1.3.0）复核（2027-01-02）

- 版本与产物：llama.cpp `b13865`（v1.3.0 稳定标签的 `nightly-tag.txt` 指向它，标签目标提交 `f1abd29bce8675f9c57a8d970e8a520b37f87b2a`）；Linux amd64 CPU 发行包 `llama-b13865-bin-ubuntu-x64.tar.gz`，24,927,653 B，SHA-256 `ddd9c07014aaf3c89a2875bd7c1bf7049552616146c5fcf6900aa45b988e8ba3`，与 [安装清单](../internal/llamapack/assets.go) 一致。五个固定头文件的 SHA-256 见 [headers/README](../llama/headers/README.md) 与 [`surface.yaml`](../llama/surface.yaml)。
- 公开头文件：`include/` 仍只有 `llama.h` 与 `llama-cpp.h`；`llama.h` 的改动是 `llama_context_params` 新增 `type_act`、`moe_cache_host_size`、`kv_offload_dir`，`llama_model_quantize_params` 新增 `dkl_probes`，以及新查询 `llama_model_n_embd_nextn`，没有草稿模型加载、绑定或 draft/verify/accept 调用。
- 导出符号：`libllama.so` 未修饰的 `llama_*` 导出相对 b13368 只新增 `llama_model_n_embd_nextn`；投机相关未修饰导出仍只有 NextN / DFlash / 配对上下文原语（22 个）。`libllama-common.so` 的 `common_speculative` 相关导出为 202 个，全部是 Itanium C++ 修饰名，未修饰的 `speculat*`/`draft*` 为 0。
- 绑定：`llama/surface.yaml` 中与投机相关的表面仍只有 `load_mtp`、`ctx_other` 和 `LLAMA_CONTEXT_TYPE_MTP`；`llama_version()` 报告 `1.3.0-dev`，`go run ./script/llamagen -check -manifest llama/surface.yaml` 通过。结论与 b13368 相同：阻塞于缺少通用草稿模型的 C ABI。

## 为什么不在 Infer 侧补齐

- **不是“零新算子”能覆盖的**：draft 采样、目标模型批量验证、接受前缀、KV 回滚、与批处理/会话/语法约束的交互都要由 Infer 重新实现。这既是任务禁止的 Go 模拟，也会让贪心一致性、采样分布保持和 KV 状态正确性变成自研责任。
- **C++ 公共库不可直接调用**：`common_speculative_*` 使用 C++ ABI、`std::vector` 和 `common_params` 引用。用 purego 按修饰名调用需要猜测并按版本维护 C++ 对象布局，不可接受。写 C 包装层需要为目标平台构建并分发新的本机产物，并把版本与 ABI 维护责任转移到本仓库；Go 侧虽可用 purego 加载，构建期仍需要 C/C++ 工具链，同样越过当前边界。
- **NextN 不能替代通用草稿模型**：NextN 草稿需要目标模型对应的 NextN 权重，且 `ctx_other` 传递隐藏状态的编排仍要调用方完成；Qwen2.5 没有这样的草稿权重，无法用于既定验收。

## 解除阻塞的条件

满足任一条件后重新评估：

1. `llama.h` / `libllama` 增加草稿模型绑定与完整的 draft/accept 接口，例如 `llama_set_draft_model` 加投机解码调用；或 `libllama`/`libllama-common` 把 `common_speculative_*` 以稳定的 C ABI 导出（参数为 C 标量/指针，可由 purego 构造）。
2. 自持 `llama` 绑定完整的投机解码 API，包括草稿加载、draft、accept 和统计，且参数可用 purego 构造；`llama/surface.yaml` 能按头文件声明完整绑定。
3. 只做 NextN 路径时，提供目标模型对应的 NextN 草稿权重，并由自持 `llama` 绑定 `common_speculative_draft` / `common_speculative_accept` 的 MTP 实现；作为独立特性重新立项，不沿用本任务的通用草稿模型验收。

升级 llama.cpp 或扩展自持绑定时先重复 [b13865 复核](#b13865v130复核2027-01-02)（以及 [b13368 复核](#b13368v120复核2026-12-19)）中的头文件与符号核查，再决定是否解除。至少确认：上游 `include/` 下是否有新的公开 C 头文件；`llama.h` 是否新增草稿模型加载/绑定或 draft/verify/accept 调用；`nm -D --defined-only libllama.so` 的未修饰导出是否出现新符号；`libllama-common.so` 是否导出未修饰的 C ABI。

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
