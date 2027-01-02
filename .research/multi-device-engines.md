# 多设备推理：引擎能力映射

本文记录 llama.cpp b13368、MLX/mlx-c 和 Infer 当前代码能填[设计文档](../.design/multi-gpu.md)中哪些格子，以及证据来源。它只影响分阶段，不改变模式分析（见[模式调研](multi-device-modes.md)）和设计取舍。头文件与符号核对基于 main 5f7c0db，Infer 侧状态更新到 main 531a87f（2026-12-28）；引擎升级后需要重新核对。GoInfer 后端已于 [#211](https://github.com/tingly-dev/tingly-infer/pull/211) 删除，不再列入。

标注约定同[模式调研](multi-device-modes.md)：**[已核]**、**[文档]**、**[推断]**。

## llama.cpp b13368（核对本仓库固定的上游头文件 `llama/headers/`）

| 能力 | 头文件中的依据 | 结论 |
|---|---|---|
| 切分模式 | `enum llama_split_mode`：`NONE`、`LAYER`、`ROW`（注释：“use tensor parallelism if supported”）、`TENSOR = 3` | **[已核]** 存在独立的 tensor 模式；`ggml_backend_dev_type` 还新增了 `META`：“wrapping multiple other devices for tensor parallelism”。按 b13368 源码（`src/llama.cpp` `llama_prepare_model_devices`、`src/llama-model.cpp`）：tensor 把 `devices` 包成一个 meta 设备，`tensor_split` 决定各卡切片；`llm_arch_supports_sm_tensor` 拒绝 47 个架构，`prism.hadamard` 折叠权重也被拒绝；row 需要后端导出 `ggml_backend_split_buffer_type`：上游只在 SYCL 与 Hexagon 实现，CUDA、Vulkan、Metal 都没有，`llama-model.cpp` 的 `make_gpu_buft_list` 在后端缺少 split buffer 时直接抛 `does not support split buffers`（不是静默按层切）；`main_gpu` 只在 `NONE` 时选单卡。各后端上 meta 设备的成熟度与吞吐未测 |
| 设备与比例 | `llama_model_params.devices`、`main_gpu`、`tensor_split`（按 `llama_max_devices()`） | **[已核]** |
| 逐张量放置 | `tensor_buft_overrides`（`pattern` → `buft`），`llama_max_tensor_buft_overrides()` | **[已核]** 专家下放 CPU、组件级放置的底层机制 |
| KV 位置 | `llama_context_params.offload_kqv`（“including the KV cache”）、`op_offload`、`kv_unified`、`swa_full` | **[已核]** KV 可留主机 |
| KV 导出导入 | `llama_state_seq_get_data` / set | **[已核]** 分层卸载已在用；分离式迁移的构件（同引擎同版本） |
| 设备属性 | `ggml_backend_dev_props.device_id`（PCI 总线号）、`ggml_backend_dev_memory`、设备类型 GPU/IGPU/ACCEL/META | **[已核]** 稳定设备 ID 可得 |
| 草稿 | 草稿上下文与目标上下文配对（`ctx_other`）、NextN / DFlash 接口 | **[已核]** 接口存在；草稿是独立模型，可独立选设备 **[推断]** |
| RPC | `llama_supports_rpc()` | **[已核]** 存在；客户端/服务端用法 **[文档]** |
| 上游自动适配 | public `llama.h` 中**没有** `params_fit` 类接口 | **[已核]**（未出现）；上游的自动适配逻辑若存在，应在 common 层，不在我们绑定的公开 ABI 里 **[推断]** |
| 多后端共存 | `ggml_backend_load_all_from_path`、`ggml_backend_sched` 多后端调度 | **[已核]** 跨后端调度存在；性能未测 |

## Infer 当前绑定与运行时

- **已暴露 [已核]**：`ModelParams` 的 `NGpuLayers`、`MainGPU`、`SplitMode`（生成代码含 `SplitModeTensor` 常量）、`Devices`、`TensorSplit`；`ContextParams` 的 `OffloadKQV`、`OpOffload`、`KVUnified`、`SWAFull`；`StateSeqGetData/SetData`。
- **运行时实际使用 [已核]**：`applyOwnPlacement` 单卡 `SplitModeNone`、多卡 layer、tensor 或 SYCL 上的 row（`SplitModeTensor`；其他后端的 row 回退 layer）、`MainGPU=0`（[own.go](../internal/backend/llamacpp/own.go)）；`CPUOptions.SplitMode` 接受 layer/row/tensor/auto（auto 由自动选卡按规则解析）；`OffloadKQV` 随卸载打开；拒绝跨后端、排除 RPC（[devices.go](../internal/backend/llamacpp/devices.go)）。
- **自动放置 [已核]**：共享规划器 [internal/placement](../internal/placement/placement.go)（#187）服务 Manager、`tingly-infer plan` 与 `setup.Plan`：对 `OffloadLayers` 为 -1 或正数且未指定设备的实例，按 单卡 → 同后端多卡 → 专家档（#197）→ 部分卸载 → CPU 搜索，10% 余量、账本取小、副本避让，可驱逐时先驱逐、否则降档；需求按 GGUF 张量表逐层计算（#193）。单个 GGUF 的 `runtime.Open` 也走同一规划器（#203）。即[设计文档 §3.9](../.design/multi-gpu.md#39-自动规划的默认搜索)第 1–5 步；第 6 步多节点未做。
- **已暴露（P1 设备账本）**：`ggml_backend_dev_get_props` → `llama.Device.BusID`（设备 `device_id`），用于稳定设备 ID 与 CUDA/Vulkan 去重；CUDA/Vulkan 是否真正填写待实卡确认 **[推断]**。
- **已接 [已核]**：`tensor_buft_overrides`（`ModelParams.TensorOverrides`，CPU 专家与通用 `-ot`）。
- **已接 [已核]**：`offload_kqv=false` 作为 `-kv-placement host`（#199）。
- **未暴露 [已核]**：RPC 设备、草稿模型的独立放置、mmproj 独立设备。

## MLX / mlx-c

- **mlx-c 导出了分布式原语 [已核]**：本机缓存的 Linux `libmlxc.so`（mlxgo 对拍所用）动态符号表含 `mlx_distributed_init`、`mlx_distributed_init_with_all_gather`、`mlx_distributed_is_available`、`mlx_distributed_group_new/split/get_rank/get_size/free`、`mlx_distributed_all_sum/all_gather/all_max/all_min/sum_scatter`、`mlx_distributed_send/recv/recv_like`、`mlx_distributed_clear_backends`。C++ 层 `init(bool, std::string backend)` 说明后端可按名选择。**未核**：该缓存库与固定提交 `3a68346…` 是否完全一致；macOS 构建上的 `jaccl` 可用性。
- **后端 [文档]**：`ring`（TCP）、`mpi`、`jaccl`（TB5 RDMA，新版 macOS）、`nccl`（CUDA）。
- **mlx-lm 的切分是 Python 层实现 [文档]**：tensor 切分（分片线性层 + all_sum）与 pipeline（按层分段 + send/recv）都在 Python 模型代码里。我们的 MLX 路线在 Go 里从 config + 权重构图（[MLX](../.design/mlx.md)），因此需要在 Go 图构建中实现同样的分片/分段，mlx-c 提供通信原语即可 **[推断]**。
- **Infer 当前 [已核]**：Go 的 mlx 绑定没有分布式相关函数；MLX 单机为单设备（统一内存）。
- **启动与成员 [文档]**：上游用 `mlx.launch` 加主机清单静态组建；我们需要自己的成员与认证层（见[设计文档](../.design/multi-gpu.md#35-成员故障与信任)）。

## 覆盖矩阵

✓ 引擎具备且 Infer 已接；◐ 引擎具备、Infer 未接或未验收；○ 需要我们在其原语之上实现；✗ 无。

| 格子 | llama.cpp b13368 | MLX / mlx-c | vdevice（模拟） |
|---|---|---|---|
| 单设备 | ✓（自动选卡） | ✓ | ✓ |
| 部分卸载（层） | ✓ 手动 + 自动降级（#187），未实卡验收 | ✗（统一内存，无意义） | ✓ |
| 节点内层切分 | ✓ 手动 + 自动，未实卡验收 | ✗ 单机单设备 | ✓ |
| 节点内张量并行 | ◐ layer/tensor 可配、row 仅 SYCL（CUDA 回退 layer）、auto 规则选 tensor（#194），未实卡验收 | ✗ | ✓（代价常数未校准） |
| 专家下放 CPU | ✓ `tensor_buft_overrides`，自动专家档（#197），未实卡验收 | ✗ | ✓ |
| KV 放主机 | ✓ 显式 `-kv-placement host`（#199），未进自动档位 | ✗ | ✓ |
| KV 分层卸载 | ✓ | ◐ | ✗ 未模拟 |
| 副本 | ✓ | ✓（Manager） | ✓ |
| 草稿分离 | ◐ 接口在，投机解码受阻 | ○ | ✗ |
| 组件放置 | ◐ mmproj 设备未单独选择 | — | ✗ |
| 跨后端单实例 | ◐ 上游调度器支持，Infer 主动拒绝 | — | — |
| 多机层切分 | ◐ RPC（需认证隧道） | ○ send/recv + Go 图分段 | ✓ 跨节点流水线与节点故障（#198） |
| 多机张量并行 | ✗（RPC 只做设备级） **[推断]** | ○ all_sum + Go 分片线性层 | ✗ |
| 预填充/解码分离 | ○ `state_seq` 导出导入（同引擎） | ○ | ✗ |
| 跨引擎分离 | ✗ 无公共 KV 格式 | ✗ | ✗ |

vdevice 一列表示该格子能否在模拟设备上测试规划、账本与故障路径，不代表真实引擎支持；模拟吞吐未校准。
