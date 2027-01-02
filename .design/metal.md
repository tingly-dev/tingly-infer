# Metal 自动装载和 KV 预算

```mermaid
flowchart LR
    A[GGUF 层数与注意力维度] --> P[Metal 规划器]
    B[macOS 物理内存] --> P
    C[GGML 本机 MTL 设备与可用量] --> P
    D[窗口 × 并发与缓存槽] --> P
    P --> H[进程内统一内存预留]
    H --> L[llama.cpp 层数与工作集]
    L --> K[按需创建 KV context]
    K -->|预算紧张| E[回收最久空闲的自动前缀]
```

## 启动路径

在 Apple Silicon 上运行 `task llama:fetch`、`task llama:check`，随后执行 `task start MODEL=...` 或 `task tb:start MODEL=...`。mac 和 mac:metal 默认传入 -2。仅运行 `task mac` 会交叉构建，实际加载发生在启动时。

原生 Go 使用 `infer.Open(path, infer.CPUOptions{Library: dir, OffloadLayers: infer.AutoMetal, PrefixSlots: 2})`。未指定库时仍需显式选择 llama.cpp 并提供可信库。TB 单独启动时设置 TINGLY_INFER_PROFILE=metal、TINGLY_INFER_OFFLOAD_LAYERS=-2 和库路径。本次不修改 TB 的默认配置。GPU 层数 0、-1、正整数保持 CPU、全部层和指定层数语义。手动 VRAM 预算沿用原逻辑，在 Metal 配置下省略层数时按 -1 处理，显式 -2 与手动预算互斥。

## 预算与资源生命周期

[模型模块](../internal/model/inspect.go)从 GGUF 提取 block_count、KV 头数和 K/V 维度。下式按配置的 KV 类型取每个元素的实际存储大小，窗口向上对齐至 256：f16 每 32 元素 64 字节，q8_0 为 34 字节（f16 比例 + 32 个 int8），q4_0 为 18 字节（f16 比例 + 32 个 4-bit）。Qwen2.5 0.5B 每 token 12 KiB（f16）或 6528 字节（q8_0），512 窗口分别约 6 MiB 和 3.19 MiB。

```text
row(type, n) = n / 32 × 34 (q8_0)、n / 32 × 18 (q4_0)、n × 2 (f16)
KV 字节 = 层数 × (row(type, KV 头数 × K 维度) + row(type, KV 头数 × V 维度)) × 对齐后的窗口
每序列预留 = 向上取整的 KV MiB + 256 MiB 工作区
序列数 = Parallel + Sessions + PrefixSlots（批处理且配置 LoRA 适配器时再加 Parallel）
统一内存预留 = 完整文件大小 + 适配器文件字节 + 每序列预留 × 序列数
```

[规划器](../internal/metal/plan.go)使用下列初始经验参数，后续按实测校准。量化 KV 的行宽须为 32 的倍数，配置阶段会拒绝不满足的模型。

- 通过无 CGO 的 sysctl 读取 hw.memsize。进程内自动规划的模型共用物理内存 75% 上限，部分卸载也计入完整权重。该值不能表示系统实时空闲内存。
- GPU 工作集上限取统一内存上限与 GGML 总量 90% 的较小值。可用空间再受 GGML 当前空闲量 90% 限制。先保留全部序列空间，再尝试全量卸载。部分卸载使用文件大小除以层数并增加 20% 余量。零层可用、几何参数缺失或预算不足时报错，不自动改用 CPU。
- 统一内存与 GPU 工作集是同一批资源的两道检查，两者不能相加。所有自动实例和目录新旧快照在同一进程中共享额度。失败、热更新排空或关闭后归还。手动加载和其他进程不参与该账本。
- `Runtime.MetalPlan()` 返回预留上限与层数决策。`Status().DeviceBudget` 记录本模型权重和已创建 context 的估计占用。实际驻留由 GGML 决定。混合注意力、循环状态、MoE、非均匀层及临时缓冲会产生误差。当前没有物理驻留测量或系统压力通知。

## KV Cache

复用[现有策略](prefix.md)。TB 决定 Scope，Infer 比较实际 token，最后一个输入 token 重算 logits。独立 worker 使用显式会话。GPU 模式让 llama.cpp 卸载 KQV。显式会话与自动前缀使用独立上下文，普通批处理请求使用共享多序列上下文。KV 元素类型由 `kvType` 决定，量化 V 缓存要求 flash attention（llama.cpp 自动启用），规划器的每序列 KV 估算随类型降低；手动 `-device-context-mib` 需自行调整，见[KV 量化](resources.md#kv-量化)。

启用预算时，分配 context 前再次检查 GGML 空闲量。若不足，释放账本锁，回收本模型最久空闲的自动前缀并重试，最多八次。不会回收在用租约或显式会话。仍无法分配返回 ErrBusy。对应计数为 `Status().PrefixCache.Reclaimed`，JSON 名为 pressure_evictions。此机制不响应已经发生的驱动分配失败。启用[分层 KV 卸载](prefix.md#分层-kv-卸载)时，被回收的前缀先复制到主机内存，下次命中时恢复。

## 真机验收

```sh
export YZMA_LIB="$PWD/lib/b13865/darwin-arm64-metal"
export TINGLY_QWEN="$PWD/.local/qwen.gguf"
TINGLY_TEST_METAL=1 CGO_ENABLED=0 go test -count=1 -v -run '^TestAutoMetalPrefix$' ./internal/runtime
task bench MODEL="$TINGLY_QWEN" ROUNDS=10 > metal.jsonl
task bench MODEL="$TINGLY_QWEN" ROUNDS=10 -- -offload-layers 0 > cpu.jsonl
```

真机测试固定使用内置 Qwen2.5 Q8_0，检查设备选择、KV 估算、前缀命中、输出一致与清理后额度归还。另需对照 llama.cpp 加载日志确认真实卸载层数。Linux 上的模拟预算和交叉编译无法验证 Metal 驱动执行或性能。
