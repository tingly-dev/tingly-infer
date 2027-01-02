# vdevice：用于推理模拟的虚拟设备（实验性）

> 状态：**实验性，V0（设备与内存）、V1（模拟引擎、`script/limit --vdevice`）、V2（引擎故障、合批收益、隔离 worker、limit 故障场景）、V3（拓扑提供者与 Manager 纪元失效、profile 表驱动测试、plan/eval-perf/soak 接入、`vdevice` 命令）与 V4（多机故障与跨节点流水线、`predict`、`calibrate`）已实现**，其余阶段为设计（§12）。包、场景文件格式与内置 profile **不承诺稳定**，任何版本都可能变化；**当前只服务 Infer 自身的测试与验证**；面向 TB 的用法（§10）暂缓、目前不计划（§12.1 决策 8）。决策记录见 §12.1。本文是设计取舍与接入方案；调研性质的旁证（同类模拟器、已有测试替身）放在 [.research/vdevice-prior-art.md](../.research/vdevice-prior-art.md)。
>
> 关系：vdevice 是[多设备与多机推理](multi-gpu.md)抽象（DeviceProvider、Node/Device/Link/Topology、Demand/Fit/Cost、Placement、纪元）下的 `vdevice` **设备提供者**，接口边界见其 [§3.6](multi-gpu.md#36-与-vdevice-的接口)。本文引用其 §3 的词汇，不重复定义。
>
> 标注约定：**[已核]** 在 main（`5f7c0db`，V0 实现时 `78d841f`）代码里核对过；**[文档]** 来自公开资料，未在本机复现；**[推断]** 是我的推理或估算。

## 1. 问题

我们没有多卡机器、没有 Mac 集群，CI 也没有 GPU。可推理管理层里越来越多的逻辑只在“有设备”时才跑：自动选卡与层切分、设备账本、部分卸载降级、压力驱逐、副本反亲和、冷启动与空闲卸载、准入排队与合批、隔离 worker 的崩溃重启。今天这些逻辑靠三类手段验证：

- 零散的测试替身：`placement_test.go` 里的 `fakeGPUs` 按估算的 90% 模拟驱动占用、卸载时归还 **[已核]**；`memory_pressure_test.go` 的 `fakePressureProbe` **[已核]**；`isolation_test.go` 的 `fakeWorkerModel/fakeWorkerGenerate` **[已核]**。每个替身各写各的，互不组合，没有时间和带宽概念。
- TinyStories 参考后端与 llama.cpp CPU 构建：能真实生成，但没有设备、没有显存，速度与 GPU 无关（GoInfer CPU 曾是第三条，已于 2026-12-27 删除）。
- 用户的真机验收：昂贵、慢、不可重复，只能做最后一步。

vdevice 把这些替身收敛成**一个可配置、可组合、确定性的虚拟硬件**：一份场景描述（机器、设备、链路、模型形状、故障脚本），在其上真实地运行 Manager、规划器、账本、调度器和（可选的）隔离 worker，只把“读设备、分配显存、执行一步解码”换成模拟。

它与 TB 的 vmodel 同源但层次不同：vmodel 模拟**网关之上游**（协议正确的假模型，替代真实提供商）；vdevice 模拟**Infer 之下的硬件**（替代 GPU、主机内存和链路），Infer 本身的代码全部真实运行。

## 2. 目标与非目标

**目标**

1. **G1 管理逻辑可测**：在无 GPU 的 Linux CI 上覆盖多卡/多机放置、设备账本、Fit 档位与部分卸载降级、压力驱逐、副本、冷启动/空闲卸载、准入、合批。
2. **G2 故障可注入**：设备丢失、加载/解码 OOM、外部进程抢占显存、链路变慢、设备降频、worker 崩溃/卡死、主机内存压力，按时间或事件触发。
3. **G3 确定性**：同一场景、同一种子，事件轨迹逐行一致；能写黄金文件；在 `testing/synctest` 气泡内运行时虚拟时间瞬间推进。
4. **G4 量级可信的时序**：首 token 时间、解码速度、加载时间按 roofline 模型给出合理量级，足以驱动排队、超时、合批和“多卡反而更慢”这类行为；可用真机测量校准。
5. **G5 一份配置、多处复用**：Go API 与 YAML 场景文件同构；单元测试、`script/limit`、`script/soak`、evalperf 都消费同一套 profile（TB 的 UI/e2e 暂缓，见 §10）。
6. **G6 走同一抽象**：作为 multi-gpu §3.1 的 DeviceProvider，规划器分不出真假设备；不引入第二套放置词汇。

**非目标**

- **不是性能预测器**。数字只要求量级正确、趋势正确（更多带宽更快、跨卡有代价），不作为对外性能承诺，也不替代真机验收（multi-gpu §7 仍要真机）。
- **不模拟数值**。不产出真实 logits，不验证模型输出质量、采样分布或不同切分下的逐字一致；这些归[后端对拍](parity.md)。
- **不模拟驱动细节**：不模拟 CUDA 流、kernel、碎片化分配器、Metal 驻留集。分配器只用“开销 + 系数”两参数近似。
- **不做数据中心规模**：与“本地、小规模推理优先”的范围约定一致，目标是 1–8 台机器、每台 1–8 个设备，不做数千卡调度仿真。
- **不进入生产默认路径**：必须显式开启；开启时所有状态输出标记 `simulated`（见 §11）。包是公开的、实验性、不承诺稳定（§12.1 决策 1）；目前只用于 Infer 自身，TB 与面向用户的“目标硬件预演”暂缓（决策 8）。

## 3. 总体结构

```mermaid
flowchart TB
  SC[场景 Scenario<br/>YAML / Go API / 内置 profile] --> SIM[vdevice.Sim<br/>设备状态权威 · 时钟 · 故障调度 · 轨迹]
  SIM -->|DeviceProvider<br/>今天: gpus/probe 钩子<br/>multi-gpu 后: Topology| MGR[runtime.Manager<br/>规划 · 驱逐 · 副本 · 冷启动]
  SIM -->|memory.Probe| PR[内存压力控制器]
  SIM -->|backend=sim| ENG[模拟引擎 backend.Engine<br/>Decode / NewState / Account]
  MGR --> ENG
  ENG -->|真实| LEDGER[memory 设备账本]
  ENG -->|真实| SCHED[scheduler 准入 / Batcher]
  ENG -->|真实| CACHE[cache 会话池 / 前缀]
  ENG -.隔离模式.-> W[isolate worker 子进程<br/>运行同一模拟引擎]
  SIM -->|setup.Host 覆盖| SETUP[setup.Plan / DeviceFit]
  SIM --> TR[事件轨迹 JSONL<br/>黄金文件 · 报告]
```

真实运行的部分：Manager、规划器（`choosePlacement`/将来的 Plan）、设备账本、HostBudget、内存压力状态机、准入、Batcher、会话池与前缀缓存、模板与分词（见 §6.3）、HTTP 服务、隔离 worker 的帧协议与看门狗。

被替换的只有四个接缝：**设备枚举**、**主机内存读数**、**引擎执行**、**时间**。

## 4. 接入点

### 4.1 设备提供者（放置与 Fit）

**今天的接缝 [已核]**：`Manager` 有可替换字段 `devices func(lib string) ([]llamacpp.Device, error)` 和隔离模式下的 `probe func(lib, iso)`（[manager.go](../internal/runtime/manager.go)），`place` 只消费 `Device{Name, Backend, FreeBytes, TotalBytes}`（[placement.go](../internal/runtime/placement.go)）。V0 已填这个钩子：`internal/vdevice.LlamaDevices(sim, node)` 返回该节点当前存活的非 CPU 设备（引擎名、后端、描述），`FreeBytes = Memory − Reserved − 已分配 − 外部占用`（统一内存/集显再与主机可用取小）。不改运行时接口，`placement_test.go` 的 `fakeGPUs` 已由它替代。

**提供者与纪元（V3 已实现）**：[internal/placement/topology.go](../internal/placement/topology.go) 定义了 §3.7 形状的 `Topology{Epoch, Nodes, Devices, Links}`（设备为 `NodeDevice` = 规划器 `Device` + 节点 + 提供者）与 `Provider{Name, Topology(ctx), Epoch}`；`Epoch()` 代替草案里的 `Watch`，因为 Manager 只需在租用与释放时廉价地比较纪元，不需要常驻的通知 goroutine。`internal/vdevice.Provider(sim)` 是第一个实现（`Name()` 为 `vdevice`）。原生的 `ggml`/`host` 提供者属于 multi-gpu P0b，不在本文范围；在它们落地前 `Manager.provider` 为 nil，真实实例不绑定纪元，行为不变。

**Manager 响应纪元**：加载自动或显式放置的实例时，Manager 记下提供者（`VDevice` 实例用其 `Sim`，其他实例用 `Manager.provider`）、加载前的纪元与放置用到的设备名（`binding`）。纪元变化且放置里有设备已不在拓扑中，即为**失效**：
- 下一次租用时如果没有别的租约，先卸载失效实例（`retire`，归还账本与幸存设备上的占用），再按现存设备重新规划加载；
- 正在被使用的实例保留租约，在途请求按设备错误自然失败；最后一个租约释放时立即卸载，不等下一个请求；
- 只有纪元变化而放置未受影响（例如别的卡丢失或恢复）时不动；
- `ManagedStatus.StaleUnloads` 计数，日志 `model_placement_stale`。
这对应 multi-gpu §3.5 的“失效 → 卸载 → 重新规划 → 重新加载”，此前没有任何硬件能稳定触发它。

本地真实提供者从 llama.cpp/MLX 枚举设备、按类型推断链路；vdevice 从场景构造节点、设备和**显式链路**（带宽、延迟、`Source: "simulated"`）。设备 ID 遵循 §3.1 的 `节点/提供者/稳定标识`，即 `<node>/vdevice/<stable>`：`stable` 取场景里的 `stable`（有 PCI 总线号的硬件用总线号，同时填入 `PhysicalID`），没有时用小写的引擎名；单节点默认节点 ID 为 `local`；每个节点的 CPU 设备是 `<node>/vdevice/cpu`。`Kind` 报告被模拟硬件的类型（`gpu`/`unified`/…），**是否模拟由 `Provider` 字段表达**，因此 §3.7 草案中的 `virtual` 类型不需要（§12.1 决策 3）。设备丢失、链路变化让纪元递增，Manager 走 multi-gpu §3.5 的“失效 → 卸载 → 重新规划 → 重新加载”路径——这条路径今天没有任何真实硬件能稳定触发，vdevice 是它唯一可重复的测试来源。

### 4.2 主机内存

`memory.Probe` 接口只有 `Read() (Reading, error)` **[已核]**（[pressure.go](../internal/memory/pressure.go)），`configureMemoryPressure` 接受注入的 probe **[已核]**。V0 提供 `internal/vdevice.Probe(sim, node)`：可用内存 = 节点 RAM − `ramReserved` − CPU 设备上的分配（部分卸载、专家下放、全 CPU 实例、KV 主机卸载由调用方按此记账） − 统一内存/集显上的分配 − `host-pressure` 故障注入的外部占用。PSI 暂不报告；按“可用比例低于阈值的持续时间”合成 PSI 留到 V2。统一内存设备（Mac）的显存与主机内存是**同一池**，两边读数一起变化。

### 4.3 模拟引擎（V1 已实现）

只测放置与账本时不需要引擎（V0 的假 endpoint 写法，占用由 `Sim` 计算）。要测准入、TTFT、超时、取消、会话与前缀复用时，用**真正走 `backend.Engine` 的模拟引擎** [internal/backend/sim](../internal/backend/sim/engine.go)：

- **开启方式**：`CPUOptions.VDevice = "<profile|scenario 文件|RegisterVDevice 的名字>"`，CLI `-vdevice`，InferenceService `spec.runtime.vdevice`。模拟实例**扮演 llama.cpp**：`backendName()` 视为 `llama`，因此自动放置、设备账本、会话、前缀缓存、KV 卸载与 llama 的配置校验全部照常生效；`Status.Backend` 报告 `sim`，作为模拟标记。不加载任何原生库（`-lib` 被忽略）。同一进程里引用同一场景的模型共享一个 `Sim`（`internal/vdevice.Shared`），宿主也可以用 `infer.RegisterVDevice(name, sim)` 先登记自己的 `Sim` 以便注入故障、读取轨迹。
- **模型形状**：V1 读取真实 GGUF 的头部（分词器、模板、KV 几何、量化标签），不读权重；权重字节取文件大小，参数量按量化位宽估算（§6.3）。纯参数化形状留到后续。
- `backend.Engine` 字段 **[已核字段]**：
  - `Chat`：模板与分词照常；`Decode` 先按 §6.3 计算未命中部分的预填充，再逐 token 计算解码，每一步通过 `Sim.Occupy` 在放置涉及的所有设备上排队，等待时间尊重 `ctx` 取消。共享同一设备的实例（包括其他模型）因此互相排队，与真实硬件一致。
  - `NewState`：模拟 KV，记录已求值的 token；`Match` 返回最长公共前缀，**前缀与会话命中真实缩短预填充**（至少重算最后一个 token）。实现 `cache.Offloader`：卸载载荷与真实 KV 一样大（token 数 × 每 token KV 字节），所以主机/磁盘卸载预算的行为与硬件一致。
  - `Account`：配置了 设备账本时，加载按权重份额 `ReserveDevices`，每个活动序列 `Contexts(1)`，与 llama 路径一致。
  - 真实占用：加载时按放置份额（权重、KV、工作区，与规划器同一估算）向 `Sim.Alloc` 申请，经各设备分配器放大或缩小；部分卸载与纯 CPU 的层权重占用主机内存（CPU 设备）。分配失败（真实不足或注入的 OOM）使加载以 `ErrBackend` 失败并完整回滚。
  - `Memory []DeviceMemory`：加载前后从 `Sim` 读空闲量，`placement` 报告 `estimated_mib` 与 `measured_mib` 的差。
- **加载时间**：文件字节 ÷ 节点 `disk`（缺省 2 GB/s）+ 每设备 100 ms 初始化，乘场景 `timeScale`。
- **输出**：确定性的填充文本，起点由提示 token 哈希决定（并发下仍确定），跳过停止 token；默认生成到 `max_tokens`（`finish_reason=length`）。场景写了 `output: {min, max}` 时，每个回答的长度由 `(seed, 提示哈希)` 在区间内确定地选出，提前结束（`end_turn`/`stop`），像模型自己发出了结束符（V2）。
- **合批（V2）**：`batch: true` 时并发序列的步合并为一步，按 §6.3 的批公式计时：每段权重每步只读一次，加上各解码序列的 KV，算力按 token 求和。实现是“领队”式：最先到达的序列等待 `gather`（50 µs）收集同时到达的其他序列，执行这一步并唤醒它们，不留后台 goroutine；synctest 下所有可运行序列都会在 `gather` 内加入，因此批的组成确定。预填充也作为一个 lane 参与合批（不做分块）。不开合批时各序列轮流占用设备（V1 行为）。
- **限制**：mmproj、LoRA 与 embedding-only 模型被拒绝。设备在运行中丢失时，请求以 `ErrBackend` 失败；实例本身仍保持加载，直到 Manager 支持纪元失效（V3）。

### 4.4 隔离 worker（V2 已实现）

[故障隔离](isolation.md)让每个 llama 副本跑在子进程里 **[已核]**。`VDevice` 与 `Isolation` 可以同时开启：模拟引擎在 worker 里运行，`worker-crash` 是**真实的进程退出**（退出码 3，`sim.CrashExitCode`），`worker-hang` 在 worker 里忽略取消、真的卡住，看门狗、退避重启、在途请求失败与 gob 线协议全部真实覆盖。

- **状态权威只有一个**：宿主在 `loadIsolated` 里用与进程内相同的 `simConfig` 算出放置份额，`sim.Charge` 向宿主的 `Sim` 申请，实例关闭时归还；worker 以 `Accounted` 运行，不再分配，只建自己的 `Sim` 副本计时（`internal/vdevice.OpenWorker`）。因此跨 worker 的设备排队（`Occupy`）不共享，每个 worker 的时间线是独立的 **[已知简化]**。设备与主机故障（`device-lost`、`external-alloc`、`host-pressure`）作用于宿主的 `Sim`（放置与记账）；worker 副本里的同一条定时故障相对 worker 自己的启动时间，只影响它的计时（`throttle`、`slow-link`、丢卡后的步失败）。隔离场景里要让计时故障可预期，用 `afterSteps` 触发。
- **场景引用要能跨进程**：worker 收到 `internal/vdevice.Portable` 的结果（场景文件的绝对路径或内置 profile 名）；`RegisterVDevice` 的名字只存在于宿主进程，与隔离同时使用时报错。
- **按生命周期计数**：`workerLoad.Life` 记录 worker 的第几次启动；`worker-crash`/`worker-hang` 只在前 `count` 次生命中生效，每次生命最多触发一次，所以重启后的 worker 会恢复，而不是无限崩溃。worker 的定时故障相对它自己的启动时间。
- 测试：`internal/runtime/vdevice_isolation_test.go`（需要 `TINGLY_QWEN` 指向任意 GGUF，只读头部，不需要 llama.cpp 库）。

### 4.5 `setup.Host` 覆盖

`setup.Host` 今天只有 `GOOS/GOARCH/Profile/TotalRAM/AvailableRAM/RAMKnown`，`DetectHost` 的 Profile 固定为 `cpu` **[已核]**。multi-gpu §3.7 计划给 `Host` 加 `Topology`、给 `ModelPlan` 加 `DeviceFit`。#187 已落地 `Host.Devices` 与 `ModelPlan.Device`，V0 因此直接提供了转换函数 `setup.HostFromVDevice(sim, node)`（放在 `setup` 而不是 `vdevice`：公开 `vdevice` 不能导入 `setup`，否则运行时接入 sim 后会形成导入环）。Profile 取首个加速器的后端（CUDA→cuda、Vulkan→amd、Metal→metal，否则 cpu），设备 ID 用规划器的 `后端/稳定标识` 形式，`Description` 标为 `vdevice`：

```go
sim := vdevice.MustNew(vdevice.MustProfile("2x-rtx4090-pcie4"))
h, _ := setup.HostFromVDevice(sim, "")                 // GOOS/GOARCH/Profile=cuda/RAM/Devices
plan, _ := setup.PlanFromCatalog(ctx, cat, "qwen3-8b", h) // plan.Device / plan.Fit 用虚拟硬件计算
```

这使 `setup.Plan` 的设备适配可以在 Infer 的测试里对着任意虚拟机器验证，而不需要下载任何运行库。原计划给 TB 模型卡预演用的部分暂缓（§10、决策 8）；函数保留，作为 Infer 内的测试工具。

V3 的表驱动测试：`setup/vdevice_test.go` 的 `TestDeviceFitOnProfiles` 对每个内置 profile × 目录里每个模型跑 `PlanFromCatalog`，结果写成 [setup/testdata/vdevice-fit.txt](../setup/testdata/vdevice-fit.txt)；`internal/placement` 的 `TestPlanSweepOnProfiles` 对每个 profile 的每个节点扫 1–512 GiB 的稠密模型，写成 [vdevice-sweep.txt](../internal/placement/testdata/vdevice-sweep.txt)。两者都检查“模型变大档位不会变好”，并以黄金文件比较（`TINGLY_UPDATE_GOLDEN=1` 重写），规划器改动会以可读的差异出现在所有虚拟机器上。目录里的模型都在 8B 以内，所以档位的变化主要靠扫描表覆盖。

**CLI（V3）**：`tingly-infer plan -vdevice <profile|file>` 用模拟机器的设备做计划（报告附“devices are simulated”假设）；RAM 指引与主机内存检查用模拟主机的内存（`summary.host_mib` 对 `host_available_mib`，放不下时 `limited_by: host memory`、退出码 1）；没有加速器的 profile（如 `cpu-laptop-16g`）按纯 CPU 计划，不再假设一张大小未知的理论设备；`tingly-infer vdevice list | show <ref> [-json] | faults <ref> [-until D]` 列出 profile、展示解析后的场景与拓扑、在私有时钟上预演定时故障脚本（计数触发的故障列为“等待负载”）。

## 5. 设备模型

每个设备的参数分为**容量**（决定 Fit）、**速度**（决定 Cost 与时序）和**分配器真相**（决定估算偏差）。

| 字段 | 含义 | 用于 |
|---|---|---|
| `name`、`stable` | 引擎名（`CUDA0`、`MTL0`、`Vulkan1`）与稳定标识（PCI 总线号，缺省为小写引擎名） | 放置、账本键、设备 ID `<node>/vdevice/<stable>` |
| `kind` | `gpu`（缺省）/ `igpu` / `unified` / `accel`；`cpu` 是每个节点的隐式设备 | Fit 档位、统一内存共享 |
| `backend` | `CUDA` / `ROCm` / `Vulkan` / `Metal` / `CPU` | “不混后端”规则、引擎能力 |
| `description` | 显示名，如 `NVIDIA GeForce RTX 4090` | 状态与 UI |
| `memory` | 总容量 | Fit |
| `reserved` | 驱动/显示/系统保留，不可分配 | 让 `free < total` 成为常态 |
| `memBandwidth` | 显存/内存带宽，字节/秒 | 解码时间 |
| `tflops` | 稠密 FP16 峰值（V0 只解析；按精度细分留到 V1） | 预填充时间 |
| `efficiency` | `memory`、`compute` 达成率（0–1），默认 0.7 / 0.5 [推断]（V1） | 从峰值到实际 |
| `allocator` | `factor`（实际/请求，缺省 1）、`overhead`（每次分配的固定开销）；`granularity` 留到 V1 | 估算 vs 实测偏差 |
| `loadBandwidth` | 主机到设备装载速度（缺省取链路带宽）（V1） | 冷启动时间 |

**节点**：`id`、`os/arch`、`ram`、`ramReserved`、`memBandwidth`、`devices`；`disk`（读带宽，影响加载）留到 V1。CPU 总是一个隐式设备（引擎名 `CPU`，ID `<node>/vdevice/cpu`），带宽取主机内存带宽，用来表达部分卸载与专家下放。

**链路**：`a`、`b`（节点 ID，或设备引用：完整 ID、`节点/名称`、`节点/stable`、全场景唯一的名称或 stable）、`kind`（`same-memory`/`nvlink`/`pcie`/`tb-rdma`/`tb-ip`/`ethernet`/`wifi`）、`bandwidth`、`latency`。未声明的节点内链路按[链路量级](../.research/multi-device-modes.md#12-链路量级-推断量级参考)由 `kind` 推断（V1）；节点间链路必须显式声明。

### 5.1 内置 profile（数值为公开规格的量级，**[文档/推断]**，可被场景覆盖）

| profile | 构成 | 对应 multi-gpu 场景 |
|---|---|---|
| `cpu-laptop-16g` | 16 GB RAM，无独显 | 基线 |
| `rtx4060-8g-32g` | 1× RTX 4060 8 GB（~272 GB/s）+ 32 GB DDR5 | S4 单卡 + CPU |
| `2x-rtx4090-pcie4` | 2× RTX 4090 24 GB（~1 TB/s），PCIe 4.0 x16（~25 GB/s 有效） | S1 同构 |
| `rtx3090-rtx4060-pcie` | 3090 24 GB + 4060 8 GB，第二卡 x4 | S1 异构，比例与慢卡在关键路径 |
| `2x-rtx3090-nvlink` | 2× 3090 + NVLink 桥（~50 GB/s 量级） | S1 快链路，张量并行对照 |
| `mac-m2pro-32g` | 单台统一内存 32 GB（~200 GB/s），Metal 可用 21.3 GiB（推荐工作集，2026-12-27 由 24 GiB 修正） | Metal 单机 |
| `mac-m2max-32g` | 用户的 M2 Max，统一内存 32 GB（MLX 报告 `ram_bytes` 34359738368；~400 GB/s），Metal 可用约 2/3（21.3 GiB）；CPU 效率与 `disk`（154 MB/s，即报告 Open 中位时间折算，含 Open 的全部开销）由 `vdevice calibrate` 对仓库内 llama.cpp CPU 基线拟合（V4，§9.4）。原名 `mac-m2max-64g`，内存写错且缺 disk（加载预测 −92%），2026-12-27 改名修正 | 实测校准示例 |
| `4x-mac-studio-tb5` | 4× M3 Ultra 512 GB（~800 GB/s），TB5 环（~10 GB/s，RDMA 级延迟） | S2 Mac 集群 |
| `homelab-mixed` | Linux 1× 4090 + Mac 64 GB + 笔记本，1 GbE / 10 GbE | S3 混合 |

profile 是普通场景文件，以 `embed` 打包在公开包里；用户可以 `extends: 2x-rtx4090-pcie4` 再改个别字段。

## 6. 工作负载代价模型

### 6.1 模型形状

模拟需要的是模型的**形状**，不是权重。两种来源：

1. **仅头部的 GGUF（推荐）**：读取真实 GGUF 的元数据与张量表，得到逐张量字节（区分 `blk.N.*`、`token_embd`、`output`、专家张量 `*_exps`）、层数、KV 头、头维、词表、上下文、chat template 与词表。可以用一个小工具把真实 GGUF 剥成“头 + 稀疏空洞”的文件（几 MB），或直接引用 HF 缓存里已有的文件只读头部。这样 70B、235B-A22B 这种我们跑不动的模型也能有**精确的逐层字节**，同时顺带解决 multi-gpu §6 缺口 5（估算按文件大小均摊）——Demand 应读张量表，vdevice 与真实规划器共用这一读取函数。
2. **参数化形状**：`family/params/activeParams/layers/hidden/ffn/heads/kvHeads/headDim/vocab/experts/expertsUsed/quant`，按常见架构公式算出逐层字节。用于手写极端情况（超长上下文、巨大词表）。

### 6.2 内存：估算 vs 真相

规划器与账本用的是**估算**（今天的 `EstimateCapacity`/`estimateDemand` **[已核]**，将来的 Demand）。vdevice 计算的是**真相**，二者故意来自不同公式，否则测试就是同义反复：

```
真实占用(设备 d, 实例 i) =
    Σ 落在 d 上的张量字节 × allocator.factor
  + contexts × allocator.contextOverhead                 // 每个 llama context 的驱动开销
  + KV：已分配的位置数 × 每位置 KV 字节(按 KVType)      // 可选“按需增长”而非一次性
  + 计算缓冲：f(batchTokens, hidden, vocab, n_ubatch)      // 输出头 logits 缓冲在词表大时显著
  + 向上取整到 allocator.granularity
```

- `allocator.factor < 1` 重现今天 `fakeGPUs` 的“驱动比估算少用 10%”；`> 1` 制造“估算偏低 → 加载 OOM”，用来验证 10% 余量、`ErrNoPlacement`/`ErrBusy` 驱逐、`measured_mib` 校准。
- KV 可选“预分配”（llama 今天的行为）或“按需增长”（用于测试解码中途 OOM）。
- 统一内存设备上，真实占用同时计入主机可用内存。

### 6.3 时序：roofline

记一个实例的放置为若干**段**（layer 切分的每个设备、CPU 尾部各是一段；tensor 切分是一个并行组）。对一段 s，记 `W_s` 为该段每步要读的权重字节（MoE 只计激活专家），`F_s` 为每 token 的 FLOP（≈ 2 × 段内激活参数），`B_s`、`C_s` 为设备带宽和算力乘效率。

- **解码一步（批大小 b，各序列当前长度 L_j）**：
  `t_s = max( (W_s + Σ_j KV_s(L_j)) / B_s ,  b·F_s / C_s )`
  - layer 切分：`t = Σ_s t_s + (段数−1) × (b·hidden·act_bytes / link_bw + link_lat)`
  - tensor 切分：`t = max_s t_s + 层数 × 2 × (copies × (b·act_bytes / link_bw + link_lat) + sync_overhead)`；row 每层 4 次归约（row 只在 SYCL 设备上生效，运行时对 CUDA 等后端先回退 layer 并记录原因）。`copies`/`sync_overhead` 按链路种类取 **[推断]**：PCIe（含未列出的设备对）上消费级卡没有 P2P，每次归约经主机内存中转两次并同步流，取 2 次、30 µs；NVLink 与同一内存点对点，取 1 次、4 µs。结果：7B 级单流解码 tensor 相对 layer 在 PCIe 上约 1.1×，在 NVLink 上约 1.8×；32B 级 PCIe 约 1.4×，NVLink 约 1.9×（`TestTensorSplitCost`），与 `ChooseSplit`“PCIe 上用 layer”一致。修正前每次归约只算一次 10 µs 拷贝，PCIe 与 NVLink 都是 1.7–1.9×（multi-gpu-results §4.2）。
  - 这直接产生“低并发时多卡反而更慢”“慢卡/慢链路在关键路径”这类行为。
- **预填充一块（n 个 token，起始位置 p）**：`t_s = max( W_s / B_s , (n·F_s + attn(n, p)) / C_s )`，`attn` 按层数 × 头 × 头维 × n × (p + n/2) 计算二次项；分块大小遵循真实的 `BatchTokens`。
- **加载**：`Σ 段字节 / min(disk, loadBandwidth) + 每设备初始化常数`；冷启动、驱逐后重载的耗时因此与模型大小成正比，`keepAlive` 与 `maxLoaded` 的取舍可以被测出来。
- **抖动**：每步乘以 `1 + ε`，`ε` 由 `(seed, 设备, 步序号)` 哈希得到，默认关闭；开启时仍是确定的。
- **故障修正**：降频乘 `compute/memory` 系数，慢链路改 `link_bw/lat`（§7）。V2 实现：每一步开始时引擎向 `Sim.Speed`/`Sim.LinkSpeed` 取当前系数，按段缩放带宽与算力、按段间链路缩放带宽并加延迟，所以故障在运行中途生效。

MoE（头部有 `expert_count` 与 `expert_used_count`、张量表里有 `*_exps`）：一个 token 只读、只算路由到的那份专家，`route = expert_used_count / expert_count`；一步 T 个 token 读到的专家比例按独立路由取 `1 − (1 − route)^T`，所以解码只读约 route 份，长预填充几乎读全部。专家档（CPU experts）把被选块的专家移到主机，CPU 每步读它们被触及的那份、算路由到的那份（取两者较大），与设备段串行。修正前专家按稠密整读，Qwen3-30B-A3B 在 4090 上只有 ~37 tok/s，专家档相对部分卸载的优势消失（multi-gpu-results §4.1）；`TestMoEReadsRoutedExperts` 覆盖。

V1 实现在 [cost.go](../internal/backend/sim/cost.go)：参数量 = 文件字节 × 8 ÷ 量化位宽（Q8≈8.5、Q4≈4.5 …），隐藏维按 KV 头 × 头维 × 4（假设 GQA 为 4）估计 **[推断]**；未声明带宽/算力的设备用 GPU 500 GB/s、50 TFLOPS，CPU 50 GB/s、1 TFLOPS，链路缺省 PCIe 25 GB/s、10 µs。

与 multi-gpu Cost 的关系：Cost 是**规划器的估计**，§6.3 是**模拟世界的物理**。两者可以共享同一套纯函数（输入段与链路，输出时间），但参数来源不同：规划器用保守常数或校准值，vdevice 用场景里的“真实”效率与抖动。真机测量（evalperf、`/healthz` placement）可以反过来拟合 profile 的 `efficiency`，见 §9.4。

### 6.4 token 内容

模拟引擎需要输出“看起来像文本”的 token，并尊重 `max_tokens`、停止串、`finish_reason`、工具调用：

- 默认：由提示哈希决定起点的确定性填充文本；长度由场景的 `output: {min, max}` 区间决定（V2，均匀、由 `(seed, 提示哈希)` 确定），没写时生成到上限返回 `length`，否则 `stop`。对数正态等分布未实现。用提示哈希而非到达顺序，保证并发下仍确定。
- 可插拔 `Responder` 接口：测试可给出固定回复、工具调用回复，或脚本化回复（接入 TB vmodel 的设想随 TB 用法暂缓，决策 8）。
- 分词与模板：有 GGUF 头时用公开 `tokenizer` 包和内嵌模板，token 计数真实；纯参数化形状时用内置的字节级分词器与 ChatML 模板。

## 7. 故障注入与脚本化场景

故障是场景里的一条规则：**触发条件 + 动作 + 持续时间**。场景里写了未支持的动作或动作不接受的字段（例如给 `device-lost` 写 `factor`）会被校验拒绝，而不是静默忽略。

| 动作（YAML `kind`） | 字段 | 效果 | 覆盖的逻辑 | 阶段 |
|---|---|---|---|---|
| `device-lost` | `device`, `for` | 设备从枚举中消失，其上分配作废，纪元 +1；其上实例的下一步返回设备错误 | 实例失败、重新规划、副本兜底 | V0 |
| `device-return` | `device` | 设备空着回来，纪元 +1 | 重新纳入放置 | V0 |
| `oom` | `device`, `phase: load\|context\|decode`, `count`, `model`（非 load） | load：该设备接下来 `count` 次分配失败；context：在该设备上运行的实例下一次申请序列上下文失败；decode：下一步失败 | 加载回滚、账本归还、请求失败而实例继续服务 | V0（load）、V2 |
| `external-alloc` | `device`, `bytes`, `for` | 外部进程占用显存（账本不知道） | `min(free, ledger)`、估算失效 | V0 |
| `host-pressure` | `node`, `bytes`, `for` | 外部进程占用主机内存；`MemoryPressurePolicy.VDevice` 让压力控制器读模拟主机 | 压力状态机、驱逐保护等级 | V0、V2 |
| `throttle` | `device`（可为 CPU）, `factor`, `for` | 设备以 `factor` 倍速度运行（可叠加） | 慢设备在关键路径 | V2 |
| `slow-link` | `device` 或 `node`, `peer`, `factor`, `latency`, `for` | 链路带宽乘 `factor`、延迟加 `latency` | 多卡时序、超时 | V2 |
| `slow-load` | `model`, `factor`, `count` | 接下来 `count` 次加载耗时乘 `factor` | 加载超时、并发冷启动 | V2 |
| `hang-load` | `model`, `for`, `count` | 加载卡住 `for`（缺省一天）后失败；隔离时 `LoadTimeout` 先触发 | 加载看门狗 | V2 |
| `worker-crash` | `model`, `phase: load\|decode`, `count` | 隔离 worker 进程退出；进程内则该次调用以 `sim.ErrCrashed` 失败 | 看门狗、退避重启、在途请求失败 | V2 |
| `worker-hang` | `model`, `phase`, `for`, `count` | 引擎停止响应：隔离时忽略取消（看门狗杀进程），进程内可被取消 | 看门狗超时 | V2 |
| `node-leave` / `node-join` | `node`, `for`（leave） | 节点连同全部设备（含 CPU）离开，分配作废、主机读数报错（`ErrNodeGone`），纪元 +1；`for` 到期或 `node-join` 时空着回来 | 成员、纪元、跨节点实例失效 | V4 |
| `partition` | `node`, `peer`, `for` | 两个节点互不可达：拓扑隐藏两侧之间的链路，跨两侧的 `Occupy` 以 `ErrUnreachable` 失败，纪元 +1 | 分区下的流水线失败与重新规划 | V4 |

**引擎故障**（`slow-load`、`hang-load`、`worker-crash`、`worker-hang`、context/decode 阶段的 `oom`）由触发条件**武装**，等引擎到达对应时刻才**触发**：引擎在加载、申请上下文、每一步（预填充或一个 token）时调用 `Sim.Engine(model, devices, phase)`，取回 `EngineAction` 并消耗匹配的故障。`model` 匹配实例的模型 ID（分配标签），oom 还要求实例运行在该设备上。轨迹里武装记为故障名，触发记为 `<kind>-fired`。

**触发条件**：`at: 30s`（模拟时间）、`afterAllocs: N`（分配尝试计数，可限定设备）、`afterSteps: N`（V2：引擎步数，一步是一个序列的预填充或它的一个 token，合批的一步有几个序列就计几步；指定 `model` 时只数该模型的步；本步计入，武装的故障从下一步起生效），三者恰好一个。`for: 10s` 给出持续时间，到期自动撤销（`device-lost` 到期即 `device-return`）。`when`（状态边沿）与 `probability`（种子决定）未实现：步数触发已能把故障放到请求序列里的确定位置。故障在 Sim 下次被调用时惰性生效，轨迹记录其计划时间，因此不需要后台 goroutine，synctest 下结果逐行一致。

**运行时注入**：除了场景脚本，测试可调用 `sim.Inject(fault)` 在任意时刻注入；经 HTTP 调试端点注入的设想随 TB 用法暂缓（§10、决策 8）。

**断言（可选）**：场景文件可带 `expect` 段，供 `vdevice run` 和 limit/soak 的场景执行器检查，例如：

```yaml
expect:
  - placement: {model: large, devices: [CUDA0, CUDA1]}
  - evicted: {model: small, before: large.ready}
  - noErrors: {except: [device_lost]}
  - p95TTFT: {model: qwen, below: 800ms}
```

Go 测试直接对 `sim.Trace()` 和 Manager 状态写断言，不需要这一段。

## 8. 确定性与时钟

- **一个时钟抽象，两种模式**：`virtual` 与 `scaled`。模拟引擎、故障调度器、加载延时统一调用时钟的 `Sleep/After/Now`。
  - `virtual`：直接使用标准库 `time`，配合 `testing/synctest`（Go 1.25 起稳定，本仓库 `control_test.go` 已在用 **[已核]**）。气泡内所有 goroutine 阻塞时虚拟时间瞬间推进，一个“跑 10 分钟”的驱逐场景几毫秒完成，且调度顺序确定。
  - `scaled`：真实时间乘一个系数（如 `0.01` 即 100 倍速），用于跨进程（隔离 worker、`script/limit` 起的真实服务）——这些场景有真实管道/套接字 I/O，不能放进 synctest 气泡。
- **确定性的来源**：种子派生的伪随机（按 `(seed, 设备, 实例, 步序号)` 或提示哈希，不按 goroutine 到达顺序取随机数）；设备枚举按 ID 排序；故障按“时间，再规则序号”排序；轨迹事件带模拟时间与单调序号。
- **轨迹**：`sim.Trace()` 返回事件序列，`sim.WriteTrace` 写 JSONL。V0 的事件：`alloc`、`alloc-failed`（OOM 或设备丢失）、`free`、各故障类型及其 `-end` 撤销，每条带序号、模拟时间、纪元、设备 ID、标签、字节与之后的空闲量；V1 增加 `load/step{kind,lanes,tokens,dur}`。synctest 下同一场景两次运行逐行一致，可作黄金文件；scaled 模式只保证事件集合与顺序约束，不保证时间戳逐值一致。
- **synctest 的边界**：气泡内不能有真实网络或子进程；隔离 worker 场景只能 scaled；`net/http` 端到端可用 `httptest` + 内存管道放进气泡，具体可行性实现时核对 **[推断]**。

## 9. 使用方式

### 9.1 单元与集成测试（Go）

V0 的实际写法（节选自 [vdevice_test.go](../internal/runtime/vdevice_test.go)）：

```go
sc, _ := vdevice.Load([]byte(`
extends: 2x-rtx4090-pcie4
faults:
  - {kind: device-lost, device: CUDA1, at: 10m}
`))
synctest.Test(t, func(t *testing.T) {
    gpus := newSimDevices(t, sc) // Manager.devices = internal/vdevice.LlamaDevices(sim, "")
    m := placementManager(t, gpus, sizes, configs...) // 假 llama 加载向 Sim 分配估算值
    a, b := use("a"), use("b")       // 一卡一个
    big := use("big")                // a、b 被占用无可驱逐：降级为两卡部分卸载（Level offload）
    time.Sleep(time.Minute); m.release(a); m.release(b); m.release(big)
    time.Sleep(10 * time.Minute)     // CUDA1 丢失，纪元 1
    use("c")                         // 只剩 CUDA0：驱逐空闲的 b、big 后单卡放下
    gpus.sim.WriteTrace(&trace)      // 两次运行逐行一致，并与黄金文件比较
})
```

这个测试同时暴露了一个现状缺口：CUDA1 丢失后，原先在它上面的 `a` 仍显示为已加载（空闲），因为 Manager 还不响应拓扑纪元（multi-gpu §3.5）；测试把这一点写成断言，等 Manager 支持纪元失效时随之更新。

压力路径：`m.configureMemoryPressure(policy, internal/vdevice.Probe(sim, ""), false)`，再 `sim.Inject(host-pressure)` 后 `tick`，空闲模型按 LRU 卸载、常驻模型保留。`placement_test.go` 的 `fakeGPUs` 已由 Sim 替代，原断言不变；`memory_pressure_test.go` 中依赖逐次读数队列的测试保留原替身（它们测的是控制器对读数序列的反应，与硬件无关）。测试助手暂时放在 `runtime` 包的测试文件里，V1 接入模拟引擎时再视需要抽成 `vdevtest`。

### 9.2 `script/limit` 与 `script/soak`

- **V1 已实现** `--vdevice <profile|scenario.yaml>`：worker 以 `-lib none -vdevice …` 启动，并行大于 1 的场景在 YAML 中加 `batch: true`（与 llama GPU 的规则一致，V2 起有合批收益）；报告的 engine 为 `sim:<profile>`。
- **V2**：memory 场景在 `--vdevice` 下把主机卸载预算从 8 MiB 降到 2 MiB：llama 式载荷只按已用 token 计（每会话约 1–3 MiB），8 MiB 是按 GoInfer 更大的快照调的，放得下所有被卸载的会话而不溢出；2 MiB 约放一个会话，驱逐就会溢出到磁盘。新增三个只在 vdevice 下运行的故障场景（`--vdevice` 时进入默认集合）：`oom-recovery`（decode 阶段 OOM 只让一个请求失败）、`worker-crash`（`isolation: worker`，真实进程退出、一次重启、之后恢复）、`slow-device`（降到 25% 速度后请求至少慢 2.5 倍且无错误）。每个场景写出 `<scenario>/vdevice.yaml`（所选场景 + 故障），8 个串行请求，用 `afterSteps` 把故障放在第 3 个请求（预热 2 步，每请求 `max_tokens+1` 步）。实测（2026-12-26，真实 Qwen2.5-0.5B Q8_0 的 GGUF 头）：`2x-rtx4090-pcie4` 上 9/9 通过（memory：offloads=8 restores=4 spills=6；slow-device 72.8 ms → 273.5 ms，×3.76）；`cpu-laptop-16g` 上 memory 与三个故障场景通过。
- 后续（V3）：`device-lost`（需要 Manager 响应纪元）、`multi-model`、`pressure-evict`。
- **V3**：`device-lost` 场景（首个节点的所有加速器在第 3 个请求中丢失，之后的请求由 Manager 卸载失效放置后在 CPU 上服务；检查只失败一个请求、最后一个成功、`stale_unloads ≥ 1`；纯 CPU 场景跳过）。实测 `rtx3090-rtx4060-pcie` 通过。
- **soak（V3）**：`script/soak -vdevice <ref> [-fault-every D]`，worker 以 `-lib none -vdevice` 运行，并行时加 `batch: true`；`-fault-every` 生成故障脚本：每个周期轮流丢失首个节点的一个加速器、持续半个周期，所以无论模型在哪张卡上都会被打到并迁到已恢复的卡。原有的泄漏检查（goroutine、fd、会话、卸载文件、错误率）因此也覆盖了“失效卸载 → 重新放置”。
- 报告带 `simulated: true` 与场景摘要。

### 9.3 evalperf

- **V4**：`tingly-infer vdevice predict <ref> -model m.gguf [-devices CUDA0,CUDA1|node/NAME,…|all|cpu] [-split-mode layer|row|tensor] [-split 3,1] [-offload-layers N] [-cpu-experts -1|N] [-kv-placement host] [-context N] [-prompt N] [-tokens N]` 只读 GGUF 头（不需要分词器、不哈希权重，稀疏的“仅头部”大模型文件也能用），按服务时同一套估算（`runtime.SimConfig`：每卡份额含权重、KV、workspace，主机字节、专家与主机 KV）检查显存与主机内存是否放得下（放不下时打印 `fit NO` 与缺口，时序照常给出并注明“假设已加载”），并不加载、不分配地计算一次请求的加载时间、TTFT、解码速度与总时长（`sim.Predict`，当前生效的故障计入），用来快速比较放置、切分方式与机器，例如 `4x-mac-studio-tb5` 上 1/2/4 台 Mac 的层流水线（单请求只多出每 token 一次 TB 跳转，不会更快），或 NVLink 3090 上 layer/tensor（row 只在 SYCL 设备上生效，CUDA 上请求会回退 layer 并在输出中注明）。
- **V3 已实现** `tingly-infer eval-perf -vdevice <ref>`：引擎为 `sim`（`Fingerprint.Engine = "sim"`、`EngineVersion = "vdevice:<场景>"`、`config.simulated = true`），子进程（冷启动探测）同样在模拟硬件上运行，并行时开合批。得到的是“如果在这台机器上”的**预测表**（TTFT、tok/s、加载时间），用于比较放置与硬件，不是性能结论。
- `-compare` 拒绝真/模拟混比（一方引擎是 `sim` 另一方不是时直接报错，在测量之前）。

### 9.4 校准

**V4 已实现**。输入是公开类型 `vdevice.Calibration`（YAML/JSON：基础场景、节点、设备或 `CPU`、GGUF、来源、测量列表；测量种类 `decode`（某上下文位置的 tok/s）、`ttft`（某长度提示的首 token 毫秒数）、`load`（加载毫秒数））；`tingly-infer vdevice calibrate -from <eval-perf 报告> -scenario <base> -model <gguf>` 把报告转换成同样的测量（解码中位数在平均位置、每个 TTFT 档、冷启动的加载时间；设备缺省为 CPU，GPU 运行用 `-device CUDA0` 等指明，因为报告只有 GPU 的商品名，也不记录是否在 GPU 上跑；拒绝模拟报告），也可以 `-measurements cal.yaml` 直接给出用别的工具测到的数字。

拟合（[calibrate.go](../internal/backend/sim/calibrate.go)，各项取中位数）：
- 解码按带宽受限：`内存效率 = (权重 + 该位置的 KV) / (峰值带宽 × 每 token 时间)`；
- TTFT 减去拟合后的首 token 即预填充，比读一遍权重更久时按算力受限：`算力效率 = 预填充 FLOPs / (峰值算力 × 时间)`；少于 64 token 的提示由开销主导，跳过；
- 加载时间减去每设备初始化给出磁盘速度（它包含 Open 做的一切，不只是读文件，所以只作参考）；
- 超过 1 的效率被截到 1，并提示“profile 的峰值偏低”。

输出是派生场景（`<base>-calibrated`：设备的 `efficiency`，CPU 时为节点的新字段 `cpuEfficiency`，以及 `disk`），并打印每个测量在拟合前后的模型误差。第一次真实校准（2026-12-26，见 HISTORY）用仓库里的 `eval/perf/qwen2.5-0.5b.apple-m2-max-llama-b13368-8t.json`（llama.cpp b13368 在 M2 Max 的 CPU 上）拟合新的内置 profile `mac-m2max-32g` 的 CPU：内存效率 0.237、算力效率 0.552（CPU 峰值按 4 TFLOPS **[推断]**；按缺省 1 TFLOPS 时拟合出 221%，工具因此提示峰值偏低）；拟合后解码 0%、TTFT（130）0%、TTFT（1024）−11%、TTFT（21）−18% 的误差。GPU 与多卡的校准等用户在 CUDA/Metal 上跑出 eval-perf 报告后用同一命令完成。

## 10. TB 如何使用（暂缓，目前不计划）

> **2026-12-26 用户决定**：vdevice 暂时只服务 Infer，不扩展到 TB；TB 侧保持 v0.2.0，不做改动。本节保留原设想作为记录，**不排期**。已存在的 `setup.HostFromVDevice` 与 `infer.RegisterVDevice` 保留，用途限于 Infer 自己的测试（安装前设备适配、宿主登记自己的 `Sim` 注入故障）；不承诺 TB 使用，也不为 TB 扩展它们。

原设想：TB 原生嵌入 Infer（`Runtime.Chat`），可以在**没有 GPU 的开发机和 CI** 上：

- **模型卡与安装对话框**：用 `setup.HostFromVDevice(sim, node)`（V0 已提供）作为 `setup.Host`，对同一目录分别渲染 `cpu-laptop-16g`、`rtx4060-8g-32g`、`2x-rtx4090-pcie4`、`4x-mac-studio-tb5` 下的卡片状态（可运行 / 较慢 / 需要多台设备 / 内存不足）和对话框文案（multi-gpu §5）。配合现有 `ui-preview` 截图做视觉回归。
- **聊天与加载体验**：TB 配置（或环境变量，例如 `TINGLY_INFER_VDEVICE=2x-rtx4090-pcie4`，名称待定）让 infer 扩展以 `backend: sim` 运行；流式速度、冷启动进度、排队与 429 都有真实时序，前端不必区分。
- **故障演示与 e2e**：模拟模式下注册一个调试端点（例如 `/api/v1/infer/debug/vdevice/faults`，仅模拟模式存在）注入设备丢失、OOM、worker 崩溃，验证 UI 的错误态、重新加载与提示。
- **安装**：模拟模式下 `setup.Ensure` 不下载运行库（运行时解析为 `sim`），模型文件用头部 GGUF 或纯形状——“虚拟安装”的具体语义是开放问题（§13）。
- **与 vmodel 组合**：vmodel 测网关路由与协议，vdevice 测 infer 扩展；需要时 vdevice 的 `Responder` 可以接 vmodel 脚本，让同一个 e2e 同时有确定的内容和真实的时序。

## 11. 包放置与可见性

遵循[包结构](packages.md)的规则：根部公共包只依赖标准库/小依赖、不引用 `internal/...`；运行时装配留在 `internal/`。

| 包 | 公开？ | 内容 |
|---|---|---|
| `vdevice` | **公开，实验性** | 场景规格：`Scenario/Node/Device/Allocator/Link/Fault`、单位类型 `Bytes/Rate/Duration`、`Load/LoadFile`（严格 YAML/JSON，`extends` 内置 profile）、`Validate`；内置 profile（embed）`Profiles/Profile/MustProfile`；**模拟状态** `Sim`（`New/Alloc/Inject/Topology/Device/Host/Epoch/Trace/WriteTrace`）与快照类型 `Topology/NodeState/DeviceState/LinkState`、`Event`、`OOMError/ErrOutOfMemory/ErrDeviceLost`。只依赖标准库与 `go.yaml.in/yaml/v3`（`TestImportBoundary` 锁定），Infer 的测试可直接用它预演硬件、注入故障与断言轨迹（TB 用法暂缓，决策 8）。 |
| `internal/vdevice` | 内部 | 运行时接缝的适配：`LlamaDevices(sim, node)` 替代 `Manager.devices`/`probe`，`Probe(sim, node)` 实现 `memory.Probe`，`PlacementDevices(sim, node)` 给规划器，`Provider(sim)` 实现 `placement.Provider`（V3）；进程级 `Shared(ref)`/`Register(ref, sim)`，隔离 worker 用 `Portable`/`OpenWorker`（V2）。 |
| `setup` | 公开 | `HostFromVDevice(sim, node)` 把一个模拟节点变成 `setup.Host`，`DeviceSourceVDevice` 标记设备来源。目前用于 Infer 测试；TB 预演用途暂缓（决策 8）。 |
| `internal/backend/sim` | 内部（V1/V2 已实现） | 模拟引擎：`backend.Engine`、`Decode` 时序、模拟 `cache.State`（含 Offloader）、代价模型 `cost.go`（`step` 批公式）、引擎内合批、引擎故障与 `Charge`（隔离宿主记账）。 |
| 根包 `infer` | 公开 | `CPUOptions.VDevice`（别名自运行时）与 `RegisterVDevice(name, sim)`（Go 调用方登记自己的 `Sim`；面向 TB 宿主的用法暂缓，决策 8）。 |
| `cmd`/CLI | — | `-vdevice <profile|file>`，InferenceService `spec.runtime.vdevice`（相对路径按工作目录解析）；`plan -vdevice`、`eval-perf -vdevice`、`tingly-infer vdevice list|show|faults`（V3）；`vdevice predict|calibrate`（V4）。 |

**安全与误用**：模拟必须显式开启；开启后 `/healthz`、`/metrics`、placement、设备 ID（节点名默认 `sim`）都带 `simulated` 标记，调试注入端点只在模拟模式注册。

**拓扑类型的归属**：multi-gpu 草案把 `Device/Link/Topology` 放在根包 `infer`。公开 `vdevice` 不能导入根包（根包导入运行时，运行时导入 `internal/vdevice`，后者导入公开 `vdevice`）。因此 `vdevice` 定义自己的快照类型，字段与 §3.7 一一对应；multi-gpu P0 落地根包类型后，由 `internal/vdevice` 做逐字段转换。若届时改为叶子包 `topology`，`vdevice` 可直接改用它（预发布期允许破坏性变更）。

## 12. 分阶段与决策

### 12.1 决策（2026-12-26）

1. **定位**：包可以对外，但标注为**实验性、不承诺稳定**；godoc 与本文都写明。（用户确认；使用范围见决策 8）
2. **包放置**：采用公开 `vdevice` + `internal/vdevice` + `internal/backend/sim`。对外有用的部分可以公开：模拟状态 `Sim` 本身只依赖标准库，因此放在公开包，Go 调用方不经运行时也能预演与断言；运行时接缝的适配留在内部。（用户确认）
3. **与 multi-gpu §3.6 对齐**：vdevice 是提供者 `vdevice`；设备 ID `<node>/vdevice/<stable>`，单节点为 `local`；`Kind` 报告被模拟的硬件类型，模拟身份由 `Provider` 表达（建议从 §3.7 草案删去 `virtual` 类型）；链路 `Source` 为 `simulated`；设备丢失/恢复推进纪元。
4. **推进**：V0 立即开工，与 multi-gpu P0 并行，只使用现有测试接缝（`Manager.devices/probe/open`、`configureMemoryPressure` 的 probe 参数），不改 `placement.go` 与 `setup` 的现有逻辑（只新增 `setup.HostFromVDevice`），避免与单机放置修复线程（#187，已先合并）冲突。
5. **故障生效方式**：惰性生效（Sim 每次被调用时先应用到期故障），轨迹记录计划时间；不起后台 goroutine，synctest 下天然确定。未支持的故障类型在校验时报错。
6. **模拟引擎扮演 llama.cpp（V1）**：不新增 `backend: sim` 的配置分支，而是 `VDevice` 让实例走 llama 的全部校验与放置，只把 `llamacpp.Load` 换成 `sim.Load`；`Engine.Backend` 报 `sim`。理由：llama 路径上与设备相关的规则（并行需合批、KV 量化、会话需要序列管理、自动放置）正是要验证的对象，另起一个后端名会让这些分支在模拟下失效。
7. **设备时间线放在公开 `Sim`**：`Sim.Occupy(devices, d)` 让共享设备的工作串行，`Scale` 应用 `timeScale`；代价模型（roofline）放在 `internal/backend/sim`，因为它依赖模型元数据。
8. **使用范围（2026-12-26，用户决定）**：vdevice 暂时只服务 Infer（单元/集成测试、`script/limit`、后续 soak 与 evalperf），**不扩展到 TB**；TB 保持 v0.2.0。§10 的 TB UI/e2e、TB 模型卡预演（`setup.HostFromVDevice`）、TB 宿主登记（`RegisterVDevice`）、调试注入端点与“虚拟安装”均暂缓，目前不计划。已有代码对 Infer 测试有用，保留。
9. **引擎故障“武装—触发”（V2）**：设备/主机故障直接改变 `Sim` 状态；引擎故障（加载变慢/卡住、worker 崩溃/卡死、context/decode 阶段 OOM）由触发条件武装，在引擎报告到达加载、上下文申请或一步时由 `Sim.Engine` 交付并消耗。理由：故障仍是场景里的声明、`Sim` 仍是唯一的计数与轨迹来源，而引擎只需在三个固定点询问，不必知道场景语法。新增 `afterSteps` 触发，用引擎步数把故障放到请求序列中的确定位置（limit 的故障场景依赖它），比墙钟时间稳。
10. **隔离下的记账（V2）**：宿主 `Sim` 记账（`sim.Charge`），worker 用自己的 `Sim` 副本只计时；跨 worker 的设备排队不共享，接受这一简化，换取不跨进程同步分配。worker 级故障按生命周期计数，重启后的 worker 恢复。
11. **纪元失效只看放置用到的设备（V3）**：提供者接口用廉价的 `Epoch()` 代替 `Watch` 通道；Manager 在租用与释放时比较纪元，只有放置里的设备消失才卸载。理由：纪元因任何设备变化而递增（包括恢复），按纪元一刀切会让无关实例反复重载；释放时立即卸载避免失效实例占着账本等下一个请求。在途请求不重放，与 multi-gpu §3.5 一致。
12. **校准只动效率，不动峰值（V4）**：拟合的是“达到峰值的比例”，峰值（带宽、TFLOPS）仍取公开规格；拟合值超过 1 时截断并提示提高峰值，而不是静默改峰值。理由：同一台机器换模型、换引擎时峰值不变，效率才随软件变化；把误差集中在一个有物理含义的数上，偏差一眼可见。多机方面 vdevice 只模拟拓扑、成员和跨节点时序，Manager 不做跨节点放置（multi-gpu P2），`predict` 与跨节点 `sim.Config` 是给那条设计准备的测试台。

### 12.2 阶段

| 阶段 | 内容 | 完成标志 | 依赖 |
|---|---|---|---|
| **V0 设备与内存（已完成）** | 公开 `vdevice`：场景类型、单位、严格加载与 `extends`、8 个内置 profile、`Sim`（分配器真相、统一内存共享主机、5 类故障、两种触发、`for` 撤销、纪元、Topology 快照、JSONL 轨迹）；`internal/vdevice` 的 `LlamaDevices`/`Probe` 适配；`setup.HostFromVDevice`；`fakeGPUs` 替换为 Sim | 原放置测试通过；新增 2×4090 上“占用时降级为两卡部分卸载 → 丢卡 → 驱逐后单卡重新放置”的 Manager 测试与压力卸载测试（基于 #187 的共享规划器）；synctest 下两次运行轨迹一致并与黄金文件（`vdevice/testdata`、`internal/runtime/testdata`）一致 | 无 |
| **V1 模拟引擎（已完成）** | `internal/backend/sim`：roofline 时序、设备时间线排队、模拟 State（前缀/会话命中缩短预填充、KV 卸载载荷）、账本扣费、真实占用与 OOM 回滚、DeviceMemory、加载时间；`CPUOptions.VDevice`、`-vdevice`、`spec.runtime.vdevice`、`infer.RegisterVDevice`；`script/limit --vdevice`；#187 的规划器层级与 Manager 回退顺序在 profile 上的测试（`internal/placement/profiles_test.go`、`internal/runtime/vdevice_engine_test.go`），含 OOM 与丢卡 | 引擎单测（synctest 精确时长）；limit 在 2×4090 上 5/6 通过（memory 的磁盘溢出见证见 §9.2）；Manager 在 2×4090、3090+4060 上的回退顺序、OOM 回滚、丢卡后重新放置 | V0 |
| **V2 故障与合批（已完成）** | 引擎故障 `slow-load`/`hang-load`/`worker-crash`/`worker-hang`、context/decode 阶段 `oom`，设备/链路故障 `throttle`/`slow-link`，`afterSteps` 触发（`Sim.Engine`/`Speed`/`LinkSpeed`）；引擎内步合并的合批收益；隔离 worker 运行 sim（宿主 `Sim` 记账、worker 计时、按生命周期计数）；`MemoryPressurePolicy.VDevice`；`output` 长度区间；limit 的 memory 预算修正与 `oom-recovery`/`worker-crash`/`slow-device` | 设备 OOM、worker 崩溃/卡死的恢复路径有可重复测试（`internal/backend/sim/faults_test.go`、`internal/runtime/vdevice_engine_test.go`、`vdevice_isolation_test.go`）；limit `--vdevice 2x-rtx4090-pcie4` 9/9 通过 | V1 |
| **V3 接入统一抽象（已完成）** | `placement.Topology/Provider` 与 `internal/vdevice.Provider`；Manager 按纪元使失效放置卸载并重新放置（`binding`、`StaleUnloads`）；`setup.Plan` 与规划器在全部 profile 上的表驱动黄金测试；`plan -vdevice`、`eval-perf -vdevice`（`sim` 引擎、拒绝混比）、`vdevice list|show|faults`；limit `device-lost`；soak `-vdevice -fault-every` | 2×4090 上丢卡后实例迁到另一张卡（`TestVDeviceStaleOnRelease`、淘汰黄金轨迹）；limit `device-lost` 通过；soak 带周期性丢卡通过 | V2 |
| **V4 多机与校准（已完成）** | `node-leave`/`node-join`/`partition`（成员进拓扑与纪元，`ErrNodeGone`/`ErrUnreachable`）；模拟引擎的放置可以跨节点（`node/NAME`，节点链路承载激活，缺省 1 GbE；每个节点从自己的磁盘并行读自己那份层，加载时间取最慢的节点，符合 MLX 分布式各机各读分片 **[推断]**，llama RPC 由主机推权重时会更慢）；`sim.Predict` 与 `vdevice predict`；`vdevice.Calibration`、`sim.Calibrate` 与 `vdevice calibrate`（吃 eval-perf 报告）；节点 `cpuEfficiency`；内置 `mac-m2max-32g` 由真实基线校准 | 节点故障、跨节点流水线与分区失败有测试；合成测量能被拟合回原效率；M2 Max CPU 基线校准误差记录在 HISTORY | V3 |

V0–V4 已全部完成。未做、按需再选的：`expect` 断言段与 `vdevice run`（Go 测试与 limit/soak 的检查已覆盖同样的断言）、`when`/`probability` 触发、预填充分块、`Responder` 接口、原生 `ggml`/`host` 提供者（multi-gpu P0b）。GPU 与多卡 profile 的校准等真机 eval-perf 报告；Manager 的跨节点放置属于 multi-gpu P2，届时 vdevice 的多节点拓扑与 `predict` 可直接作为它的测试台。

V1 在 profile 上运行 #187 规划器时观察到两点（行为符合规划器的既定规则，记录以免误读）：外部进程占用的显存（`external-alloc`）在规划器看来“清空后能放下”，于是先请求驱逐，Manager 找不到可驱逐的空闲实例后再按 `Fallback` 降级；超大模型在卡已被空闲模型占满时会驱逐空闲模型以获得部分卸载，而不是直接落到 CPU（“offload 优于 cpu”）。

## 13. 开放问题

已决的定位、包放置与推进时机见 §12.1。

1. **拓扑类型归属**：根包 `infer` 还是叶子包 `topology`？由 multi-gpu P0 决定，vdevice 随之调整。
2. **`virtual` 设备类型**：是否同意从 multi-gpu §3.7 删去，统一用 `Provider` 表示模拟？
3. **模型形状来源**：是否接受“仅头部 GGUF”为首选（需要一个剥离工具，并把 Demand 改为读张量表，与 multi-gpu 缺口 5 合并做），纯参数化形状为补充？
4. **token 内容**：默认确定性填充够不够？是否需要首版就支持 `Responder` 接 vmodel 脚本？
5. **时序保真度**：roofline + 效率系数 + 可选抖动是否足够？还是需要像 Vidur 那样按算子剖面建模（我建议不需要，见 [.research](../.research/vdevice-prior-art.md)）？
6. **隔离 worker**：是否在 V2 就让 sim 跑在真实子进程里以覆盖崩溃重启？代价是这类测试只能 scaled 时钟、较慢。
7. ~~**TB 虚拟安装**~~：随 TB 用法暂缓（决策 8），不再待决。
8. **故障脚本表达力**：时间、计数、状态边沿、概率四类触发是否够用，还是需要条件组合（“当 big 就绪且 CUDA0 占用 > 80% 时”）？
9. **`extends` 的覆盖粒度**：V0 中子场景的 `links` 整体替换基底、`faults` 追加；给出 `nodes` 时替换基底节点并丢弃基底的链路与故障（它们指向基底设备）。是否需要按节点/设备 ID 合并单个字段（例如只把 CUDA1 改成 16 GiB）？Go 调用方可直接修改 `MustProfile` 返回的副本。
10. **输出长度**：V1 总是生成到 `max_tokens`。是否需要按场景配置长度分布（固定、均匀、对数正态）以模拟“自然停止”？
