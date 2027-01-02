# 多设备与多机推理

> 状态（2026-12-28，main 531a87f）：**单节点子集已实现，待真机验收**。P0a 单机放置（[#187](https://github.com/tingly-dev/tingly-infer/pull/187)）、设备命名（[#191](https://github.com/tingly-dev/tingly-infer/pull/191)）、按稳定 ID 的设备账本（[#192](https://github.com/tingly-dev/tingly-infer/pull/192)）、逐层需求（[#193](https://github.com/tingly-dev/tingly-infer/pull/193)）、切分模式 layer/row/tensor/auto（[#194](https://github.com/tingly-dev/tingly-infer/pull/194)）、MoE 专家下放 CPU（[#197](https://github.com/tingly-dev/tingly-infer/pull/197)）、KV 放主机（[#199](https://github.com/tingly-dev/tingly-infer/pull/199)）、plan 参数与验收任务（[#200](https://github.com/tingly-dev/tingly-infer/pull/200)）及修复（[#201](https://github.com/tingly-dev/tingly-infer/pull/201)、[#203](https://github.com/tingly-dev/tingly-infer/pull/203)）已合并；vdevice V0–V4（[#188](https://github.com/tingly-dev/tingly-infer/pull/188)、[#189](https://github.com/tingly-dev/tingly-infer/pull/189)、[#195](https://github.com/tingly-dev/tingly-infer/pull/195)、[#196](https://github.com/tingly-dev/tingly-infer/pull/196)、[#198](https://github.com/tingly-dev/tingly-infer/pull/198)）提供无硬件测试。GoInfer 已移除、Go 降到 1.26（[#211](https://github.com/tingly-dev/tingly-infer/pull/211)、[#220](https://github.com/tingly-dev/tingly-infer/pull/220)），llama.cpp 与 MLX 是剩下的两个引擎。剩余工作见 [§9](#9-剩余工作)，待用户回答的问题见 [§10](#10-开放问题)。本文只记录我们要决定和构建的内容：正交维度、抽象、取舍决策、分阶段、现状缺口和待定问题。模式原理、通信量与外部系统的调研见[多设备模式调研](../.research/multi-device-modes.md)，现有引擎能做到哪一步见[引擎能力映射](../.research/multi-device-engines.md)。实现上的限制只影响分阶段，不用来删减方案。
>
> 已落地、相关的部分：[多卡分层](resources.md#多卡分层的取舍)、[自动选卡](resources.md#自动选卡与实测校准)、[切分模式](resources.md#切分模式)、[容量规划](resources.md#容量规划)、[多实例调度](lifecycle.md#多实例调度)、[故障隔离](isolation.md)。

## 1. 问题、场景与约束

用户有几张卡，单卡显存放不下模型，希望几张卡（或几台机器）一起推理；TB 接入时 UI 只显示能否运行，其余由后端决定。“多设备”实际是一族问题：怎么切一个模型、开几个实例、KV 放哪、哪个阶段在哪跑、要不要跨机器，见[模式调研](../.research/multi-device-modes.md#2-模式全景)。

| 场景 | 典型配置 | 主要诉求 |
|---|---|---|
| **S1 单机多卡 PC** | 2–4 张消费卡，PCIe 4.0，少数有 NVLink | 跑单卡放不下的模型；多模型并存 |
| **S2 Mac 集群** | 2–4 台 Apple Silicon，Thunderbolt 4/5 或 10GbE | 合并多台 Mac 的内存跑超大模型 |
| **S3 家庭实验室混合** | Linux GPU 机 + Mac + 笔记本，以太网，可能混合厂商 | 用上所有设备；某台专做预填充或草稿 |
| **S4 单卡 + CPU** | 一张 8–16 GB 卡 + 大内存 | 放不下时仍能以可接受速度运行 |

约束：

- **未正式发布，允许破坏性变更**，规则见 [AGENTS.md](../AGENTS.md#保持架构边界)。现有 `CPUOptions.OffloadLayers/Devices/Split/SplitMode`、`LlamaDevices`、`setup.Host`、`ModelPlan` 都可以被新类型替换（命名已统一为设备术语，见 §3.10），不保留兼容层；正式发布时用户会另行通知。TB 侧随之调整。
- 单二进制、`CGO_ENABLED=0`。公开后端契约仍按用户决定推迟，下文“引擎能力”与“设备提供者”是内部接口。
- 并行、逐步推进，不追求一次支持所有模式。
- TB MVP：模型卡只显示能否运行；`max_loaded` 0、按需加载、空闲 5 分钟卸载、内存压力下驱逐空闲模型。
- 没有多卡机器和 Mac 集群；多设备性能结论在用户机器上验收前都只是推断。测试依赖模拟设备（见 §3.6 与 [vdevice](vdevice.md)），模拟结果未校准。
- TB 固定在 infer v0.2.0，只发布当前 MVP，不随本文新增功能改动（用户 2026-12-26）；vdevice 只服务 Infer。

## 2. 正交维度

### 2.1 维度表

| 维度 | 取值 | 说明 |
|---|---|---|
| **T 拓扑范围** | 单设备 / 单节点多设备 / 多节点 | 一等维度：决定可用链路与故障域 |
| **P 实例内切分** | none / layer / tensor / expert / sequence | 可**分层组合**：机间 layer × 机内 tensor，层内再把专家放到 CPU |
| **O 卸载深度** | 全部上设备 / 部分（尾部在 CPU） / 全 CPU | 与 P 独立；CPU 也是设备 |
| **K KV 放置** | 跟随层 / 主机 / 分层（主机→磁盘→远端） / 按序列切分 | 与 P=sequence 联动 |
| **R 实例与放置** | 副本数；每副本的设备组；反亲和与故障域 | 与 P 相乘：4 卡 = 2 副本 × 每副本 2 卡 |
| **F 阶段分配** | 统一 / 预填充-解码分离 / 草稿分离 | 每个阶段各有一个放置 |
| **C 组件** | 主干 / 编码器 / 草稿 / 适配器 / 扩散组件 | 每个组件各有一个放置 |
| **H 异构度** | 同构 / 同后端异容量 / 跨后端 / 跨 OS 或架构 / 跨引擎 | 约束 P 与链路的可选值 |

横切维度：**决策者**（自动 / 手动 / 混合：手动限定候选，自动算比例与层数）；**时变性**（加载时静态决定 / 设备或成员变化时重新规划）。

### 2.2 组合矩阵（P × 链路）

只写技术匹配度，不做范围判断：**◎** 自然匹配；**○** 可行，有明确代价；**△** 可行但通常不如其他组合；**⊘** 技术冲突（写明原因）。通信量依据见[调研 §1.3](../.research/multi-device-modes.md#13-每种切分要传多少-推断以一个-70b-级稠密模型为例)。

| P \ 设备组所在链路 | 单设备 | 节点内 NVLink/PCIe 同构 | 节点内异构 / 跨后端 | 节点间低延迟（TB5 RDMA） | 节点间以太网/TB-IP | 广域网 |
|---|---|---|---|---|---|---|
| none | ◎ | ◎（作副本） | ◎（作副本） | ◎（作副本） | ◎（作副本） | ◎（作副本） |
| layer | ⊘ 只有一个设备 | ◎ | ○ 慢段拖速；跨后端经主机中转 | ◎ | ◎ | ○ 延迟高 |
| tensor | ⊘ | ◎ 有 NVLink 最佳；PCIe ○ | △ 每层等最慢成员 | ○ | △ 每 token 上百次同步 × TCP 延迟 | △ |
| expert | ○ 专家进 CPU | ◎ | ○ | ◎ | ○ all-to-all 延迟 | △ |
| sequence | ⊘ | ○ 超长上下文 | △ | ○ | △ | △ |

### 2.3 其他维度之间

- **tensor × KV 在主机**：每层把 KV 搬到 N 张卡，○ 带宽吃紧。
- **sequence × KV 跟随层**：天然一致；与分层卸载组合需分块换入，○。
- **分离 × 跨引擎**：KV 格式不通用，⊘（除非定义中间格式）；同引擎跨节点 ○。
- **草稿分离 × 任意 P**：◎；跨节点时每轮同步延迟决定收益，○。
- **副本 × layer**：设备组不重叠 ◎；重叠 ○（已有“副本避让”）。
- **组件 × 任意**：◎。
- **统一内存设备**：节点内 P 恒为 none；跨节点时作为成员参与。
- **部分卸载 × 多节点**：远端 CPU 尾部 ○，不如放远端 GPU。

### 2.4 分层组合

真实部署是一棵树，单机单卡是退化情况：

```text
Deployment(model=X, replicas=2, anti-affinity=node)
├─ Replica 0
│  └─ Placement
│     ├─ stage 0 @ node A: tensor over [A/CUDA0, A/CUDA1]   (节点内低延迟 → tensor)
│     │   └─ experts beyond budget → A/CPU                    (层内专家下放)
│     └─ stage 1 @ node B: none on [B/Metal0]               (节点间 → layer)
│     KV: follow layers; offload tier: host → disk
│     draft: A/iGPU0
└─ Replica 1 ...
```

## 3. 抽象与词汇

目标：先实现单节点子集，但类型和词汇不因多节点、分离、专家放置或模拟设备而重做。

### 3.1 设备提供者与拓扑

- **DeviceProvider（设备提供者）**：拓扑的唯一来源。规划器只看提供者无关的字段，不知道设备来自哪里。预期的提供者：
  - `ggml`：llama.cpp/GGML 枚举的本地设备（含 CPU）；
  - `mlx`：MLX 的 Metal/CPU 设备；
  - `host`：本机 CPU 与主机内存（无原生库时也可用，供安装前规划）；
  - `remote`：一个远端节点，经认证连接后上报它的设备；
  - `vdevice`：模拟的设备与拓扑，用于推理模拟与测试（另行设计，见 §3.6）。

  提供者负责：枚举设备与链路、报告空闲量快照、可选的变化通知（成员与热插拔），以及把规划结果翻译为引擎可执行的句柄。多个提供者的结果合并成一份拓扑；同一物理设备被两个提供者看到时（如 CUDA 与 Vulkan 都枚举到同一张卡），以稳定物理标识去重。
- **Node（节点）**：一个 Infer 进程宿主。属性：稳定 ID、OS/架构、主机内存、可用引擎与版本、权重摘要清单、地址、凭据、故障域。本机为 `local`。
- **Device（设备）**：可分配内存的计算单元。ID 为 `节点/提供者/稳定标识`，稳定标识优先 PCI 总线号（GGML 设备属性提供，见[引擎能力](../.research/multi-device-engines.md#llamacpp-b13368核对本仓库固定的上游头文件-llamaheaders)），没有时用后端名加序号。属性：提供者、后端、类型（独显/集显/统一内存/CPU/加速器/模拟）、总量与空闲、带宽与算力等级、是否与主机共享内存、物理标识（用于去重）。**CPU 也是设备**。
- **Link（链路）**：两个端点（设备或节点）之间的连接：类型（同一内存/NVLink/PCIe/TB-RDMA/TB-IP/以太网/Wi-Fi/广域）、带宽、延迟、来源（探测/实测/假设/模拟）。
- **Topology（拓扑）**：节点、设备、链路构成的图，带**纪元号**。成员或设备变化时纪元递增，放置绑定纪元。

### 3.2 需求、适配与代价

- **Demand（需求）**：与设备无关，从模型元数据算出。内存：逐张量权重（区分注意力、专家、输出头、嵌入）、每 token KV、每上下文工作区、组件（mmproj、LoRA、草稿）。通信：层边界每 token 激活字节、张量并行每层同步次数与字节、MoE all-to-all 量、KV 迁移字节。约束：KV 头数与矩阵维度整除性、专家数。
- **Fit（适配度）**：只回答内存上放不放得下、需要哪一档，从好到差：`device`（单设备）、`multi-device`（节点内多设备）、`offload`（部分层或专家在 CPU）、`cpu`、`multi-node`（纳入其他节点才放得下）、`insufficient`。`multi-node` 是否参与由 Policy 决定，默认不跨节点。
- **Cost（代价）**：估算候选放置的每 token 解码时间与预填充吞吐：各分段“读字节 ÷ 带宽”之和（串行）或最大值（并行），加通信“字节 ÷ 带宽 + 次数 × 延迟”。**Fit 决定可行性，Cost 在可行候选之间排序。**估算可粗，但必须能被实测校准（已有 `estimated_mib` 与 `measured_mib`）。

### 3.3 放置与部署

- **Partition（切分）**：树节点：`none` | `layer(ratios)` | `tensor(ratios)` | `expert(rule)` | `sequence(blocks)`，子节点为更低层级的切分。
- **DeviceGroup（设备组）**：切分节点作用的有序设备列表；约束（同后端、是否允许 CPU 尾部、是否跨节点）来自引擎能力与 Policy。
- **Placement（放置）**：一个实例的完整落位：切分树（部分卸载表达为设备组末尾的 CPU 段）+ 张量规则（专家下放等，名称模式 → 设备）+ KV 放置与层级 + 阶段（预填充/解码/草稿）与组件的子放置 + 拓扑纪元。它是运行时执行的值，也是状态报告的值。
- **Deployment（部署）**：一个模型 ID 的副本数、每副本的 Placement、反亲和与故障域规则。
- **Plan（规划）**：输入 Demand、拓扑快照、账本剩余、已加载实例与 Policy，输出 Fit 与按 Cost 排序的候选 Placement。安装前与加载时调用同一个函数，只是拓扑快照来自不同提供者（安装前常为 `host` 加静态探测，加载时为 `ggml`/`mlx`，测试时为 `vdevice`）。

### 3.4 策略与能力

- **Policy（策略）**：默认 `auto`；可选候选设备/节点白名单、允许的最高档位、优化目标（容量/单流延迟/吞吐）、最低链路要求。手动 Placement 覆盖一切，规划器只校验不改写。
- **Capability（引擎能力）**：引擎声明能实现哪些切分及组合深度、能否跨后端、KV 能否放主机或导出导入、能否作为远端分段。规划器只在能力交集里搜索。

### 3.5 成员、故障与信任

多节点时启用，单节点时退化为常量。

- **成员**：节点经显式配置或局域网发现加入，心跳维持；离开或超时使拓扑纪元递增。
- **故障**：放置在其纪元失效时实例转为失败；Manager 沿用“卸载 → 重新规划 → 重新加载”，在途请求按现有规则失败，不重放生成。副本按故障域分散。
- **信任**：节点间必须认证（预共享密钥或 mTLS）；权重按 [hfcache](../hfcache/) 固定摘要校验；引擎版本不一致时拒绝组建。
- **与现有隔离的关系**：远端节点可视为“经网络连接的 worker”，复用[故障隔离](isolation.md)的帧协议，传输从匿名管道换成认证后的流 **[推断]**。

### 3.6 与 vdevice 的接口

vdevice（模拟设备，放在 infer 库，类似 TB 的 vmodel，用于推理模拟与测试验证）由[单独的设计](vdevice.md)负责，V0–V4 已实现：模拟设备与主机内存、模拟引擎、引擎与节点故障、拓扑提供者与 Manager 纪元失效、跨节点流水线、`predict`/`calibrate`。本文只约定接口边界：

- vdevice 是一个 **DeviceProvider**，可以声明任意节点、设备、链路（容量、带宽、延迟、故障注入），拓扑纪元可由测试推进。
- 规划器、账本、Manager 的放置与驱逐路径对 vdevice 与真实提供者一视同仁，因此多卡、异构、多节点、成员变化都可以在没有硬件的机器上测试。
- 执行侧是否也模拟（如按 Cost 模型产生延迟与 token）由 vdevice 设计决定；本文要求放置结果对提供者无关，使其可以被模拟执行。

### 3.7 Go 类型草案

名称与字段待讨论，只示意形状。

```go
// 根包 infer
type DeviceProvider interface {
    Name() string                                   // ggml, mlx, host, remote, vdevice
    Topology(ctx context.Context) (Topology, error) // 设备、链路与空闲量快照
    Watch(ctx context.Context) <-chan uint64        // 可选：纪元变化；不支持返回 nil
}

type Device struct {
    ID         string // node/provider/stable-id, e.g. local/ggml/0000:c1:00.0
    Node       string
    Provider   string
    Name       string // engine name, e.g. CUDA0
    Backend    string
    Kind       string // gpu, igpu, unified, cpu, accel, virtual
    PhysicalID string // dedupe the same card seen by two providers
    TotalBytes, FreeBytes uint64
    MemBandwidth float64 // bytes/s, 0 = unknown
}
type Link struct {
    A, B      string
    Kind      string // same-memory, nvlink, pcie, tb-rdma, tb-ip, ethernet, wifi, wan
    Bandwidth float64
    Latency   time.Duration
    Source    string // probed, measured, assumed, simulated
}
type Topology struct {
    Epoch   uint64
    Nodes   []Node
    Devices []Device
    Links   []Link
}

type Partition struct {
    Kind     string   // none, layer, tensor, expert, sequence
    Devices  []string
    Ratios   []float64
    Children []Partition
}
// 卸载深度不单独用整数表达：部分卸载是一个 layer 切分，其设备组末尾是 CPU 设备，
// Ratios 给出各段层数；专家下放与组件内张量放置用 Rules（张量名模式 → 设备）。
type TensorRule struct {
    Pattern string // e.g. experts of blocks 20..47
    Device  string
}
type Placement struct {
    Epoch      uint64
    Root       Partition
    Rules      []TensorRule
    KV         string                // follow, host, tiered
    Components map[string]*Placement // mmproj, draft, text-encoder ...; nil = with the main model
    Prefill    *Placement            // nil = same as decode
}
type PlacementPolicy struct {
    Devices   []string
    MaxLevel  string // device, multi-device, offload, cpu, multi-node
    Objective string // capacity, latency, throughput
}
// ModelConfig: Placement *Placement（手动）或 Policy *PlacementPolicy（自动），取代 GPU* 字段。

// setup
type DeviceFit struct {
    Level     string
    Placement *infer.Placement
    NeedBytes, OfferBytes uint64
    Reason    string
}
// Host 携带 Topology；ModelPlan 携带 Device DeviceFit。
```

### 3.8 与现有组件的关系

- **setup.Plan**：RAM 判断与 `DeviceFit` 合并为一个结果；安装期结果只用于展示和选运行时，**最终放置在加载时决定**。
- **Result.ModelConfig**：GPU Profile 下默认给出 Policy，不写死设备名。
- **Manager**：冷启动调用 Plan（现有 `place` 相当于“单节点、P∈{none, layer}”子集）；ErrBusy 驱逐与重试语义不变；纪元变化时把受影响实例标记为待重载。
- **设备账本**（`memory.DeviceBudget`，原 `VRAMBudget`）：按 Placement 的逐设备份额扣费，以设备 ID 而非引擎名为键；CPU 份额进入内存压力视野。**已实现键与上限部分**：键为 `节点/提供者/稳定标识`（ggml 设备为 `local/ggml/<PCI 总线号>`，无总线号时 `local/ggml/<小写设备名>`；vdevice 为 `local/vdevice/<stable>`），同一张卡的 CUDA0/Vulkan0 共用一条记录、单实例重复扣同一张卡被拒绝；只带设备名的扣费（图像、隔离 worker）沿用账本学到的名字→ID 映射。默认每卡一个上限，`SetDeviceLimit`/`-device-limits`/`resources.deviceLimits` 按 ID 或引擎名逐卡覆盖（ID 优先）。`/healthz` 的 `device_budget.devices[]` 与 `tingly_infer_device_budget_{limit,reserved,instance}_bytes` 指标逐卡报告（见[资源](resources.md#按设备预留显存)）。CPU 份额进入内存压力视野仍待做。
- **副本**：Deployment 级反亲和，按设备或节点故障域。
- **内存压力**：部分卸载与专家下放实例的估算释放量按 CPU 份额计算。
- **`tingly-infer plan`**：调用同一个 Plan，消除与 Manager 的两套数字（§6 缺口 4）。

### 3.9 自动规划的默认搜索

枚举候选并按 Cost 排序，默认目标“容量优先，其次单流延迟”：

1. 单设备全放下（选空闲最多的，与同模型副本反亲和）；
2. 节点内多设备：同构且链路快时比较 tensor 与 layer 的 Cost，否则 layer，比例按扣除工作区后的余量并参考带宽；
3. MoE：注意力与共享层上设备，超预算的专家放 CPU；
4. 部分卸载：取能放下的最大层数；
5. 全 CPU；
6. Policy 允许时，多节点 layer（节点内可嵌套 tensor）；
7. `insufficient`。

每步先扣 10% 驱动余量和账本剩余；“清空空闲模型就能放下”返回 Busy 交给 Manager 驱逐，“清空也放不下”时降一档而不是逐个驱逐。

### 3.10 命名约定

公开 API、CLI、YAML、状态 JSON 与指标统一使用**设备（device）**术语，不再用 “GPU” 指代“可分配内存的计算单元”。CPU、集显、统一内存和模拟设备都是设备；“卸载（offload）”指把层放到非 CPU 设备上。只在确实特指 GPU 硬件时保留 GPU：设备类型 `gpu`/`igpu`（`KindGPU`）、GGML 设备类型常量、原生绑定镜像的 C 字段（`n_gpu_layers`、`main_gpu`、`use_gpu`、`whisper.ContextParams.UseGPU`）、Metal 规划（`internal/metal` 的 `gpu_weights_mib`/工作集）、MLX 的 `"gpu"` 执行设备、catalog 的 `HardwareGPU` 硬件类别、主机指纹里的 GPU 型号。（GoInfer 的 `cuda`/`metal` 构建标签与 `TINGLY_GPU` 测试变量已随 GoInfer 删除，[#211](https://github.com/tingly-dev/tingly-infer/pull/211)。）

`vdevice` 保留：它是与 `ggml`/`mlx`/`host`/`remote` 并列的设备提供者（ID 为 `节点/vdevice/稳定标识`），如同 vmodel 与 model 并列；公开包 `vdevice` 与 `internal/vdevice` 的包名不变。

已统一的名称（未发布，直接改名，不保留别名）：

| 位置 | 旧名 | 新名 |
|---|---|---|
| `CPUOptions` / `ModelConfig.Options` | `GPULayers` | `OffloadLayers`（-2 自动 Metal，0 CPU，-1 全部，正数为层数） |
| 同上 | `GPUDevice` | `Devices`（逗号分隔的有序设备名） |
| 同上 | `GPUSplit` / `GPUSplitMode` | `Split` / `SplitMode` |
| `runtime.Replica` | `GPUDevice`/`GPUSplit`/`GPUSplitMode`/`GPULayers` | `Devices`/`Split`/`SplitMode`/`OffloadLayers` |
| `internal/backend.Config` | `GPUWeightMiB`、`GPU*` | `DeviceWeightMiB`、同上 |
| `SpeechModel` / `SpeechSpec` | `UseGPU`（JSON `use_gpu`） | `Offload`（JSON `offload`） |
| 根包 | `LlamaGPU`、`LlamaGPUs(lib)` | 删除，用 `Device`、`LlamaDevices(lib)` |
| `Runtime` | `GPUOffload()` | `Offload()` |
| `internal/backend/llamacpp` | `LlamaGPU`、`LlamaGPUs` | `Device`、`Devices` |
| `internal/vdevice` | `LlamaGPUs(sim, node)` | `LlamaDevices(sim, node)` |
| `profile.Device/Devices` 参数 | `[]infer.LlamaGPU` | `[]infer.Device` |
| 包 | `internal/device`（GoInfer 编译后端与驻留检查） | 并入 `internal/backend/goinfer`（当时的重命名；该目录已于 2026-12-27 随 GoInfer 后端删除） |
| 包 | `internal/device/metal` | `internal/metal` |
| CLI（serve/reload/plan） | `-gpu-layers`、`-gpu-device`、`-gpu-split`、`-gpu-split-mode`、`-list-gpus` | `-offload-layers`、`-devices`、`-split`、`-split-mode`、`-list-devices` |
| CLI `plan` | `-device`、`-gpus N` | `-devices`、`-device-count N` |
| 环境变量（文档、Taskfile、测试） | `TINGLY_INFER_GPU_LAYERS`、`_GPU_DEVICE`、`_GPU_SPLIT`、`_GPU_SPLIT_MODE`、`TINGLY_TEST_GPUS` | `TINGLY_INFER_OFFLOAD_LAYERS`、`TINGLY_INFER_DEVICES`、`TINGLY_INFER_SPLIT`、`TINGLY_INFER_SPLIT_MODE`、`TINGLY_TEST_DEVICES` |
| 服务 YAML | `spec.runtime.gpuLayers`、语音 `useGpu` | `spec.runtime.offloadLayers`、`offload`（模型级 `placement.devices/split/splitMode/layers` 原本就是设备术语） |
| `-models` JSON / 副本覆盖 | `gpu_device`、`gpu_split`、`gpu_split_mode`、`gpu_layers` | `devices`、`split`、`split_mode`、`offload_layers` |
| `Status` JSON（`/healthz`） | `gpu_device`、`gpu_layers_requested`、`gpu_split`、`gpu_split_mode` | `devices`、`offload_layers_requested`、`split`、`split_mode` |
| `Placement` / `placement` 状态与 `plan -json` | `gpu_layers` | `offload_layers` |
| `doctor` 检查项 | `gpu` | `devices` |
| 隔离 worker 帧 | `gpus` | `devices` |
| 根包 / `internal/memory` | `VRAMBudget`、`NewVRAMBudget`、`VRAMStatus` | `DeviceBudget`、`NewDeviceBudget`、`DeviceBudgetStatus`（新增 `DeviceLedger`、`SetDeviceLimit`、`Snapshot`） |
| `CPUOptions` / `backend.Config` / `sim.Config` | `VRAM` | `DeviceBudget` |
| `memory.ReserveModel` / `Remaining` | 设备名字符串 | `memory.DeviceRef{ID, Name}`；`DeviceCharge` 新增 `ID` |
| CLI | `-vram-mib`、`-vram-context-mib` | `-device-mib`、`-device-context-mib`；新增 `-device-limits` |
| 服务 YAML | `spec.resources.vramMiB`、`vramContextMiB` | `spec.resources.deviceMiB`、`deviceContextMiB`；新增 `deviceLimits` |
| `Status` JSON（`/healthz`） | `vram`，逐卡 `reserved_by_device_mib`（按引擎名） | `device_budget`，逐卡 `devices[]`（`id`、`name`、`limit_mib`、`reserved_mib`、`instance_mib`） |
| 设备 ID | `CUDA/0000:01:00.0`、`backend/name` | `local/ggml/0000:01:00.0`、`local/ggml/cuda0`；安装前探测为 `local/host/...`，vdevice 为 `local/vdevice/...`；`Device.PhysicalID` 为 PCI 总线号 |
| 错误文案 | `... VRAM requires N MiB` | `... device memory requires N MiB` |

保留原名：sd.cpp 的 `MaxVRAM`/`max_vram`（原生参数镜像）；TB v0.2.0 的启动环境变量 `TINGLY_INFER_VRAM_MIB`/`TINGLY_INFER_VRAM_CONTEXT_MIB` 属于 TB，重新固定版本时随 TB 改名。

## 4. 取舍与决策

### 4.1 逐模式评估

价值按 §1 场景打分（★ 低 / ★★ 中 / ★★★ 高）。各模式的原理与失败模式见[模式调研](../.research/multi-device-modes.md#2-模式全景)，引擎现状见[覆盖矩阵](../.research/multi-device-engines.md#覆盖矩阵)。

| 模式 | S1 | S2 | S3 | S4 | 复杂度 | 主要风险 | 依赖 |
|---|---|---|---|---|---|---|---|
| 部分卸载降级 | ★★ | — | ★ | ★★★ | 低 | 速度预期管理 | 逐层估算 |
| 节点内层切分 | ★★★ | — | ★★ | — | 低（已实现） | 实卡未验收 | 多卡验收机 |
| 节点内张量并行 | ★★ | — | ★ | — | 中 | 同构要求；输出非逐字一致 | 上游 tensor 模式成熟度 |
| 专家下放 CPU | ★★★ | — | ★★ | ★★★ | 中 | 张量名随架构变 | 逐张量估算；tensor override |
| 专家并行（多设备/节点） | ★ | ★★ | ★ | — | 高 | 负载不均 | 引擎支持 |
| 序列/上下文并行 | ★ | ★ | ★ | — | 高 | 内核支持 | 引擎支持 |
| KV 放主机 | ★★ | — | ★ | ★★ | 低 | 注意力变慢 | 开放开关 |
| KV 分层卸载 | ★★ | ★★ | ★★ | ★★ | 已有 | — | — |
| 副本 × 设备组 | ★★ | ★ | ★★ | — | 已有 | 显存浪费 | — |
| 预填充/解码分离（同节点） | ★ | — | — | — | 中 | 迁移抵消收益 | KV 导出导入 |
| 预填充/解码分离（跨节点） | — | ★ | ★★★ | — | 高 | 两端 KV 兼容 | 同引擎或中间格式；成员管理 |
| 草稿分离 | ★★ | ★ | ★★ | ★ | 中 | 同步抵消加速 | 投机解码解阻 |
| 组件放置 | ★★ | ★ | ★ | ★★ | 低–中 | — | 组件级估算 |
| 混合厂商（同后端，如 Vulkan） | ★ | — | ★★ | — | 中 | 驱动组合难测 | 混合机器 |
| 跨后端单实例 | ★ | — | ★ | — | 中 | 经主机中转慢 | 引擎支持 |
| 多机层切分（MLX ring/TB） | — | ★★★ | ★★ | — | 高 | 成员、安全、版本 | mlx-c 分布式绑定；Go 图分段 |
| 多机张量并行（MLX TB5 RDMA） | — | ★★★ | — | — | 高 | 新 macOS、TB5 硬件 | 同上 + jaccl |
| 多机（llama.cpp RPC） | — | — | ★★ | — | 中 | 上游自述不安全 | 认证隧道 |
| 广域群（Petals 式） | — | — | ★ | — | 很高 | 隐私、延迟 | — |

### 4.2 决策与进展

不否决任何模式，只给顺序和理由。每条末尾是 2026-12-28 的进展。

- **决策 1：抽象一次到位，实现分档推进。**采用 §3 的提供者/拓扑/切分树/Placement/Deployment/Demand/Fit/Cost/Policy/Capability。先填单节点子集，类型按树形、节点 ID 与提供者设计。允许直接替换现有 GPU 字段。**进展**：已按此实现单节点子集（见 §6 末），命名统一见 §3.10（#191）。
- **决策 2（现在）：单节点基础闭环。**GPU 自动接通（§6 缺口 1）、部分卸载降级、setup 设备适配、Plan 三处统一、节点内层切分验收。S1/S4 价值最高、复杂度最低，也是 TB 用上 GPU 的前提。**进展**：完成（#187、#193、#200、#203），待真机验收。
- **决策 3（现在，并行）：DeviceProvider 接口与 vdevice。**先有提供者接口和模拟设备，后续所有阶段才能在无硬件环境下测试。vdevice 本身另行设计。**进展**：vdevice V0–V4 完成，拓扑提供者与纪元已接入 Manager（#196）；原生 `ggml`/`host` 提供者未做（设备仍由放置时直接枚举）。
- **决策 4（下一步）：MoE 专家下放 CPU 与组件放置。**本地跑大 MoE 的最大杠杆，llama.cpp 已有底层机制，代价是逐张量估算。**进展**：逐张量估算（#193）与专家下放（#197）完成；mmproj 等组件独立放置未做。
- **决策 5（下一步）：Mac 集群多机层切分，基于 MLX distributed。**S2 价值 ★★★；mlx-c 已导出通信原语；我们的 MLX 路线是 Go 构图 + mlx-c 运行时，分段即在 Go 图的层边界加 send/recv。成员先用静态主机清单，动态发现推后。**进展**：未开始；vdevice 已能模拟跨节点流水线与节点故障（#198），可作测试床。
- **决策 6（稍后）：多机张量并行（TB5 RDMA）、节点内张量并行进入自动规划、跨节点预填充/解码分离、草稿分离、KV 放主机。**都有价值，但依赖新硬件、上游成熟度或前面的基础设施。跨节点分离要求跨引擎 KV 格式，单列研究项。**进展**：节点内 tensor 已有规则版 `auto`（#194）；KV 放主机已作显式选项（#199）；其余未开始。
- **决策 7（稍后，可按需求提前）：llama.cpp RPC 跨机。**让 Linux GPU 机加入拓扑，但必须包认证隧道；与 MLX 多机共用成员与信任模型。**进展**：未开始，RPC 设备仍被排除。
- **决策 8（观察）：序列并行、跨节点专家并行、广域群。**抽象已能表达，出现具体需求再排期。
- **决策 9：路由边界。**一个实例内部跨节点由 Infer 负责（它是放置的一部分）；多个独立实例之间的路由留在 TB，与“网关功能属于 TB”一致。**进展**：作为默认边界执行，用户未提出异议。

## 5. TB 集成

> TB 目前固定在 infer v0.2.0，以下是 TB 重新固定版本后的目标形态，现在不改 TB。重新固定时需要跟随 #191/#192 的改名（`CPUOptions` 四个字段与设备预算），见项目共享输出目录（仓库外）的 `infer/v0.3.0-readiness.md`。

- **配置**：随 Infer 的新类型调整，不保留旧 `gpu_*` 字段的兼容；默认全自动，不需要 UI；高级用户手写 YAML 给出手动 Placement 或 Policy。多机时增加节点清单（地址 + 凭据），默认空。
- **模型卡**：只显示合并后的一个状态。`device`/`multi-device` →“可运行”；`offload` →“可运行（较慢）”；有 GPU 时 `cpu` →“仅 CPU（较慢）”；`multi-node` →“需要多台设备”；`insufficient` →“内存不足”。
- **安装对话框**：只在需要时加一行，例如“将使用 2 张显卡”“部分在 CPU 上运行，速度较慢”“将使用 2 台 Mac”。不出现比例、层数、链路。
- **重新规划**：TB 启动、Profile 变化、设备或节点成员变化时重算模型卡状态；运行中的变化由 Manager 在下次冷启动处理。
- **加载策略不变**：多设备、多节点实例仍是一个实例，驱逐粒度不变。

## 6. 已处理的缺口（发现于 main 5f7c0db）

这些缺口在 5f7c0db 上按所列函数核对 **[已核]**，现已全部处理：1–4 由 #187，5 由 #193，6 由 #192。状态写在每条末尾：

1. **TB 路径实际不用 GPU**：`setup.DetectHost` 的 Profile 固定为 `cpu`（[host.go](../setup/host.go)）；`Result.ModelConfig` 不设置 `OffloadLayers`（[result.go](../setup/result.go)）。TB 未显式配置 profile 时，即使有 CUDA 卡也会安装 CPU 运行时并在 CPU 上运行；TB 配置注释写“empty detects it”，实际总是 cpu。
   **已修复**：空 Profile 在运行中的平台上探测（`nvidia-smi`/NVIDIA 驱动 → cuda，amdgpu sysfs → amd/Vulkan，Apple Silicon → metal，只在有固定运行库时采用），`Host.Devices` 记录预探测的设备与显存；显式 Profile 为手动覆盖。`ModelConfig` 按已安装运行库请求卸载（cuda/amd `-1`，metal `AutoMetal`）。见[首次运行](setup.md#公共-setup-api)。
2. **自动放置没有部分卸载降级**：`choosePlacement` 只有“全放下”或报错（[placement.go](../internal/runtime/placement.go)）。
   **已修复**：共享规划器 [internal/placement](../internal/placement/placement.go) 按 单卡 → 同后端多卡 → 部分卸载（层数最多的单卡或多卡组）→ CPU 搜索；“清空空闲模型就能放下”时先驱逐，没有可驱逐实例时降档（`ErrNoPlacement.Fallback` + Manager degrade 重试）。见[自动选卡](resources.md#自动选卡与实测校准)。
3. **setup.Plan 只有 RAM 判断**：`ModelPlan` 只有 `RAM catalog.RAMFit`（[plan.go](../setup/plan.go)）；设备枚举 `LlamaDevices` 需要已安装的原生库，安装前拿不到显存。
   **已修复**：`ModelPlan.Device`（设备、推荐放置、档位、需求/可用量）与合并 RAM 的 `ModelPlan.Fit`（ok/slow/tight/insufficient/unknown）；安装前用系统探测方案 (b)（[多设备 §10](#10-开放问题) 已关闭的原问题 7） 系统探测，安装后 `Result.DeviceFit` 读 GGUF 头精确计算，`RuntimeDevices` 可换成运行库枚举。
4. **`plan` 命令与 Manager 两套数字**：`FitCapacity` 把权重与 KV 按设备数均分并对所有设备用同一预算（[capacity.go](../internal/runtime/capacity.go)）；Manager 按每卡空闲量比例切分。
   **已修复**：`plan` 在检测到设备且未指定 `-devices`/`-device-count` 时调用同一规划器并报告 `placement`；`FitCapacity` 改为按每卡比例与每卡预算计算；显式设备按 `-split` 或均分，与运行时一致。
5. **估算按文件大小均摊**：不读逐张量大小，无法区分专家、输出头与注意力。
   **已处理**：`model.ReadWeights` 从 GGUF 头读张量表，按层归类（输入层、重复层的注意力/FFN/路由专家、输出层）；`Demand` 携带逐层字节，规划器按 llama.cpp 的层分配（输出层先上设备、`tensor_split` 连续切层）求部分卸载深度与多卡份额，KV 随层，计算缓冲区按模型维度估算。张量表不可用时回退到文件大小。滑窗/混合层的 KV 仍按稠密计。见[逐层估算](resources.md#逐层估算)。
6. **设备 ID 不稳定**：放置与账本用引擎设备名（如 `CUDA0`），未用 PCI 总线号。
   **已处理**：绑定生成 `ggml_backend_dev_get_props` 与 `ggml_backend_dev_props`/`_caps`（56/6 字节，`llamagen` 布局检查覆盖），`llama.Device.BusID` 取 `device_id`（PCI 总线号，小写；RPC 设备不探测）。ggml 设备 ID 为 `local/ggml/<总线号>`，没有时回退到 `local/ggml/<小写设备名>`（设备名自带后端序号，与 vdevice 的回退规则一致）。同一张卡被 CUDA 与 Vulkan 都枚举时 ID 相同：账本共用一条记录；自动放置的候选经 `llamacpp.Unique` 去重并保留厂商后端（显式白名单只列 Vulkan 别名时仍用 Vulkan）；`-list-devices` 打印 `id=` 并标注 `(same device as CUDA0)`。`Placement.devices[]` 状态也带 `id`。安装前探测用 `local/host/<总线号>`，`PhysicalID` 与 ggml 一致。**未验证**：CUDA/Vulkan 后端在 b13865 实际是否填写 `device_id` 只能在用户的多卡机器上确认（命令见 §7）；本机 CPU 库已确认符号可绑定且 CPU 设备返回空总线号。

已实现的单节点子集与 §3 的对应：`infer.Device`（=`internal/placement.Device`，提供者无关，ID/Name/Backend/Kind/总量/空闲）；`Room`（扣除 10% 余量与账本后的可用量）；`Demand`（权重、固定组件、KV、工作区、层数，以及来自 GGUF 张量表的逐层字节、输出层与留在主机的输入层）；`Partition`（none/layer/row/tensor，映射 llama.cpp `split_mode`；`Policy.SplitMode` 为 auto 时按 [ChooseSplit](../internal/placement/split.go) 规则在相同型号、快速链路的卡上选 tensor，`Link` 来自 vdevice 拓扑或 `nvidia-smi topo -m`，规则与理由见[切分模式](resources.md#切分模式)）；`Placement`（档位、切分、逐卡份额、GPU 层数、卸载比例、主机份额）；`Level` 六档（`multi-node` 只占位）；`Policy`（最高档位、避让设备、NoEvict）。`Topology`/`Provider`（纪元用廉价的 `Epoch()` 读取，链路复用 `Link`）已在 [internal/placement/topology.go](../internal/placement/topology.go)，第一个实现是 vdevice 提供者；Manager 记录放置的纪元与设备，设备消失时卸载并重新放置（§3.5，见 [vdevice §4.1](vdevice.md#41-设备提供者放置与-fit)）。专家档（§3.9 第 3 步）已实现：MoE 路由专家经 `tensor_buft_overrides` 留在主机，见[专家下放](resources.md#专家下放moe)。KV 放置（§3 的 K 维）实现了跟随层与主机两种（`offload_kqv`），主机 KV 从设备需求中扣除，主设备与输出层的处理见 [KV 放置与主设备](resources.md#kv-放置与主设备)。原生 `ggml`/`host` 提供者、Cost 排序与 Capability 未实现（见 §9）。

## 7. 风险与验证

**风险**：估算与驱动实际分配有偏差；低并发时多设备不升反降；异构比例把慢设备放进关键路径；设备/节点 ID 漂移；安装期 Fit 与运行期放置不一致；多机时版本不一致、网络安全、成员抖动导致频繁重载。

**无硬件验证**：

- 规划器是纯函数（[internal/placement](../internal/placement/placement.go)）：用 vdevice 配置做表驱动测试，覆盖各档位、降级、账本受限、副本反亲和、纪元变化后失效、清空也放不下时降档；`task multigpu:test` 汇总运行。
- 切分模式可行性：llama.cpp 只在 SYCL 实现 row split（`ggml_backend_split_buffer_type`），CUDA/Vulkan/Metal 请求 row 时规划器、llama 后端与模拟引擎都回退 layer 并写明原因，不会把 llama.cpp 无法执行的模式交出去；`TestChooseSplit`、`TestSplitModesOnProfiles`、`TestApplyOwnPlacement`、`TestVDeviceRowSplitFallback` 覆盖。
- Demand 用本地真实 GGUF 头（Qwen2.5 0.5B、Qwen3 0.6B）做黄金值；`plan`、setup、Manager 三处一致性测试。
- Cost 模型用[调研 §1.3](../.research/multi-device-modes.md#13-每种切分要传多少-推断以一个-70b-级稠密模型为例) 的手算例子做黄金值，并接入 `estimated_mib`/`measured_mib` 校准。
- 多机协议：两个本地进程 + 注入延迟/丢包的回环链路模拟节点；MLX 分布式原语可在 Linux CPU 版 libmlxc 上以 `ring` 后端做两进程冒烟 **[推断，待核]**。
- TB 侧用注入拓扑验证模型卡状态与对话框文案。

**用户多卡机器（CUDA 双卡为例，路径按实际替换）**：

```bash
LIB=lib/b13865/linux-amd64-cuda
tingly-infer -list-devices -lib $LIB
nvidia-smi topo -m                                       # NVLink / PIX / PHB / SYS
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,memory.used --format=csv
tingly-infer plan -model big.gguf -lib $LIB -offload-layers -1 -context 8192 -json
tingly-infer -model big.gguf -lib $LIB -offload-layers -1 -context 8192   # 自动放置
curl -s localhost:<port>/healthz | jq '[.models[]?.placement]'       # 逐卡 estimated_mib / measured_mib
tingly-infer -model big.gguf -lib $LIB -offload-layers -1 -devices CUDA0,CUDA1 -split 1,1
tingly-infer -model big.gguf -lib $LIB -offload-layers -1 -devices CUDA0,CUDA1 -split 1,1 -split-mode row
  # row 只在 SYCL 上生效；在 CUDA 上应正常加载，placement.split_mode=layer 且 reason 写明 row 回退（不再让 llama.cpp 抛 does not support split buffers）
tingly-infer -model big.gguf -lib $LIB -offload-layers -1 -devices CUDA0,CUDA1 -split 1,1 -split-mode tensor
tingly-infer -model big.gguf -lib $LIB -offload-layers -1 -split-mode auto   # NVLink 同型号 → tensor，否则 layer；看 placement.reason
TINGLY_TEST_DEVICES=1 YZMA_LIB=$PWD/$LIB TINGLY_QWEN=<gguf> \
  CGO_ENABLED=0 go test ./internal/runtime -run TestAutoPlacementCheckpoint -v
```

P0a 落地后的补充验收（预期写在注释里）：

```bash
# 1. 安装前探测与设备适配（与 TB 的 setup.Plan(ctx, name, setup.Host{}) 同一路径）：
#    应为 gpu cuda (detected true)，逐卡带 PCI 总线号与空闲 MiB，device.level 为 device/multi-device
tingly-infer setup --model qwen3-8b --profile auto --dry-run
tingly-infer setup --model qwen3-8b --profile auto --dry-run --json | jq '.device'
nvidia-smi --query-gpu=index,pci.bus_id,memory.free --format=csv   # 与上面的 ID/空闲量对照
# 2. plan 走共享规划器：不写 -devices/-device-count，看 JSON 的 placement 与逐卡 total_mib 是否按余量
tingly-infer plan -model big.gguf -lib $LIB -context 8192 -json | jq '{placement, devices: [.devices[] | {name, total_mib, budget_mib}]}'
# 3. 部分卸载降级：选一个单卡放不下、两卡合计也放不下的模型，应自动部分卸载而不是报错
tingly-infer -model huge.gguf -lib $LIB -offload-layers -1 -context 4096
curl -s localhost:<port>/healthz | jq '[.models[]?.placement | {level, offload_layers, devices}]'   # level=offload
# 4. 驱逐优先、无可驱逐时降档：两个模型常驻占满卡且都有请求在跑时请求第三个，应 offload 而不是 503
```

逐层估算（缺口 5）的补充验收：

```bash
# 5. plan 用张量表：weight_source 应为 tensors，逐卡 total_mib 按层分配（输出层所在卡更多）
tingly-infer plan -model big.gguf -lib $LIB -context 8192 -json | jq '{placement, weight_source: .model.weight_source, devices: [.devices[] | {name, weights_bytes, workspace_bytes, total_mib}]}'
# 6. 加载后对照估算与驱动实测：estimated_mib 与 measured_mib 偏差应在 10% 内（KV 按需创建不在 measured 中）
tingly-infer -model big.gguf -lib $LIB -offload-layers -1 -context 8192 &
curl -s localhost:<port>/healthz | jq '[.models[]?.placement.devices[] | {name, estimated_mib, measured_mib}]'
# 7. 部分卸载深度：选一个两卡放不下的模型，记录 offload_layers 与 llama.cpp 日志 "offloaded N/M layers" 一致，且无 OOM
tingly-infer -model huge.gguf -lib $LIB -offload-layers -1 -context 4096 2>&1 | grep -i offloaded
# 8. 手动比例对照：同一模型 -split 1,1 时两卡 measured_mib 之差约等于输出层大小
tingly-infer -model big.gguf -lib $LIB -offload-layers -1 -devices CUDA0,CUDA1 -split 1,1
```

设备账本与稳定 ID 的验收（P1，预期写在注释里）：

```bash
# 1. 稳定 ID：每行 id=local/ggml/<PCI 总线号>，应与 nvidia-smi 的 pci.bus_id（小写、8 位域）一致
tingly-infer -list-devices -lib $LIB
nvidia-smi --query-gpu=index,pci.bus_id --format=csv
# 同时装有 CUDA 与 Vulkan 后端的库：同一张卡出现两行，第二行带 "(same device as CUDA0)"
# 2. 账本按 ID 计费与逐卡上限：CUDA1 上限压到 4000 MiB 后，自动放置应避开或只部分使用 CUDA1
tingly-infer -models models.json -lib $LIB -offload-layers -1 -device-mib 20000 -device-context-mib 512 -device-limits CUDA1=4000
curl -s localhost:<port>/healthz | jq '[.. | .device_budget? // empty | .devices[]]'   # id / limit_mib / reserved_mib / instance_mib
curl -s localhost:<port>/metrics | grep tingly_infer_device_budget_                              # 每卡一次 limit/reserved，逐副本 instance
# 3. 跨后端去重（有 Vulkan 别名时）：一个模型用 -devices CUDA0、另一个用 -devices Vulkan0，
#    两者 reserved_mib 应相加在同一个 id 上；超过上限时第二个返回 503（device memory requires）
TINGLY_TEST_DEVICES=1 YZMA_LIB=$PWD/$LIB CGO_ENABLED=0 go test ./llama -run TestDevicesSurface -v   # 日志打印每个设备的 bus id
```

切分模式、MoE 专家下放与 KV 放主机的验收（P1/P3，预期写在注释里；无 GPU 时同样的命令加 `-vdevice <profile>` 在模拟设备上运行）：

```bash
# 1. 切分模式：status 与指标中的 split_mode 是实际传给 llama.cpp 的模式
tingly-infer -model big.gguf -lib $LIB -offload-layers -1 -devices CUDA0,CUDA1 -split 1,1 -split-mode tensor
curl -s localhost:<port>/healthz | jq '[.models[]?.placement | {split_mode, reason}]'   # tensor
curl -s localhost:<port>/metrics | grep tingly_infer_placement_info                    # split_mode="tensor"
# 自动选择：NVLink 同型号 → tensor（reason "auto: similar devices on a fast link"），PCIe → layer
task multigpu:plan MODEL=big.gguf SPLIT_MODE=auto            # 本机设备
task multigpu:plan MODEL=big.gguf SPLIT_MODE=auto PROFILE=2x-rtx3090-nvlink RESERVE_MIB=700
# 2. MoE 专家下放：llama.cpp 日志出现 "buffer type overridden to CPU"，placement.cpu_experts 与 host_mib 非零
tingly-infer -model qwen3-30b-a3b-q4_k_m.gguf -lib $LIB -offload-layers -1 -cpu-experts -1 2>&1 | grep -m3 "overridden to CPU"
tingly-infer -model qwen3-30b-a3b-q4_k_m.gguf -lib $LIB -keep-alive 1h   # 单卡放不下时自动走专家档（level=offload, offload_layers=-1）
# 单个 GGUF 不加 -keep-alive 也会自动放置（runtime.Open 在真机与 -vdevice 上都调用 Manager 的同一规划器，候选限于设备 profile 匹配的卡）
tingly-infer -model qwen3-30b-a3b-q4_k_m.gguf -lib $LIB                # 期望与 -keep-alive 相同的 level/cpu_experts，而不是整模型压到第一张卡上 OOM
tingly-infer -model qwen3-30b-a3b-q4_k_m.gguf -vdevice rtx4060-8g-32g     # 期望 level=offload、cpu_experts>0，而不是 OOM 退出
# plan 的逐卡行与 fits 结论都扣除主机上的专家；placement.host_mib 含专家、嵌入层与主机 KV
task multigpu:plan MODEL=qwen3-30b-a3b-q4_k_m.gguf PROFILE=rtx4060-8g-32g -- -context 8192   # fits:true，devices[0].weights_bytes 远小于文件
tingly-infer vdevice predict rtx4060-8g-32g -model qwen3-30b-a3b-q4_k_m.gguf -cpu-experts -1 -context 8192   # fit yes；不加 -cpu-experts 时 fit NO
# 3. KV 放主机：placement.kv_placement=host，逐卡 measured_mib 比默认少约 kv_mib，解码随上下文变慢
tingly-infer -model big.gguf -lib $LIB -offload-layers -1 -context 8192 -kv-placement host
```

完整命令与预期输出见项目共享输出目录（仓库外）的 `infer/multi-gpu-validation.md`；`task multigpu:test` 运行全部相关单元测试。

Mac（Apple Silicon）：

```bash
# setup 探测应为 metal，MTL0 为 Metal 推荐工作集：≤ 36 GB 时约统一内存的 2/3（32 GB → 21.3 GiB），更大时 3/4，device.level=device；安装后 ModelConfig.OffloadLayers=-2 (AutoMetal)
tingly-infer setup --model qwen3-4b --profile auto --dry-run --json | jq '.device'
sysctl -n hw.memsize                                               # 对照：总量 × 2/3（≤ 36 GB）或 × 3/4；llama.cpp 日志的 recommendedMaxWorkingSetSize 为准
tingly-infer plan -model qwen3-4b.gguf -lib lib/b13865/darwin-arm64-metal -json | jq '.placement'
CGO_ENABLED=0 go test ./setup ./internal/placement ./internal/runtime -run 'Detect|Fit|Plan|Place'
```

以上是当前 CLI；新类型落地后命令随之更新。

**Mac 集群基线 [文档]**：用 `mlx.launch` 加主机清单、`ring` 后端运行 mlx-lm 分布式生成，记录单机与双机的 token/s、首 token 时间与链路类型，作为 Go 实现的对拍基线。命令以 MLX/mlx-lm 当前文档为准。

结果写入 [HISTORY](../HISTORY.md) 与[路线图](roadmap.md)“显存实测校准与异构选卡验证”行。

## 8. 分阶段

并行推进，每阶段独立可交付。状态截至 2026-12-28（main 531a87f）。

| 阶段 | 内容 | 状态 | 完成标志 |
|---|---|---|---|
| P0a 单节点闭环 | §6 缺口 1–4；部分卸载降级；setup 设备适配与 GPU 探测；Plan 三处统一 | **已实现**（[#187](https://github.com/tingly-dev/tingly-infer/pull/187)、[#203](https://github.com/tingly-dev/tingly-infer/pull/203)），待真机验收 | 用户多卡机器上 layer 切分验收 |
| P0b 提供者与 vdevice | 拓扑、纪元与提供者接口；vdevice；`ggml`/`host` 原生提供者 | **部分**：vdevice V0–V4 与 Manager 纪元失效已实现（[#188](https://github.com/tingly-dev/tingly-infer/pull/188)、[#189](https://github.com/tingly-dev/tingly-infer/pull/189)、[#195](https://github.com/tingly-dev/tingly-infer/pull/195)、[#196](https://github.com/tingly-dev/tingly-infer/pull/196)、[#198](https://github.com/tingly-dev/tingly-infer/pull/198)）；原生提供者未做 | 规划器与 Manager 在 vdevice 多卡/异构拓扑上通过（已达成） |
| P1 逐张量估算与专家/组件放置 | 命名统一；稳定设备 ID 与账本；GGUF 张量表需求；MoE 专家下放；mmproj 独立放置 | **大部分已实现**：[#191](https://github.com/tingly-dev/tingly-infer/pull/191)、[#192](https://github.com/tingly-dev/tingly-infer/pull/192)、[#193](https://github.com/tingly-dev/tingly-infer/pull/193)、[#197](https://github.com/tingly-dev/tingly-infer/pull/197)；mmproj 独立放置未做 | 30B-A3B 类模型在单卡 + CPU 上实测（模拟已通过，真机待测） |
| P2 Mac 集群多机层切分 | mlx-c 分布式绑定；Go 图层边界分段；静态主机清单 + 认证；纪元与失败重载 | **未开始**（vdevice 跨节点流水线可作测试床） | 双 Mac 对拍 mlx-lm 基线 |
| P3 按需扩展 | 节点内张量并行；KV 放主机；TB5 RDMA 张量并行；草稿分离；llama.cpp RPC + 认证隧道；跨节点分离研究 | **部分**：切分模式 layer/row/tensor/auto 的规则版（[#194](https://github.com/tingly-dev/tingly-infer/pull/194)）、KV 放主机显式选项（[#199](https://github.com/tingly-dev/tingly-infer/pull/199)）、plan 参数与 `multigpu:*` 任务（[#200](https://github.com/tingly-dev/tingly-infer/pull/200)、[#201](https://github.com/tingly-dev/tingly-infer/pull/201)）；其余未开始 | 各自实测数据 |
| 观察 | 序列并行、跨节点专家并行、广域群 | 未排期 | 出现具体需求 |

## 9. 剩余工作

按依赖排列。第 1 项阻塞其余的性能结论，但不阻塞功能开发。

1. **真机验收与校准**：在用户的多卡机器上跑 §7 的命令与项目共享输出目录（仓库外）的 `infer/multi-gpu-validation.md` 清单，确认 CUDA/Vulkan 是否填写 PCI 总线号、`estimated_mib` 与 `measured_mib` 的偏差、layer/tensor（以及 SYCL 上 row；CUDA 上 row 请求应回退 layer）的实际吞吐、专家档与 KV 放主机的速度；用 `tingly-infer vdevice calibrate` 把 eval-perf 报告回灌到 vdevice 配置。目前所有吞吐数字都来自未校准的模拟（项目共享输出目录（仓库外）的 `infer/multi-gpu-results.md`）。Mac 单机的 Metal 部分同样未校准。
2. **`auto` 切分与档位的代价排序**：§3.2 的 Cost 尚未用于在候选之间排序，`auto` 是规则版（同型号 + 快速链路 → tensor）。拿到第 1 项数据后改为按 Cost 排序，并决定 KV 放主机、专家档是否进入自动档位的更多场景。
3. **原生提供者**：`ggml`/`host` 实现 `Provider`，让真机设备也有纪元与热插拔失效（目前只有 vdevice 有）。
4. **组件放置**：mmproj、草稿等组件的独立放置（§2 的 C 维）。
5. **多机（真实）**：MLX distributed（P2：mlx-c 分布式绑定、Go 图分段、静态主机清单 + 认证、成员与纪元）；llama.cpp RPC（加认证隧道，解除对 RPC 设备的排除）。
6. **草稿模型放另一张卡**：依赖投机解码解阻（[投机解码](speculative.md)在 main 531a87f 上仍标为受阻，2026-12-28 核对）。
7. **预填充/解码分离**：先同引擎同节点（`state_seq` 导出导入），跨节点或跨引擎需要 KV 中间格式，属研究项。
8. **TB5 RDMA 张量并行**：依赖第 5 项的 MLX 多机与新 macOS、TB5 硬件。
9. **TB 跟进**：TB 重新固定 infer 版本时随 #191/#192 改名，并按 §5 显示合并后的适配度；目前按用户决定暂缓。
10. **观察项**：序列并行、跨节点专家并行、广域群，出现需求再排期。

## 10. 开放问题

已关闭（保留以便追溯）：

- 抽象是否接受（原问题 1）：按 §3 实现并合并，未见异议，关闭。
- Mac 集群与 MoE 专家下放谁先（原问题 2）：专家档已落地（#197），问题失效。
- 安装前设备探测（原问题 7）：采用 (b) 系统探测（`nvidia-smi`/sysfs/Apple），#187。
- GPU Profile 自动探测（原问题 8）：Infer 空 Profile 自动探测并只在有固定运行库时采用（#187）；TB 仍在 v0.2.0，不受影响。
- 部分卸载门槛（原问题 10）：setup 已给出合并结论 `ok/slow/tight/insufficient/unknown`，“不建议”的门槛随 TB 跟进再定。
- 路由边界（原问题 4）：按决策 9 执行。
- 跨节点分离（原问题 5）：先只做同引擎，跨引擎 KV 格式列为研究项（§9 第 7 项）。

暂缓（不是关闭）：

- 默认目标与单卡选择（原问题 9）：暂时保持“容量优先、单卡选空闲最多”；真机数据回来后随 §9 第 2 项重新比较“空闲最多”与“刚好放下”。

仍需用户回答：

1. **验收硬件**：多卡机器几张卡、型号/厂商、有无 NVLink（`nvidia-smi topo -m` 的输出）？是否方便跑验收清单（§7 的命令；完整版在项目共享输出目录（仓库外）的 `infer/multi-gpu-validation.md`）？有几台 Mac、什么互联（TB4/TB5/以太网）、macOS 版本？
2. **下一步方向**：真机数据回来之前，是先开始 MLX 多机（P2），还是先做原生提供者与组件放置（§9 第 3、4 项），多机等校准之后？
3. **多机形态**（开始 P2 时需要）：第一版用静态主机清单（类似 `mlx.launch`）还是局域网自动发现（类似 exo）？节点认证用预共享密钥还是 mTLS？
4. **llama.cpp RPC**：是否作为 Linux GPU 机加入多机拓扑的路径（前提是我们包一层认证隧道）？
