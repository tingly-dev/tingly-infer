# 多设备与多机推理：理论、取舍与抽象（讨论稿）

> 状态：**讨论中，未实现**。阅读顺序即论证顺序：先把理论方案讲全（§2–§4），再给统一抽象（§5），然后做取舍并给出供你拍板的建议（§6–§7），最后才是“现有引擎能做到哪一步”的实现映射（§8）和已发现的事实缺口（§9）。实现上的限制只影响分阶段，不用来删减前面的方案。
>
> 已落地、与本文相关的部分：[多卡分层](resources.md#多卡分层的取舍)、[自动选卡](resources.md#自动选卡与实测校准)、[行切分](resources.md#行切分)、[容量规划](resources.md#容量规划)、[多实例调度](lifecycle.md#多实例调度)、[故障隔离](isolation.md)。
>
> 标注约定：**[已核]** 在本仓库代码、固定的上游头文件或本机库符号表里核对过；**[文档]** 来自上游公开文档或公开资料，未在本机复现；**[推断]** 是我的推理或估算。

## 1. 问题与场景

用户的问题：有几张卡，单卡显存放不下模型，只能几张卡一起推理，llama.cpp 支持吗，我们怎么做。展开后，“多设备”覆盖一族问题：怎么切一个模型、开几个实例、KV 放哪、哪个阶段在哪跑、要不要跨机器。

本地优先下的四类典型用户，后文的取舍都按它们打分：

| 场景 | 典型配置 | 主要诉求 |
|---|---|---|
| **S1 单机多卡 PC** | 2–4 张消费卡（如 2×24 GB、3090+4060），PCIe 4.0，少数有 NVLink 桥 | 跑单卡放不下的模型；多个模型并存 |
| **S2 Mac 集群** | 2–4 台 Apple Silicon（统一内存 64–512 GB），Thunderbolt 4/5 或 10GbE 互联 | 把多台 Mac 的内存合起来跑超大模型（如 400B+ MoE） |
| **S3 家庭实验室混合** | 一台 Linux GPU 机 + 一两台 Mac + 笔记本，千兆/万兆以太网，可能混合厂商 | 把手头所有设备用起来；某台机器专门做预填充或草稿 |
| **S4 单卡 + CPU** | 一张 8–16 GB 卡 + 大内存 | 卡放不下时仍能跑，速度可接受 |

约束：

- 单二进制、`CGO_ENABLED=0`；根包 `infer` 与 TB 原生接入保持兼容；公开引擎/后端契约已被用户推迟，下文的“引擎能力”只作内部接口。
- TB MVP 约定：UI 极简，模型卡只显示能否运行，其余后端决定；`max_loaded` 0、按需加载、空闲 5 分钟卸载、内存压力下驱逐空闲模型。
- 我们没有多卡机器，也没有 Mac 集群。所有多设备性能结论在你的机器上验收前都只是推断。

## 2. 基本量：为什么多设备是通信问题

### 2.1 解码受内存带宽约束

单请求解码每生成一个 token，要把全部（MoE 为激活的）权重从显存读一遍。时间下限 ≈ 权重字节 ÷ 内存带宽。多设备的收益与代价都可以换算成这条式子的变化：

- 切分后每个设备读得更少，但如果设备**串行**工作（流水线），总时间不变；
- 设备**并行**工作（张量并行）才缩短单 token 时间，但每层要同步，引入通信延迟；
- 增加副本不缩短单 token 时间，只提高并发吞吐。

### 2.2 链路量级 [推断，量级参考]

| 链路 | 单向带宽 | 单次小消息延迟 | 典型出现 |
|---|---|---|---|
| 显存（GDDR6X/HBM） | 0.5–3 TB/s | — | 卡内 |
| Apple 统一内存 | 100–800 GB/s | — | Mac 内 |
| 主机 DDR4/DDR5 | 40–100 GB/s（双通道） | — | CPU 层、主机 KV |
| NVLink（消费级桥/数据中心） | ~50 / 300–900 GB/s | 数 µs | S1 少数 |
| PCIe 4.0 x16 / x8 / x4 | ~32 / 16 / 8 GB/s | ~5–20 µs（经主机中转更高） | S1 主流 |
| PCIe 5.0 x16 | ~64 GB/s | 同上 | 新平台 |
| Thunderbolt 5 RDMA | ~10 GB/s 级 | 个位到数十 µs | S2（新 macOS） |
| Thunderbolt 4 / TB 上的 IP | ~2–4 GB/s 实际 | 数十到上百 µs（TCP） | S2 |
| 10GbE / 1GbE（TCP） | 1.25 GB/s / 125 MB/s | 50–200 µs | S2、S3 |
| Wi-Fi / 互联网 | 10–100 MB/s | 毫秒到上百毫秒 | S3 笔记本、Petals |

### 2.3 每种切分要传多少 [推断，以一个 70B 级稠密模型为例]

设隐藏维 8192、80 层、GQA 8 个 KV 头 × 128 维，Q4 权重约 40 GB；f16 激活每 token 16 KiB（llama.cpp 跨后端常以 f32 传，32 KiB）；f16 KV 每 token = 2 × 80 × 8 × 128 × 2 B = 320 KiB，8K 窗口约 2.5 GiB。

| 方式 | 解码每 token 通信 | 解码每 token 同步次数 | 4K 预填充通信 | 关键约束 |
|---|---|---|---|---|
| 层切分，k 个分段 | (k−1) × 16–32 KiB | k−1 次跳转 | (k−1) × 64–128 MiB | 跳转延迟；带宽几乎无关 |
| 张量并行，N 设备 | ≈ 80 层 × 2 次 all-reduce × 16–32 KiB ≈ 2.5–5 MiB | **160 次** | ≈ 10–20 GiB | 同步延迟 × 160；预填充吃带宽 |
| 专家并行（MoE） | 每个 MoE 层 2 次 all-to-all，量随 top-k | 2 × MoE 层数 | 随 token 数线性 | 负载不均、延迟 |
| 预填充/解码分离 | 每请求一次 KV 迁移 | 1 | 4K × 320 KiB ≈ 1.25 GiB | 迁移带宽 |
| 副本 | 0 | 0 | 0 | 显存 × N |

把它代入 2×24 GB 卡（显存约 1 TB/s）：

- 层切分：两卡各读 20 GB，串行 ≈ 40 ms/token，PCIe 跳转 1 次可忽略，约 25 token/s。它不比假想的“单张 48 GB 卡”快，但让模型能跑。
- 张量并行：两卡并行各读 20 GB ≈ 20 ms，加 160 × PCIe 同步（约 10–20 µs）≈ 2–3 ms，约 40–45 token/s。同步换成 10GbE TCP（约 100 µs）就要 +16 ms，收益大半被吃掉。

结论（与引擎无关）：**层切分解决容量，张量并行解决单流速度但要求低延迟链路，副本解决并发，分离与 KV 分层解决长上下文和阶段特性。**多机时链路延迟高一到两个数量级，因此跨节点更偏向流水线，节点内才适合张量并行（与数据中心“机内 TP、机间 PP”同理）。

## 3. 模式全景

每种模式按五方面写：原理、通信、显存与计算、何时占优、失败模式。最后一行给各家叫法，只为对齐词汇。

### 3.1 部分卸载（CPU + GPU 混合）

- **原理**：前 N 层（或指定张量）放 GPU，其余在 CPU 上用主机内存计算。
- **通信**：每 token 在 GPU/CPU 边界跨 PCIe 一两次，量小；预填充时边界激活随 token 数增长。
- **显存与计算**：显存按层数线性节省；CPU 层受主机内存带宽约束（40–100 GB/s，约为显存的 1/10–1/20），速度随 CPU 层占比近线性下降。
- **何时占优**：S4；S1 中“多卡加起来也差一点”时，作为最后一档。
- **失败模式**：CPU 层多时速度断崖；主机内存压力上升，与浏览器等抢内存（我们已有[内存压力](resources.md#操作系统内存压力)响应）；mmap 权重被换出时首 token 抖动。
- **叫法**：llama.cpp `-ngl N`；Ollama `num_gpu`；LM Studio GPU offload 滑条；vLLM `cpu_offload_gb`。

### 3.2 层切分（流水线并行）

- **原理**：按层把权重与该层 KV 分到 k 个设备，激活依次流过。
- **通信**：每分段边界每 token 传一个隐藏向量；对带宽要求很低，对跳转延迟敏感但次数少（k−1）。
- **显存与计算**：权重与 KV 按比例分摊；每个设备各自需要计算缓冲（工作区）。单流时同一时刻只有一个设备在算，其余空等（流水线气泡）；多请求或预填充微批可以填满气泡。
- **何时占优**：S1 跑单卡放不下的模型；S2/S3 跨机器时几乎是唯一对延迟宽容的切法；异构设备可按能力给不等比例。
- **失败模式**：单流不提速；最慢分段决定速度；任一设备或链路故障整个实例失效；比例按显存分还是按算力分会得出不同结果（大显存的慢卡会拖慢整体）。
- **叫法**：llama.cpp `--split-mode layer` + `--tensor-split`；vLLM `pipeline_parallel_size`；Ollama 放不下时自动跨卡；LM Studio“均分/优先顺序”；exo 按内存加权的环形分段；mlx-lm pipeline 切分；Petals 按“块区间”分给不同服务器。

### 3.3 张量并行（含 llama.cpp 的 row / tensor 模式）

- **原理**：每层的矩阵按行或列切到 N 个设备，各自计算一部分，再 all-reduce（Megatron 式每层 2 次）。注意力按头切，GQA 的 KV 头数需能被 N 整除，否则复制部分 KV。
- **通信**：每 token 每层同步；量不大但次数多（§2.3 中 160 次），**延迟主导**；预填充时量随 token 数增长，**带宽主导**。
- **显存与计算**：权重和 KV 都约 1/N；所有设备同时工作，单流解码可接近 N 倍提速（受同步开销和最慢设备约束）。
- **何时占优**：S1 同型号卡、NVLink 或 PCIe 直连；S2 中 TB5 RDMA 这类低延迟链路；需要单流低延迟的交互场景。
- **失败模式**：异构卡时每层等最慢的卡；普通以太网/TCP 上同步延迟吃掉收益；all-reduce 顺序带来的浮点不确定性会让输出与单卡不逐字一致；对 KV 头数、矩阵维度有整除约束。
- **叫法**：llama.cpp `--split-mode row`（以及新的 tensor 模式，见 §8）；vLLM `tensor_parallel_size`；MLX 分布式 tensor parallel（mlx-lm `shard`）；exo 1.x 张量并行。

### 3.4 专家放置与专家并行（MoE）

- **原理**：MoE 每层有很多专家，每 token 只激活 top-k 个。可以把注意力、共享层留在快设备，专家放在其他设备（含 CPU）或均匀分到多个设备。
- **通信**：路由后把 token 激活发到专家所在设备，再收回（all-to-all）；本地放置（专家在 CPU）则是 PCIe/内存往返。
- **显存与计算**：专家通常占 MoE 权重的绝大部分；激活参数少，因此“专家在 CPU”时 CPU 每 token 只读激活的专家，代价远小于同体量稠密模型的部分卸载。
- **何时占优**：S4/S1 跑 30B-A3B、235B-A22B 这类模型（注意力上卡、专家进内存）；S2 用专家并行把超大 MoE 分到多台 Mac。
- **失败模式**：路由不均导致热点专家所在设备成为瓶颈；按张量名匹配放置，依赖模型架构命名；估算需要逐张量大小，不能用文件大小均摊。
- **叫法**：llama.cpp `--override-tensor` / `--cpu-moe` / `--n-cpu-moe`；vLLM `enable_expert_parallel`；DeepSeek/SGLang 的 EP。

### 3.5 序列/上下文并行（ring attention）

- **原理**：把一个很长的序列按位置切成块分给 N 个设备，各自持有一段 KV；注意力计算时 KV 块沿环传递，与计算重叠。
- **通信**：每个环步传一块 KV；总量 ≈ KV 总量 ×（N−1）/N，可与计算重叠。
- **显存与计算**：单序列 KV 按 N 切；对超长上下文的预填充收益最大，解码阶段收益有限。
- **何时占优**：超长上下文（100K+）文档问答、代码库级上下文，单设备放不下 KV 时。
- **失败模式**：实现复杂，需要注意力内核支持分块与重叠；短上下文时纯开销；与张量并行组合后通信叠加。
- **叫法**：Ring Attention、Striped Attention、DeepSpeed Ulysses、vLLM/SGLang context parallel。

### 3.6 KV 放置与分层卸载

- **原理**：KV 默认跟随所在层的设备；也可以放主机内存，或按冷热分层（显存 → 主机 → 磁盘 → 远端节点），恢复时回迁。
- **通信**：主机 KV 让注意力每步跨 PCIe 读 KV，或在 CPU 上算注意力；分层卸载只在换入换出时搬运。
- **显存与计算**：腾出显存给权重或更多会话；代价是注意力变慢或恢复延迟。
- **何时占优**：多会话、长会话、Agent 场景（会话之间的空闲期长）；显存刚好放下权重、放不下长窗口 KV 时。
- **失败模式**：PCIe 带宽成为注意力瓶颈；换入延迟让首 token 变慢；跨进程/跨节点 KV 需要格式与版本一致。
- **叫法**：llama.cpp `--no-kv-offload`；vLLM KV offload / LMCache；Infer 已有[分层 KV 卸载](lifecycle.md)。

### 3.7 数据并行副本

- **原理**：同一模型多个完整实例，各占一张卡、一组卡或一台机器。
- **通信**：实例之间无通信；只需路由。会话粘滞才能复用 KV。
- **显存与计算**：显存 × N；吞吐近线性提升。
- **何时占优**：S1 多卡跑中小模型、多人共享；S3 多台机器分担请求。
- **失败模式**：显存浪费；路由不感知 KV 时缓存命中下降；跨机副本的健康检查与路由属于网关职责还是 Infer 职责需要划界（见开放问题）。
- **叫法**：vLLM `data_parallel_size`；Ollama 多实例 / `OLLAMA_SCHED_SPREAD`；Infer [replicas](lifecycle.md#多实例调度)。

### 3.8 预填充/解码分离

- **原理**：预填充（算力受限）和解码（带宽受限）放在不同设备组，预填充完成后迁移 KV。
- **通信**：每请求一次 KV 迁移（§2.3：4K token 的 70B 级模型约 1.25 GiB）。
- **显存与计算**：两组设备各自按其瓶颈选型；解码组无需为长提示预留预填充工作区。
- **何时占优**：本地也有真实例子：S3 中把算力强、带宽一般的设备（如 DGX Spark 类机器或独显）用于预填充，把带宽大、内存大的设备（如 Mac Studio）用于解码。exo 公开演示过这种组合并报告了明显加速 **[文档]**。长提示 + 短输出的 Agent、RAG 场景收益最大。
- **失败模式**：KV 迁移时间可能超过节省；两端 KV 布局（量化类型、层序、头数）必须兼容，跨引擎时几乎不可能；两段调度与故障恢复更复杂。
- **叫法**：vLLM disaggregated prefill（KV connector）、DistServe、Mooncake；exo 的 prefill/decode 分离。

### 3.9 投机解码草稿分离

- **原理**：草稿模型（小）和目标模型（大）放在不同设备，草稿连续猜 k 个 token，目标一次验证。
- **通信**：每轮传 k 个 token ID 与接受结果，量极小，但每轮一次同步。
- **显存与计算**：草稿不占目标设备显存；小卡、iGPU、CPU 都可以跑草稿。
- **何时占优**：S1 中有一张小卡；S3 中有闲置的 iGPU。
- **失败模式**：跨设备同步延迟抵消加速；接受率低时纯开销；草稿与目标的词表必须一致。
- **叫法**：llama.cpp `--device-draft`、`-ngld`；本仓库[投机解码](speculative.md)当前受阻。

### 3.10 组件放置

- **原理**：一个“模型”往往由多个组件组成：文本主干、视觉/音频投影器（mmproj）、草稿、LoRA、扩散模型的文本编码器与 VAE。每个组件可以有自己的放置。
- **通信**：组件边界的张量（图像嵌入、文本条件）一次性传递，量小。
- **显存与计算**：把不常用或算力需求低的组件放 CPU 或另一张卡，为主干腾显存。
- **何时占优**：VLM、生图；S1/S4。本仓库已有先例：生图在显存不足时把文本编码器放 CPU（见[图像生成](image.md)）。
- **失败模式**：组件之间版本/精度不匹配；组件在慢设备上成为首 token 瓶颈。

### 3.11 异构设备组

- **形态**：iGPU + dGPU；同厂商不同型号；混合厂商（NVIDIA + AMD + Intel）；跨操作系统与架构（Linux x86 + macOS arm64）；跨引擎（一段 llama.cpp、一段 MLX）。
- **通信**：同一后端内由后端决定（CUDA P2P 或经主机）；跨后端只能经主机内存中转；跨 OS/引擎只能经网络与公共张量格式。
- **显存与计算**：容量可以相加，速度受最慢成员约束；比例应同时考虑显存与带宽。
- **何时占优**：S3；S1 中“一张大卡 + 一张旧卡”。注意 Vulkan 后端可以在同一后端下同时枚举不同厂商的卡，这让“混合厂商 + 同一后端”成为可能 **[推断]**。
- **失败模式**：慢成员拖垮流水线；同一张卡被两个后端（CUDA 与 Vulkan）同时枚举时会被重复计算容量（本仓库自动选卡已避免）；跨引擎时 KV 与激活格式不兼容；驱动/版本组合爆炸，难以测试。

### 3.12 多机分布式

多机不是一种新的切分方式，而是让 §3.2–§3.9 的切分跨越节点。它额外引入四个问题：**成员管理**（发现、加入、离开、心跳）、**故障域**（一台机器掉线）、**信任与安全**（激活和权重在网络上传输）、**版本与权重一致性**。

| 方案 | 切分方式 | 链路 | 成员与故障 | 安全 | 备注 |
|---|---|---|---|---|---|
| **MLX distributed** | 通信原语（all_sum、all_gather、send/recv、sum_scatter、group split）；mlx-lm 在其上实现 pipeline 与 tensor 切分 | `ring`（TCP，以太网/TB 上的 IP）、`mpi`、`jaccl`（TB5 RDMA，新版 macOS）、`nccl`（CUDA） **[文档]** | 由启动器（`mlx.launch` + 主机清单）静态组建，无动态成员 **[文档]** | 依赖网络隔离 | mlx-c 已导出这些原语 **[已核，§8.3]** |
| **exo** | 自动发现设备，按内存加权的环形流水线；新版支持张量并行与 TB5 RDMA；演示过预填充/解码分离 **[文档]** | 以太网、TB | 自动发现、动态成员 **[文档]** | 依赖局域网信任 | 产品形态最接近“家庭实验室零配置” |
| **llama.cpp RPC** | 远端 `rpc-server` 暴露其设备，客户端把它们当作本地设备参与层切分 **[文档]** | TCP | 静态地址列表；远端断开即实例失败 **[文档]** | 上游明确警告不要暴露在不可信网络 **[文档]** | 加载时把权重发到远端，可在远端缓存 **[文档]** |
| **Petals 式群** | 服务器各自承载一段连续层，客户端经路由链调用；掉线后重新路由 **[文档]** | 互联网 | 动态、容错 | 激活对服务器可见，隐私差 | 面向公网共享，延迟高 |

多机特有的失败模式：任一节点或链路掉线导致实例失效；节点间 Go/引擎/权重版本不一致导致静默错误；网络抖动让每 token 延迟不稳定；暴露端口带来的攻击面（远程执行、权重泄露）。

## 4. 正交维度

### 4.1 维度表

| 维度 | 取值 | 说明 |
|---|---|---|
| **T 拓扑范围** | 单设备 / 单节点多设备 / 多节点 | 一等维度：决定可用链路与故障域 |
| **P 实例内切分** | none / layer / tensor / expert / sequence | 可**分层组合**：例如机间 layer × 机内 tensor，层内再把专家放到 CPU |
| **O 卸载深度** | 全部上设备 / 部分（尾部在 CPU） / 全 CPU | 与 P 独立；CPU 也是一个设备 |
| **K KV 放置** | 跟随层 / 主机 / 分层（主机→磁盘→远端） / 按序列切分 | 与 P=sequence 联动 |
| **R 实例与放置** | 副本数；每副本的设备组；反亲和与故障域 | 与 P 相乘：4 卡 = 2 副本 × 每副本 2 卡 |
| **F 阶段分配** | 统一 / 预填充-解码分离 / 草稿分离 | 每个阶段各有一个放置 |
| **C 组件** | 主干 / 编码器 / 草稿 / 适配器 / 扩散组件 | 每个组件各有一个放置 |
| **H 异构度** | 同构 / 同后端异容量 / 跨后端 / 跨 OS 或架构 / 跨引擎 | 约束 P 与链路的可选值 |

横切维度：

- **决策者**：自动规划 / 手动固定 / 混合（手动限定候选设备或节点，自动算比例与层数）。
- **时变性**：静态（加载时决定直到卸载）/ 动态（设备或成员变化时重新规划；运行中迁移）。

### 4.2 组合矩阵（P × 链路）

不做范围判断，只写技术上的匹配度：**◎** 自然匹配；**○** 可行，有明确代价；**△** 可行但通常不如同场景的其他组合；**⊘** 技术上互相冲突（写明原因）。

| P \ 设备组所在链路 | 单设备 | 节点内 NVLink/PCIe 同构 | 节点内异构 / 跨后端 | 节点间低延迟（TB5 RDMA） | 节点间以太网/TB-IP | 广域网 |
|---|---|---|---|---|---|---|
| none | ◎ | ◎（作副本） | ◎（作副本） | ◎（作副本） | ◎（作副本） | ◎（作副本） |
| layer | ⊘ 只有一个设备 | ◎ | ○ 慢段拖速；跨后端经主机中转 | ◎ | ◎ | ○ 延迟高（Petals） |
| tensor | ⊘ | ◎ 有 NVLink 时最佳；PCIe ○ | △ 每层等最慢成员 | ○ | △ 160 次同步 × TCP 延迟 | △ 不实用 |
| expert | ○ 专家进 CPU | ◎ | ○ | ◎ | ○ all-to-all 延迟 | △ |
| sequence | ⊘ | ○ 超长上下文 | △ | ○ | △ | △ |

### 4.3 其他维度之间

- **P=tensor × K=主机**：每层都要把 KV 从主机搬到 N 张卡，○ 带宽吃紧。
- **P=sequence × K=跟随层**：天然一致（KV 按位置切）；与 K=分层卸载组合时要分块换入，○。
- **F=分离 × H=跨引擎**：KV 格式不通用，⊘（除非定义中间格式）；同引擎跨节点 ○，代价是每请求一次 KV 迁移。
- **F=草稿分离 × 任意 P**：正交，◎；跨节点时每轮同步延迟决定收益，○。
- **R 副本 × P=layer**：副本设备组不重叠时 ◎；重叠时 ○（显存够、负载低才划算，本仓库已有“副本避让”）。
- **C 组件 × 任意**：正交，◎。
- **统一内存设备**（Apple、多数 iGPU）：节点内 P 恒为 none；跨节点（S2）时它是 layer/tensor/expert 的一个成员。
- **O=部分 × T=多节点**：远端节点的 CPU 尾部 ○，但不如把那些层放到远端的 GPU。

### 4.4 分层组合

真实部署是一棵树，而不是在每个维度上取一个扁平值：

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

抽象必须能表达这棵树，单机单卡只是退化情况。

## 5. 抽象与词汇

目标：**今天只实现单节点子集，但类型和词汇不需要因为多节点、分离或专家放置而重做。**

### 5.1 拓扑

- **Node（节点）**：一个运行 Infer 的进程宿主。属性：稳定 ID、OS/架构、主机内存（总量/可用）、可用引擎与版本、权重摘要清单、地址、信任凭据、所属故障域。本机是 ID 为 `local` 的节点。
- **Device（设备）**：节点内一个可分配内存的计算单元。ID 是 `节点/后端/稳定标识`，稳定标识优先 PCI 总线号（llama.cpp 的设备属性提供 **[已核]**），没有时用后端名加序号。属性：类型（独显/集显/统一内存/CPU/加速器）、后端、总量/空闲、带宽与算力等级（可测、可估）、是否与主机共享内存。**CPU 也是设备**，用来统一表达部分卸载和专家下放。
- **Link（链路）**：两个端点（设备或节点）之间的连接。属性：类型（同一内存/NVLink/PCIe/TB-RDMA/TB-IP/以太网/Wi-Fi/广域）、带宽、延迟、来源（探测/实测/假设）。节点内链路多数由类型推断，节点间链路可实测。
- **Topology（拓扑）**：节点、设备、链路构成的图，带一个**纪元号**。成员或设备变化时纪元递增，所有放置都绑定在某个纪元上。

### 5.2 需求、适配与代价

- **Demand（需求）**：与设备无关，从模型元数据算出。
  - 内存：逐张量权重（区分注意力、专家、输出头、嵌入）、每 token KV 字节（按 KV 类型）、每上下文计算工作区、组件（mmproj、LoRA、草稿）。
  - 通信：每个层边界每 token 的激活字节、张量并行每层同步次数与字节、MoE 每层 all-to-all 量、KV 迁移字节（用于分离）。
  - 约束：KV 头数、矩阵维度的整除性（张量并行）、专家数（专家并行）。
- **Fit（适配度）**：只回答“内存上放不放得下、要用到哪一档”，按档位从好到差：
  1. `device`：单设备全放下；
  2. `multi-device`：节点内多设备切分全放下；
  3. `offload`：需要部分层或专家放 CPU；
  4. `cpu`：只能 CPU；
  5. `multi-node`：本节点放不下，但纳入其他节点能放下；
  6. `insufficient`：已知的所有资源都放不下。

  `multi-node` 是否参与排序由 Policy 决定，默认不跨节点（见 §6 决策）。
- **Cost（代价）**：给一个候选放置估算每 token 解码时间与预填充吞吐：各分段“读字节 ÷ 带宽”之和（串行）或最大值（并行），加上通信“字节 ÷ 带宽 + 次数 × 延迟”。**Fit 决定可行性，Cost 用于在可行候选之间排序。**估算可以粗，但要能被实测校准（我们已经记录 `estimated_mib` 与 `measured_mib`）。

### 5.3 放置与部署

- **Partition（切分）**：一个树节点：`none` | `layer(ratios)` | `tensor(ratios)` | `expert(rule)` | `sequence(blocks)`，子节点是更低层级的切分。`expert(rule)` 的规则例如“预算内的专家上卡，其余放 CPU”。
- **DeviceGroup（设备组）**：一个切分节点作用的有序设备列表。组内的约束（同后端、是否允许 CPU 尾部、是否允许跨节点）来自引擎能力与 Policy。
- **Placement（放置）**：一个实例的完整落位：切分树 + 卸载深度 + KV 放置与卸载层级 + 每个阶段（预填充/解码/草稿）与组件的子放置 + 拓扑纪元。它就是运行时执行的值，也是 `Status.placement` 报告的值。
- **Deployment（部署）**：一个模型 ID 的副本数、每个副本的 Placement，以及反亲和与故障域规则。
- **Plan（规划）**：输入 Demand、Topology 快照、账本剩余、已加载实例与 Policy，输出 Fit 与按 Cost 排序的候选 Placement。安装前（静态探测或用户提供的拓扑）与加载时（实时空闲量）调用同一个函数，只是输入快照不同。

### 5.4 策略与能力

- **Policy（策略）**：决策者维度。默认 `auto`；可选：候选设备/节点白名单、允许的档位上限（是否允许多设备、部分卸载、专家下放、跨节点）、优化目标（容量优先/单流延迟优先/吞吐优先）、最低链路要求。手动 Placement 覆盖一切，规划器只校验不改写。
- **Capability（引擎能力）**：引擎声明它能实现哪些切分（及组合深度）、能否跨后端、能否把 KV 放主机、能否导出/导入 KV、能否作为远端分段、能否枚举设备。规划器只在能力交集里搜索。它是内部接口，遵守公开后端契约推迟的决定。

### 5.5 成员、故障与信任（多节点时启用，单节点时退化为常量）

- **成员**：节点通过显式配置或局域网发现加入；心跳维持；离开或超时使拓扑纪元递增。
- **故障**：放置在其纪元失效时，实例转为失败；Manager 沿用现有“卸载 → 重新规划 → 重新加载”的路径，在途请求按现有规则失败（不重放生成）。副本按故障域分散。
- **信任**：节点之间必须认证（预共享密钥或 mTLS），权重按固定摘要校验（沿用 [hfcache](../hfcache/) 的固定摘要），引擎版本不一致时拒绝组建。
- **与现有隔离的关系**：本仓库已有“每个副本一个 llama.cpp 子进程，经匿名管道 + gob 协议通信”的[故障隔离](isolation.md)。远端节点可以视为“通过网络连接的 worker”，传输从管道换成认证后的流即可复用同一套帧协议 **[推断]**。

### 5.6 Go 类型草案（名称待讨论，只示意形状）

```go
// 根包 infer
type NodeID string
type Device struct {
    ID       string // node/backend/stable-id, e.g. local/CUDA/0000:c1:00.0
    Node     NodeID
    Name     string // engine name, e.g. CUDA0
    Backend  string
    Kind     string // gpu, igpu, unified, cpu, accel
    TotalBytes, FreeBytes uint64
    MemBandwidth float64 // bytes/s, 0 = unknown
}
type Link struct {
    A, B      string // device or node IDs
    Kind      string // same-memory, nvlink, pcie, tb-rdma, tb-ip, ethernet, wifi, wan
    Bandwidth float64
    Latency   time.Duration
    Source    string // probed, measured, assumed
}
type Topology struct {
    Epoch   uint64
    Nodes   []Node
    Devices []Device
    Links   []Link
}
func LocalTopology(lib string) (Topology, error) // 单节点：设备 + 推断的链路

type Partition struct {
    Kind     string   // none, layer, tensor, expert, sequence
    Devices  []string // the group
    Ratios   []float64
    Rule     string   // expert placement rule
    Children []Partition
}
type Placement struct {
    Epoch     uint64
    Root      Partition
    GPULayers int    // offload depth
    KV        string // follow, host, tiered
    Draft     *Placement
    Prefill   *Placement // nil = same as decode
}
type PlacementPolicy struct {
    Devices   []string // allow-list, empty = all local
    MaxLevel  string   // device, multi-device, offload, cpu, multi-node
    Objective string   // capacity, latency, throughput
}
// ModelConfig 增加 Placement *PlacementPolicy；现有 GPULayers/GPUDevice/GPUSplit/GPUSplitMode 仍是手动放置。

// setup
type DeviceFit struct {
    Level     string // device, multi-device, offload, cpu, multi-node, insufficient
    Placement *infer.Placement
    NeedBytes, OfferBytes uint64
    Reason    string
}
// Host 增加 Topology；ModelPlan 增加 Device DeviceFit。
```

### 5.7 与现有组件的关系

- **setup.Plan**：在 RAM 判断旁增加 `DeviceFit`。安装期结果只用于展示和选择运行时，**最终放置在加载时决定**，因为空闲量随其他模型变化。
- **Result.ModelConfig**：GPU Profile 下默认交给规划器（设置卸载深度与 Policy），不写死设备名。
- **Manager**：每次冷启动调用 Plan（现有 `place` 相当于“单节点、P∈{none, layer}”的子集）；ErrBusy 驱逐、重试语义不变；拓扑纪元变化时把受影响实例标记为待重载。
- **VRAM 账本**：按 Placement 的逐设备份额扣费；CPU 设备的份额进入内存压力的视野。
- **副本**：Deployment 级反亲和，按设备或节点故障域。
- **内存压力**：部分卸载与专家下放的实例占主机内存，压力驱逐的估算释放量应按 CPU 份额计算。
- **`tingly-infer plan`**：直接调用同一个 Plan，消除与 Manager 的两套数字（见 §9）。

### 5.8 自动规划的默认搜索

规划器枚举候选并按 Cost 排序，默认目标“容量优先，其次单流延迟”。在默认 Policy 下，偏好顺序与 Ollama、LM Studio 的用户预期一致：

1. 单设备全放下（选空闲最多的，与同模型副本反亲和）；
2. 节点内多设备：同构且链路快时比较 tensor 与 layer 的 Cost，否则 layer，比例按“扣除工作区后的余量”并参考带宽；
3. MoE：注意力与共享层上设备，超出预算的专家放 CPU；
4. 部分卸载：取能放下的最大层数；
5. 全 CPU；
6. Policy 允许跨节点时，再考虑多节点 layer（节点内可嵌套 tensor）；
7. `insufficient`。

每一步先扣 10% 驱动余量和账本剩余；“清空空闲模型就能放下”时返回 Busy 交给 Manager 驱逐，“清空也放不下”时降一档，而不是逐个驱逐其他模型。

## 6. 取舍

### 6.1 逐模式评估

价值按 §1 场景打分（★ 低 / ★★ 中 / ★★★ 高）；复杂度与风险是我们实现与维护的代价。

| 模式 | S1 单机多卡 | S2 Mac 集群 | S3 混合实验室 | S4 单卡+CPU | 复杂度 | 主要风险 | 依赖 |
|---|---|---|---|---|---|---|---|
| 部分卸载降级 | ★★ | — | ★ | ★★★ | 低 | 速度预期管理 | 逐层估算 |
| 节点内层切分 | ★★★ | — | ★★ | — | 低（已实现） | 实卡未验收 | 多卡验收机 |
| 节点内张量并行 | ★★（同构+快链路） | — | ★ | — | 中 | 同构要求；输出非逐字一致 | 上游 tensor 模式成熟度 |
| 专家下放 CPU | ★★★（大 MoE） | — | ★★ | ★★★ | 中 | 张量名匹配随架构变 | 逐张量估算；绑定 tensor override |
| 专家并行（多设备/节点） | ★ | ★★ | ★ | — | 高 | 负载不均 | 引擎支持 |
| 序列/上下文并行 | ★ | ★ | ★ | — | 高 | 内核支持 | 引擎支持 |
| KV 放主机 | ★★ | — | ★ | ★★ | 低 | 注意力变慢 | 绑定开关 |
| KV 分层卸载 | ★★ | ★★ | ★★ | ★★ | 已有 | — | — |
| 副本 × 设备组 | ★★ | ★ | ★★ | — | 已有 | 显存浪费 | — |
| 预填充/解码分离（同节点） | ★ | — | — | — | 中 | KV 迁移抵消收益 | KV 导出导入 |
| 预填充/解码分离（跨节点） | — | ★ | ★★★（GPU 机 + Mac） | — | 高 | 两端 KV 格式兼容 | 同引擎或中间格式；成员管理 |
| 草稿分离 | ★★ | ★ | ★★ | ★ | 中 | 同步抵消加速 | 投机解码解阻 |
| 组件放置 | ★★ | ★ | ★ | ★★ | 低–中 | — | 组件级估算 |
| 混合厂商（同后端，如 Vulkan） | ★ | — | ★★ | — | 中 | 驱动组合难测 | 混合机器 |
| 跨后端单实例 | ★ | — | ★ | — | 中 | 经主机中转慢 | 引擎支持 |
| 多机层切分（MLX ring/TB） | — | ★★★ | ★★ | — | 高 | 成员、安全、版本一致 | MLX distributed 绑定；Go 图分段 |
| 多机张量并行（MLX TB5 RDMA） | — | ★★★（单流速度） | — | — | 高 | 新 macOS、TB5 硬件 | 同上 + jaccl |
| 多机（llama.cpp RPC） | — | — | ★★（跨 OS 的 GPU 机） | — | 中 | 上游自述不安全 | 加认证隧道 |
| 广域群（Petals 式） | — | — | ★ | — | 很高 | 隐私、延迟 | — |

### 6.2 建议的决策（待你确认）

不否决任何模式，只给出顺序建议和理由。

- **决策 1：抽象一次到位，实现分档推进。**采用 §5 的 Topology/Partition 树/Placement/Deployment/Demand/Fit/Cost/Policy/Capability。第一批代码只填单节点子集，但公开类型按树形与节点 ID 设计。理由：你要求的“抽象不重做”；单节点只是 `Node=local`、树深为 1 的退化。
- **决策 2（建议“现在”）：单节点基础闭环。**GPU 自动接通（§9 缺口 1）、部分卸载降级、`setup.Plan` 的设备适配、Plan 三处统一、节点内层切分验收。理由：S1/S4 价值最高、复杂度最低，并且是 TB 能用上 GPU 的前提。
- **决策 3（建议“下一步”）：MoE 专家下放 CPU 与组件放置。**理由：本地跑大 MoE 的最大杠杆（S1/S4 ★★★），llama.cpp 已有底层机制，代价主要是逐张量估算。
- **决策 4（建议“下一步”）：Mac 集群的多机层切分，基于 MLX distributed。**理由：S2 价值 ★★★，你明确点名 MLX 多机；mlx-c 已导出通信原语（§8.3），我们的 MLX 路线本来就是“Go 构图 + mlx-c 运行时”，分段只是在 Go 图的层边界加 send/recv。成员管理先用静态主机清单（与 `mlx.launch` 一致），动态发现推后。
- **决策 5（建议“稍后”）：多机张量并行（TB5 RDMA）、节点内张量并行进自动规划、跨节点预填充/解码分离、草稿分离、KV 放主机。**理由：都有真实价值，但依赖新硬件、上游成熟度或前面的基础设施；其中 S3 的“GPU 机预填充 + Mac 解码”要求跨引擎 KV 格式，单列为研究项。
- **决策 6（建议“稍后”，可按需求提前）：llama.cpp RPC 跨机。**理由：可以让 S3 中 Linux GPU 机加入 Mac 以外的拓扑，但上游自述不安全，必须包一层认证隧道；与 MLX 多机共用同一套成员与信任模型。
- **决策 7（建议“观察”）：序列并行、专家并行跨节点、Petals 式广域群。**理由：本地场景收益有限或复杂度很高；抽象已能表达，等出现具体需求再排期。
- **决策 8：多机的路由边界。**建议“一个实例内部跨节点”由 Infer 负责（它是放置的一部分），“多个独立实例之间的路由”保持在 TB（与“网关功能属于 TB”的既定方向一致）。

## 7. TB 集成

- **配置**：TB `infer` 配置已透传 `gpu_layers/gpu_device/gpu_split/gpu_split_mode` 与 `profile`。新增字段默认全自动，不需要 UI；高级用户手写 YAML 覆盖。多机时增加一个节点清单（地址 + 凭据），默认空（单机）。
- **模型卡**：只显示合并后的一个状态。`device`/`multi-device` →“可运行”；`offload` →“可运行（较慢）”；有 GPU 时 `cpu` →“仅 CPU（较慢）”；`multi-node` →“需要多台设备”；`insufficient` →“内存不足”。RAM 与显存合并判断。
- **安装对话框**：只在需要时加一行说明，例如“将使用 2 张显卡”“部分在 CPU 上运行，速度较慢”“将使用 2 台 Mac”。不出现比例、层数、链路。
- **重新规划**：TB 启动、Profile 变化、设备或节点成员变化时重新计算模型卡状态；运行中的变化由 Manager 在下次冷启动处理。
- **加载策略不变**：`max_loaded` 0、按需加载、空闲 5 分钟卸载、压力驱逐。多设备、多节点实例仍是一个实例，驱逐粒度不变。

## 8. 实现映射（与上文抽象分开）

本节只回答“现有引擎能填哪些格子”。它影响分阶段，不改变 §3–§6 的结论。

### 8.1 llama.cpp b13368（核对本仓库固定的上游头文件 `llama/headers/`）

| 能力 | 头文件中的依据 | 结论 |
|---|---|---|
| 切分模式 | `enum llama_split_mode`：`NONE`、`LAYER`、`ROW`（注释：“use tensor parallelism if supported”）、`TENSOR = 3` | **[已核]** 存在独立的 tensor 模式；`ggml_backend_dev_type` 还新增了 `META`：“wrapping multiple other devices for tensor parallelism”。成熟度与适用后端未核 |
| 设备与比例 | `llama_model_params.devices`、`main_gpu`、`tensor_split`（按 `llama_max_devices()`） | **[已核]** |
| 逐张量放置 | `tensor_buft_overrides`（`pattern` → `buft`），`llama_max_tensor_buft_overrides()` | **[已核]** 专家下放 CPU、组件级放置的底层机制 |
| KV 位置 | `llama_context_params.offload_kqv`（“including the KV cache”）、`op_offload`、`kv_unified`、`swa_full` | **[已核]** KV 可留主机 |
| KV 导出导入 | `llama_state_seq_get_data` / set | **[已核]** 分层卸载已在用；分离式迁移的构件（同引擎同版本） |
| 设备属性 | `ggml_backend_dev_props.device_id`（PCI 总线号）、`ggml_backend_dev_memory`、设备类型 GPU/IGPU/ACCEL/META | **[已核]** 稳定设备 ID 可得 |
| 草稿 | 草稿上下文与目标上下文配对（`ctx_other`）、NextN / DFlash 接口 | **[已核]** 接口存在；草稿是独立模型，可独立选设备 **[推断]** |
| RPC | `llama_supports_rpc()` | **[已核]** 存在；客户端/服务端用法 **[文档]** |
| 上游自动适配 | public `llama.h` 中**没有** `params_fit` 类接口 | **[已核]**（未出现）；上游的自动适配逻辑若存在，应在 common 层，不在我们绑定的公开 ABI 里 **[推断]** |
| 多后端共存 | `ggml_backend_load_all_from_path`、`ggml_backend_sched` 多后端调度 | **[已核]** 跨后端调度存在；性能未测 |

### 8.2 Infer 当前绑定与运行时

- **已暴露 [已核]**：`ModelParams` 的 `NGpuLayers`、`MainGPU`、`SplitMode`（生成代码含 `SplitModeTensor` 常量）、`Devices`、`TensorSplit`；`ContextParams` 的 `OffloadKQV`、`OpOffload`、`KVUnified`、`SWAFull`；`StateSeqGetData/SetData`。
- **运行时实际使用 [已核]**：`applyOwnPlacement` 单卡 `SplitModeNone`、多卡 layer 或 row、`MainGPU=0`（[own.go](../internal/backend/llamacpp/own.go)）；`CPUOptions.GPUSplitMode` 只接受 layer/row；`OffloadKQV` 随卸载打开；拒绝跨后端、排除 RPC（[devices.go](../internal/backend/llamacpp/devices.go)）。
- **自动放置 [已核]**：Manager 冷启动时，对 `GPULayers` 为 -1 或正数且未指定设备的实例，按空闲量选单卡或同后端多卡层切分，10% 余量、账本取小、副本避让、ErrNoPlacement 触发驱逐（[placement.go](../internal/runtime/placement.go)）。即 §5.8 第 1、2 步（只有 layer）。
- **未暴露 [已核]**：`tensor_buft_overrides`、设备 `device_id`、tensor 模式、RPC 设备、草稿模型的独立放置。

### 8.3 MLX / mlx-c

- **mlx-c 导出了分布式原语 [已核]**：本机缓存的 Linux `libmlxc.so`（mlxgo 对拍所用）动态符号表含 `mlx_distributed_init`、`mlx_distributed_init_with_all_gather`、`mlx_distributed_is_available`、`mlx_distributed_group_new/split/get_rank/get_size/free`、`mlx_distributed_all_sum/all_gather/all_max/all_min/sum_scatter`、`mlx_distributed_send/recv/recv_like`、`mlx_distributed_clear_backends`。C++ 层 `init(bool, std::string backend)` 说明后端可按名选择。**未核**：该缓存库与固定提交 `3a68346…` 是否完全一致；macOS 构建上的 `jaccl` 可用性。
- **后端 [文档]**：`ring`（TCP）、`mpi`、`jaccl`（TB5 RDMA，新版 macOS）、`nccl`（CUDA）。
- **mlx-lm 的切分是 Python 层实现 [文档]**：tensor 切分（分片线性层 + all_sum）与 pipeline（按层分段 + send/recv）都在 Python 模型代码里。我们的 MLX 路线在 Go 里从 config + 权重构图（[MLX](mlx.md)），因此需要在 Go 图构建中实现同样的分片/分段，mlx-c 提供通信原语即可 **[推断]**。
- **Infer 当前 [已核]**：Go 的 mlx 绑定没有分布式相关函数；MLX 单机为单设备（统一内存）。
- **启动与成员 [文档]**：上游用 `mlx.launch` 加主机清单静态组建；我们需要自己的成员与认证层（§5.5）。

### 8.4 GoInfer

- **[已核]**：CPU 为主；实验性 cuda/metal 后端只支持单设备，且要求 `parallel=1`、无会话、无批处理（[options.go](../internal/runtime/options.go) `validateDevice`）。无多设备能力。
- 作为抽象的一个“Capability = 单设备 CPU”实现即可，不建议在 GoInfer 上投入多设备。

### 8.5 覆盖矩阵

✓ 引擎具备且 Infer 已接；◐ 引擎具备、Infer 未接或未验收；○ 需要我们在其原语之上实现；✗ 无。

| 格子 | llama.cpp b13368 | MLX / mlx-c | GoInfer |
|---|---|---|---|
| 单设备 | ✓（自动选卡） | ✓ | ✓ CPU；◐ cuda/metal 实验 |
| 部分卸载（层） | ◐ 手动 ✓，自动降级 ✗ | ✗（统一内存，无意义） | ✗ |
| 节点内层切分 | ✓ 手动+自动，实卡未验收 | ✗ 单机单设备 | ✗ |
| 节点内张量并行 | ◐ row 可配未验收；tensor 模式未接 | ✗ | ✗ |
| 专家下放 CPU | ◐ `tensor_buft_overrides` 未接 | ✗ | ✗（Inkling 专家仅 CPU） |
| KV 放主机 | ◐ `offload_kqv` 已绑定未开放 | ✗ | — |
| KV 分层卸载 | ✓ | ◐ | — |
| 副本 | ✓ | ✓（Manager） | ✓ |
| 草稿分离 | ◐ 接口在，投机解码受阻 | ○ | ✗ |
| 组件放置 | ◐ mmproj 设备未单独选择 | — | — |
| 跨后端单实例 | ◐ 上游调度器支持，Infer 主动拒绝 | — | — |
| 多机层切分 | ◐ RPC（需认证隧道） | ○ send/recv + Go 图分段 | ✗ |
| 多机张量并行 | ✗（RPC 只做设备级） **[推断]** | ○ all_sum + Go 分片线性层 | ✗ |
| 预填充/解码分离 | ○ `state_seq` 导出导入（同引擎） | ○ | ✗ |
| 跨引擎分离 | ✗ 无公共 KV 格式 | ✗ | ✗ |

## 9. 已发现的事实缺口（当前 main，5f7c0db）

这些是现状问题，与上面的取舍无关，无论选哪条路线都要先处理：

1. **TB 路径实际不用 GPU [已核]**：`setup.DetectHost` 的 Profile 固定为 `cpu`（[host.go](../setup/host.go)）；`Result.ModelConfig` 不设置 `GPULayers`（[result.go](../setup/result.go)）。TB 未显式配置 profile 时，即使有 CUDA 卡也会安装 CPU 运行时并在 CPU 上运行。TB 的注释写“empty detects it”，实际探测结果总是 cpu。
2. **自动放置没有部分卸载降级 [已核]**：`choosePlacement` 只有“全放下”或返回错误（[placement.go](../internal/runtime/placement.go)）；部分卸载只能手动指定层数。
3. **setup.Plan 只有 RAM 判断 [已核]**：`ModelPlan` 只有 `RAM catalog.RAMFit`（[plan.go](../setup/plan.go)）；设备枚举 `LlamaGPUs` 需要已安装的原生库，安装前无法得到显存。
4. **`plan` 命令与 Manager 两套数字 [已核]**：`FitCapacity` 把权重与 KV 按设备数**均分**，并对所有设备用同一预算（[capacity.go](../internal/runtime/capacity.go)）；Manager 按每卡**空闲量比例**切分。异容量多卡时两者结论可能不同。
5. **估算按文件大小均摊 [已核]**：权重取 GGUF 文件大小、按层数比例折算，不读逐张量大小，无法区分专家、输出头与注意力，专家放置的估算无从谈起。
6. **设备 ID 不稳定 [已核]**：放置与账本使用引擎设备名（如 `CUDA0`），没有使用 PCI 总线号；重启或插拔后编号可能漂移。

## 10. 风险与验证

**风险**：估算与驱动实际分配有偏差；多设备在低并发时不升反降；异构比例把慢设备放进关键路径；设备/节点 ID 漂移；安装期 Fit 与运行期放置不一致（模型卡说能跑但加载失败）；多机时版本不一致、网络安全、成员抖动导致频繁重载。

**没有硬件时的验证**：

- 规划器是纯函数：用假拓扑（设备 + 链路 + 节点）做表驱动测试，覆盖各档位、降级、账本受限、副本反亲和、纪元变化后失效、清空也放不下时降档而非驱逐。现有 `TestChoosePlacement` 的 `gpuView` 可扩展。
- Demand 用本地真实 GGUF 头（Qwen2.5 0.5B、Qwen3 0.6B 等）做黄金值；`plan`、`setup.Plan`、Manager 三处输出一致性测试。
- Cost 模型用 §2.3 的手算例子做黄金值，并用已有的 `estimated_mib`/`measured_mib` 做校准接口。
- 多机协议：用两个本地进程 + 注入延迟/丢包的回环链路模拟节点；MLX 分布式原语可在 Linux CPU 版 libmlxc 上用 `ring` 后端做两进程冒烟 **[推断，待核]**。
- TB 侧用注入的拓扑验证模型卡状态和对话框文案。

**你的多卡机器（以 CUDA 双卡为例，路径按实际替换）**：

```bash
LIB=lib/b13368/linux-amd64-cuda
tingly-infer -list-gpus -lib $LIB                        # 设备名与空闲量
nvidia-smi topo -m                                       # 卡间链路：NVLink / PIX / PHB / SYS
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,memory.used --format=csv
tingly-infer plan -model big.gguf -lib $LIB -gpu-layers -1 -context 8192 -json
# 自动放置：不写 -gpu-device，看 /healthz 的 placement（估算 vs 实测逐卡 MiB）
tingly-infer -model big.gguf -lib $LIB -gpu-layers -1 -context 8192
curl -s localhost:<port>/healthz | jq '.placement'
# 手动对照：layer 与 row，比较单流 token/s 与逐卡显存
tingly-infer -model big.gguf -lib $LIB -gpu-layers -1 -gpu-device CUDA0,CUDA1 -gpu-split 1,1
tingly-infer -model big.gguf -lib $LIB -gpu-layers -1 -gpu-device CUDA0,CUDA1 -gpu-split 1,1 -gpu-split-mode row
TINGLY_TEST_GPUS=1 YZMA_LIB=$PWD/$LIB TINGLY_QWEN=<gguf> \
  CGO_ENABLED=0 go test ./internal/runtime -run TestAutoPlacementCheckpoint -v
```

**Mac 集群（建立参照基线，命令以 MLX/mlx-lm 当前文档为准）[文档]**：用 `mlx.launch` 加主机清单，以 `ring` 后端运行 mlx-lm 的分布式生成，记录单机与双机的 token/s、首 token 时间、链路类型（TB/以太网）。这组数字作为我们 Go 实现的对拍基线。

结果写入 [HISTORY](../HISTORY.md) 与路线图“显存实测校准与异构选卡验证”行。

## 11. 分阶段（建议，随 §6.2 决策调整）

| 阶段 | 内容 | 完成标志 |
|---|---|---|
| P0 抽象与单节点闭环 | §5 类型（单节点子集）；§9 缺口 1–4；部分卸载降级；setup 设备适配；TB 模型卡状态 | 假拓扑测试；Plan 三处一致；你的多卡机器上 layer 切分验收 |
| P1 逐张量估算与专家/组件放置 | Demand 读 GGUF 张量表；绑定 `tensor_buft_overrides`；MoE 专家下放；mmproj 独立放置；稳定设备 ID | 30B-A3B 类模型在单卡 + CPU 上可运行并有实测 |
| P2 Mac 集群多机层切分 | mlx-c 分布式绑定；Go 图在层边界分段；静态主机清单 + 认证；拓扑纪元与失败重载 | 双 Mac 对拍 mlx-lm 基线 |
| P3 按需扩展 | 节点内张量并行进入自动规划；TB5 RDMA 张量并行；KV 放主机；草稿分离；llama.cpp RPC + 认证隧道；跨节点分离研究 | 各自的实测数据 |
| 观察 | 序列并行、跨节点专家并行、广域群 | 出现具体需求 |

## 12. 开放问题

1. **抽象**：是否接受 §5 的拓扑（Node/Device/Link + 纪元）、切分树、Placement/Deployment、Fit 与 Cost 分离、Policy/Capability 这套抽象？Fit 的六档是否合适？
2. **决策 4 的优先级**：Mac 集群多机（MLX distributed）放在“下一步”（P2）是否合适？是否要排在 MoE 专家下放之前？
3. **多机的形态**：第一版是静态主机清单（类似 `mlx.launch`），还是要求局域网自动发现（类似 exo）？节点之间的认证用预共享密钥还是 mTLS？
4. **路由边界（决策 8）**：实例内跨节点归 Infer、实例间路由归 TB，是否同意？
5. **跨节点预填充/解码分离**（GPU 机预填充 + Mac 解码）：要不要立项研究跨引擎 KV 中间格式，还是先只做同引擎？
6. **llama.cpp RPC**：要不要作为 S3（Linux GPU 机加入拓扑）的路径，前提是我们包一层认证隧道？
7. **安装前的设备探测**：(a) 先装小运行时包只做枚举；(b) 读 `nvidia-smi`/sysfs/IOKit 等系统信息（无 cgo，按厂商实现）；(c) 安装前只给 RAM 判断，装完再给设备判断。选哪个？
8. **GPU Profile 自动探测**：TB 默认是否自动选择 cuda/amd（会下载数百 MB 的 CUDA 运行时），还是保持 cpu、由用户切换？
9. **默认目标**：自动规划默认“容量优先”还是“单流延迟优先”？单卡放得下时选“空闲最多”（现状，分散负载）还是“刚好放下”（把大卡留给大模型）？
10. **部分卸载的门槛**：CPU 层占比超过多少时，模型卡从“较慢”改为“不建议”？
11. **验收硬件**：你的多卡机器是几张卡、什么型号/厂商、有无 NVLink（`nvidia-smi topo -m` 的输出最好）？有没有两台以上的 Mac，用什么互联（TB4/TB5/以太网）、macOS 版本？
