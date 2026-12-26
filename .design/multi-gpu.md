# 多设备推理：模式、正交维度与抽象（讨论稿）

> 状态：**讨论中，未实现**。本文先整理多设备推理有哪些模式、可以拆成哪些正交维度、我们用什么抽象和词汇，与具体引擎无关。llama.cpp、MLX、GoInfer 能否支持是[实现映射](#7-实现映射与抽象分开)问题，单独放在后面。已落地的部分见[多卡分层](resources.md#多卡分层的取舍)、[自动选卡](resources.md#自动选卡与实测校准)、[行切分](resources.md#行切分)和[容量规划](resources.md#容量规划)。

## 1. 问题

用户有几张卡，单卡显存放不下一个模型，希望几张卡一起跑；TB 接入时只想在模型卡片上显示“能不能跑”，其余由后端决定（见 TB MVP 约定：`max_loaded` 0、按需加载、空闲 5 分钟卸载、内存压力下驱逐空闲模型）。

“多卡”在业界包含很多互不相同的东西：切模型、开副本、把 KV 放到别处、把预填充和解码分开、把草稿模型放到另一张卡。混在一起讨论容易出现“llama.cpp 支持多卡吗”这种无法回答的问题。所以先拆开。

约束：

- 本地优先（单机、消费级 8–24 GB 卡、Apple Silicon、小团队），不是数据中心服务。vLLM 只作词汇参考，不是集成目标。
- `CGO_ENABLED=0`；根包 `infer` 与 TB 原生接入保持兼容；公开引擎/后端契约已被用户推迟，本文的引擎能力描述只作内部接口。
- 我们没有多卡机器，所有多卡结论在用户的机器上验收之前都只是推断。

## 2. 多设备模式调研

下表用业界常见叫法描述每种模式，引擎列只用来对齐词汇，不代表我们会照搬。引擎行为来自各项目公开文档与参数名，未在本机逐一复核版本。

| 模式 | 做什么 | 解决什么 | 代价 | 各家叫法（词汇参考） |
|---|---|---|---|---|
| **层切分 / 流水线切分** | 按层把权重分到多张卡，激活顺序流过各卡 | 单卡放不下 | 单请求延迟≈各卡串行，卡间只传激活（小）；并发低时其余卡空等 | llama.cpp `--split-mode layer` + `--tensor-split`；vLLM `pipeline_parallel_size`；Ollama 放不下时自动跨卡；LM Studio “split evenly / priority order”；exo 按内存比例分层 |
| **张量并行 / 行切分** | 每层的矩阵按行或列拆到多卡，每层后 all-reduce | 放不下 + 单请求提速 | 每层都要跨卡同步，依赖 NVLink/PCIe 带宽；同构卡才划算 | llama.cpp `--split-mode row`；vLLM `tensor_parallel_size`；MLX 分布式 tensor parallel（跨 Mac） |
| **专家放置 / 专家并行（MoE）** | 把专家张量放在不同设备（含 CPU），注意力与共享层留在快卡 | 大 MoE 模型（如 30B-A3B）在小显存卡上可跑 | 路由到慢设备的专家拖慢；放置粒度是张量而非层 | llama.cpp `--override-tensor` / `--cpu-moe` / `--n-cpu-moe`；vLLM `enable_expert_parallel` |
| **KV 放置与卸载** | KV 跟随所在层，或集中放主机内存 / 磁盘，按需回迁 | 长上下文、多会话 | 主机侧 KV 让注意力走 PCIe 或 CPU | llama.cpp `--no-kv-offload`；vLLM KV offload / LMCache；Infer 已有[分层 KV 卸载](lifecycle.md) |
| **部分卸载（CPU+GPU 混合）** | 前 N 层上 GPU，其余留 CPU | 消费级最常见：一张卡也放不全 | 速度随 CPU 层数近线性下降 | llama.cpp `-ngl N`；Ollama `num_gpu`；LM Studio GPU offload 滑条；vLLM `cpu_offload_gb` |
| **数据并行副本** | 同一模型多个完整实例，各占一张（或一组）卡 | 并发吞吐 | 显存翻倍；会话亲和才能复用 KV | vLLM `data_parallel_size`；Ollama `OLLAMA_SCHED_SPREAD`/多实例；Infer 已有 [replicas](lifecycle.md#多实例调度) |
| **预填充/解码分离** | 预填充在一组设备，解码在另一组，KV 在两者间传输 | 数据中心长提示 + 高并发 | 需要 KV 传输通道，单机小规模收益很小 | vLLM disaggregated prefill（KV connector） |
| **异构设备组** | iGPU+dGPU、不同型号、不同厂商、CPU 作为一层 | 把手里所有内存都用上 | 慢设备决定流水线速度；跨厂商通常不能在同一后端里同步 | llama.cpp 可同时加载 CUDA/Vulkan 等多个后端；LM Studio 可逐卡启用；exo 跨 Mac/Linux 异构 |
| **草稿模型放另一张卡** | 投机解码的草稿模型和目标模型分开放 | 小卡跑草稿、大卡跑目标 | 两卡同步每轮 | llama.cpp `--device-draft` / `-ngld` |
| **跨机器** | 设备不在同一台机器（RPC、ring） | 单机内存不够 | 网络延迟；安全面扩大 | llama.cpp RPC 后端；exo；MLX distributed（ring/MPI，Thunderbolt） |

观察：

- **Ollama / LM Studio 的产品形态**最接近我们：默认“单卡能放就单卡，放不下才跨卡，再放不下就部分卸载”，用户最多看到一个滑条或开关。这和 TB 的极简 UI 一致。
- **vLLM 的四个维度**（TP/PP/DP/EP）正好说明“切分方式”和“实例数”是两件事，可以相乘。
- **MLX** 的单机只有一个统一内存 GPU，“多卡”在 Apple 上只意味着跨机分布式，对我们来说不属于单机问题。

## 3. 正交维度

把上面的模式拆成六个互相独立的维度。一个具体部署是每个维度各取一个值。

| 维度 | 取值 | 说明 |
|---|---|---|
| **D1 实例内切分** Partition | `none` / `layer` / `tensor` / `expert` | 一个模型实例的权重如何分到设备组。`expert` 可与 `layer` 叠加（层按层分，专家另放） |
| **D2 卸载深度** Offload | 全部上设备 / 前 N 层上设备 / 全 CPU | 与 D1 独立：`none`+部分卸载 = 单卡 CPU 混合；`layer`+部分卸载 = 多卡且仍有层在 CPU |
| **D3 KV 位置** KV | 跟随层 / 主机内存 / 分层回迁（主机→磁盘） | 跟随层是默认；主机 KV 用显存换速度 |
| **D4 实例数与放置** Instances | 1 / N 副本；每个副本一个设备组；副本间反亲和 | 与 D1 相乘：4 卡上可以是 2 副本 × 每副本 2 卡层切分 |
| **D5 阶段分配** Phase | 统一 / 预填充与解码分离 / 草稿在别组 | 大多数本地场景取“统一” |
| **D6 设备组构成** Group | 单设备 / 同后端同型号 / 同后端异容量 / 跨后端 / 含 CPU 层 | 约束 D1 可取的值 |

另有一个横切维度 **决策者**：自动规划 / 手动固定 / 混合（手动限定候选设备，自动算比例和层数）。它不改变部署形态，只决定谁填上面的值。

### 组合矩阵

✓ 有意义；△ 可行但收益存疑；✗ 排除（理由列出）。

| D1 切分 \ D6 设备组 | 单设备 | 同后端同型号 | 同后端异容量 | 跨后端 | 含 CPU 层 |
|---|---|---|---|---|---|
| none | ✓ 默认 | ✓（多副本时） | ✓（多副本时） | — | ✓ 即部分卸载 |
| layer | ✗ 无可切 | ✓ | ✓ 按空闲比例 | △ 跨后端流水线，激活经主机内存中转 | ✓ 层切分 + 尾部 CPU |
| tensor | ✗ | △ 需高带宽互联才快 | ✗ 每层同步被慢卡拖住 | ✗ 无共同的 all-reduce | ✗ |
| expert | ✓ 专家放 CPU | ✓ | ✓ | △ | ✓ 主要场景 |

其他维度间的约束：

- D3=主机 KV 与 D1=tensor 组合时每层都要把 KV 搬回多卡，✗。
- D5=分离 需要 KV 跨设备传输与两套调度，单机小规模收益低，整体排除。
- D5=草稿在别组 与任意 D1 正交，但要求两个实例同进程或低开销通信，△。
- D4 副本 × D1 layer：每个副本的设备组互不重叠时 ✓；重叠时只在显存够且负载低时 △（与现有“副本避让”一致）。
- 统一内存设备（Apple、多数 iGPU）上 D1 恒为 none；它与独显同组时只作为 △ 的“慢层”。

## 4. 抽象与词汇

以下名词在文档、代码、状态字段和 TB 文案里统一使用。

- **Device（设备）**：一个可分配内存的计算单元。属性：稳定 ID（后端 + 引擎给出的名字，例如 `CUDA0`；有 UUID 时优先 UUID，避免重启后编号漂移）、后端、类型（独显 / 集显 / 统一内存 / CPU）、总量与空闲量、是否与主机共享内存。CPU 也是设备，用来统一表达部分卸载。
- **DeviceGroup（设备组）**：有序设备列表，一个实例的所有权重只落在一个组里。组内顺序即层的顺序。组的约束（同后端、是否允许 CPU 尾部）由引擎能力给出。
- **Partition（切分策略）**：D1 的值加参数：`layer` 带每设备比例，`tensor` 带比例，`expert` 带“专家去哪个设备”的规则（例如“超出部分放 CPU”）。
- **Placement（放置）**：一个实例的完整落位 = 设备组 + 切分策略 + 卸载层数 + KV 位置（+ 可选草稿设备组）。这是运行时真正执行的值，也是 `Status.placement` 报告的值。
- **Deployment（部署）**：一个模型 ID 的副本数和每个副本的 Placement，以及反亲和规则。
- **Demand（需求）**：与设备无关的资源需求：逐层权重字节（来自 GGUF 张量表，不再按文件大小均摊）、输出头与嵌入、每 token KV 字节（按 KV 类型）、每上下文工作区、投影器与 LoRA。
- **Fit（适配度）**：Demand 对一组设备的判断，分级：
  1. `gpu`：单设备全放下；
  2. `multi-gpu`：需要多设备切分才全放下；
  3. `partial`：只能部分层上设备，其余 CPU；
  4. `cpu`：只能 CPU（含无 GPU）；
  5. `insufficient`：主机内存也不够。

  每一级附带推荐的 Placement 和预期速度等级（粗分，不承诺 token/s）。
- **Plan（规划）**：给定 Demand、设备快照、账本剩余、已加载实例和策略，输出 Fit 与 Placement。安装前（无原生库）和加载时（有实时空闲量）用同一个函数，只是输入的设备快照来源不同。
- **Policy（策略）**：决策者维度。`auto`（默认）、可选的候选设备白名单、是否允许多卡、是否允许部分卸载、是否允许专家下放 CPU；手动 Placement 覆盖一切。
- **Capability（引擎能力）**：引擎声明它能填哪些矩阵格子（支持哪些 Partition、组内是否可跨后端、能否把 KV 放主机、能否枚举设备）。规划器只在能力交集里搜索。它是内部接口，不进入公开 API（遵守公开后端契约推迟的决定）。

### 决策规则（自动规划的默认偏好）

按顺序尝试，第一个放得下的胜出，与 Ollama/LM Studio 的用户预期一致：

1. 单设备全放下 → 选空闲最多的设备（与同模型其他副本反亲和）。
2. 同后端多设备层切分全放下 → 按空闲量从大到小加卡，比例取扣除每卡工作区后的余量；尽量少用卡。
3. MoE 且引擎支持专家下放 → 注意力和共享层全上 GPU，超出的专家放 CPU（后续阶段）。
4. 部分卸载 → 在单设备或多设备组上取能放下的最大层数，余下留 CPU。
5. 全 CPU。
6. 主机内存也不够 → `insufficient`。

每一步都先扣 10% 驱动余量和共享账本剩余；“放不下但清空空闲模型能放下”时返回 Busy 由 Manager 驱逐，“清空也放不下”时直接降一级而不是驱逐。

### 与现有组件的关系

- **setup.Plan**：在 RAM 判断旁增加设备维度的 Fit。安装前没有原生库，设备快照来自轻量探测（见[开放问题](#11-开放问题)）或调用方传入。
- **ModelConfig**：现有 `GPULayers/GPUDevice/GPUSplit/GPUSplitMode` 继续作为“手动 Placement”。新增的只是“交给规划器”的明确表达，见 §5。
- **Manager**：每次冷启动调用 Plan（现在的 `place` 是其中第 1、2 步的实现）；驱逐、ErrBusy、重试语义不变。
- **VRAM 账本**：按 Placement 的逐设备份额扣费，CPU 设备的份额进主机内存压力的视野。
- **副本**：Deployment 级反亲和；每个副本单独 Plan。
- **内存压力**：部分卸载与全 CPU 的实例占主机内存，压力驱逐时它们的估算释放量应按 CPU 份额而非文件大小。

## 5. 公开 API 草案（不绑定引擎）

只列形状，名称待讨论。

```go
// 根包
type Device struct {
    ID, Name, Backend string   // ID 稳定；Name 为引擎名，如 CUDA0
    Kind              string   // gpu, igpu, unified, cpu
    TotalBytes, FreeBytes uint64
}
func ListDevices(lib string) ([]Device, error) // 取代/包装现有 LlamaGPUs

type PlacementPolicy struct {
    Auto          bool     // ModelConfig 未填手动字段时默认 true
    Devices       []string // 候选白名单，空表示全部
    AllowMulti    bool     // 默认 true
    AllowPartial  bool     // 默认 true
    AllowCPUExperts bool   // 后续
}
// ModelConfig 增加 Placement *PlacementPolicy；手动 GPU 字段优先。

// setup
type Host struct { /* 现有字段 */ ; Devices []infer.Device; DevicesKnown bool }
type DeviceFit struct {
    Level     string   // gpu, multi-gpu, partial, cpu, insufficient
    Devices   []string // 推荐设备组
    Split     []uint64
    GPULayers int
    NeedBytes, OfferBytes uint64
    Reason    string   // 给人看的一句话
}
type ModelPlan struct { /* 现有字段 */ ; Device DeviceFit }
// Result.ModelConfig：Profile 为 GPU 且 Fit≥partial 时，填 GPULayers=-1/N 并启用自动放置；
// 不写死设备名（设备在加载时才最终确定，避免安装时与运行时快照不一致）。
```

要点：

- 安装期 Fit 只用于展示和选运行时；**最终放置在加载时决定**，因为空闲量随其他模型变化。
- 手动配置永远可用，规划器不改写手动字段，只校验。
- `plan` 命令、`setup.Plan` 与 Manager 共用一套 Demand/Plan，避免三套数字（当前 `plan` 多卡按层均分，Manager 按空闲比例，见 §7）。

## 6. TB 集成

- **配置**：TB `infer` 配置已透传 `gpu_layers/gpu_device/gpu_split/gpu_split_mode` 与 `profile`。新增不需要 UI 的字段，默认全自动；高级用户仍可手写 YAML。
- **卡片徽标**：现在只按 RAM 判定（`catalog.CheckRAM`）。改为显示 Fit 级别的合并结果：`gpu`/`multi-gpu` 都显示“可运行”，`partial` 显示“可运行（较慢）”，`cpu` 在有 GPU 的机器上显示“仅 CPU（较慢）”，`insufficient` 显示“内存不足”。RAM 与 VRAM 合并成一个判断，用户不需要区分。
- **安装对话框**：只在 Fit=`multi-gpu` 或 `partial` 时加一行说明，例如“将使用 2 张显卡”“部分在 CPU 上运行，速度较慢”。不出现比例、层数。
- **重新规划**：TB 启动、Profile 变化、设备数量或总显存变化时重新计算徽标；运行中设备变化由 Manager 在下次冷启动自然处理。
- **加载策略不变**：`max_loaded` 0、按需加载、空闲 5 分钟卸载、压力驱逐。多卡实例只是占用多张卡的一个实例，驱逐粒度仍是实例。

## 7. 实现映射（与抽象分开）

本节回答“底层能填哪些格子”，基于本仓库 main（5f7c0db）代码与 llama.cpp b13368 的公开参数；标“推断”的未在本机验证。

### 已有（Infer）

- 有序设备列表、比例、层数、layer/row 切分写入 `llama_model_params`，单卡 `SplitModeNone`，多卡 `MainGPU=0`（[own.go](../internal/backend/llamacpp/own.go) `applyOwnPlacement`）；拒绝跨后端、排除 RPC（[devices.go](../internal/backend/llamacpp/devices.go)）。
- 自动放置：`GPULayers` 为 -1 或正数且未指定设备时，Manager 冷启动按空闲量选单卡或同后端多卡层切分，10% 余量、账本取小、副本避让、ErrNoPlacement 驱动驱逐（[placement.go](../internal/runtime/placement.go)）。即决策规则的第 1、2 步。
- 逐卡原子账本（[vram.go](../internal/memory/vram.go)）、加载前后空闲量记录到 `Status.placement`。
- 容量规划命令 `tingly-infer plan`，估算公式见[容量规划](resources.md#容量规划)。

### 矩阵覆盖

| 格子 | llama.cpp b13368（上游） | Infer 已接 | MLX | GoInfer |
|---|---|---|---|---|
| none / 单设备 | ✓ | ✓ 自动选卡 | ✓（统一内存单设备） | CPU；cuda/metal 实验后端仅单设备 |
| none + 部分卸载 | ✓ `n_gpu_layers` | 手动 ✓，**自动 ✗**（放不下直接报错，不降级） | — | — |
| layer 多卡 | ✓ | ✓ 手动 + 自动 | ✗ 单机无多 GPU | ✗ |
| tensor（row） | ✓ `split_mode=row`（CUDA 为主，推断） | 可配置，未实卡验证，自动规划不选 | 仅跨机分布式 | ✗ |
| expert 下放 CPU | ✓ tensor buffer override（推断：`tensor_buft_overrides`） | ✗ 绑定未暴露 | — | Inkling 原生专家仅 CPU |
| KV 放主机 | ✓ `offload_kqv=false` | ✗（`OffloadKQV` 随层数固定打开） | — | — |
| 草稿在别组 | ✓ 草稿模型独立设备参数（推断） | ✗（[投机解码](speculative.md)受阻） | — | — |
| 跨后端组 | 上游可多后端共存 | ✗ 主动拒绝 | — | — |
| 上游自动适配 | 新版上游有按空闲显存自动调层数/比例的 fit 逻辑（推断，需核对 b13368 头文件） | ✗ 未绑定；我们自己的规划器优先，可作对照 | — | — |
| 跨机器 | RPC | ✗ 排除 | distributed | — |

### 缺口（按影响排序）

1. **TB 路径根本没上 GPU**：`setup.DetectHost` 的 Profile 固定为 `cpu`（[host.go](../setup/host.go)），`Result.ModelConfig` 不设 `GPULayers`（[result.go](../setup/result.go)），TB 未显式配置 profile 时即使有 CUDA 卡也装 CPU 运行时、跑 CPU。多卡的前提是先把单卡自动化接通。
2. **没有部分卸载降级**：自动放置只有“全放下”或失败，消费级最常见的情况没覆盖。
3. **setup.Plan 无设备 Fit**：只有 RAM；且设备枚举 `LlamaGPUs` 需要已安装的原生库，安装前无法知道显存（鸡生蛋）。
4. **估算粗**：权重按文件大小均摊到层，不读张量表；`plan` 多卡均分与 Manager 按空闲比例不一致。
5. MoE 专家下放、KV 放主机、草稿设备：绑定层未暴露。

## 8. 范围

| 模式 | 结论 | 理由 |
|---|---|---|
| 单设备自动 + 部分卸载降级 | **现在** | 消费级主场景；TB 徽标依赖它 |
| 同后端多卡层切分（含异容量） | **现在**（已实现，补验证与规划统一） | 本次需求的核心 |
| 副本 × 设备组放置 | **现在**（已实现） | 多卡并发 |
| 自动规划 + 手动覆盖 | **现在** | TB 极简 UI 的前提 |
| MoE 专家下放 CPU | **稍后** | 本地跑大 MoE 价值高，需绑定 tensor override 和逐张量估算 |
| 张量/行切分 | **稍后**（保留手动开关） | 依赖互联，消费级多卡多为 PCIe，收益待实测 |
| KV 放主机 | **稍后** | 长上下文需要时再开 |
| 草稿模型放另一张卡 | **稍后** | 跟随投机解码解阻 |
| iGPU+dGPU、跨厂商单实例 | **不做**（作为副本放置可以） | 慢设备拖垮流水线；跨后端同步复杂 |
| 预填充/解码分离 | **不做** | 数据中心场景 |
| 跨机器（RPC / exo / MLX distributed） | **不做** | 本地单机范围；安全面扩大 |

## 9. 风险与验证

**风险**：估算与驱动实际分配有偏差（输出头、计算图缓冲、驱动缓存）；多卡层切分在低并发时速度不升反降；异容量比例算法可能把慢卡放进组；设备编号在重启或热插拔后漂移；TB 安装期 Fit 与运行期放置不一致造成“徽标说能跑但加载失败”。

**无多卡环境下的验证**：

- 规划器纯函数用假设备表驱动（现有 `TestChoosePlacement` 的 `gpuView`），覆盖：单卡/多卡/异容量/部分卸载降级/账本受限/副本反亲和/清空也放不下时降级而非驱逐。
- Demand 用真实 GGUF 头（Qwen2.5 0.5B 等本地权重）做黄金值；`plan`、`setup.Plan`、Manager 三处输出一致性测试。
- TB 侧用注入的 Host.Devices 验证徽标与对话框文案。

**用户多卡机器上的验收命令**（以 CUDA 双卡为例，路径按实际替换）：

```bash
LIB=lib/b13368/linux-amd64-cuda
tingly-infer -list-gpus -lib $LIB                        # 设备名与空闲量
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
tingly-infer plan -model big.gguf -lib $LIB -gpu-layers -1 -context 8192 -json
# 自动放置：不写 -gpu-device，观察 /healthz 的 placement（估算 vs 实测逐卡 MiB）
tingly-infer -model big.gguf -lib $LIB -gpu-layers -1 -context 8192
curl -s localhost:<port>/healthz | jq '.placement'
# 手动对照：固定两卡与比例，比较吞吐
tingly-infer -model big.gguf -lib $LIB -gpu-layers -1 -gpu-device CUDA0,CUDA1 -gpu-split 1,1
TINGLY_TEST_GPUS=1 YZMA_LIB=$PWD/$LIB TINGLY_QWEN=<gguf> \
  CGO_ENABLED=0 go test ./internal/runtime -run TestAutoPlacementCheckpoint -v
```

记录：每卡估算与实测差、单卡 vs 双卡 token/s、row 与 layer 对比，写入 [HISTORY](../HISTORY.md) 和路线图“显存实测校准与异构选卡验证”行。

## 10. 分阶段

1. **P0 单卡自动接通**：GPU Profile 探测、`Result.ModelConfig` 默认自动放置、部分卸载降级、`setup.Plan` 设备 Fit、TB 徽标。没有这一步，多卡对 TB 用户不可见。
2. **P1 多卡统一**：抽出共享 Plan（`plan`/setup/Manager 一致），逐层张量估算，用户机器上验收双卡层切分。
3. **P2 MoE 专家下放**：绑定 tensor override，规划器第 3 步。
4. **P3 按需**：KV 放主机、草稿设备、row 切分自动选择（有实测数据后）。

## 11. 开放问题

1. **词汇与抽象**：Device / DeviceGroup / Partition / Placement / Deployment / Demand / Fit / Policy 这套名字是否接受？Fit 的五级是否合适？
2. **范围**：MoE 专家下放 CPU 放在“稍后”还是提到 P1？（本地跑 30B-A3B 这类模型很依赖它。）
3. **安装前的设备探测**：没装原生库时怎么知道显存？选项：(a) 先装小的 CPU/Vulkan 包只做枚举；(b) 读 `nvidia-smi`/sysfs 等系统信息（无 cgo，但按厂商分别实现）；(c) 安装前只显示 RAM，装完运行时再出 VRAM 徽标。
4. **GPU Profile 自动探测**：TB 默认 Profile 是否应自动选 cuda/amd（会触发数百 MB 的 CUDA 运行时下载），还是保持 cpu、由用户在设置里切换？
5. **多卡偏好**：单卡能放下时选“空闲最多”（分散负载，现状）还是“刚好放下”（把大卡留给大模型）？
6. **部分卸载的门槛**：CPU 层占比多高时不再推荐（例如超过 50% 时徽标显示“较慢”还是“不建议”）？
7. **row/张量切分**：保持手动开关不进自动规划，可以吗？
8. **验收机器**：你的多卡机器是几张、什么型号/厂商、有无 NVLink？这决定 P1 的验收矩阵。
