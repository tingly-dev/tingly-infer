# vdevice 调研：同类模拟器与仓库内已有替身

> 配套设计见 [.design/vdevice.md](../.design/vdevice.md)。本文只记录旁证，不做决策。
>
> 标注：**[已核]** 在本仓库或 TB 仓库中核对过；**[文档，未复核]** 来自公开资料的记忆，未在本次联网复核，引用前需核对。

## 1. 仓库内已有的模拟（vdevice 要收敛的对象）

| 位置 | 模拟了什么 | 局限 |
|---|---|---|
| `internal/runtime/placement_test.go` `fakeGPUs` **[已核]** | 设备总量/占用；加载按估算的 90% 扣占用，关闭时归还；Manager 的 `gpus`/`open` 钩子注入 | 只有容量；无时间、无链路、无故障；只在一个测试文件里可用 |
| `internal/runtime/memory_pressure_test.go` `fakePressureProbe` **[已核]** | 主机内存读数序列 | 与设备、模型占用无关联 |
| `internal/runtime/isolation_test.go` `fakeWorkerModel/Generate` **[已核]** | 隔离 worker 内的假模型 | 无时序模型；故障需逐测试手写 |
| `internal/memory/device_test.go`（`TestDeviceBudget`）**[已核，文档提及]** | 并发争用下的账本 | 纯账本，无驱动真相 |
| TinyStories / GoInfer CPU **[已核]** | 真实生成 | 无设备概念 |

结论：替身已经证明 Manager 的钩子足以注入虚拟设备（`gpus`、`probe`、`open`、`resolve` 都是字段），缺的是一个统一、带时间和故障的实现。

## 2. TB vmodel（同源思路）**[已核]**

`/home/x0079/tingly-box/vmodel`：协议正确的虚拟模型，既支撑生产的 `/virtual/v1/*`（演示、上手、干跑），也作为测试的进程内上游。可借鉴：

- **注册纪律**：生产默认注册表只放面向用户的演示项，测试夹具用显式的 `Register*Mocks` 选择加入 → vdevice 的内置 profile 只放有代表性的硬件，测试专用的极端设备由测试自建。
- **错误注入分阶段**：`ErrorStagePreContent` vs `ErrorStageMidStream`，并说明哪种必须/不得重试 → vdevice 的 OOM 分 `load|context|decode` 阶段，对应不同的恢复语义。
- **统一定义 + 期望**：`spec` 下一份 YAML 同时描述模型行为与 `expect` → vdevice 场景文件的 `expect` 段。
- **脚本化多会话**（`vmodel/script`）：按轨道路由并发会话 → vdevice 用提示哈希而非到达顺序决定内容，以在并发下保持确定。

## 3. 外部同类工作 **[文档，未复核]**

| 项目 | 做法 | 对我们的意义 |
|---|---|---|
| Vidur（Microsoft，MLSys 2024） | 对算子做剖面测量，再离散事件模拟 LLM 服务调度，用于搜索部署配置 | 保真度高但需要每种硬件的算子剖面；我们没有硬件，roofline + 校准更合适 |
| LLMServingSim 等服务模拟器 | 模拟批处理/调度与硬件的协同 | 面向数据中心，规模与范围超出本地优先 |
| LLM-Viewer / roofline 分析类工具 | 按带宽与算力上界估算预填充、解码时间 | 与 vdevice §6.3 的公式同类，可作为量级对照 |
| Run:ai `fake-gpu-operator`、Kubernetes KWOK | 在无 GPU/无真实节点的集群里伪造 GPU 资源与节点，用于测试调度器 | 与 vdevice 的 V0 定位最接近：只伪造资源与状态，不执行计算 |

## 4. 取舍记录

- 不做算子级剖面：没有硬件可剖，且管理逻辑测试不需要那种精度。
- 不复用外部模拟器：Python 实现、面向数据中心，与单二进制 Go、`CGO_ENABLED=0` 不符。
- 时序公式与 multi-gpu 的 Cost 共享纯函数、参数来源分开，避免“规划器测自己”的同义反复。
