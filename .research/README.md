# Tingly Infer 调研索引

[设计索引](../.design/README.md) · [路线图](../.design/roadmap.md)

`.research/` 记录调研与证据：问题空间里有哪些做法、外部系统怎么做、我们依赖的引擎实际提供什么。取舍、抽象和分阶段放在 [.design](../.design/README.md)，并链接回这里。

文件按主题命名，使用小写英文词组和连字符。证据标注统一为：**[已核]** 在本仓库代码、固定的上游头文件或本机库里核对过；**[文档]** 来自上游公开文档，未在本机复现；**[推断]** 是推理或估算。引擎升级后需要重新核对标为 [已核] 的内容。

| 主题 | 内容 | 对应设计 |
|---|---|---|
| [多设备模式调研](multi-device-modes.md) | 带宽与通信量、链路量级；层/张量/专家/序列并行、KV 放置、副本、预填充解码分离、草稿、组件放置、异构；多机（MLX distributed、exo、llama.cpp RPC、Petals） | [多设备与多机推理](../.design/multi-gpu.md) |
| [vdevice 同类调研](vdevice-prior-art.md) | 仓库内已有测试替身、TB vmodel 的可借鉴做法、外部推理模拟器（Vidur、LLMServingSim、roofline 工具、fake-gpu-operator/KWOK） | [vdevice](../.design/vdevice.md) |
| [多设备引擎能力映射](multi-device-engines.md) | llama.cpp b13368 头文件、mlx-c 分布式符号、Infer 当前绑定、覆盖矩阵（含 vdevice 可测范围） | [多设备与多机推理](../.design/multi-gpu.md) |
| [GoInfer 与 aikit 使用清单](goinfer-usage.md) | Go 1.27 门槛来源、直接 import 与传递依赖、上游代码量、自研替代现状 | [GoInfer 退役计划](../.design/goinfer-retirement.md) |
