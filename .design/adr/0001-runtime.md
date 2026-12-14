# ADR-0001 · 由 Infer 管理推理，计算交给可替换后端

已采用 · 2026-12-14 · [决策索引](README.md)

## 背景

模型构图和量化算子迭代快。逐个用 Go 重写会让每种新架构都依赖自研实现，完整托管给外部服务又会分散资源控制。

## 决策

对 Go 调用方保留 Runtime 和 Backend。Infer 判断模型能力、执行准入、调度、取消和计量。GoInfer 支持纯 Go CPU 路径，yzma 在进程内加载 llama.cpp 处理 GGUF 构图和解码。Infer 可关闭 CGO 构建。

## 影响

部署端无需 Python。llama.cpp 仍需要匹配的动态库，原生故障可能影响宿主进程。需要故障隔离时可选择独立 worker。

## 验证

运行 `CGO_ENABLED=0 go test ./...`，另用真实权重分别验证两个后端。交叉构建不能证明 GPU 可用。

## 相关设计

[包结构](../packages.md) · [后端与安装](../execution.md) · [模型识别](../models.md) · [早期选型](../decisions.md)
