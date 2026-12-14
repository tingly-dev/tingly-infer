# ADR-0002 · 由 TB 统一处理协议和身份

已采用 · 2026-12-14 · [决策索引](README.md)

## 背景

TB 已有鉴权、路由和多协议接口。让每次本地调用再经过 HTTP 会增加序列化开销，也需要维护两套协议行为。

## 决策

原生 provider 直接调用 Runtime.Chat。Infer 通过回调传递增量内容，通过 Result 返回用量和停止原因。TB 负责 OpenAI 和 Anthropic 的报文、令牌及身份范围。

## 影响

同一实例能为两种协议服务。独立 worker 仍可提供 OpenAI 兼容入口，原生模式无需同时启动它。TB 保持自身 CGO 构建环境。

## 验证

按照[原生接入](../../NATIVE.md#一键启动)运行 TestBoxCacheUsage，检查两个协议的普通与流式用量。

## 相关设计

[生成与协议](../generation.md) · [TB 用量](../gateway-usage.md) · [迁移](../migration.md)
