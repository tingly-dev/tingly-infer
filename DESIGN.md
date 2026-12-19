# Tingly Infer 设计文档

[设计索引](.design/README.md)按主题组织架构决策、实现细节和验证方法；任务状态统一记录在[路线图](.design/roadmap.md)。全部主题以设计索引为准，常用入口：

- [控制面与能力契约](.design/control.md) · [模型生命周期、调度与 KV 会话](.design/lifecycle.md) · [包边界](.design/packages.md)
- [计算后端与硬件](.design/execution.md) · [模型识别与多模态](.design/models.md) · [模板](.design/templates.md)
- [生成、工具与网关协议](.design/generation.md) · [网关用量](.design/gateway-usage.md) · [KV 前缀复用与缓存](.design/prefix.md)
- [资源管理、显存与内存压力](.design/resources.md) · [Metal](.design/metal.md) · [故障隔离](.design/isolation.md)
- [评测框架](.design/eval.md) · [性能评测与回归](.design/benchmarks.md) · [后端对拍与依赖迁移基线](.design/parity.md)
- [观测、日志与请求追踪](.design/observability.md) · [安全边界](.design/security.md) · [输入解析模糊测试](.design/fuzzing.md)
- [首次运行与模型目录](.design/setup.md) · [离线与内网部署](.design/bundle.md) · [第三方组件声明与许可](.design/licensing.md)
- [图像生成与编辑](.design/image.md) · [MLX 接入与 Go 图构建](.design/mlx.md) · [投机解码（受阻）](.design/speculative.md)
- [yzma 退役记录](.design/yzma-retirement.md) · [独立仓库迁移](.design/migration.md) · [M0–M7 原始设计决策和验收计划](.design/decisions.md)
