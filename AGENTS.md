# Tingly Infer 协作指南

本文件适用于整个仓库。开始前用 `git status -sb` 确认工作区状态，从[设计索引](.design/README.md)查找与任务相关的主题。保留用户已有的改动。

## 记录设计决策

- 设计文档直接放在 `.design/`，按主题用小写英文和连字符命名，例如 `gateway-usage.md`。不用顺序编号或里程碑作文件名前缀，也不另建 ADR 目录。
- 先补充已有主题。新主题在[设计索引](.design/README.md)登记，链接到相关实现和验证方法。
- 调研与证据放在 `.research/`，同样按主题命名并在[调研索引](.research/README.md)登记：模式原理、外部系统做法、引擎能力核对等。`.design/` 只记录我们的决定、抽象、分阶段和待定问题，并链接到对应调研。
- 保留 ADR 的核心信息，按内容灵活组织。说明问题、约束、考虑过的方案、选择理由、代价和如何验证。改变决策时说明旧方案的局限和替换原因，保留可追溯的提交或文档链接。
- [README.md](README.md) 以英文为默认入口，[README.zh-CN.md](README.zh-CN.md) 是内容一致的中文版本；两者同时更新。其余详细文档用中文维护：详细操作放在[使用指南](GUIDE.md)、[原生接入](NATIVE.md)或[动态库指南](LLAMA.md)，里程碑与实测记录放在 [HISTORY.md](HISTORY.md)。

## 保持架构边界

- 正式发布前允许破坏性变更，不强制保持根包 `infer` 公开 API 与 TB 原生接入的兼容，改动时同步调整 TB；正式发布由用户另行通知。新增实现按[包职责](.design/packages.md)放入对应模块。
- TB 负责身份、鉴权、路由和对外协议，原生接入直接调用 Go API。Infer 提供推理、流式回调、用量和缓存机制。缓存范围由调用方提供，详见[前缀复用](.design/prefix.md)。
- Infer 管理模型生命周期、准入、调度与资源预算。计算经自持 `llama` 包加载的 llama.cpp 执行（另有实验性 MLX 与 vdevice 模拟引擎）；没有纯 Go 推理后端，无原生库的测试与 CI 使用模拟引擎。保持 Infer 支持 `CGO_ENABLED=0`，TB 沿用自身构建配置。
- 接入模型时先检查 GGUF 元数据和[通用模板](.design/templates.md)能力。只有确认通用路径无法表达模型差异时，才增加专用逻辑并补充回归用例。

## 验证与提交

- 使用 Go 1.27 和 Task v3。在仓库根目录运行 `task --list` 查看已有任务。
- Go 改动对涉及的文件执行 `gofmt`，运行 `CGO_ENABLED=0 go test ./...` 和 `go vet ./...`。并发改动在支持的环境中对相关包运行 `CGO_ENABLED=1 go test -race`。内循环用 `task check:changed`（即 `go run ./script/check changed`）：按 git 变更或显式包路径只对受影响包运行 fmt/tidy/vet/cross/test，涉及文档或生成器输入时补跑 docs/generated，无法判定范围时回退到完整 `all`；可用 `--base <ref>` 指定基线。提交前和 CI 使用完整快速集 `task check`（即 `go run ./script/check all`，CI 使用同一组子命令）；单项检查用 `task check:test` 等，说明与耗时见 [script/check/README.md](script/check/README.md)。
- 按改动范围验证真实模型、缓存、流式输出或 TB 双协议。区分交叉构建、动态库加载与实机推理，明确未验证项。仅修改文档时运行 `task docs:check`，检查相对链接、锚点、任务名与设计索引。
- 提交前检查 `git diff --cached --check` 和暂存内容。按独立变更保留 Git 提交，避免提交权重、动态库、令牌和本地配置。用户要求推送时再 push。
