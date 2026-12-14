# Tingly Infer 独立仓库迁移

2026-12-14 · 后续推理开发在 [tingly-dev/tingly-infer](https://github.com/tingly-dev/tingly-infer) 的 main 分支进行。

## 1. 历史与目录

从 [TB 实验分支快照](https://github.com/tingly-dev/tingly-box/tree/f32110db0ad477ade8661d8a9557d77b70c0c165/infer) 提取 44 个修改过 infer/ 的提交，移除路径前缀，保留作者、提交人、时间、消息和先后顺序。每次迁移后的根树均已比对原提交的 infer 子树。哈希变化见[提交对照](commits.md)。原仓库保留完整混合提交、网关实现和可独立回退的实验分支。

| 原位置 | 新位置与职责 |
|---|---|
| infer/go.mod、infer/*.go | 迁移时放在根目录。后续[分层](packages.md)保留 infer.go 作为入口，包名 infer，模块路径 github.com/tingly-dev/tingly-infer |
| infer/cmd、infer/profile、infer/internal | cmd、profile、internal，独立服务与计算后端 |
| infer/Taskfile.yml、infer/script | Taskfile.yml、script，构建、示例、运行库安装与网关联调 |
| infer/.design | .design，设计决策和验收记录 |
| TB internal/client、middleware、protocol、command | 保留在 TB，负责协议、身份与网关生命周期 |

权重、运行库、配置、密钥与构建产物不进入 Git。已有安装可通过 MODEL 和 LIB 指定原来的绝对路径，也可在新仓库按 [README](../README.md) 重新准备。TB_CONFIG 默认使用新仓库的 .local/tb，首次启动会创建独立的本地配置。

## 2. 过渡期联调

独立运行与测试只需本仓库。使用 [task tb:start](../NATIVE.md#一键启动) 时，TB_DIR 默认是同级 ../tingly-box，需检出 experiment/tingly-infer 并准备好 TB 自身的 Go 依赖。脚本读取 TB 的 native.work，将其中的 ./infer 替换为当前仓库。生成的工作区与校验文件只在临时目录存在。Go build 的 overlay 仅对 TB 原生客户端改写旧模块导入。构建退出即移除临时文件，输出留在本仓库 .local/bin。

验证时运行 `GOWORK=off CGO_ENABLED=0 go test ./...`，再执行 `task tb:build`。用 `go version -m .local/bin/tingly-box` 核对依赖包含 github.com/tingly-dev/tingly-infer。回归测试使用缺少旧 infer 目录的最小 TB 工程，检查实际链接结果与源码完整性。双协议实测步骤见 [NATIVE](../NATIVE.md)。

## 3. 后续切换

待公开 Go 接口稳定后，在 TB 的后续集成变更中直接导入新模块并固定已验证的版本。确认普通构建、原生构建、流式工具调用、用量和身份隔离回归后，再移除临时导入适配。保留原实验分支作为对照。独立仓库不再向 TB 快照同步推理代码。
