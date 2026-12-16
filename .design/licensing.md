# 第三方组件声明

[设计索引](README.md) · [README 第三方组件](../README.md#third-party-components) · [完整声明](../THIRD_PARTY_NOTICES.md) · [许可链接](../THIRD_PARTY_LICENSES.txt)

Tingly Infer 自己只提供管理层与自持绑定；计算依赖 llama.cpp、stable-diffusion.cpp、MLX（经 mlx-c），纯 Go 路径依赖 GoInfer 与 aikit。这些项目都不是 Tingly 的，必须在 README 与发行物中准确署名，同时不能暗示上游背书或把第三方代码算作本项目的一部分。

## 决策

README（两种语言）、`THIRD_PARTY_NOTICES.md` 与 `tingly-infer licenses` 都从**同一份内嵌数据**渲染：

- 数据：`internal/notices/components.json`，每项记录名称、用途、许可、上游链接、许可原文链接、使用方式与是否进入 README 表格。
- 渲染：`internal/notices` 生成 Markdown 章节、完整声明与 CLI 文本。
- 生成：`go run ./script/notices -write` 重写 `THIRD_PARTY_NOTICES.md` 及两个 README 中标记之间的内容；不带 `-write` 时只报告漂移。
- 防漂移：`internal/notices` 的测试要求两个 README 的标记区与完整声明等于渲染结果，并检查 `go.mod` 的每个 require 都被某个组件条目覆盖（子模块由父模块覆盖）。新增依赖却未写声明会让 `go test ./...` 失败。

选择单一声明数据而不是三处手写，是因为许可与版本会随依赖升级变化；一旦分叉，最容易留下的就是 README 与声明不一致。CLI 让运维无需打开仓库就能核对当前二进制携带的组件。

## Go 模块许可链接

`THIRD_PARTY_NOTICES.md` 解释每个组件与上游链接。完整许可全文**不随发行物打包**，而是为每个链接进二进制的 Go 模块提供上游许可原文链接。`THIRD_PARTY_LICENSES.txt` 因此是第二份生成文件，内容只有链接：

- 来源：`go list -deps ./cmd/tingly-infer` 的模块集合，而不是 `go.sum` 全量；四个发布目标取并集，平台专属模块也不会漏。
- 内容：每个模块一节，含模块路径、版本、许可类型、上游许可原文链接、项目地址与 pkg.go.dev 源码链接，不包含许可正文。
- 链接来源：`internal/notices/components.json` 的 Go 模块条目，与声明共用同一份数据。链接模块没有对应条目或条目缺少许可链接时，生成与发布直接失败，绝不静默省略。
- 确定性：模块按路径排序，行尾统一为 LF，不含时间戳或本地缓存路径；同一份模块图输出相同字节。
- 生成与校验：`go run ./script/licenses -write` 重写文件，`-check` 报告漂移；`task release` 在构建前重新生成，容器构建也先执行 `-check`。
- 分发：归档根目录同时包含 `THIRD_PARTY_NOTICES.md` 与 `THIRD_PARTY_LICENSES.txt`，二者缺失都会让发布失败；两个容器镜像都放到 `/usr/share/doc/tingly-infer/`。`tingly-infer licenses` 也会为每个组件打印许可原文链接。
- 边界：llama.cpp、stable-diffusion.cpp、MLX 与 mlx-c 不是 Go 模块，未编译进二进制，也不随归档分发，因此不在该文件中；它们的许可与上游链接只在 `THIRD_PARTY_NOTICES.md`，唯一例外是内含 llama.cpp 与演示模型的 `cpu` 镜像，声明已写明。

## 分发边界

- **源码树与发行归档**不包含原生库，也不包含模型权重。运行期只从运维方控制的显式路径打开原生库；`llama:fetch`、`sdcpp:fetch`、`mlx:fetch` 与 `setup` 下载固定版本的上游构建，权重由用户提供。
- **可选 `cpu` 容器镜像**在构建期运行 `setup`，把固定版本的 llama.cpp CPU 运行库与 SmolLM2 演示模型装进镜像，因此该镜像会再分发这些组件；声明中的全局分发说明明确写出这一例外。两个镜像都把 `THIRD_PARTY_NOTICES.md` 与 `THIRD_PARTY_LICENSES.txt` 放到 `/usr/share/doc/tingly-infer/`。
- **Go 模块**（GoInfer、aikit、purego、gonja、yaml、x/sys 及其传递依赖）编译进二进制，属于正常静态链接；声明按模块列出许可。
- **模型权重**不随本仓库分发，各自适用其许可（例如 Qwen 为 Apache-2.0，LLaMA 系列为 Meta Llama 社区许可）；用户负责合规。

## 数据来源

许可与上游链接在 2026-12-16 从各项目仓库的 `LICENSE` 原文核对：

| 组件 | 许可 | 核对位置 |
|---|---|---|
| llama.cpp | MIT | [LICENSE](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) |
| stable-diffusion.cpp | MIT | [LICENSE](https://github.com/leejet/stable-diffusion.cpp/blob/master/LICENSE) |
| MLX | MIT | [LICENSE](https://github.com/ml-explore/mlx/blob/main/LICENSE) |
| mlx-c | MIT | [LICENSE](https://github.com/ml-explore/mlx-c/blob/main/LICENSE) |
| goinfer | MIT | [LICENSE](https://github.com/townsendmerino/goinfer/blob/main/LICENSE) |
| aikit | MIT | [LICENSE](https://github.com/townsendmerino/aikit/blob/main/LICENSE) |
| purego | Apache-2.0 | [LICENSE](https://github.com/ebitengine/purego/blob/main/LICENSE) |
| gonja | MIT | [LICENSE](https://github.com/nikolalohinski/gonja/blob/master/LICENSE) |
| go.yaml.in/yaml/v3 | MIT AND Apache-2.0 | [LICENSE](https://github.com/yaml/go-yaml/blob/v3.0.6/LICENSE) |
| golang.org/x/sys | BSD-3-Clause | [LICENSE](https://github.com/golang/sys/blob/master/LICENSE) |

其余传递依赖的许可随 `go.mod` 记录在 `components.json`；升级后应重新核对，而不是沿用旧值。`llama/headers/LICENSE` 保留固定 llama.cpp 头文件对应的 MIT 原文。

## 验证

```sh
go run ./script/notices            # 声明是否与数据一致
go run ./script/licenses -check    # 许可链接是否与模块图一致
CGO_ENABLED=0 go test ./internal/notices ./internal/licenses
CGO_ENABLED=0 go test ./...
task docs:check
```

`tingly-infer licenses`（可加 `-json`）输出同一份声明数据，并为每个组件打印许可原文链接。
