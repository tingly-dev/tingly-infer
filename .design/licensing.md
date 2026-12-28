# 第三方组件声明

[设计索引](README.md) · [README 第三方组件](../README.md#third-party-components) · [完整声明](../THIRD_PARTY_NOTICES.md) · [许可与全文](../THIRD_PARTY_LICENSES.txt)

Tingly Infer 自己只提供管理层与自持绑定；计算依赖 llama.cpp、stable-diffusion.cpp、MLX（经 mlx-c），Go 侧依赖 purego、gonja、yaml、x/sys 与 go-mp3。GoInfer 与 aikit 已在 2026-12-27（[退役计划](goinfer-retirement.md)工作流 G）从 go.mod 删除；`internal/chat`、`internal/sampling` 与 `internal/gbnf` 改写自 GoInfer 的部分在“改写进 Infer 的代码”分组里保留 MIT 署名。这些项目都不是 Tingly 的，必须在 README 与发行物中准确署名，同时不能暗示上游背书或把第三方代码算作本项目的一部分。

## 决策

README（两种语言）、`THIRD_PARTY_NOTICES.md` 与 `tingly-infer licenses` 都从**同一份内嵌数据**渲染：

- 数据：`internal/notices/components.json`，每项记录名称、用途、许可、上游链接、许可原文链接、使用方式与是否进入 README 表格。
- 渲染：`internal/notices` 生成 Markdown 章节、完整声明与 CLI 文本。
- 生成：`go run ./script/notices -write` 重写 `THIRD_PARTY_NOTICES.md` 及两个 README 中标记之间的内容；不带 `-write` 时只报告漂移。
- 防漂移：`internal/notices` 的测试要求两个 README 的标记区与完整声明等于渲染结果，并检查 `go.mod` 的每个 require 都被某个组件条目覆盖（子模块由父模块覆盖）。新增依赖却未写声明会让 `go test ./...` 失败。

选择单一声明数据而不是三处手写，是因为许可与版本会随依赖升级变化；一旦分叉，最容易留下的就是 README 与声明不一致。CLI 让运维无需打开仓库就能核对当前二进制携带的组件。

## Go 模块许可与全文

`THIRD_PARTY_NOTICES.md` 解释每个组件与上游链接。`THIRD_PARTY_LICENSES.txt` 是第二份生成文件，把链接进二进制的 Go 模块的许可记录完整落到发行物中：

- 来源：`go list -deps ./cmd/tingly-infer` 的模块集合，而不是 `go.sum` 全量；四个发布目标取并集，平台专属模块也不会漏。
- 逐模块表：模块路径、版本、许可类型、该模块 `LICENSE`/`COPYING` 中的版权行、项目地址、上游许可原文链接与 pkg.go.dev 源码链接。MIT/BSD 的版权行逐模块不同，必须逐个保留；Apache-2.0 的标准正文没有版权行时写明 “not stated in the licence text”，而不是编造一个。
- 许可全文按类型去重：实际用到几种许可类型就附几份正文，而不是每个模块一份。MIT/BSD 在同一类型内的授权与免责条款相同，差异只在版权行，版权行已在表中逐模块列出；Apache-2.0 第 4(a) 节要求随分发提供 License 副本，第 4(d) 节要求携带上游 NOTICE，因此正文附一份 Apache-2.0 全文，NOTICE 原样收在 “NOTICE files” 一节。
- 去重键：已知类型按许可类型合并，正文取按模块路径排序后的第一份并去掉版权行；无法识别的自定义文本按规范化文本哈希单独成节（哈希忽略版权行、标题、空行和空白差异），绝不强行归入已知类型。已知类型不按文本哈希分组，是因为各上游的 MIT 正文存在 “all copies” 之类的措辞差异，按哈希会把同一条款重复附上；类型才是稳定的去重键。
- 绝不猜测：缺少 `LICENSE`/`COPYING`、MIT/BSD/自定义文本找不到版权行、模块源码目录不可读时，生成直接失败，错误信息带模块路径；`components.json` 声明的类型与文件内容不一致也失败。
- 确定性：模块按路径排序，行尾统一为 LF，不含时间戳或本地缓存路径；正文来自固定版本的模块归档，同一份模块图输出相同字节。
- 体积：当前 15 个模块、5 种许可文本、3 个 NOTICE，约 33 KB。正文一律完整输出；单份正文达到 64 KiB 时在节头标注“按原文完整输出、未截断”，从不截断。
- 生成与校验：`go run ./script/licenses -write` 重写文件并报告模块数与字节数，`-check` 报告漂移；`task release` 在构建前重新生成，容器构建也先执行 `-check`。`go run ./script/check generated`（即 `task check:generated`）同样调用 `-check`，所以 `task check` 会直接报告陈旧的 `THIRD_PARTY_LICENSES.txt`，无需等到 `go test ./...`。`script/check` 只依赖 `-check` 的退出状态并转述其诊断输出，不解析文本；`go run` 会把生成器的 0/1/2 退出码折叠为非零。
- 分发：归档根目录同时包含 `THIRD_PARTY_NOTICES.md` 与 `THIRD_PARTY_LICENSES.txt`，二者缺失都会让发布失败；两个容器镜像都放到 `/usr/share/doc/tingly-infer/`。`tingly-infer licenses` 会为每个组件打印许可原文链接，并说明正文是否随文件附带。
- 边界：llama.cpp、stable-diffusion.cpp、MLX 与 mlx-c 不是 Go 模块，未编译进二进制，也不随归档分发，因此不在该文件中，仍只有链接；它们的许可与上游链接只在 `THIRD_PARTY_NOTICES.md`，唯一例外是内含 llama.cpp 与演示模型的 `cpu` 镜像，声明已写明。模型权重同样不随本仓库分发。

## 分发边界

- **源码树与发行归档**不包含原生库，也不包含模型权重。运行期只从运维方控制的显式路径打开原生库；`llama:fetch`、`sdcpp:fetch`、`mlx:fetch` 与 `setup` 下载固定版本的上游构建，权重由用户提供。
- **可选 `cpu` 容器镜像**在构建期运行 `setup`，把固定版本的 llama.cpp CPU 运行库与 SmolLM2 演示模型装进镜像，因此该镜像会再分发这些组件；声明中的全局分发说明明确写出这一例外。两个镜像都把 `THIRD_PARTY_NOTICES.md` 与 `THIRD_PARTY_LICENSES.txt` 放到 `/usr/share/doc/tingly-infer/`。
- **Go 模块**（purego、gonja、yaml、x/sys、go-mp3 及其传递依赖）编译进二进制，属于正常静态链接；声明按模块列出许可。
- **macOS 系统框架**（Foundation、CoreFoundation、CoreGraphics、Vision、AVFoundation 等）随操作系统提供。本仓库与发行归档不分发这些二进制，运行期只经 purego 调用公开 API，因此不在本文件中列出；ObjC 运行时能力由已列出的 purego 提供。使用需要 TCC 授权的 API（如语音识别）或参与 App Store 分发时，按 Apple 平台规则单独评估，见 [macOS 原生能力](apple-native.md#平台许可与分发)。
- **模型权重**不随本仓库分发，各自适用其许可（例如 Qwen 为 Apache-2.0，LLaMA 系列为 Meta Llama 社区许可）；用户负责合规。

## 数据来源

许可与上游链接在 2026-12-16 从各项目仓库的 `LICENSE` 原文核对：

| 组件 | 许可 | 核对位置 |
|---|---|---|
| llama.cpp | MIT | [LICENSE](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) |
| stable-diffusion.cpp | MIT | [LICENSE](https://github.com/leejet/stable-diffusion.cpp/blob/master/LICENSE) |
| MLX | MIT | [LICENSE](https://github.com/ml-explore/mlx/blob/main/LICENSE) |
| mlx-c | MIT | [LICENSE](https://github.com/ml-explore/mlx-c/blob/main/LICENSE) |
| goinfer（改写来源） | MIT | [LICENSE](https://github.com/townsendmerino/goinfer/blob/main/LICENSE) |
| purego | Apache-2.0 | [LICENSE](https://github.com/ebitengine/purego/blob/main/LICENSE) |
| go-mp3 | Apache-2.0 | [LICENSE](https://github.com/hajimehoshi/go-mp3/blob/main/LICENSE) |
| gonja | MIT | [LICENSE](https://github.com/nikolalohinski/gonja/blob/master/LICENSE) |
| go.yaml.in/yaml/v3 | MIT AND Apache-2.0 | [LICENSE](https://github.com/yaml/go-yaml/blob/v3.0.6/LICENSE) |
| golang.org/x/sys | BSD-3-Clause | [LICENSE](https://github.com/golang/sys/blob/master/LICENSE) |

其余传递依赖的许可随 `go.mod` 记录在 `components.json`；升级后应重新核对，而不是沿用旧值。`llama/headers/LICENSE` 保留固定 llama.cpp 头文件对应的 MIT 原文。

## 验证

```sh
go run ./script/notices            # 声明是否与数据一致
go run ./script/licenses -check    # 许可记录与许可全文是否与模块图一致
go run ./script/check generated    # 上面两项加上 llamagen 与 Taskfile 的生成物检查
CGO_ENABLED=0 go test ./internal/notices ./internal/licenses
CGO_ENABLED=0 go test ./...
task docs:check
```

`tingly-infer licenses`（可加 `-json`）输出同一份声明数据，并为每个组件打印许可原文链接与正文是否随 `THIRD_PARTY_LICENSES.txt` 附带。
