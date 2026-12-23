# 离线与内网部署（bundle）

2026-12-16。目标主机没有外网，甚至只能通过一次性介质传入文件时，`pull` 的镜像下载不可用。本文记录 `tingly-infer bundle export/import` 的格式取舍、安全边界和验证方法，回答“当前版本分发后，如何快速拉取依赖与目标模型并跑起来”。

实现位于 [`internal/bundle`](../internal/bundle/bundle.go)（归档、清单、导入）和 [`cmd/tingly-infer/bundle.go`](../cmd/tingly-infer/bundle.go)（配置解析、组件收集、报告）。归档之外的下载路径仍只有 [`hfcache`](../hfcache/doc.go)／[`modelfetch`](../internal/modelfetch/modelfetch.go)，离线时应先用联网主机执行 `pull`，再导出 bundle。

## 问题与约束

- 一个可运行部署需要：InferenceService 文件本身、每个模型的权重／mmproj／LoRA／生图组件、llama.cpp 运行时目录；图像模型还可能需要 stable-diffusion.cpp，macOS arm64 可能还需要 MLX 运行时。
- 目标主机不能联网，不能重新解析 Hugging Face revision，也不能假设它保留了同样的绝对路径。
- 目标主机可能由不同的人操作，归档可能经手多跳复制；导入必须在写任何文件之前完成完整校验。
- 归档要可比较：同一棵树重复导出应得到相同字节，便于用 SHA-256 在传输后核对。
- 运行时目录的收据（`.sha256.json`、`install.json`）是安装产物，不应被当作可信输入；bundle 的清单才是信任锚。

## 方案

`bundle export` 读取与启动、热重载相同的 InferenceService 解析路径，因此 `source`、生命周期、placement 和路径解析不会出现“服务能启动但导出器看错”的分叉。它收集：

| 组件 | 来源 | 安装位置（相对 bundle 根） |
|---|---|---|
| config | `--config` | 保留配置相对根的位置 |
| model:* | 配置中每个模型的 path、mmproj、adapters、image 组件 | 配置声明的相对路径 |
| llama:* | `runtime.library: auto` 的托管目录或显式 `-lib` | `lib/<llamapack.Version>/<target>` |
| sdcpp:* | 图像模型的 `image.library` | 配置声明的相对路径 |
| mlx:* | 显式 `--mlx-lib` | `lib/mlx/<mlxpack.Version>/<target>` |

模型和配置必须位于 `--root`（默认配置文件所在目录）内；运行时库可以来自仓库根目录或其他位置，因为安装位置是固定的标准目录。默认的 `config/*.yaml` 使用 `../.local/*.gguf`，导出时用 `--root` 指向共同的父目录即可，无需移动文件。

### 归档格式

归档是一个 gzip 压缩的 tar 文件，包含：

- `payload/<安装路径>`：普通文件，按安装路径排序；
- `manifest.json`：**最后一个条目**，记录 schema、工具版本、平台三元组、每个文件的 SHA-256／大小／安装路径、符号链接别名、运行时 pack，以及按组件汇总的字节数。

清单最后写入是为了让导出只读一遍源文件：写入每个文件时同时计算摘要，最后把摘要写成清单。tar 头的时间戳固定为零，uid/gid 与 uname/gname 为空，gzip 头不写文件名和时间，因此重复导出字节一致。

`manifest.json` 中的 `path` 与 `dest` 是分开的：`path` 是归档内路径，`dest` 是安装路径。导入只使用 `dest`，且只允许干净的相对路径（拒绝绝对路径、`..`、反斜杠、盘符、Windows 设备名）。

### 导入安全

导入分两遍读归档：

1. 第一遍只校验，不写文件：检查每个 tar 条目都是普通文件、名称安全、清单唯一且 schema/组件/总字节自洽，并核对每个 payload 的大小和 SHA-256，拒绝清单外的多余文件和缺失文件。总载荷限制为 32 MiB + 64×压缩归档大小，挡住小型 gzip 膨胀炸弹（真实模型 bundle 压缩比接近 1）。清单条目的模式拒绝 world-writable，工具/组件/角色标签拒绝控制字符；`whisper` 也是受支持的 pack kind。
2. 预检每个目标：如果父路径上存在符号链接或非目录、目标已存在且内容不同、目标本身是符号链接或非普通文件，都在写入前报错。没有 `--force` 时不会覆盖任何已有文件；有 `--force` 时也只替换普通文件。
3. 第二遍把已验证的字节解压到 bundle 根下的临时目录，再逐个 `rename` 到最终位置（同一文件系统内原子替换）。所有父目录逐级创建并再次拒绝符号链接，因此不会写到根目录之外。
4. 最后按清单里的 pack 重新生成托管收据：llama.cpp 重新 `Seal`，stable-diffusion.cpp 重新 `Seal`，MLX 用归档中记录的 provenance 重新 `Seal`。sd.cpp 的版本链符号链接在导出时转成清单中的 link 条目，导入时在同目录内创建硬链接（失败则复制），不会从 tar 中物化符号链接。

第二遍会再次核对 payload 摘要和清单摘要，防止两遍之间归档被替换。导入成功后打印每个文件的动作、按组件汇总、以及下一步 `validate` 命令；`--dry-run` 只做前两遍并打印计划。

### 分割 bundle

`--exclude-libs` 只导出配置和模型，`--exclude-models` 只导出配置和运行时；两者可以分别传到不同主机或分两次传输。配置在两种情况下都会做同样的归一化：绝对路径改成相对配置文件目录的路径，`--model` 选中的模型之外的条目会被删除。因此同一次导出的 full／libs／models 三个 bundle 携带**字节相同**的配置，导入同一目录时后一个只会跳过或补齐，不会因配置不同而触发覆盖拒绝。

`--model a,b` 通过 YAML 节点删除未选中的 `spec.models` 条目，保留注释和其余字段；它同时只收集这些模型的 payload。未声明的 ID 会直接报错并列出可选的模型。

## 验证

单元测试在 [`internal/bundle/bundle_test.go`](../internal/bundle/bundle_test.go) 和 [`cmd/tingly-infer/bundle_test.go`](../cmd/tingly-infer/bundle_test.go)：

- 确定性导出、`List` 不计算摘要；
- 含 llama.cpp、sd.cpp（带符号链接链）和 MLX 的完整往返，导入后收据可 `Verify`，第二次导入全部跳过；
- 损坏归档、摘要不符、缺失文件、清单外多余文件、路径穿越、Windows 保留名、覆盖拒绝、`--force`、符号链接父目录拒绝、dry-run 不落盘；
- 模型选择、绝对路径归一化、分割 bundle 配置一致、模型位于根目录外时报错。

真实往返用 SmolLM2-135M Q8_0 加 CPU llama.cpp 运行时：在临时目录导出，导入另一个临时目录，再对导入树执行 `validate`。运行时代码位置见[模型与 GPU 配置](../LLAMA.md)，部署前检查的语义见[部署前校验与拉取](lifecycle.md#部署前校验与拉取)。
