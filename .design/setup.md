# 首次运行：setup 与 doctor

分发后的二进制用户没有源码树、`task` 或 Go 工具链。`tingly-infer setup` 把“装运行时、拉一个模型、写服务配置”合并成一次可重复执行的命令；`tingly-infer doctor` 用一次离线检查回答“现在能不能跑、缺什么、怎么补”。

## 模型目录

`catalog/models.yaml` 是随二进制嵌入的短名到模型文件的映射，公共包 `catalog` 负责解析与校验。每个条目固定仓库提交、文件路径、字节数和 SHA-256，并标注许可证、硬件类别（`cpu`、`embedding`、`vision`、`audio`、`image`；`gpu` 预留给需要独显的条目）以及 `min_ram_gib`/`recommended_ram_gib` 主机内存指引（默认上下文的权重、KV、工作区与系统余量，见[模型目录与内存指引](models.md#本地模型目录与内存指引)）。默认条目是 `qwen2.5-0.5b`；3–4B Q4_K_M 条目面向 16 GB 机器，`qwen3-8b` 面向 32 GB 机器。

校验拒绝会移动的引用：`revision` 必须是完整的 40 位小写提交，`sha256` 必须是 64 位小写十六进制，名字必须唯一且只能是小写字母、数字、`.`、`_`、`-`，RAM 指引必须为正且推荐值不低于最低值。`go test ./catalog` 固定这些规则，也拒绝重复名字、未知硬件类别、未知字段和会逃出模型目录的 `dest`。

刷新条目的方法写在 `models.yaml` 顶部：从 Hugging Face API 读取仓库提交和文件树的 LFS 大小与 oid，更新后运行 `go test ./catalog`。不要把 `revision` 指向 `main`。

## setup

```sh
tingly-infer setup                         # 默认 qwen2.5-0.5b，目录 ~/.tingly-infer
tingly-infer setup --model smollm2-135m --dir /opt/infer --yes
HF_ENDPOINT=https://hf-mirror.com tingly-infer setup --model qwen3-0.6b
tingly-infer setup --offline --model qwen2.5-0.5b   # 只用本地 HF 缓存
tingly-infer setup --no-lib --json                  # 不装 llama.cpp，输出机器可读报告
tingly-infer setup --model qwen3-4b --dry-run       # 只看模型、文件与 RAM 指引，不下载不写盘
```

步骤固定为：识别 `GOOS-GOARCH-profile`；用 `internal/llamapack` 安装或校验固定版本的 llama.cpp；按目录条目经 `modelfetch`/`hfcache` 把模型拉到 `<dir>/models/<短名>/`；写 `<dir>/service.yaml`；在本机运行 `plan`；打印可复制的 `serve` 与 `curl` 命令。

- 安装目录来自 `--dir`、`TINGLY_INFER_DIR` 或 `~/.tingly-infer`。`service.yaml` 里的模型路径相对配置文件，运行时库写绝对路径，因此可以在任意工作目录启动。
- `--endpoint` 只影响本次下载；不写进配置。下载失败的错误会点名 `HF_ENDPOINT`、`HF_HUB_CACHE` 和 `--offline` 三个补救方向。
- 已有且摘要一致的文件视为“present”，不会重新下载；摘要不一致时报错并要求先移走文件，绝不覆盖。第二次运行只做校验，不联网。
- 已有且内容相同的 `service.yaml` 保留；内容不同则报错，避免覆盖手工修改。
- 图像条目只拉权重：`sd-turbo` 还需要 stable-diffusion.cpp 运行时，`setup` 会明确警告，且配置中 `runtime.library` 写 `none`。
- `--json` 输出稳定报告（`ok`、`dry_run`、`model`、`ram`、`runtime`、`files`、`config`、`commands`、`plan`、`warnings`）。交互确认只在标准输入是终端且没有 `--yes` 时出现。
- 头部 `memory` 行比较主机内存与目录指引（“needs about N GiB RAM (M GiB recommended); you have X total, Y available”）；低于最低或推荐值时记入警告。`--dry-run` 不安装运行时、不下载、不建目录、不写配置，只报告将执行的动作和 RAM 指引。

安装器部分从 `script/llama` 抽到 `internal/llamapack`：资产清单、下载、暂存安装和修复轮转都是库函数，`script/llama` 只剩参数解析。`setup`、源码树的 `task llama:fetch` 和测试因此安装同一份字节，而不是互相调用 shell。

## 分发入口

`install.sh` 装完只打印下一步：`tingly-infer setup --yes`、`tingly-infer doctor`，以及无网络时的 `bundle export`／`bundle import`。安装器不再给出手写的 `-lib/-model` 示例，避免和目录里的默认条目分叉。

`cpu` 镜像在构建期执行 `tingly-infer setup --yes --model smollm2-135m --dir /data`：运行库、权重和 `/data/service.yaml` 都由同一条目录路径产生，镜像里不再保留单独的 pull 配置。`DEMO_MODEL` 构建参数可以换目录条目。

## doctor

```sh
tingly-infer doctor
tingly-infer doctor --dir /opt/infer --json
tingly-infer doctor --config /etc/tingly/inference.yaml
```

一次检查：二进制与 `GOOS/GOARCH/profile`；llama.cpp 绑定版本（用 `llama.Check` 校验运行期 `llama_version()` 与绑定期望的 `1.2.0-dev` 一致，并核对绑定头版本 `b13368` 与安装清单 pin 相同）；模型文件是否存在且摘要匹配；服务配置能否解析；端口是否可用；空闲磁盘和主机内存是否覆盖权重、KV 与工作区；配置模型匹配目录条目时按 `min_ram_gib`/`recommended_ram_gib` 输出 `ram` 检查；以及显卡情况（没有 GPU 时明确写“未检测到 GPU”）。`plan` 在匹配目录条目时同样输出 `memory:` 行。

分级：配置解析失败、模型缺失、摘要不符、运行时版本不匹配、内存不够总容量、磁盘不够是错误；端口被占用、可用内存偏紧、缺少 llama.cpp、模型类别通常需要 GPU 是警告；信息项不改变退出码。只有错误返回非零，警告以 `ok with warnings` 结束。

没有配置、没有网络也能运行：缺少 `service.yaml` 只给警告，仍检查目录、运行时、端口、磁盘、内存和 GPU。所有需要联网的动作都不在 `doctor` 里；它只读本地文件和已安装的库。

## 验证

- `go test ./catalog`：摘要格式、唯一名字、不可变提交、未知字段与不安全目标；新条目的固定元数据与 RAM 指引校验、判定逻辑。
- `go test ./internal/llamapack`：归档校验、符号链接链、离线修复与损坏轮转。
- `go test ./cmd/tingly-infer`：`setup` 用内存 Hub 和临时目录跑两遍，证明第二次零下载、零网络、配置不变；`setup --dry-run` 不下载、不安装、不写盘并输出 RAM 指引；`plan` 与 `doctor` 输出 RAM 指引并覆盖错误/警告分级、JSON 输出和无配置路径。
- 主机实测：`tingly-infer setup --model smollm2-135m --dir <temp> --yes` 后紧接 `tingly-infer doctor --dir <temp>`，第二次 `setup` 只报告 present。
