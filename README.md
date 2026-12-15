# Tingly Infer

Tingly Infer 是一个用 Go 编写的实验性本地推理引擎。它可以直接嵌入 Tingly Box（TB），也可以独立提供 OpenAI 兼容的聊天接口。Infer 管理模型加载、请求调度、KV 缓存和流式生成，计算由 GoInfer 或 llama.cpp 执行。

[快速开始](#快速开始) · [使用指南](GUIDE.md) · [TB 原生接入](NATIVE.md) · [架构决策](.design/README.md#实现与决策)

## 快速开始

准备 Go 1.27 和 [Task v3](https://taskfile.dev/installation/)。以下命令在仓库根目录执行。先用纯 Go CPU 路径跑一次 Qwen2.5，首次下载官方 0.5B Instruct Q8_0 权重约 645 MiB。

```sh
task example:qwen:fetch
task example:qwen -- -prompt "中国的首都是哪里？"
```

示例输出回答后退出。权重已在本机 Hugging Face 缓存（`~/.cache/huggingface/hub` 或 HF_HUB_CACHE）时，fetch 校验 SHA-256 后直接复用，不重复下载。

一条命令完成下载、构建、后台启动 worker 和 curl 检查（普通与流式），结束后自动停止。需要 Bash、curl 和 jq。

```sh
task try:qwen                      # 纯 Go CPU，中文问答
task try:hy                        # 腾讯混元 HY-MT1.5，中英互译，自动安装 llama.cpp
task try:qwen -- -dry-run          # 只打印步骤和 curl 命令
task try:hy PORT=18200 KEEP=1      # 换端口，测试后保留服务
```

参数见[示例说明](script/example/README.md#一键试用)。要手动保留服务，在当前终端运行以下命令，模型默认读取 `.local/qwen.gguf`。

```sh
task start TARGET=linux:cpu LIB=none
```

macOS 将目标改为 `mac:cpu`，Windows 改为 `win:cpu`。`LIB=none` 强制使用 GoInfer。另开终端发送请求，下面使用 Bash 语法。

```sh
curl -fsSN http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen2.5-0.5b-instruct",
    "messages": [{"role":"user","content":"中国的首都是哪里？"}],
    "max_tokens": 64,
    "stream": true
  }'
```

流式响应以 `[DONE]` 结束。其他权重的模型 ID 可通过 `curl -fsS http://127.0.0.1:18191/v1/models` 查询。

## Task 构建与启动

`task build` 只构建，`task start` 构建并启动本机服务。使用 llama.cpp 时先安装匹配平台的运行库。Infer 可用 `CGO_ENABLED=0` 构建，加载 llama.cpp 仍需要本机动态库。

| 平台 | 默认目标 | 其他目标 |
|---|---|---|
| macOS | `mac`（Metal） | `mac:cpu` |
| Windows | `win:cpu` | `win:amd`、`win:cuda` |
| Linux | `linux:cpu` | `linux:amd`、`linux:cuda` |

以下命令使用本机默认目标。切换配置时给每条命令传入相同的 `TARGET`，例如 `TARGET=win:amd`。

```sh
task llama:fetch
task llama:check
task start
```

`llama:fetch` 校验已安装目录，完整时跳过。缺少安装时，优先复用本地大小与 SHA-256 均匹配的压缩包。详见[离线安装与设备选择](LLAMA.md#动态库安装)。

## 按需启动与多卡推理

```sh
# 首次请求加载，空闲五分钟后释放
task start MODEL=.local/qwen.gguf -- -lazy -keep-alive 5m

# 已安装 CUDA 运行库的 Linux 双卡主机，按实际设备名调整
task start TARGET=linux:cuda MODEL=/models/chat.gguf -- -gpu-device CUDA0,CUDA1 -gpu-split 3,2 -lazy -keep-alive 5m
```

用 `task serve CONFIG=config/local.yaml` 启动 [YAML 服务配置](GUIDE.md#yaml-服务配置)。可按模型 ID 配置不同显卡、预热和空闲期限，参见[双卡示例](config/multi-gpu.yaml)。参见[模型清单与 LRU 淘汰](GUIDE.md#按需加载与空闲卸载)、[分层配置](LLAMA.md#多卡分层)和[Go Manager](NATIVE.md#按模型-id-冷启动)。

## 加载自己的 GGUF

```sh
task inspect MODEL=/path/to/model.gguf
task start MODEL=/path/to/model.gguf
```

只加载可信权重、模板和动态库。先查看模型 ID、模板来源与后端要求。默认优先使用 GGUF 内嵌模板。实际可用性还取决于分词器和后端支持。参见[模型兼容性](.design/models.md)及[混元翻译示例](script/example/README.md#腾讯混元-hy-mt15-18b)。

## 接入 Tingly Box

需要 OpenAI 和 Anthropic 两种协议时，TB 可以在进程内调用 Infer。先准备同级目录的 TB `experiment/tingly-infer` 分支、TB 所需的 CGO 编译环境，以及前文的模型和运行库。

```sh
task tb:start
```

默认模型别名为 `local-chat`，服务地址为 `http://127.0.0.1:18477`。TB 负责鉴权、路由和协议，无需同时运行独立服务。参见[令牌获取与双协议验证](NATIVE.md#一键启动)。

## 开发与文档

| 任务 | 入口 |
|---|---|
| 运行测试 | `CGO_ENABLED=0 go test ./...`、`go vet ./...` |
| 查看可用任务 | `task --list` |
| 集成 Go API | [原生调用](NATIVE.md) · [包结构](.design/packages.md) |
| 排查性能 | [推理观测](.design/observability.md) · [基准与回归](.design/benchmarks.md) |
| 理解设计 | [架构图](.design/README.md) · [实现与决策](.design/README.md#实现与决策) |
| 追溯变更 | [实验记录](HISTORY.md) · [仓库迁移](.design/migration.md) |

## 许可

参见 [MPL 2.0](LICENSE.txt) 和[商业许可](LICENSE-COMMERCIAL.txt)。模型、动态库及第三方依赖各自适用其许可条款。
