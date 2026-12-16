# Tingly Infer

Tingly Infer 是一个用 Go 编写的实验性本地推理引擎。它可以直接嵌入 Tingly Box（TB），也可以独立提供 OpenAI 兼容的聊天、嵌入与生图接口；原生 Go API 以 Anthropic Messages 为首要协议。Infer 管理模型加载、请求调度、KV 缓存、流式生成、嵌入和生图，计算由 GoInfer、llama.cpp 或 stable-diffusion.cpp 执行，可用 `CGO_ENABLED=0` 构建。

[快速开始](#快速开始) · [使用指南](GUIDE.md) · [TB 原生接入](NATIVE.md) · [架构决策](.design/README.md#实现与决策)

## 快速开始

准备 Go 1.27 和 [Task v3](https://taskfile.dev/installation/)。以下命令在仓库根目录执行。先用纯 Go CPU 路径跑一次 Qwen2.5，首次下载官方 0.5B Instruct Q8_0 权重约 645 MiB。

```sh
task example:qwen:fetch
task example:qwen -- -prompt "中国的首都是哪里？"
```

示例输出回答后退出。权重已在本机 Hugging Face 缓存（`~/.cache/huggingface/hub` 或 HF_HUB_CACHE）时，fetch 校验 SHA-256 后直接复用，不重复下载。

两个终端试用：`serve:*` 下载缺失权重、构建并在前台启动 worker（Ctrl-C 停止），`curl:*` 对运行中的 worker 发送普通和流式请求并检查回答。需要 Bash、curl 和 jq。

```sh
task serve:qwen            # 终端一：纯 Go CPU 启动 Qwen2.5
task curl:qwen             # 终端二：中文问答
task serve:hy              # 或腾讯混元 HY-MT1.5，自动安装 llama.cpp
task curl:hy               # 中英互译
task curl:hy -- -dry-run   # 只打印 curl 命令；PORT=18200 可换端口
```

参数见[示例说明](script/example/README.md#一键试用)。也可直接用 task start 启动服务，模型默认读取 `.local/qwen.gguf`。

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

## 生图模型（CPU）

生图模型由多个文件组成。`image:fetch` 按固定清单把它们放进 `.local/image/<模型>/`：先查本地布局，再用 `IMAGE_SOURCE` 指定的本机文件，然后用共享的 HF 缓存，最后才下载；每个文件都按清单校验大小与 SHA-256。`image:check` 完全离线地校验文件、摘要和 `manifest.json` 来源记录。

```sh
task image:fetch          # SD-Turbo Q8_0，约 1.9 GiB，CPU 可跑
task image:check
```

Qwen-Image 与 Qwen-Image-Edit 需要 GPU，权重 11–17 GiB，不随默认流程下载：

```sh
task image:list
task image:fetch IMAGE_MODEL=qwen-image-q4-k-m
```

镜像站用 `HF_ENDPOINT`（例如 `https://hf-mirror.com`）或 `IMAGE_ENDPOINT`；token 用 `HF_TOKEN`；离线用 `IMAGE_OFFLINE=1`。本机已有相同文件时用 `IMAGE_SOURCE=<目录或文件>` 直接复用（多个用 `:` 分隔）。文件角色、上游固定提交与管理层的对接见[模型供给](.design/image.md#模型供给)。

生图已接入管理层：取到文件后，在 InferenceService 的 `spec.models[].image` 里按角色填路径，`serve` 直接提供 `POST /v1/images/generations` 与 `POST /v1/images/edits`。`task sdcpp:fetch` 安装固定版本的 stable-diffusion.cpp 运行库（默认 `lib/sdcpp/<版本>/<平台>/`），`library` 填该目录；也可以指向自行解压的官方共享库。

```yaml
# service.yaml
apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: images}
spec:
  models:
    - id: sd-turbo
      image:
        diffusion: .local/image/sd-turbo/model.gguf
        library: lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu
        threads: 4
        defaults: {steps: 1, width: 256, height: 256, cfg: 1}
```

```sh
task serve CONFIG=service.yaml
```

非 Linux CPU 主机按 `task sdcpp:fetch` 输出的目录改写 `library`（例如 macOS 的 `darwin-arm64-metal`）。

另开终端生成一张 256×256 的图；`data[0].b64_json` 是 PNG：

```sh
curl -fsS http://127.0.0.1:18191/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"sd-turbo","prompt":"a lovely cat","size":"256x256","steps":1,"response_format":"b64_json"}' \
  | jq -r '.data[0].b64_json' | base64 -d > cat.png
```

图像编辑走 OpenAI 的 multipart 形状：`image` 必填，`mask` 可选，白色或透明像素重绘；`strength` 属于 (0,1]，省略时默认 0.75，越大越偏离原图。`n` 只能为 1，单张输入上限 16 MiB。生成与编辑共用 `spec.models[].image` 的默认值、显存预算、准入、隔离与追踪。

```sh
curl -fsS http://127.0.0.1:18191/v1/images/edits \
  -F model=sd-turbo -F prompt="make it snow" -F strength=0.6 \
  -F image=@cat.png -F mask=@mask.png \
  | jq -r '.data[0].b64_json' | base64 -d > cat-snow.png
```

详见[图像生成](.design/image.md)与[图像编辑](.design/image.md#图像编辑img2img-与局部重绘2026-12-15)。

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

`llama:fetch` 校验已安装目录，完整时跳过。校验失败时把旧目录改名为同级的 `<target>.invalid-<时间戳>` 备份后重装，最多保留两个备份；`LLAMA_NO_REPAIR=1` 保持原来的拒绝行为。缺少安装时，优先复用本地大小与 SHA-256 均匹配的压缩包。详见[离线安装与设备选择](LLAMA.md#动态库安装)。升级候选版本前运行 `task llama:upgrade-check VERSION=<release>`，它只写 `.local/upgrade/` 报告，不改当前固定版本；流程见[升级与兼容](.design/execution.md#升级与兼容)。

生图模型另需 stable-diffusion.cpp 运行库（固定发行版，同样校验摘要并优先复用本地归档）：

```sh
task sdcpp:fetch
task sdcpp:check
```

## 按需启动与多卡推理

```sh
# 首次请求加载，空闲五分钟后释放
task start MODEL=.local/qwen.gguf -- -lazy -keep-alive 5m

# 已安装 CUDA 运行库的 Linux 双卡主机，按实际设备名调整
task start TARGET=linux:cuda MODEL=/models/chat.gguf -- -gpu-device CUDA0,CUDA1 -gpu-split 3,2 -lazy -keep-alive 5m
```

用 `task serve CONFIG=config/local.yaml` 启动 [YAML 服务配置](GUIDE.md#yaml-服务配置)。可按模型 ID 配置不同显卡、预热和空闲期限，参见[双卡示例](config/multi-gpu.yaml)。参见[模型清单与 LRU 淘汰](GUIDE.md#按需加载与空闲卸载)、[分层配置](LLAMA.md#多卡分层)和[Go Manager](NATIVE.md#按模型-id-冷启动)。

## 更多能力

| 能力 | 试一下 | 配置或入口 | 设计 |
|---|---|---|---|
| 视觉与音频理解 | `task start MODEL=... -- -mmproj ...` | `-mmproj`、`spec.models[].mmproj` | [图像输入](GUIDE.md#图像输入视觉理解) · [音频输入](GUIDE.md#音频输入语音理解) |
| 嵌入模型 | `task serve CONFIG=...` 后调用 | `POST /v1/embeddings` | [嵌入模型](GUIDE.md#嵌入模型与-v1embeddings) |
| 批量推理 | 向 `/v1/batches` 提交内联 JSON | `Runtime.BatchChat`、`Manager.BatchChat` | [批量推理](.design/control.md#批量推理) |
| LoRA 适配器 | 在 YAML 或 JSON 清单写 `adapters` | 请求字段 `adapter`、`adapter_scale` | [LoRA 适配器](GUIDE.md#lora-适配器) |
| 多副本与缓存路由 | `replicas: {count: 2}` | `spec.routing.cacheWeight`、`pinWeight` | [多副本缓存局部性路由](.design/prefix.md#多副本缓存局部性路由) |
| KV 量化 | `-kv-type q8_0` | `spec.runtime.kvType`、`spec.models[].kvType` | [KV 量化](.design/resources.md#kv-量化) |
| llama.cpp 绑定 | `task start`（自持 `llama` 包，默认） | `-lib`、`spec.runtime.library` | [llama.cpp 后端](GUIDE.md#llamacpp-后端) · [后端基线](.design/parity.md) |
| 故障隔离 | `task serve CONFIG=... -- -isolation worker` | `spec.runtime.isolation`、`spec.models[].isolation` | [故障隔离](GUIDE.md#故障隔离) |
| 请求追踪 | `task start MODEL=... -- -request-ring 256` | `/debug/requests`、`infer.WithObserver` | [请求追踪](.design/observability.md#请求追踪与-debugrequests) |
| 排空与就绪 | `GET /readyz`、`POST /admin/drain` | `-drain-timeout`、`spec.server.drainTimeout` | [排空、就绪与退出](GUIDE.md#就绪排空与退出) |
| 部署前校验与拉取 | `task validate CONFIG=...`、`task pull CONFIG=...` | `source`、`mmprojSource` | [部署前校验与模型拉取](GUIDE.md#部署前校验与模型拉取) |
| MLX（macOS arm64） | `task mlx:fetch`、`task bench:mlx MLX_MODEL=...` | `MLX_LIB`、`MLX_MODEL` | [MLX 接入](.design/mlx.md) |

## 公共 Go 包

以下包位于仓库根部，可被其他程序直接 import；它们只依赖标准库或 purego，不引用 `internal/...`。原生绑定通过显式路径加载动态库（`Open`/`Load`），不会在系统路径中隐式搜索。

| 包 | 用途 |
|---|---|
| [`hfcache`](hfcache/doc.go) | 按 Hugging Face hub 缓存布局解析与下载模型 |
| [`llama`](llama/doc.go) | 自持的 llama.cpp purego 绑定：从固定 b13171 头文件生成，`surface.yaml` 记录符号签名、结构布局与头摘要，加载时自检符号和 `llama_version()` |
| [`mlx`](mlx/doc.go) | mlx-c 的 purego 绑定：数组、量化 matmul、注意力、RoPE、采样与 KV |
| [`mlx/graph`](mlx/graph/doc.go) | 导出图清单（`manifest.json` + `.mlxfn`）的匹配与校验 |
| [`mlx/plan`](mlx/plan/doc.go) | `config.json` 与 safetensors 头 → 归一化模型计划 |
| [`mlx/graph/oracle`](mlx/graph/oracle/oracle.go) | 与 mlx-lm 参考逐位置比较 logit、argmax 与贪心 token |
| [`sdcpp`](sdcpp/doc.go) | stable-diffusion.cpp 的 purego 绑定 |
| [`ggml`](ggml/doc.go) | 同一进程内拒绝加载不同 ggml 构建 |
| [`limitread`](limitread/doc.go) | 带字节上限读取不可信文件 |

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
| 跨平台构建 | `task build:matrix`（四个目标 build/vet）· `task check:platforms`（另跑本机测试） |
| 检查文档 | `task docs:check`（相对链接、锚点、任务名与设计索引） |
| 端到端冒烟 | `task e2e`（`task e2e -- --list`、`task e2e -- --only chat,vision`） |
| 查看可用任务 | `task --list` |
| 集成 Go API | [原生调用](NATIVE.md) · [包结构](.design/packages.md) |
| 排查性能 | [推理观测](.design/observability.md) · [基准与回归](.design/benchmarks.md) |
| 理解设计 | [架构图](.design/README.md) · [实现与决策](.design/README.md#实现与决策) |
| 追溯变更 | [实验记录](HISTORY.md) · [仓库迁移](.design/migration.md) |

## 许可

参见 [MPL 2.0](LICENSE.txt) 和[商业许可](LICENSE-COMMERCIAL.txt)。模型、动态库及第三方依赖各自适用其许可条款。
