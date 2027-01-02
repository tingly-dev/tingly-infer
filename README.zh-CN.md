[English](README.md) · **简体中文**

# Tingly Infer

**自带管理层、无需 CGO 的 Go 推理运行时。**

Tingly Infer 把本地模型变成可运维的推理服务。Go 程序获得原生推理 API，运维获得一个 Go 二进制：准入、调度、KV 与前缀缓存、副本、预算、故障隔离和观测都在里面。原生请求模型以 Anthropic Messages 为准，OpenAI 通过 HTTP 提供；llama.cpp、stable-diffusion.cpp 与 MLX 都经自持 purego 绑定加载，运行时不依赖 CGO，也不依赖 Python。

[![Go 1.26](https://img.shields.io/badge/Go-1.26-00ADD8?logo=go&logoColor=white)](go.mod)
[![无 CGO](https://img.shields.io/badge/CGO-disabled-success)](Taskfile.yml)
[![许可证：MPL 2.0](https://img.shields.io/badge/license-MPL--2.0-blue)](LICENSE.txt)
[![解码 50.8 tok/s](https://img.shields.io/badge/decode-50.8%20tok%2Fs-informational)](#性能)

[快速开始](#快速开始) · [能力](#能力) · [架构](#架构) · [性能](#性能) · [部署](#部署) · [发行与容器](RELEASE.md) · [状态](#项目状态与路线图) · [文档](#文档)

## 为什么需要它

薄封装足以演示一次调用；服务要回答的是另外一些问题：十个客户端同时到达时谁先执行，模型尚未加载时怎么办，原生工作进程崩溃后如何恢复，显存不足时淘汰谁。Tingly Infer 补的就是这一半。

- **是管理层，不是代理。** Infer 决定模型何时加载、哪些请求可以执行、哪个副本持有 KV、模型能预留多少显存，以及原生工作进程崩溃后如何处理。计算仍由 llama.cpp 完成，Infer 让它可运维。
- **无需 CGO，运行时也不需要 Python。** 服务、库与所有引擎绑定都用 `CGO_ENABLED=0` 构建，动态库按显式路径经 purego 打开。Python 只出现在开发阶段，为已提交的对拍基线生成 MLX 参考值。
- **Anthropic 优先，兼容 OpenAI。** 原生 Go 契约与 Anthropic Messages 一一对应：system 块、内容块、`cache_control`、思考预算、停止序列和分项用量。OpenAI Chat、补全、嵌入、重排、生图与语音转写是同一运行时的 HTTP 适配层。一个工作进程可以经 [Tingly Box](https://github.com/tingly-dev/tingly-box) 同时服务两类客户端。
- **一个二进制，多种引擎。** llama.cpp 负责 GGUF 文本与多模态，stable-diffusion.cpp 负责生图与编辑，whisper.cpp 负责语音转文字，MLX 面向 Apple Silicon。每个绑定在使用前都会解析所需符号；llama 与 whisper 绑定还会校验固定的库版本。
- **运维工具是内置的。** YAML `InferenceService`、`validate`/`pull`/`plan`、就绪与排空、按模型限制、副本放置、崩溃隔离、Prometheus 指标和请求级追踪。

Infer 有意不做网关：身份、租户、配额和对外协议转换属于 Tingly Box 或你自己的边缘层。它也不是 llama.cpp 的重写：计算交给引擎，Infer 负责治理。

## 快速开始

需要 Go 1.26+ 与 [Task v3](https://taskfile.dev/installation/)。以下命令在仓库根目录执行。

### 1. 得到第一个回答

不需要原生库，也不需要 CGO。首次会下载官方 Qwen2.5-0.5B-Instruct Q8_0 权重（约 645 MiB，校验 SHA-256；已有 Hugging Face 缓存时直接复用）。

```sh
task llama:fetch
task example:qwen:fetch
task example:qwen -- -prompt "What is the capital of France?"
```

示例打印回答后退出，运行在 llama.cpp 上（`LIB=` 可指向其它库目录）。

### 2. 用 llama.cpp 提供 GGUF 服务

```sh
task llama:fetch    # 为当前主机安装固定版本 llama.cpp v1.3.0（b13865）-> lib/
task llama:check    # 校验动态库与设备选择
task start          # 构建、加载 .local/qwen.gguf，监听 127.0.0.1:18191
```

另开终端，发送一个流式 OpenAI Chat 请求：

```sh
curl -fsSN http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen2.5-0.5b-instruct",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 64,
    "stream": true
  }'
```

流式响应以 `[DONE]` 结束。模型 ID 见 `GET /v1/models`。`TARGET=` 选择本机构建（例如 `mac:cpu`、`linux:cuda`、`win:amd`）；交叉构建用 `task build` 与 `task llama:fetch`，`task start` 必须在目标主机上运行。

### 3. 语音转文字

Whisper 经 whisper.cpp 在 CPU 上本地运行，无需 CGO 或 Python：

```sh
task whisper:fetch                                  # 固定 whisper.cpp b5907 运行库 -> lib/whisper/
tingly-infer setup --model whisper-small --yes      # 下载并校验 ggml 权重（不写服务配置）
task whisper:transcribe MODEL=whisper-small AUDIO=benchmark/media/audio-quick-brown-fox.wav WHISPER_LANG=en TIMING=1
```

CLI 解码 WAV 或 MP3，重采样到 16 kHz 单声道，输出带时间戳的分段。`PLAIN=1` 只打印文本，`JSON=1` 输出机器可读对象，`BEAM=`/`THREADS=` 调整解码。预编译运行库只有 CPU 后端，覆盖 Linux amd64/arm64 与 Windows amd64；macOS 按 [LLAMA.md](LLAMA.md#whispercpp-语音转文字运行库) 用 CMake 构建固定源码。

同一模型也可以直接提供 HTTP 服务。Whisper 总是在受监管子进程中运行，因为它的 ggml 构建无法与 llama.cpp 共享地址空间：

```sh
tingly-infer -speech ~/.tingly-infer/models/whisper-small/model.bin \
  -speech-lib lib/whisper/b5907/linux-amd64-cpu -speech-threads 4 -port 18191

curl -X POST http://127.0.0.1:18191/v1/audio/transcriptions \
  --form-string model=whisper-small \
  --form-string response_format=verbose_json \
  -F file=@benchmark/media/audio-quick-brown-fox.wav
# {"task":"transcribe","language":"en","duration":2.965,"text":"The quick brown fox jumps over the lazy dog.", ...}
```

InferenceService 文件使用 `speech:` 块（`path`、`library`、`threads`、`language`、`maxBytes`、`maxSeconds`）。支持 `json`、`text` 与 `verbose_json`；`srt`/`vtt` 返回 400。详见[语音转文字](.design/audio.md#服务集成第二阶段)。

### 4. 嵌入 Go 程序

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/tingly-dev/tingly-infer"
)

func main() {
	// 不再有纯 Go 引擎：Library 指向可信的 llama.cpp 目录
	// （task llama:fetch 安装的托管包位于 lib/<build>/<target>）。
	rt, err := infer.Open(".local/qwen.gguf", infer.CPUOptions{Backend: "llama", Library: "lib/b13865/linux-amd64-cpu"})
	if err != nil {
		log.Fatal(err)
	}
	defer rt.Close() // 请求结束后、回调之外关闭

	res, err := rt.Chat(context.Background(),
		[]infer.Message{{Role: "user", Content: "What is the capital of France?"}},
		infer.ChatOptions{MaxTokens: 32},
		func(text string) error { fmt.Print(text); return nil },
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\n%d prompt, %d completion tokens\n",
		res.Usage().InputTokens, res.Usage().OutputTokens)
}
```

`Runtime` 提供 `Handler()`，同一进程可以直接提供 OpenAI HTTP。需要模型 ID、冷启动与副本时使用 `infer.NewManager`；见 [NATIVE.md](NATIVE.md#按模型-id-冷启动)。

## 能力

| 能力 | 得到什么 | 参考 |
|---|---|---|
| 对话与流式 | OpenAI Chat 与 SSE；stop、seed、logprobs、`response_format` 与 usage；原生 Anthropic 形状的内容块。 | [OpenAI 参数](GUIDE.md#openai-参数) · [Anthropic 映射](NATIVE.md#anthropic-messages-映射) |
| 带语法约束的工具调用 | `tool_choice` auto/required、增量 `tool_calls`；llama.cpp 上用 GBNF 约束 JSON，而不是只靠提示解析。 | [工具语法](.design/generation.md#工具调用语法约束) |
| 思考 | 按请求设置思考预算；thinking、text、tool_use 块，带 Anthropic 停止原因与分项用量。 | [Anthropic 对齐](.design/gateway-usage.md#anthropic-messages-对齐) |
| 视觉 | llama.cpp mtmd + mmproj；image 内容块、OpenAI `image_url` data URI、能力上报。 | [图像输入](GUIDE.md#图像输入视觉理解) |
| OCR 与文档 | GLM-OCR（备选 Qwen3-VL-2B / Qwen2.5-VL-3B）走同一条 mtmd 路径：`task ocr` 读取单张图片，`ocr` 评测套件覆盖英文、中文与简单表格。 | [OCR](GUIDE.md#ocrglm-ocr) |
| macOS 原生 OCR | 经公共 `apple` 包接入 Apple Vision：无权重、无下载、无 HTTP；`infer.NewNativeOCR` 返回文本、置信度与包围盒，`infer.NativeCapabilities()` 上报 `apple-vision.ocr`。 | [macOS 原生](.design/apple-native.md) |
| macOS 原生语音合成 | 经公共 `apple` 包接入 AVSpeechSynthesizer：系统语音、无权重、无下载、无 HTTP；`infer.NewNativeSpeech` 返回交错 16-bit PCM 与 `WAV()`，可列出语音，能力名为 `apple-avspeech.tts`。 | [macOS 原生](.design/apple-native.md#与-llamacpp-tts-的分工) |
| 音频 | mtmd 音频投影；纯 Go WAV 与 MP3 解码；OpenAI `input_audio`。 | [音频输入](GUIDE.md#音频输入语音理解) |
| 语音转文字 | Whisper ggml 模型经 whisper.cpp；WAV/MP3 解码、语言识别、分段时戳与 `/v1/audio/transcriptions`；每个实例运行在受监管 worker 中。 | [语音转文字](GUIDE.md#语音转文字whisper) |
| 嵌入与重排 | `/v1/embeddings` 返回 L2 归一化向量；`/v1/rerank` 按余弦排序（基于嵌入，不是 cross-encoder）。 | [嵌入](GUIDE.md#嵌入模型与-v1embeddings) · [重排](.design/generation.md#重排-v1rerank) |
| 生图与编辑 | `/v1/images/generations` 与 multipart `/v1/images/edits`；文生图、img2img 与局部重绘。 | [图像生成](.design/image.md) |
| 批量 | `BatchChat`/`Manager.BatchChat` 与 `/v1/batches`：逐项错误、期限、优先级与按 token 分块。 | [批量推理](.design/control.md#批量推理) |
| LoRA 适配器 | 随基座加载的固定 GGUF 适配器；请求用 `adapter` 与 `adapter_scale` 选择；缓存按适配器分区。 | [LoRA 适配器](.design/models.md#lora-适配器) |
| 副本与缓存路由 | 每个模型最多 16 个实例；会话固定在自己的 KV 上；就绪副本按前缀与 pin 权重优先。 | [多副本缓存路由](.design/prefix.md#多副本缓存局部性路由) |
| KV 与前缀缓存 | 显式会话、自动前缀复用、Anthropic `cache_control` 断点、主机/磁盘卸载、f16/q8_0/q4_0 KV。 | [前缀复用](.design/prefix.md) |
| 准入与调度 | 按模型并发槽、带 `Retry-After` 的有界队列、请求优先级、可选动态合批。 | [调度与容量](GUIDE.md#调度与容量) |
| 工作进程隔离 | 每个 llama.cpp 实例可运行在受监管子进程中，支持崩溃/卡死检测与退避重启。 | [故障隔离](.design/isolation.md) |
| 就绪、排空与管理 | `/readyz`、`POST /admin/drain`、热重载、缓存清理/撤销与会话列表，统一使用一个 bearer。 | [排空与退出](.design/lifecycle.md#排空就绪与进程退出) · [控制面](.design/control.md) |
| 观测 | Prometheus `/metrics`、有界请求环 `/debug/requests`、带请求 ID 与阶段耗时的结构化日志。 | [Prometheus 指标](.design/observability.md#prometheus-指标) · [请求追踪](.design/observability.md#请求追踪与-debugrequests) |
| 模型供给 | `hfcache` 下载（镜像、续传、离线）；`validate`、`pull`、`plan` 做部署前检查与容量规划。 | [模型生命周期](.design/lifecycle.md#部署前校验与拉取) · [hfcache](hfcache/doc.go) |

## 架构

```mermaid
flowchart LR
  app["Go 应用<br/>infer.Open / Manager"] --> mgmt
  tb["Tingly Box<br/>鉴权 · 路由 · 协议"] -->|原生 Go 调用| mgmt
  http["OpenAI HTTP 客户端"] -->|HTTP / SSE| mgmt
  subgraph infer["Tingly Infer"]
    mgmt["管理层<br/>准入 · 调度 · KV/前缀缓存<br/>副本 · 预算 · 隔离"]
    gen["生成层<br/>模板 · 分词器 · 采样<br/>工具 · 思考 · 媒体"]
    mgmt --> gen
    gen --> llama["llama.cpp<br/>llama 绑定（purego）"]
    gen --> sd["stable-diffusion.cpp<br/>sdcpp 绑定（purego）"]
    gen -.-> mlx["MLX（实验）<br/>mlx 绑定（purego）"]
  end
```

**边缘与协议。** 生产中 Tingly Box（TB）是网关：API 令牌、租户、路由、配额与对外协议转换都由它负责，Infer 不重复这些职责。独立运行时，Infer 只监听回环地址并提供 OpenAI Chat、补全、嵌入、重排、生图与语音转写 HTTP 接口。它的 Go 契约采用 Anthropic Messages 的形状：system 块、内容块、`cache_control`、思考、停止序列与用量都是一等字段。TB 把 OpenAI Chat 与 Anthropic Messages 都映射到同一运行时，一个工作进程即可同时服务两类客户端。

**管理层。** 这是产品的核心。模型注册表负责加载、预热与淘汰；准入与调度分配并发槽、排队位置与优先级；缓存层处理显式会话、自动前缀、`cache_control` pin 以及主机/磁盘 KV 卸载；副本按负载与缓存局部性路由；资源账本约束显存、主机内存与上下文；隔离层监管原生工作进程。

**生成层。** GGUF 元数据决定适配器、分词器与模板。渲染优先使用模型内置的 Jinja 模板或 llama.cpp 内置模板；采样、工具语法、思考块、媒体 parts 与 Anthropic 风格的块事件都在这一层，所有引擎共用。采样、对话模板、语法约束、分词器与 GGUF 读取均为自研 Go 包，不链接第三方推理库。

**引擎。** llama.cpp 经自持 `llama` 绑定加载，绑定由固定头文件生成，并在加载时自检。没有纯 Go 回退：运行 GGUF 需要 llama.cpp 库，vdevice 模拟器（`-vdevice`）不需要，用于 CI 与测试。stable-diffusion.cpp 经 `sdcpp` 运行，MLX 经 `mlx` 运行，但它的图运行时仍是实验性质，尚未接入服务管理层。动态库只从显式可信路径打开，不在系统路径中搜索。

**运维。** 指标、请求追踪、结构化日志与管理 API 共用同一个请求 ID 和同一个 bearer。它们是运维接口，不是事后补丁。

### 公共 Go 包

以下包位于仓库根部，可被其他程序直接 import；它们的非测试代码只依赖标准库或 purego，不引用 `internal/...`。

| 包 | 用途 |
|---|---|
| [`hfcache`](hfcache/doc.go) | Hugging Face hub 缓存解析与下载：镜像、续传、离线、LFS 摘要；只用标准库。 |
| [`llama`](llama/doc.go) | 自持 llama.cpp purego 绑定，由固定 b13865（v1.3.0）头文件生成，带符号/布局清单与加载时自检。 |
| [`mlx`](mlx/doc.go) | mlx-c purego 绑定：数组、量化 matmul、注意力、RoPE、采样与 KV 缓冲。 |
| [`mlx/plan`](mlx/plan/doc.go) · [`mlx/graph`](mlx/graph/doc.go) | `config.json` 与 safetensors 头 → 归一化模型计划；带摘要校验的图清单。 |
| [`sdcpp`](sdcpp/doc.go) | stable-diffusion.cpp purego 绑定，支持文生图、img2img 与局部重绘。 |
| [`whisper`](whisper/doc.go) | whisper.cpp purego 绑定，固定 b5907，支持语音转文字；含 amd64 System V 调用跳板。 |
| [`ggml`](ggml/doc.go) | 拒绝在同一进程中加载两份不同的 ggml 构建。 |
| [`limitread`](limitread/doc.go) | 按字节上限读取不可信文件。 |

## 性能

以下数字全部来自 [HISTORY.md](HISTORY.md)，均在 Linux amd64 CPU 上测得。目前没有 GPU 吞吐数据。测试主机为共享环境（load average 约 6–21），这些数字说明方向与量级，不是 SLA；请在你自己的硬件上重跑 `task bench:backends`。

**引擎对比。** Qwen2.5-0.5B-Instruct Q8_0，2,048 token 上下文，贪心采样，生成 64 token，8 线程，5 轮中位数。TTFT 为首 token 时间，提示分别为 128 与 1,022 token。证据：[后端横向基准](HISTORY.md#2026-12-16--后端横向基准yzma--own--goinfer-cpu)。该次测得的纯 Go GoInfer CPU 后端（TTFT 717 ms，解码 48.1 与 38.3 tok/s）已被移除。

| 引擎 | TTFT 128 | 预填充 128 | 解码 128 | TTFT 1,022 | 预填充 1,022 | 解码 1,022 |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp（自持绑定） | 407 ms | 314 tok/s | 50.8 tok/s | 3.26 s | 314 tok/s | 48.1 tok/s |

**缓存与冷启动收益。**

| 场景 | 改前 | 改后 | 证据 |
|---|---:|---:|---|
| 重复 128 token 提示 | 中位 572.06 ms | 中位 67.99 ms | [前缀复用](HISTORY.md#qwen25-前缀与并发) |
| 重复 1,056 token 提示 | 5.303 s | 84.35 ms | [前缀复用](HISTORY.md#qwen25-前缀与并发) |
| 重新加载 Qwen2.5 Q8_0（645 MiB） | 2.76 s | 0.46 s | [冷启动](HISTORY.md#2026-12-16--冷启动重叠摘要受信摘要缓存与并行组件) |
| 新进程使用持久摘要缓存 | 3.05 s | 0.21 s | [持久缓存](HISTORY.md#2026-12-16--opt-in-持久摘要缓存) |
| 从主机内存恢复 694 token KV | 冷算 3.96 s | 恢复 0.44 s | [分层卸载](HISTORY.md#2026-12-16--自持绑定的分层-kv-卸载) |
| 两个副本、相同前缀 | 0/20 命中 | 15/20 命中 | [副本路由](HISTORY.md#2026-12-15--多副本缓存局部性路由) |
| 隔离工作进程，每 token | 进程内 | +2.9–3.9% | [故障隔离](HISTORY.md#2026-12-15--llamacpp-故障隔离) |

前缀两行重复几乎相同的输入，是最有利的情况；1,056 token 一行只有一次观测。冷启动两行测量的是解析与摘要：未启用持久缓存的新进程仍要完整读取并计算 SHA-256（本机 645 MiB 约 2.4 s）。KV 量化把每 token 的 KV 从 12,288 B（f16）降到 6,528 B（q8_0，53.1%）或 3,456 B（q4_0，28.1%），但 q8_0 的 32 个贪心 token 中有 11 个与 f16 不同，q4_0 的输出明显退化，因此默认仍是 f16。CPU 上 SD-Turbo 生成 256×256、1 步，原生调用耗时 6.34 s，含首次组件加载；首个请求端到端 13.9 s。

## 模型支持

| 输入 | 本仓库验证过的模型 | 引擎 | 说明 |
|---|---|---|---|
| 文本 GGUF | Qwen2.5-0.5B、Qwen3-0.6B、Qwen3.5-0.8B、SmolLM2-135M、HY-MT1.5-1.8B、Inkling-2-Mini | llama.cpp | 工具与思考取决于模型和模板；用 `task inspect` 查看选中的适配器。 |
| 参考模型 | TinyStories（`stories260K.bin` + `tok512.bin`） | `infer.Load`，纯 Go 参考模型（不经 GoInfer） | 不是 GGUF；用于协议与数值检查。 |
| 视觉 | SmolVLM-256M + mmproj；GLM-OCR、Qwen3-VL-2B 或 Qwen2.5-VL-3B + mmproj（OCR） | llama.cpp mtmd | PNG/JPEG/GIF，不支持 WebP；图像请求不使用前缀与会话 KV。 |
| 音频 | LFM2-Audio-1.5B + mmproj | llama.cpp mtmd | 无 CGO 构建支持 WAV 与 MP3；不支持 AAC；音频与图像不能混用。 |
| 语音转文字 | Whisper Base/Small/Large-v3 Turbo（ggml） | whisper.cpp | 只支持 WAV/MP3；`/v1/audio/transcriptions`（json、text、verbose_json）；Linux 与 Windows 提供 CPU 预编译运行库；macOS 需自建；不支持 srt/vtt。 |
| 嵌入 | bge-small-en-v1.5 | llama.cpp | 编码器-only；对该模型的聊天请求返回 404。 |
| 生图 | SD-Turbo（CPU）；Qwen-Image 与 Qwen-Image-Edit（GPU） | stable-diffusion.cpp | Qwen-Image 面向 24 GB 级显卡（Q8_0 全驻留需要 40–48 GB），权重 11–17 GiB；本仓库未做 GPU 验证。 |
| LoRA | Qwen2.5-0.5B 上的 2 MiB r=8 适配器 | llama.cpp | 仅 llama 后端；输出会变化，scale 0 与基座一致。 |
| MLX 权重 | mlx-community 的 Qwen2.5、Qwen3、SmolLM2 4/8bit | mlx 图运行时 | logits 对拍通过；尚未接入服务管理层。 |

其他模型先用 `task inspect` 指向可信 GGUF 查看结果。Infer 会按元数据选择适配器，但分词器、模板与引擎仍须支持它。大模型文本、Qwen-Image 与任何延迟敏感部署都需要 GPU；CUDA、Metal 与 Vulkan 运行库由 `task llama:fetch TARGET=...` 安装。CPU 路径是真实可用的，但共享 CPU 上的 0.5B 模型适合开发与边缘部署，不是数据中心的替代品。

## 部署

Infer 可以作为独立 worker 运行，也可以作为 TB 的进程内提供商。它默认只监听回环地址；容器内用 `-host` 绑定 `0.0.0.0`。远程访问请在前面放 TB 或反向代理。鉴权使用 `TINGLY_INFER_API_KEY`；设置后所有路由（包括 `/metrics`、`/debug/requests` 与 `/admin/*`）都要求该 bearer 令牌。管理端点只在设置密钥时挂载。

用 YAML（`InferenceService`）声明服务：

```yaml
apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: local}
spec:
  server: {port: 18191, timeout: 3m}
  runtime: {library: auto, context: 2048}
  resources: {maxLoaded: 1}
  models:
    - id: qwen
      path: .local/qwen.gguf
      lifecycle: {preload: false, keepAlive: 5m}
```

请把文件放在仓库根目录；路径相对 YAML 文件所在目录。[config/local.yaml](config/local.yaml) 是下文使用的可运行版本。先做部署前检查：

```sh
CGO_ENABLED=0 go build -o tingly-infer ./cmd/tingly-infer
./tingly-infer validate --config config/local.yaml          # 解析配置，检查文件、摘要、设备与预算
./tingly-infer pull --config config/local.yaml --dry-run    # 只打印下载计划
./tingly-infer plan -model .local/qwen.gguf -context 2048 -reserve-mib 8192
```

`validate` 出错时返回非零，加上 `--strict` 后警告也视为失败。`pull` 会校验已有文件，并且绝不覆盖。`plan` 只读 GGUF 头部，报告权重、KV、工作区、是否能放下，以及每张设备能容纳多少个所请求长度的完整上下文；它是准入估算，不是显存实测。

启动 worker。请先在当前 shell 设置密钥：管理端点只在服务进程看到密钥时才挂载。

```sh
export TINGLY_INFER_API_KEY="$(openssl rand -hex 32)"
task serve CONFIG=config/local.yaml                         # 构建并启动 worker
```

另开终端，导出同一个密钥后执行：

```sh
curl -fsS -H "Authorization: Bearer $TINGLY_INFER_API_KEY" http://127.0.0.1:18191/readyz
curl -fsS -H "Authorization: Bearer $TINGLY_INFER_API_KEY" http://127.0.0.1:18191/metrics
curl -fsS -X POST -H "Authorization: Bearer $TINGLY_INFER_API_KEY" \
  'http://127.0.0.1:18191/admin/drain?grace=60s'
```

要让每个 llama.cpp 实例运行在受监管子进程中，先停止上面的 worker，再以隔离模式重启：

```sh
task serve CONFIG=config/local.yaml -- -isolation worker
```

`/readyz` 给负载均衡器做探针；`/healthz` 提供模型、队列、缓存、工作进程与 KV 状态。排空不可逆：新请求收到 503 与 `Retry-After`，在途请求继续完成，之后再发 `?abort=1` 会取消剩余请求。SIGTERM 走同一条路径，排空完成后退出码为 0。`/admin/reload`、`/admin/cache/flush`、`/admin/cache/forget` 与 `/admin/sessions` 使用同一个令牌。

生产环境有两点必须注意。第一，llama.cpp、stable-diffusion.cpp 与 whisper.cpp 各自携带一份 ggml，`ggml` 守卫会拒绝在同一进程中加载两份不同构建；生图模型请放在独立进程，或开启 `-isolation worker`，语音转写则总是运行在受监管子进程中。第二，原生库与权重都是可信输入：只从运维方控制的目录加载，不要把回环服务直接暴露给不可信客户端。

### 安装发行包或运行容器

安装脚本解析最新 GitHub release（或用 `VERSION=vX.Y.Z` 固定），按 `SHA256SUMS` 校验归档，再把二进制放到 `~/.local/bin`（或 `PREFIX=/opt/tingly`）。默认拒绝 root；`BASE_URL=` 可指向镜像站。

```sh
curl -fsSL https://raw.githubusercontent.com/tingly-dev/tingly-infer/main/install.sh -o install.sh
sh install.sh
```

安装完成后运行一次 `tingly-infer setup --yes`：它把固定版本的 llama.cpp 运行库和起始模型装到 `~/.tingly-infer`，写好服务配置并打印 `serve` 与 `curl` 命令。随后 `tingly-infer doctor` 离线核对已安装的二进制、运行时与模型文件；无网络主机改为导入在别处导出的 bundle。

`cpu` 镜像自带 llama.cpp CPU 运行库、SmolLM2 135M Q8_0，以及构建期由 `setup` 生成的服务配置，因此无需额外挂载即可发出第一个请求；`slim` 只含二进制，模型与运行库挂载到 `/data`。两者都以非 root 用户运行，适配只读根文件系统，并用 `/readyz` 做健康检查。

```sh
task image:build
docker run --rm -p 18191:18191 --read-only --tmpfs /tmp tingly-infer:cpu
```

容器可被其他主机访问时请设置 `TINGLY_INFER_API_KEY`：包括 `/metrics` 与 `/debug/requests` 在内的所有路由都要求该令牌。归档命名、清单、镜像卷、镜像站与 CI 流程见[发行与容器](RELEASE.md)。

## 项目状态与路线图

**已在真实硬件上验证（Linux amd64 CPU）。**

- llama.cpp CPU 路径，覆盖工具、思考、视觉、音频、嵌入、重排、LoRA、批量、副本、KV 卸载与 KV 量化。
- `task e2e`：2026-12-15 全量 19/19 步，包括生图、img2img、排空与 YAML 服务启动。
- `task parity`：自持 llama 绑定替换旧实现后，12/12 个必需用例通过已提交基线。
- 双副本、5 分钟、2,566 次请求的浸泡：goroutine 与文件描述符保持在基线（+1 / +0），会话按 TTL 归零，错误率与 KV 账本均无泄漏。
- CPU 上的 SD-Turbo 生图与编辑；隔离子进程的崩溃/重启做了端到端验证。

**尚未验证。** 真实 GPU 上的 CUDA、Metal、ROCm 与 Vulkan 推理（二进制可以构建，缺失设备的拒绝路径有测试；多卡放置与显存估算使用模拟设备）。GPU 上的 Qwen-Image。Windows 隔离子进程的句柄继承。Apple Silicon 上的 MLX：Go 图构建在三个小模型上与 mlx-lm 的 logits 完全一致，但在 Linux CPU 参考构建上只有约 0.2 token/s，服务入口仍处于提议阶段。投机解码受阻：固定版本的 llama.cpp 没有暴露草稿模型 API。以上硬件项与其余待办统一记录在[路线图](.design/roadmap.md)。

项目尚未到 1.0。请固定提交，针对自己的权重运行 `task parity` 与 `task e2e`，并把新的测量写入 HISTORY.md。

## 文档

README 是入口，更深入的材料目前以中文维护：

| 文档 | 内容 |
|---|---|
| [GUIDE.md](GUIDE.md) | 运维手册：模型下载、工具、视觉/音频、嵌入、生图、批量、调度、会话、YAML、校验、排空、隔离。 |
| [NATIVE.md](NATIVE.md) | 在 Go 中嵌入 Infer、Anthropic Messages 映射、TB 原生模式与隔离 API。 |
| [LLAMA.md](LLAMA.md) | llama.cpp 运行库安装、GPU 卸载、Metal 与多卡分层。 |
| [RELEASE.md](RELEASE.md) | 发行归档、`SHA256SUMS`、`manifest.json`、`install.sh`、容器镜像与 GitHub Actions 流程。 |
| [HISTORY.md](HISTORY.md) | 按日期记录的测量与验证；性能一节的数字都链接到这里。 |
| [eval/README.md](eval/README.md#comparing-baselines) | 统一评测入口（`task eval`：自动引擎/模型/运行时库、`ENGINE=`、`SUITE=`、`PERF=1`、`ENGINE=mlx`）、已提交基线与多基线对比表（`task eval:report`，支持终端表格/Markdown/CSV/JSON）。 |
| [.design/benchmarks.md](.design/benchmarks.md#本地性能评测) | 本地性能评测（`task eval SUITE=perf` / `PERF=1`，自动引擎/库/模型）：冷启动、短提示 TTFT、解码、内存、模型切换、并发、缓存收益、磁盘与稳定性，基线在 `eval/perf/`。 |
| [script/limit/](script/limit/README.md) | 极限压力测试（`task limit`）：接近 8192 token 的上下文、parallel=4 queue=8 并发、长流式中止、批量边界、KV 卸载反复与混合负载，输出 `.local/limit/` 下的通过/失败 JSON 与表格。 |
| [script/check/](script/check/README.md) | 仓库检查（`task check`、`task check:changed`）：fmt、generated、tidy、docs、vet、cross、test、eval 与按变更范围缩放的 `changed` 模式。 |
| [.design/](.design/README.md) | 按主题组织的设计决策；[roadmap.md](.design/roadmap.md) 是唯一的任务跟踪表。 |
| [script/example/](script/example/README.md) | 可直接运行的示例，包括基于 llama.cpp 的 Qwen 与混元翻译。 |
| [hfcache](hfcache/doc.go)、[llama](llama/doc.go)、[mlx](mlx/doc.go)、[sdcpp](sdcpp/doc.go)、[ggml](ggml/doc.go)、[limitread](limitread/doc.go) | 代码中的公共包文档。 |

## 验证一台机器

一条命令完成整机验证，并写出一份可直接发回的报告：

```sh
git pull && task validate
```

它按操作系统和 setup 探测到的 GPU Profile 自动选择预设，把运行库和 live 测试模型拉进默认 Hugging Face 缓存（无需环境变量），然后依次运行快速检查、live 测试、TB 路径冒烟、服务冒烟（chat、`json_object`、`/healthz` 放置）、与已提交基线对比的 eval、性能 eval 与 `vdevice calibrate`、`vdevice predict`。某一步失败后继续执行后面的步骤。报告写到 `validate-out/validate-report.<host>.<preset>.<commit>.md`（另有同名 `.json`），完整日志在 `validate-out/logs/`。

| 预设 | 内容 |
|---|---|
| `mac-metal` | Apple Silicon：Metal 冒烟、Metal eval、MLX 检查/测试/基准 |
| `linux-cpu`、`windows-cpu` | CPU 构建与 eval |
| `linux-cuda`、`windows-cuda` | CUDA 构建；两张及以上 GPU 时另测 layer/tensor 切分（row 仅 SYCL，CUDA 上回退 layer）、自动切分计划、KV 放主机内存、部分卸载 |
| `linux-vulkan` | AMD 等 Vulkan GPU（llama.cpp 的 `amd` 构建），同样的 GPU 检查 |
| `vdevice` | 只用模拟硬件：在 vdevice profile 上跑服务、多卡切分与预测 |

`PROFILE=<预设>` 覆盖自动探测，`QUICK=1` 跳过 `check all` 和 eval，`STEPS=serve,eval` 只跑指定步骤，`STEPS=live-test RUN='TestA|TestB'` 只复验这几个 live 测试，`FETCH=0` 不下载，`VERBOSE=1` 实时打印每条命令的输出，`task validate -- --list` 打印计划。终端每步只打一行，只有出问题时才打印摘录；报告开头先列需要处理的问题，文档记录过的模型质量问题列为已知问题，不算失败。详见 [.design/validation.md](.design/validation.md)。

## 参与开发

```sh
task check:changed       # 内循环：只对受影响包运行 fmt/tidy/vet/cross/test
task check               # 完整快速集：fmt、generated、tidy、docs、vet、cross、test、eval
task build:matrix        # 交叉构建并 vet Linux、macOS、Windows
```

`task docs:check` 检查相对链接、锚点、任务名与设计索引；各项检查、退出码与按变更范围缩放的 `changed` 模式见 [script/check/README.md](script/check/README.md)。`task e2e`、`task stress`、`task soak` 与 `task limit` 会使用真实模型，需要本机权重（`-race` 还需要 CGO）。仓库约定见 [AGENTS.md](AGENTS.md)；改变行为前，请先在 `.design/` 中按主题记录设计决策。设计索引说明了应包含的内容：问题、备选方案、选择理由、代价与验证方法。

<!-- BEGIN GENERATED THIRD-PARTY COMPONENTS -->
## 第三方组件

Tingly Infer 是独立项目，与下列项目无从属、背书或赞助关系；名称仅用于说明 Infer 加载或引用的组件。

| 组件 | 用途 | 许可 |
|---|---|---|
| llama.cpp | GGUF 文本、视觉、音频与嵌入推理，LoRA 适配器、对话模板与 GBNF 约束的工具调用 | MIT |
| stable-diffusion.cpp | 文生图、img2img 与局部重绘 | MIT |
| whisper.cpp | WAV 与 MP3 音频的语音转文字 | MIT |
| MLX | 实验性 MLX 引擎使用的 Apple Silicon 数组与模型图运行时 | MIT |
| mlx-c | 向 Go 暴露 MLX 数组与算子的 C API | MIT |
| github.com/ebitengine/purego | 无需 CGO 的 dlopen/dlsym FFI | Apache-2.0 |
| github.com/nikolalohinski/gonja/v2 | Jinja2 对话模板渲染 | MIT |
| go.yaml.in/yaml/v3 | 解析 InferenceService 配置、对拍套件与模型目录的 YAML | MIT AND Apache-2.0 |
| golang.org/x/sys | 平台与系统调用辅助 | BSD-3-Clause |
| github.com/hajimehoshi/go-mp3 | 纯 Go MPEG Layer III（MP3）音频解码器 | Apache-2.0 |

每个组件的上游链接、许可原文与使用方式见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。[THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt) 列出发行版中的每个 Go 模块及其许可类型、逐模块版权行与上游链接，并附上许可原文与上游 NOTICE 文件。

Infer 源码树与发行归档不包含编译后的原生库，也不包含任何模型权重；仓库中唯一的第三方源码是 `llama/headers/` 下原样保存的 llama.cpp 公共头文件，仅用于生成绑定。运行时 Infer 只从运维方控制的路径打开原生库；`llama:fetch`、`sdcpp:fetch`、`whisper:fetch`、`mlx:fetch` 与安装器下载固定版本的上游构建，模型权重由你自行提供。可选的 `cpu` 容器镜像在构建时运行 `setup`，把固定版本的 llama.cpp 运行库与 SmolLM2 演示模型装进镜像，因此该镜像会再分发这些组件。

模型权重适用其自身的许可：例如 Qwen 系列为 Apache-2.0，OpenAI Whisper 模型权重为 MIT，可选 `cpu` 镜像中的 SmolLM2 演示模型为 Apache-2.0，LLaMA 系列采用 Meta Llama 社区许可，部分模型还附带可接受使用或署名条款。除该演示模型外，Infer 不向你提供任何权重。请在模型自己的仓库中核对许可并确保合规。
<!-- END GENERATED THIRD-PARTY COMPONENTS -->

## 许可

Tingly Infer 采用 [Mozilla Public License 2.0](LICENSE.txt) 或[商业许可](LICENSE-COMMERCIAL.txt)。模型、原生库与第三方依赖各自适用其许可条款；完整说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)，打包进二进制的 Go 模块的许可原文与署名见 [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt)。
