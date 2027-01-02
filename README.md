**English** · [简体中文](README.zh-CN.md)

# Tingly Infer

**A CGO-free Go inference runtime with a real management layer.**

Tingly Infer turns local models into a managed inference service. Go programs get a native inference API; operators get one Go binary with admission, scheduling, KV and prefix caching, replicas, budgets, worker isolation and observability. Anthropic Messages is the native request model, OpenAI is served over HTTP, and llama.cpp, stable-diffusion.cpp and MLX run through self-owned purego bindings — no CGO and no Python at runtime.

[![Go 1.26](https://img.shields.io/badge/Go-1.26-00ADD8?logo=go&logoColor=white)](go.mod)
[![CGO-free](https://img.shields.io/badge/CGO-disabled-success)](Taskfile.yml)
[![License: MPL 2.0](https://img.shields.io/badge/license-MPL--2.0-blue)](LICENSE.txt)
[![Decode 50.8 tok/s](https://img.shields.io/badge/decode-50.8%20tok%2Fs-informational)](#performance)

[Quick start](#quick-start) · [What it does](#what-it-does) · [Architecture](#architecture) · [Performance](#performance) · [Deployment](#deployment) · [Release](RELEASE.md) · [Status](#project-status-and-roadmap) · [Docs](#documentation)

## Why this exists

A thin wrapper is enough to call a model once. A service needs to decide what happens when ten clients arrive at once, when a model is not loaded yet, when a worker crashes, or when the GPU is full. Tingly Infer is that missing half.

- **A management layer, not a proxy.** Infer decides when a model is loaded, which requests may run, which replica holds the KV cache, how much VRAM a model may reserve, and what happens when a native worker crashes. llama.cpp still does the math; Infer makes it manageable.
- **No CGO, no Python at runtime.** The server, the library and every engine binding build with `CGO_ENABLED=0`. Shared libraries are opened by explicit path with purego. Python appears only in development, as an MLX reference oracle for committed parity fixtures.
- **Anthropic-first, OpenAI-compatible.** The native Go contract mirrors Anthropic Messages: system blocks, content blocks, `cache_control`, thinking budgets, stop sequences and split usage. OpenAI Chat, completions, embeddings, rerank and images are HTTP adapters over the same runtime. One worker can serve both audiences through [Tingly Box](https://github.com/tingly-dev/tingly-box).
- **One binary, several engines.** llama.cpp for GGUF text and multimodal models, stable-diffusion.cpp for image generation and editing, whisper.cpp for speech-to-text, MLX for Apple Silicon. Each binding resolves its required symbols before use; the llama and whisper bindings also require their pinned library versions.
- **Operator tooling included.** YAML `InferenceService` files, `validate`/`pull`/`plan`, readiness and drain, per-model limits, replica placement, crash isolation, Prometheus metrics and request-level tracing.

Infer is deliberately not a gateway: identity, tenants, quotas and public protocol conversion belong to Tingly Box or your own edge. It is also not a reimplementation of llama.cpp: the engines compute, Infer governs.

## Quick start

Requirements: Go 1.26+ and [Task v3](https://taskfile.dev/installation/). Commands run from the repository root.

### 1. First answer

Needs the pinned llama.cpp runtime (`task llama:fetch`, see step 2) but no CGO; the binary loads it at run time. This downloads the official Qwen2.5-0.5B-Instruct Q8_0 weights (about 645 MiB, SHA-256 verified; an existing Hugging Face cache is reused).

```sh
task llama:fetch
task example:qwen:fetch
task example:qwen -- -prompt "What is the capital of France?"
```

The example prints the answer and exits. It runs on llama.cpp (`LIB=` points at another library directory).

### 2. Serve a GGUF with llama.cpp

```sh
task llama:fetch    # pinned llama.cpp v1.3.0 (b13865) runtime for this host -> lib/
task llama:check    # verify the libraries and device selection
task start          # build, load .local/qwen.gguf and listen on 127.0.0.1:18191
```

In another terminal, send a streaming OpenAI Chat request:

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

The stream ends with `[DONE]`. Model IDs are listed by `GET /v1/models`. `TARGET=` selects the host build (for example `mac:cpu`, `linux:cuda`, `win:amd`); cross-target builds are done with `task build` and `task llama:fetch`, while `task start` must run on the target host.

### 3. Transcribe speech

Whisper runs through whisper.cpp on the CPU, with no CGO and no Python:

```sh
task whisper:fetch                                  # pinned whisper.cpp b5907 runtime -> lib/whisper/
tingly-infer setup --model whisper-small --yes      # download and verify the ggml weights (no service file)
task whisper:transcribe MODEL=whisper-small AUDIO=benchmark/media/audio-quick-brown-fox.wav WHISPER_LANG=en TIMING=1
```

The CLI decodes WAV or MP3, resamples to 16 kHz mono and prints timestamped segments. `PLAIN=1` prints only the text, `JSON=1` emits a machine-readable object, and `BEAM=`/`THREADS=` tune decoding. The prebuilt runtime is CPU-only and covers Linux amd64/arm64 and Windows amd64; macOS builds the pinned source with CMake, as described in [LLAMA.md](LLAMA.md#whispercpp-语音转文字运行库).

The same model can be served over HTTP. Whisper always runs in a supervised worker process, because its ggml build cannot share an address space with llama.cpp:

```sh
tingly-infer -speech ~/.tingly-infer/models/whisper-small/model.bin \
  -speech-lib lib/whisper/b5907/linux-amd64-cpu -speech-threads 4 -port 18191

curl -X POST http://127.0.0.1:18191/v1/audio/transcriptions \
  --form-string model=whisper-small \
  --form-string response_format=verbose_json \
  -F file=@benchmark/media/audio-quick-brown-fox.wav
# {"task":"transcribe","language":"en","duration":2.965,"text":"The quick brown fox jumps over the lazy dog.", ...}
```

In an InferenceService file the same model uses a `speech:` block (`path`, `library`, `threads`, `language`, `maxBytes`, `maxSeconds`). `json`, `text` and `verbose_json` are supported; `srt`/`vtt` return 400. See [Speech to text](.design/audio.md#服务集成第二阶段).

### 4. Embed it in Go

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/tingly-dev/tingly-infer"
)

func main() {
	// There is no pure-Go engine: Library names a trusted llama.cpp directory
	// (the managed pack from task llama:fetch is lib/<build>/<target>).
	rt, err := infer.Open(".local/qwen.gguf", infer.CPUOptions{Backend: "llama", Library: "lib/b13865/linux-amd64-cpu"})
	if err != nil {
		log.Fatal(err)
	}
	defer rt.Close() // after the request, outside the callback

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

`Runtime` exposes `Handler()`, so the same process can serve OpenAI HTTP. For model IDs, cold starts and replicas, use `infer.NewManager`; see [NATIVE.md](NATIVE.md#按模型-id-冷启动).

## What it does

| Capability | What you get | Reference |
|---|---|---|
| Chat and streaming | OpenAI Chat with SSE, stop sequences, seed, logprobs, `response_format` and usage; Anthropic-shaped blocks natively. | [OpenAI parameters](GUIDE.md#openai-参数) · [Anthropic mapping](NATIVE.md#anthropic-messages-映射) |
| Tools with grammar | `tool_choice` auto/required, incremental `tool_calls`, and GBNF-constrained JSON on llama.cpp instead of prompt-and-pray parsing. | [Tool grammar](.design/generation.md#工具调用语法约束) |
| Thinking | Per-request thinking budgets; thinking, text and tool-use blocks with Anthropic stop reasons and split usage. | [Anthropic alignment](.design/gateway-usage.md#anthropic-messages-对齐) |
| Vision | llama.cpp mtmd through an mmproj projector; image blocks, OpenAI `image_url` data URIs, capability reporting. | [Vision input](GUIDE.md#图像输入视觉理解) |
| OCR and documents | GLM-OCR (Qwen3-VL-2B and Qwen2.5-VL-3B available) through the same mtmd path: `task ocr` reads one image, and the `ocr` eval suite covers English, Chinese and simple tables. | [OCR](GUIDE.md#ocrglm-ocr) |
| macOS native OCR | Apple Vision through the public `apple` package: no weights, no download and no HTTP; `infer.NewNativeOCR` returns text, confidence and boxes, and `infer.NativeCapabilities()` reports `apple-vision.ocr`. | [macOS native](.design/apple-native.md) |
| macOS native speech | AVSpeechSynthesizer through the public `apple` package: system voices, no weights, no download and no HTTP; `infer.NewNativeSpeech` returns interleaved 16-bit PCM plus `WAV()`, can list voices and reports `apple-avspeech.tts`. | [macOS native](.design/apple-native.md#与-llamacpp-tts-的分工) |
| Audio | mtmd audio projectors; pure-Go WAV and MP3 decoding; OpenAI `input_audio`. | [Audio input](GUIDE.md#音频输入语音理解) |
| Speech to text | Whisper ggml models through whisper.cpp; WAV/MP3 decoding, language detection, segment timestamps and `/v1/audio/transcriptions`; each instance runs in a supervised worker. | [Speech to text](GUIDE.md#语音转文字whisper) |
| Embeddings and rerank | `/v1/embeddings` with L2-normalized vectors; `/v1/rerank` cosine ranking (embedding-based, not a cross-encoder). | [Embeddings](GUIDE.md#嵌入模型与-v1embeddings) · [Rerank](.design/generation.md#重排-v1rerank) |
| Image generation and editing | `/v1/images/generations` and multipart `/v1/images/edits`; text-to-image, img2img and masked repaint. | [Image design](.design/image.md) |
| Batch | `BatchChat`/`Manager.BatchChat` and `/v1/batches`: per-item errors, deadlines, priority and token chunking. | [Batch inference](.design/control.md#批量推理) |
| LoRA adapters | Pinned GGUF adapters loaded with the base model; per-request `adapter` and `adapter_scale`; cache partitioned by adapter. | [LoRA adapters](.design/models.md#lora-适配器) |
| Replicas and cache routing | Up to 16 instances per model; sessions stick to their KV; ready replicas are preferred by prefix and pin weight. | [Cache-aware routing](.design/prefix.md#多副本缓存局部性路由) |
| KV and prefix cache | Explicit sessions, automatic prefix reuse, Anthropic `cache_control` breakpoints, host/disk offload, f16/q8_0/q4_0 KV. | [Prefix reuse](.design/prefix.md) |
| Admission and scheduling | Per-model parallel slots, bounded queue with `Retry-After`, request priorities and optional dynamic batching. | [Scheduling](GUIDE.md#调度与容量) |
| Worker isolation | Each llama.cpp instance can run in a supervised subprocess with crash/hang detection and backoff restart. | [Fault isolation](.design/isolation.md) |
| Readiness, drain, admin | `/readyz`, `POST /admin/drain`, hot reload, cache flush/forget and session listing, all behind one bearer token. | [Drain and exit](.design/lifecycle.md#排空就绪与进程退出) · [Control plane](.design/control.md) |
| Observability | Prometheus `/metrics`, a bounded request ring at `/debug/requests`, and structured logs with request IDs and stage timings. | [Prometheus](.design/observability.md#prometheus-指标) · [Tracing](.design/observability.md#请求追踪与-debugrequests) |
| Model supply | `hfcache` downloads with mirrors, resume and offline mode; `validate`, `pull` and `plan` for pre-flight checks and capacity planning. | [Model lifecycle](.design/lifecycle.md#部署前校验与拉取) · [hfcache](hfcache/doc.go) |

## Architecture

```mermaid
flowchart LR
  app["Go application<br/>infer.Open / Manager"] --> mgmt
  tb["Tingly Box<br/>auth · routing · protocols"] -->|native Go calls| mgmt
  http["OpenAI HTTP clients"] -->|HTTP / SSE| mgmt
  subgraph infer["Tingly Infer"]
    mgmt["Management layer<br/>admission · scheduling · KV/prefix cache<br/>replicas · budgets · isolation"]
    gen["Generation layer<br/>templates · tokenizers · sampling<br/>tools · thinking · media"]
    mgmt --> gen
    gen --> llama["llama.cpp<br/>llama binding (purego)"]
    gen --> sd["stable-diffusion.cpp<br/>sdcpp binding (purego)"]
    gen -.-> mlx["MLX (experimental)<br/>mlx binding (purego)"]
  end
```

**Edge and protocols.** In production, Tingly Box (TB) is the gateway: it owns API tokens, tenants, routing, quotas and public protocol conversion. Infer does not duplicate that. Standalone, Infer exposes loopback HTTP (OpenAI Chat, completions, embeddings, rerank, images and audio transcriptions). Its Go contract is Anthropic Messages shaped: system blocks, content blocks, `cache_control`, thinking, stop sequences and usage are first-class fields. TB maps both OpenAI Chat and Anthropic Messages onto the same runtime, so one worker serves both kinds of client.

**Management layer.** This is the product. A model registry loads, preloads or evicts models; admission and scheduling assign parallel slots, queue positions and priorities; the cache layer handles explicit sessions, automatic prefixes, `cache_control` pins and host/disk KV offload; replicas route by load and cache locality; resource ledgers enforce VRAM, host memory and context limits; isolation supervises native workers.

**Generation layer.** GGUF metadata selects the adapter, tokenizer and template. Rendering prefers the model's embedded Jinja template or a llama.cpp built-in; sampling, tool grammar, thinking blocks, media parts and Anthropic-style block events live here, shared by every engine. Sampling, chat templates, grammar constraints, the tokenizer and the GGUF reader are in-house Go packages; no third-party inference library is linked.

**Engines.** llama.cpp is loaded through the self-owned `llama` binding, generated from pinned headers and self-checked at load time. There is no pure-Go fallback: running a GGUF needs the llama.cpp library, while the vdevice simulator (`-vdevice`) needs none and backs CI and tests. stable-diffusion.cpp runs through `sdcpp`; MLX runs through `mlx`, though its graph runtime is experimental and not yet wired into the serving manager. Libraries are only opened from explicit, trusted paths — never searched on the system.

**Operations.** Metrics, request tracing, structured logs and the admin API share one request ID and one bearer token. They are operator-facing, not an afterthought.

### Public packages

These packages live at the repository root and can be imported by other programs. Their non-test code depends only on the standard library or purego and never imports `internal/...`.

| Package | Purpose |
|---|---|
| [`hfcache`](hfcache/doc.go) | Hugging Face hub cache resolver and downloader: mirrors, resume, offline mode, LFS digests. Standard library only. |
| [`llama`](llama/doc.go) | Self-owned llama.cpp purego binding generated from pinned b13865 (v1.3.0) headers, with a recorded symbol/layout manifest and a load-time self-check. |
| [`mlx`](mlx/doc.go) | mlx-c purego binding: arrays, quantized matmul, attention, RoPE, sampling and KV buffers. |
| [`mlx/plan`](mlx/plan/doc.go) · [`mlx/graph`](mlx/graph/doc.go) | `config.json` plus safetensors headers → a normalized model plan; graph manifests with digest checks. |
| [`sdcpp`](sdcpp/doc.go) | stable-diffusion.cpp purego binding for text-to-image, img2img and masked repaint. |
| [`whisper`](whisper/doc.go) | whisper.cpp purego binding for speech-to-text, pinned to b5907; includes the amd64 System V call trampoline. |
| [`ggml`](ggml/doc.go) | Refuses to load two different ggml builds into one process. |
| [`limitread`](limitread/doc.go) | Reads untrusted files with a byte ceiling. |

## Performance

Every number below comes from [HISTORY.md](HISTORY.md) and was measured on Linux amd64 CPU. There are no GPU throughput numbers yet. The host was shared (load average roughly 6–21), so treat these as direction and magnitude, not as an SLA; re-run `task bench:backends` on your hardware.

**Engine comparison.** Qwen2.5-0.5B-Instruct Q8_0, 2,048-token context, greedy sampling, 64 output tokens, 8 threads, median of 5 rounds. TTFT is time to first token; prompts are 128 and 1,022 tokens. Evidence: [backend benchmark](HISTORY.md#2026-12-16--后端横向基准yzma--own--goinfer-cpu). The pure-Go GoInfer CPU backend measured in that run (717 ms TTFT, 48.1 and 38.3 tok/s decode) has since been removed.

| Engine | TTFT 128 | Prefill 128 | Decode 128 | TTFT 1,022 | Prefill 1,022 | Decode 1,022 |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp via self-owned binding | 407 ms | 314 tok/s | 50.8 tok/s | 3.26 s | 314 tok/s | 48.1 tok/s |

**Cache and cold-start gains.**

| Workload | Without | With | Evidence |
|---|---:|---:|---|
| Repeat a 128-token prompt | 572.06 ms median | 67.99 ms median | [Prefix reuse](HISTORY.md#qwen25-前缀与并发) |
| Repeat a 1,056-token prompt | 5.303 s | 84.35 ms | [Prefix reuse](HISTORY.md#qwen25-前缀与并发) |
| Reload Qwen2.5 Q8_0 (645 MiB) | 2.76 s | 0.46 s | [Cold start](HISTORY.md#2026-12-16--冷启动重叠摘要受信摘要缓存与并行组件) |
| New process, persistent digest cache | 3.05 s | 0.21 s | [Persistent cache](HISTORY.md#2026-12-16--opt-in-持久摘要缓存) |
| Restore a 694-token KV from host memory | 3.96 s cold compute | 0.44 s restore | [Layered offload](HISTORY.md#2026-12-16--自持绑定的分层-kv-卸载) |
| Two replicas, same prefixes | 0/20 cache hits | 15/20 cache hits | [Replica routing](HISTORY.md#2026-12-15--多副本缓存局部性路由) |
| Isolated worker, per token | in-process | +2.9–3.9% | [Isolation](HISTORY.md#2026-12-15--llamacpp-故障隔离) |

The prefix rows repeat nearly identical input, which is the most favorable case; the 1,056-token row was a single observation. The cold-start rows measure parsing and digest work: a new process without the opt-in persistent cache still pays the full SHA-256 read (about 2.4 s for 645 MiB on this host). KV quantization cuts per-token KV memory from 12,288 B (f16) to 6,528 B (q8_0, 53.1%) or 3,456 B (q4_0, 28.1%), but q8_0 changed 11 of 32 greedy tokens versus f16 and q4_0 degraded output badly, so f16 remains the default. On CPU, SD-Turbo generates 256×256 at 1 step in 6.34 s in the native call, including first component load (13.9 s for the first request end to end).

## Model support

| Input | Models verified in this repository | Engine | Notes |
|---|---|---|---|
| Text GGUF | Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, SmolLM2-135M, HY-MT1.5-1.8B, Inkling-2-Mini | llama.cpp | Tools and thinking depend on the model/template; `task inspect` reports the chosen adapter. |
| Reference model | TinyStories (`stories260K.bin` + `tok512.bin`) | `infer.Load`, pure-Go reference model (no GoInfer) | Not GGUF; used for protocol and numeric checks. |
| Vision | SmolVLM-256M + mmproj; GLM-OCR, Qwen3-VL-2B or Qwen2.5-VL-3B + mmproj for OCR | llama.cpp mtmd | PNG/JPEG/GIF, no WebP; image requests bypass prefix and session KV. |
| Audio | LFM2-Audio-1.5B + mmproj | llama.cpp mtmd | WAV and MP3 in the no-CGO build; AAC unsupported; audio and images cannot be mixed. |
| Speech to text | Whisper Base/Small/Large-v3 Turbo (ggml) | whisper.cpp | WAV/MP3 only; `/v1/audio/transcriptions` (json, text, verbose_json); CPU runtime prebuilt for Linux and Windows; macOS builds from source; srt/vtt not supported. |
| Embeddings | bge-small-en-v1.5 | llama.cpp | Encoder-only; chat requests to that model return 404. |
| Images | SD-Turbo (CPU); Qwen-Image and Qwen-Image-Edit (GPU) | stable-diffusion.cpp | Qwen-Image targets a 24 GB-class GPU (Q8_0 full residency needs 40–48 GB) with 11–17 GiB of weights; not validated on GPU here. |
| LoRA | A 2 MiB r=8 adapter on Qwen2.5-0.5B | llama.cpp | llama backend only; output changes, scale 0 equals the base model. |
| MLX weights | mlx-community Qwen2.5, Qwen3 and SmolLM2 in 4/8-bit | mlx graph runtime | Logit parity verified; not wired into the serving manager yet. |

Anything else: point `task inspect` at a trusted GGUF first. Infer selects an adapter from metadata, but the tokenizer, template and engine still have to support it. Large text models, Qwen-Image and any latency-sensitive deployment need a GPU; CUDA, Metal and Vulkan runtimes are installed by `task llama:fetch TARGET=...`. The CPU paths are real, but a 0.5B model on a shared CPU is a development and edge deployment, not a data-centre replacement.

## Deployment

Infer runs as a standalone worker or as an in-process provider behind TB. It listens on loopback by default; a container binds `0.0.0.0` with `-host`. Put TB or a reverse proxy in front for remote access. Authentication is `TINGLY_INFER_API_KEY`; when set, every route — including `/metrics`, `/debug/requests` and `/admin/*` — requires that bearer token. The admin endpoints are only mounted when a key is set.

Declare the service in YAML (`InferenceService`):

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

Save it at the repository root; paths are relative to the YAML file. [config/local.yaml](config/local.yaml) is the runnable version used below. Pre-flight:

```sh
CGO_ENABLED=0 go build -o tingly-infer ./cmd/tingly-infer
./tingly-infer validate --config config/local.yaml          # parse, check files, digests, devices, budgets
./tingly-infer pull --config config/local.yaml --dry-run    # show what would be downloaded
./tingly-infer plan -model .local/qwen.gguf -context 2048 -reserve-mib 8192
```

`validate` exits non-zero on errors and, with `--strict`, on warnings too. `pull` verifies existing files and never overwrites them. `plan` reads only the GGUF header and reports weights, KV, workspace, fit, and how many complete contexts of the requested length fit per device. It is a planning estimate, not a VRAM measurement.

Start the worker. Set the key in this shell first: the admin endpoints are mounted only when the serving process sees it.

```sh
export TINGLY_INFER_API_KEY="$(openssl rand -hex 32)"
task serve CONFIG=config/local.yaml                         # build and start the worker
```

From another terminal, with the same key exported:

```sh
curl -fsS -H "Authorization: Bearer $TINGLY_INFER_API_KEY" http://127.0.0.1:18191/readyz
curl -fsS -H "Authorization: Bearer $TINGLY_INFER_API_KEY" http://127.0.0.1:18191/metrics
curl -fsS -X POST -H "Authorization: Bearer $TINGLY_INFER_API_KEY" \
  'http://127.0.0.1:18191/admin/drain?grace=60s'
```

To run each llama.cpp instance in a supervised subprocess, stop the worker above and restart it with isolation:

```sh
task serve CONFIG=config/local.yaml -- -isolation worker
```

`/readyz` is the load-balancer probe; `/healthz` carries model, queue, cache, worker and KV state. Drain is irreversible: new requests get 503 with `Retry-After`, in-flight work finishes, and a later `?abort=1` cancels what remains. SIGTERM follows the same path and exits 0 when the drain completes. `/admin/reload`, `/admin/cache/flush`, `/admin/cache/forget` and `/admin/sessions` use the same token.

Two engine caveats matter in production. First, llama.cpp and stable-diffusion.cpp each ship a ggml build; the `ggml` guard refuses to load two different builds into one process. Run image models in a separate process or enable `-isolation worker`. Second, the native libraries and the weights are trusted input: load them from operator-controlled directories, and do not expose this loopback service directly to untrusted clients.

### Install a release or run a container

The installer resolves the latest GitHub release (or `VERSION=vX.Y.Z`), verifies the archive against `SHA256SUMS`, and installs the binary under `~/.local/bin` (or `PREFIX=/opt/tingly`). It refuses to run as root by default; `BASE_URL=` points it at a mirror.

```sh
curl -fsSL https://raw.githubusercontent.com/tingly-dev/tingly-infer/main/install.sh -o install.sh
sh install.sh
```

After installing, run `tingly-infer setup --yes` once: it installs the pinned llama.cpp runtime and a starter model under `~/.tingly-infer`, writes a service file and prints the serve and curl commands. `tingly-infer doctor` then checks the installed binary, runtime and model files offline; an air-gapped host imports a bundle exported elsewhere instead.

The `cpu` container image bundles the llama.cpp CPU runtime, SmolLM2 135M Q8_0 and the service file `setup` generated at build time, so a first request works without extra mounts; `slim` carries only the binary and expects a model and libraries under `/data`. Both run as a non-root user with a read-only-friendly filesystem and a `/readyz` healthcheck.

```sh
task image:build
docker run --rm -p 18191:18191 --read-only --tmpfs /tmp tingly-infer:cpu
```

Set `TINGLY_INFER_API_KEY` whenever the container is reachable from other hosts: every route, including `/metrics` and `/debug/requests`, requires it. Archive names, the manifest, image volumes, mirror settings and the CI flow are documented in [RELEASE.md](RELEASE.md) (Chinese).

## Project status and roadmap

**Verified on real hardware (Linux amd64 CPU).**

- llama.cpp CPU path, including tools, thinking, vision, audio, embeddings, rerank, LoRA, batch, replicas, KV offload and KV quantization.
- `task e2e`: 19/19 steps on 2026-12-15, including image generation, img2img, drain and YAML service startup.
- `task parity`: 12/12 required cases against committed baselines after the self-owned llama binding replaced the previous one.
- A five-minute soak with two replicas and 2,566 requests: goroutines and file descriptors stayed at baseline (+1 / +0), sessions expired to zero, and the error rate and KV ledger showed no leak.
- SD-Turbo image generation and editing on CPU; isolated worker crash/restart tested end to end.

**Not verified yet.** CUDA, Metal, ROCm and Vulkan inference on real GPUs (the binaries build and the missing-device paths are tested; multi-GPU placement and VRAM estimates use simulated devices). Qwen-Image on GPU. Windows isolated-worker handle inheritance. MLX on Apple Silicon: the Go graph builder matches mlx-lm logits exactly on three small models, but runs at about 0.2 token/s on the Linux CPU reference build, and a serving entry point is still proposed. Speculative decoding is blocked: pinned llama.cpp exposes no draft-model API. See the [roadmap](.design/roadmap.md) for the single task tracker, including these hardware items.

The project is pre-1.0. Pin commits, run `task parity` and `task e2e` against your weights, and record new measurements in HISTORY.md.

## Documentation

The README is the front door. Deeper material is maintained in Chinese today:

| Document | Contents |
|---|---|
| [GUIDE.md](GUIDE.md) | Operator manual: downloads, models, tools, vision/audio, embeddings, images, batch, scheduling, sessions, YAML, validation, drain, isolation. |
| [NATIVE.md](NATIVE.md) | Embedding Infer in Go, Anthropic Messages mapping, TB native mode and the isolation API. |
| [LLAMA.md](LLAMA.md) | llama.cpp runtime installation, GPU offload, Metal and multi-GPU split. |
| [RELEASE.md](RELEASE.md) | Release archives, `SHA256SUMS`, `manifest.json`, `install.sh`, container images and the GitHub Actions pipeline. |
| [HISTORY.md](HISTORY.md) | Dated measurements and verification records; the numbers in the Performance section link here. |
| [eval/README.md](eval/README.md#comparing-baselines) | Unified evaluation entry (`task eval`: auto engine/model/library, `ENGINE=`, `SUITE=`, `PERF=1`, `ENGINE=mlx`), committed baselines and multi-baseline comparison tables (`task eval:report`, terminal table/Markdown/CSV/JSON). |
| [.design/benchmarks.md](.design/benchmarks.md#本地性能评测) | Local performance evaluation (`task eval SUITE=perf` / `PERF=1`, auto engine/library/model): cold start, short-prompt TTFT, decode speed, memory, model switching, concurrency, cache reuse, disk and stability, with committed baselines under `eval/perf/`. |
| [script/limit/](script/limit/README.md) | Limit stress suite (`task limit`): near-8192-token context, parallel=4 queue=8 concurrency, long streaming with abort, batch boundaries, KV offload churn and mixed load, with pass/fail JSON and table under `.local/limit/`. |
| [script/check/](script/check/README.md) | Repository checks (`task check`, `task check:changed`): fmt, generated, tidy, docs, vet, cross, test, eval and the scoped `changed` mode. |
| [.design/](.design/README.md) | Topic-based design decisions; [roadmap.md](.design/roadmap.md) is the only task tracker. |
| [script/example/](script/example/README.md) | Runnable examples, including Qwen and HY-MT translation on llama.cpp. |
| [hfcache](hfcache/doc.go), [llama](llama/doc.go), [mlx](mlx/doc.go), [sdcpp](sdcpp/doc.go), [ggml](ggml/doc.go), [limitread](limitread/doc.go) | Public package documentation in the code. |

## Validate a machine

One command checks a machine end to end and writes a single report to send back:

```sh
git pull && task validate
```

It auto-detects a preset from the OS and the setup-detected GPU profile, fetches the runtime and the live-test models into the default Hugging Face cache (no environment variables), then runs the fast checks, live tests, a TB-path smoke, a serve smoke (chat, `json_object`, `/healthz` placement), the evals against the committed baselines, the performance eval with `vdevice calibrate`, and `vdevice predict`. Every step continues after a failure. The report is `validate-out/validate-report.<host>.<preset>.<commit>.md` (with a `.json` twin); full step logs go to `validate-out/logs/`.

| Preset | Runs |
|---|---|
| `mac-metal` | Apple Silicon: Metal smoke, Metal evals, MLX check/tests/benchmark |
| `linux-cpu`, `windows-cpu` | CPU build and evals |
| `linux-cuda`, `windows-cuda` | CUDA build; with two or more GPUs also layer/tensor split (row is SYCL-only and falls back to layer), automatic split plan, KV on host, partial offload |
| `linux-vulkan` | AMD and other Vulkan GPUs (the `amd` llama.cpp build), same GPU checks |
| `vdevice` | Simulated hardware only: serve, multi-GPU splits and predictions on vdevice profiles |

`PROFILE=<preset>` overrides detection, `QUICK=1` skips `check all` and the evals, `STEPS=serve,eval` selects steps, `STEPS=live-test RUN='TestA|TestB'` re-runs only those live tests, `FETCH=0` skips downloads, `VERBOSE=1` streams every command's output, and `task validate -- --list` prints the plan. The terminal shows one line per step and only prints excerpts for problems; the report leads with what needs attention and lists documented model-quality misses as known issues, not failures. See [.design/validation.md](.design/validation.md).

## Contributing

```sh
task check:changed       # scoped inner loop: fmt/tidy/vet/cross/test for affected packages
task check               # full fast set: fmt, generated, tidy, docs, vet, cross, test, eval
task build:matrix        # cross-build and vet Linux, macOS and Windows
```

`task docs:check` checks Markdown links, anchors, task names and the design index; see [script/check/README.md](script/check/README.md) for every check, exit codes and the scoped `changed` mode. `task e2e`, `task stress`, `task soak` and `task limit` exercise real models and need local weights and (for `-race`) CGO. Read [AGENTS.md](AGENTS.md) for repository conventions, and record design decisions per topic in `.design/` before changing behaviour. The design index explains the expected content: problem, alternatives, choice, cost and how to verify it.

<!-- BEGIN GENERATED THIRD-PARTY COMPONENTS -->
## Third-party components

Tingly Infer is an independent project. It is not affiliated with, endorsed by, or sponsored by the projects listed below; their names identify the components it loads or imports.

| Component | Role | License |
|---|---|---|
| llama.cpp | GGUF text, vision, audio and embedding inference, LoRA adapters, chat templates and GBNF-constrained tool calls | MIT |
| stable-diffusion.cpp | Text-to-image, img2img and masked inpainting | MIT |
| whisper.cpp | Speech-to-text transcription of WAV and MP3 audio | MIT |
| MLX | Apple Silicon array and model-graph runtime for the experimental MLX engine | MIT |
| mlx-c | C API that exposes MLX arrays and operations to Go | MIT |
| github.com/ebitengine/purego | dlopen/dlsym FFI without CGO | Apache-2.0 |
| github.com/nikolalohinski/gonja/v2 | Jinja2 chat-template rendering | MIT |
| go.yaml.in/yaml/v3 | YAML parsing for InferenceService configs, parity suites and the catalog | MIT AND Apache-2.0 |
| golang.org/x/sys | Platform and syscall helpers | BSD-3-Clause |
| github.com/hajimehoshi/go-mp3 | Pure-Go MPEG Layer III (MP3) audio decoder | Apache-2.0 |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for each component's upstream link, license text and how Infer uses it. [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt) lists every Go module in the release build with its licence type, per-module copyright and upstream links, and reproduces the licence texts and upstream NOTICE files.

The Infer source tree and its release archives do not include compiled native libraries or any model weights; the only vendored third-party source is the unmodified set of llama.cpp public headers under `llama/headers/`, kept to generate the binding. At run time Infer opens native libraries from operator-controlled paths; `llama:fetch`, `sdcpp:fetch`, `whisper:fetch`, `mlx:fetch` and the installer download pinned upstream builds, and you supply your own model weights. The optional `cpu` container image is built with `setup`, which installs a pinned llama.cpp runtime and the SmolLM2 demo model into the image, so that image redistributes those components.

Model weights carry their own licences: for example Qwen models are Apache-2.0, OpenAI Whisper model weights are MIT, the SmolLM2 demo model in the optional `cpu` image is Apache-2.0, and LLaMA-family models use the Meta Llama community licences; some models add acceptable-use or attribution terms. Except for that demo model, Infer does not convey any weights to you. Verify the licence on the model's own repository and comply with it.
<!-- END GENERATED THIRD-PARTY COMPONENTS -->

## License

Tingly Infer is available under the [Mozilla Public License 2.0](LICENSE.txt) or a [commercial license](LICENSE-COMMERCIAL.txt). Models, native libraries and third-party dependencies keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the [third-party licence texts and attribution for bundled Go modules](THIRD_PARTY_LICENSES.txt).
