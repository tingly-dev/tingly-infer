# 包边界与后端接入

2026-12-14 · 基线 `133585f`。独立仓库沿用 `github.com/tingly-dev/tingly-infer` 和包名 `infer`。业务代码只需导入根包。已有设备配置入口 `profile` 继续保留。仓库根部的公共包（`hfcache`、`llama`、`mlx`、`mlx/graph`、`mlx/plan`、`sdcpp`、`ggml`、`gguf`、`limitread`、`tokenizer`、`protocol`、`vdevice`）可被外部直接 import，只依赖标准库或 purego，不引用 `internal/...`；`setup` 与 `profile` 是公共门面，内部可调用 `internal/` 的安装器与设备包，但导出签名不出现 `internal/...` 类型；引擎图构建与运行时装配仍留在 `internal/`。

## 协议层与传输层

HTTP 服务可以被替换，请求解析和响应编码必须能被复用。`protocol` 是公开的协议层：它持有 OpenAI 兼容接口的 wire 类型、纯解析函数、SSE/JSON 编码函数和请求边界常量，不导入 `net/http`，也不导入运行时或后端。`internal/server` 只保留传输职责：路由与方法、`MaxBytesReader`/multipart 读取、鉴权与身份注入、SSE 刷新、超时、状态码映射和日志。它调用 `protocol.ParseXxx` / `protocol.EncodeXxx`，并在这里把 wire 类型转换成 `internal/contracts` 和 runtime 类型，因此 `protocol` 的导出签名里不会出现 `internal/...` 类型。

```mermaid
flowchart LR
    C[OpenAI 客户端] -->|HTTP| S[internal/server 传输层]
    TB[TB 或其它 Go 宿主] -->|直接调用| P[protocol 公共包]
    S -->|ParseXxx| P
    P -->|wire 类型与编码字节| S
    S -->|contracts 与回调| R[runtime / generation]
    S -->|net/http / SSE 写与 flush| C
```

依赖方向是单向的：`protocol` 不依赖 `server`、`contracts`、`runtime`。身份与鉴权永远留在 `server`，解析层不读取 Authorization 或身份头；模型查询、准入、超时和运行时错误映射同样属于调用方。

TB 类宿主可以直接解析和编码，不必启动 `internal/server`：

```go
import "github.com/tingly-dev/tingly-infer/protocol"

req, err := protocol.ParseChatRequest(body)
if err != nil {
    var pe *protocol.Error
    if errors.As(err, &pe) {
        // pe.Status、pe.Param、pe.Code 描述客户端的输入错误
    }
    return err
}
opts, err := req.Options() // 校验与默认值；模型查询仍由调用方完成
if err != nil {
    return err
}
stream := protocol.NewChatStream(id, req.Model, requestID, created)
events, err := stream.Content(delta) // 纯字节，调用方自己写和 flush
```

测试约束：`protocol` 的 `TestImportBoundary` 用 `go list`、源码 import 检查和 `go doc` 验证「不导入 `net/http` 或本模块 `internal/...`，导出 API 不出现内部类型」；`internal/server` 的测试继续锁定原有 HTTP 状态码、错误文本、SSE 顺序和请求边界。媒体数量与解码后大小属于宿主/运行时策略（本仓库的 `internal/media`），解析层只限制请求体字节数，复用方需自行调用媒体校验。Anthropic Messages 解析尚未实现，落地时属于 `protocol`，供 TB 与独立服务共用。


## 一次请求如何执行

```mermaid
flowchart TD
    TB[TB 鉴权、协议和身份] -->|原生 Go 调用| API[infer.Open 和 Runtime.Chat]
    CLI[独立 CLI] -->|Runtime.Handler| HTTP[server HTTP 与 SSE]
    API --> R[runtime 策略与生命周期]
    HTTP -->|同一端点| R
    R -->|检查 GGUF| C[model]
    C -->|元数据| T[template 选择与渲染]
    T -->|控制段与内容段| G
    R -->|请求准入| S[scheduler]
    R -->|租用和归还| K[cache]
    R --> G[generation 模板、采样参数和工具]
    G -->|Decode 回调| A[backend/goinfer]
    G -->|Decode 回调| B[backend/llamacpp]
    B -->|可选逐步合批| S
    B -->|权重和上下文预留| V[memory]
    A --> D[device]
```

图中箭头表示调用。编译依赖上，runtime 组装 server 的路由和状态回调，server 无需导入 runtime。两个后端装配 generation.Model 的解码函数，generation 无需导入具体后端。TB 仍然负责 OpenAI 和 Anthropic 的协议转换与身份选择，原生路径不经过独立 HTTP 服务。

## 维护边界

| 位置 | 修改什么 |
|---|---|
| [infer.go](../infer.go) | 公开类型别名、常量、错误和构造函数 |
| [contracts](../internal/contracts/chat.go) | 消息、工具、选项、结果和内部会话回调 |
| [runtime](../internal/runtime/control.go) | 模型生命周期、能力与策略、闭包组装、请求取消、状态汇总 |
| [model](models.md) | GGUF 元数据、摘要与 ID、模板适配、分词和能力选择 |
| [setup](../setup/doc.go) | 公共包：资源脚手架。`Plan`/`PlanFromCatalog` 生成固定的模型文件与按平台解析的运行库计划；`Ensure` 经 HF 缓存下载/续传/校验并安装版本化原生运行库，报告序列化进度与字节进度并支持取消；`Doctor`/`CheckRuntime` 离线核对 present/missing/outdated/invalid/unsupported；`Remove` 只删受管资源；`Result.ModelConfig` 产出 `infer.ModelConfig`。导出签名不含 `internal` 类型；不新增 HTTP，见[首次运行](setup.md)与[TB 接入](setup.md#tb-接入) |
| [vdevice](../vdevice/doc.go) | 公共包，**实验性**：推理模拟的虚拟硬件。场景与内置 profile（严格 YAML/JSON）、`Sim`（分配器真相、故障注入、纪元、Topology 快照、确定性 JSONL 轨迹）。只依赖标准库与 `go.yaml.in/yaml/v3`；运行时接缝适配在 `internal/vdevice`。见[vdevice](vdevice.md) |
| [tokenizer](../tokenizer/doc.go) | 公共包：纯 Go 分词器，读取 GGUF 内嵌词表或 `tokenizer.json`，实现 byte-level BPE 与 SentencePiece byte-fallback、预分词器注册表与显式 `PreTokenizerDecline`、特殊/新增 token 分段编码、`Decode`/`NewStream`/`TokenText`。不引用 `internal/...`，只依赖标准库与 `golang.org/x/text/unicode/norm` |
| [backend](../internal/backend/engine.go) | 加载配置与后端资源交付。GoInfer、llama.cpp、TinyStories 参考实现与 vdevice 模拟引擎（`sim`，实验性）分目录维护 |
| [template](templates.md) | 模板发现、编译、渲染与控制标记隔离 |
| [chat](../internal/chat/doc.go) | 自研对话模板家族：识别、结构化渲染、工具调用方言、思考拆分与预算，见[自研 chat 包](templates.md#自研-chat-包) |
| [generation](../internal/generation/chat.go) | 对话模板、分词、采样参数、增量文本与工具解析 |
| [sampling](../internal/sampling/sampling.go) | 宿主侧采样器：贪心、温度（Philox Gumbel-max）、top-k/top-p/min-p、logit bias、重复/存在/频率惩罚与 logprobs。llama.cpp、mlxgo 与对拍引擎共用，同一 seed 与 GoInfer 采样器逐位一致（top-p ≥ 1 视为关闭、全 -Inf 行取 argmax 两处有意不同），见[生成](generation.md) |
| [scheduler](../internal/scheduler/admission.go) | 请求槽位、等待队列、超时与[合批](../internal/scheduler/batching.go) |
| [cache](../internal/cache/sessions.go) | 作用域、TTL、LRU、独占租约、前缀匹配和缓存用量 |
| [memory](../internal/memory/device.go) | 每个设备的预算、预留和释放 |
| [goinfer](../internal/backend/goinfer/backend.go) | GoInfer 引擎、可选编译后端（cuda/metal 构建标签）和驻留检查。GGML 设备句柄留在 [llamacpp](../internal/backend/llamacpp/devices.go) |
| [server](../internal/server/http.go) | HTTP 传输适配：路由、方法、鉴权、身份、multipart 与 body 上限、SSE 写与 flush、超时和状态映射。解析与编码调用 `protocol` |
| [protocol](../protocol/doc.go) | 公共包：OpenAI 兼容接口的 wire 类型、纯解析/校验、JSON 与 SSE 编码、请求边界常量。不导入 `net/http` 或 `internal/...`，TB 等外部宿主可直接引用 |
| [llama](../llama/doc.go) | 公共包：自持 llama.cpp purego 绑定，由固定 b13368 头文件与 [surface 清单](../llama/surface.yaml) 生成，加载时校验符号、`llama_version()` 与布局；llama 引擎、对拍与升级检查的唯一原生入口 |
| [sdcpp](../sdcpp/doc.go) | stable-diffusion.cpp 的 purego 绑定（公共包）：不透明选项、生成、进度、取消、结果复制与 init image/mask。生命周期、准入、隔离与请求追踪由 runtime 接入，见[图像生成](image.md) |
| [gguf](../gguf/doc.go) | 公共包：自持 GGUF 头读取器（只依赖标准库）。全部元数据类型（含数组与嵌套数组）、张量表（名称、ggml 类型、形状、偏移，按 b13368 块布局计算每种类型含量化类型的存储字节）；只读头部，计数先按剩余字节校验再分配、默认 32 MiB 上限、嵌套 ≤16 层，重复键/张量名、非 2 的幂 `general.alignment`、>4 维与超 int64 元素数按 llama.cpp 拒绝；`Options.Keep` 跳过不需要的值，`MetadataOnly` 只读元数据段（分词器用）。取代 aikit `gguf`，model、runtime/image、eval、llamacpp 适配器检查与放置的张量统计都经它读取 |
| [ggml](../ggml/doc.go) | 公共包：按 SHA-256 标识引擎目录下的 ggml 核心库，拒绝同一进程加载不同构建；llama.cpp 与 sdcpp 加载前共用 |
| [limitread](../limitread/doc.go) | 公共包：带字节上限读取不可信文件；图清单、模型计划、下载清单等共用 |
| [atomicfile](../internal/atomicfile/atomicfile.go) | 内部助手：报告与基线写入走临时文件+rename，替换目标路径上的符号链接而不是跟随它 |
| [apple](../apple/doc.go) | 公共包：宿主原生能力。已实现 Apple Vision 文字识别与 AVSpeechSynthesizer 语音合成，purego + Objective-C 运行时打开系统框架，无 CGO、无权重、无 HTTP。能力探测、参数校验、并发上限、超时与取消在 `Engine`/`SpeechEngine`；TTS 用 `objc.NewBlock` 收缓冲、run loop 泵事件、delegate 确认完成；重点在 darwin 可用，其他平台编译并以 `ErrUnsupported` 报告不可用，见[macOS 原生能力](apple-native.md) |
| [mlx](../mlx/doc.go) | mlx-c 的 purego 算子绑定（公共包）：类型化数组、量化 matmul、注意力、RoPE、归一化、采样与 KV 更新，错误与流按 MLX 规则处理。`mlxgo` 是消费者，见[mlx-c 算子绑定](mlx.md#mlx-c-算子绑定mlxrt2026-12-15) |
| [mlx/graph](../mlx/graph/doc.go) | 公共包：读取 `script/mlxexport` 写出的 MLX 图清单，按 config 字段、safetensors 头、MLX 版本与设备匹配图，校验 SHA-256。不加载 MLX；图由 Go 侧 [mlxgo](mlx.md#go-图构建mlxgo2026-12-15) 消费 |
| [mlx/plan](../mlx/plan/doc.go) | 公共包：从 `config.json` 与 safetensors 头生成归一化的模型计划（家族、维度、注意力、MoE、量化、分词期望），供 Go 侧图构建器消费。只读头信息、不读张量、不链接 MLX；未知字段与不支持特性报错 |
| [mlx/graph/oracle](../mlx/graph/oracle/oracle.go) | 公共包：读 mlx-lm 参考文件，按 `Step` 接口（prefill/step）逐步比较 logit 差、argmax 与贪心 token。纯 Go，不加载 MLX；MLX 与权重由调用方的 Step 提供 |
| [backend/mlxgo](mlx.md#go-图构建mlxgo2026-12-15) | 内部适配层：按 `mlx/plan` 计划与 safetensors 权重在 Go 里构建 qwen2、llama、qwen3 模型图，固定容量 KV、独占 OS 线程，提供 `Prefill`/`Step`。未接入 runtime，当前入口是 `task eval ENGINE=mlx`（兼容别名 `bench:mlx`） |
| [isolate](isolation.md) | 隔离子进程的帧协议、令牌握手、多路复用、看门狗与退避重启。宿主端点与子进程处理在 [runtime/isolation.go](../internal/runtime/isolation.go) 和 [runtime/worker.go](../internal/runtime/worker.go) |

## 增加一个计算后端

1. 在 [runtime](../internal/runtime/options.go) 校验加载选项，在 model 中按元数据选择适配器，按需为已验证的权重保留固定 ID。网关密钥、缓存身份、队列策略都留在调用方或 runtime。
2. 在 internal/backend 下实现加载器，按 backend.Config 装配 backend.Engine。使用 generation.Prepare 绑定分词和模板，设置词表大小与 Decode。解码函数接收输入 ID、生成上限、可选 cache.State、采样参数和逐 token 回调，返回实际复用的输入数。回调失败时停止生成并排空底层工作。
3. 支持 KV 的实现提供 NewState。Match 比较已解码的 ID，Retained 给出确实保留的位置数，Dispose 释放底层资源。缓存池在 Finish 时扣除复用和生成部分。未支持的能力要在加载或准入时拒绝。
4. 在 [加载分派](../internal/runtime/runtime.go) 注册后端。只有支持相应能力的后端才提供批处理统计、显存账本和设备信息。关闭时先排空请求和释放缓存，再关闭后端资源。TinyStories 保留单提示参考路径。
5. 增加冷启动与复用结果一致性、取消、关闭和资源释放测试。可参考 [GoInfer](../internal/backend/goinfer/engine.go) 和 [llama.cpp](../internal/backend/llamacpp/own.go)。

## 兼容性与验证

[外部包测试](../api_test.go) 从调用方视角编译原生接口。重构前后按根包别名归一化，核对导出名称、常量值、函数签名、公开字段、嵌入关系、JSON 标签和方法集。错误直接引用原哨兵，保留 errors.Is 语义。Go 类型别名保留源码兼容性，但反射 PkgPath、部分 %T 输出和文档跳转可能指向内部定义。依赖类型全路径的调用方需单独核验。正式发布前它用于发现公开 API 的变化，而不是冻结 API：有意的破坏性变更同步更新该测试与 TB，见 [AGENTS.md](../AGENTS.md#保持架构边界)。

从仓库根目录执行普通检查。单包测试使用迁移后的路径，根目录仍保留 TB 联调测试。

```sh
GOWORK=off CGO_ENABLED=0 go test ./...
CGO_ENABLED=0 go vet ./...
CGO_ENABLED=1 go test -race ./...
task build
```

准备好本地权重和动态库后，设置 TINGLY_QWEN、YZMA_LIB，使用绝对路径。

```sh
go test -count=1 -run '^Test(PrefixCheckpoint|LlamaBatch|LlamaReuse)$' ./internal/runtime
task tb:start
```

双协议及身份范围见 [NATIVE](../NATIVE.md) 和 [缓存用量](gateway-usage.md)。仅本地推理不需要检出 TB。
