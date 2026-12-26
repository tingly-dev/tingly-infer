# 故障隔离：受监管的 llama.cpp 子进程

TB 在进程内嵌入 Infer，llama.cpp 经自持 `llama` 绑定（purego）作为动态库加载到同一进程。段错误、abort、GGML 断言或驱动内存耗尽会终止整个宿主进程，TB 的网关随之退出。[后端职责](execution.md#后端职责)只写了“需要故障隔离时可选择独立 worker”，此前没有受管理的实现。本主题记录可选的进程外后端：宿主中的监管者为每个模型实例启动一个子进程，子进程加载 llama.cpp，崩溃只影响该实例的在途请求。stable-diffusion.cpp 生图实例、llama.cpp 嵌入调用与 whisper.cpp 语音转写复用同一监管者与协议，只是帧负载换成图片请求与 PNG 回复、嵌入请求与向量回复，或转写请求与分段文本。Whisper 是唯一没有进程内模式的引擎：它的 ggml 构建与 llama.cpp 互斥，speech 实例总是隔离。

## 决策：每个副本一个子进程，匿名管道加令牌，复用内部类型

**问题与约束**

- 原生崩溃不能带走宿主进程。宿主须发现崩溃或卡死，让在途请求以可重试错误结束，并按退避重启子进程。
- Infer 保持 `CGO_ENABLED=0`。子进程是同一二进制的重新执行，或 tingly-infer 本身。
- 通道只对父子可见，不开放端口。每个子进程有随机令牌。
- 协议承载原生生成调用：Anthropic 内容块、流式块事件、取消、会话与前缀租用、用量、状态与指标；嵌入调用承载文本批次、向量、用量与计时。协议不对外公开，直接复用内部类型。
- 现有放置、显存预算、Manager LRU 与热重载在实例跨进程后照常工作。默认仍为进程内。

**隔离粒度**

| 方案 | 优点 | 代价 |
|---|---|---|
| 全部模型共用一个子进程 | 进程最少，权重只加载一次 | 一个模型的原生崩溃仍会带走所有模型，只把爆炸半径从宿主缩小到全部推理 |
| 每个模型 ID 一个子进程，副本共享 | 进程数等于模型数 | 多卡副本共享一个 GGML 进程，一张卡的驱动故障带走同模型的所有副本，Manager 也无法按副本卸载和重启 |
| **每个副本一个子进程（采用）** | 崩溃半径等于 Manager 的调度单位，放置、LRU、按副本卸载与会话粘滞（`r1.KEY`）语义不变 | 每个副本单独占用进程内存和 llama.cpp 初始化时间，同一模型多副本各自加载权重，这与进程内多副本相同 |

**通道**

| 方案 | 评价 |
|---|---|
| TCP 回环加令牌 | 跨平台，但本机任何进程都能连接端口，令牌是唯一防线，还可能与防火墙策略冲突 |
| Unix 套接字 | 文件系统权限可限制访问。Linux 的 `sun_path` 只有 108 字节，较长的 TMPDIR 会失败；Windows 需 10 1803 以上版本 |
| 标准输入输出 | 无需命名，但原生库或插件向 stdout 打印的任意字节都会破坏帧 |
| **继承的匿名管道（采用）** | 两个 `os.Pipe` 只由子进程继承，没有名字、端口或监听者。Unix 通过 `ExtraFiles` 传入 fd 3、4，Windows 通过 `SysProcAttr.AdditionalInheritedHandles` 传入句柄值。stdout 与 stderr 仍转给宿主日志，不影响协议 |

子进程连接后首先发送握手帧，内含宿主经环境变量传入的 32 字节随机令牌，宿主用常数时间比较。管道本身已私有，令牌用于确认对端是本协议版本的 worker，而不是误配置的其他程序。读到令牌后子进程立即清除这两个环境变量。

**协议**　帧使用 `encoding/gob`，每帧一个 `Frame` 结构，按调用 ID 多路复用，一条连接可承载 Parallel 个并发请求。生成请求直接携带 `contracts.Message` 与 `contracts.ChatOptions`，gob 会跳过回调和未导出字段，`Blocks`、`Prefix`、`Identity`、`Priority` 这些带 `json:"-"` 的字段照常传递。宿主声明自己安装了哪些回调（emit、OnToolCall、OnBlock、首 token），子进程只回传这些事件。结果帧携带 `contracts.Result`、新会话句柄和子进程的请求计时。加载、状态、遗忘和设备枚举等低频控制消息用 JSON 编码。没有新的公开协议，类型变化时宿主与子进程来自同一二进制，版本天然一致。

**帧类型**　`OpCall` 的负载决定调用种类，`OpDone` 的 `Reply` 带回结果：

| 调用 | 请求负载 | 回复 | 事件 | 看门狗 |
|---|---|---|---|---|
| 控制（load/status/forget/gpus） | `Method` + JSON `Body` | `Body` | — | 不计入卡死判定；加载另受 `LoadTimeout` |
| 对话 | `ChatRequest`：消息、`contracts.ChatOptions`、会话句柄、回调标志 | `contracts.Result`、会话句柄、`observe.Sample`、状态快照 | 文本、工具调用、块增量、起始、进度 | 是；每个预填充分块与生成 token 计为进度 |
| 生图 | `ImageRequest`：提示词、负向提示词、尺寸、步数、采样器、调度器、显式 seed 标志 | `ImageReply`：PNG、实际种子 | `EventImage` 进度 | 是；每步采样计为进度 |
| 嵌入 | `EmbedRequest`：文本、`Prefix` 前缀策略、`Pooling`/`Dim` 期望 | `EmbedReply`：float32 向量、输入 token 数、子进程计时 | 仅进度 | 是；每个原生编码分组计为进度 |
| 转写 | `TranscribeRequest`：编码后的 WAV/MP3、语言、提示、翻译标志、温度 | `TranscribeReply`：文本、语言、分段与时间戳、解码时长 | 原生 abort callback 轮询后每 250 毫秒最多一帧 | 是；whisper.cpp 每轮询一次 abort callback 计为进度，卡死或解码阶段停滞会触发 `HangTimeout`；取消经 abort callback 中断原生调用 |

**嵌入负载上限**　嵌入调用在宿主与子进程两端执行同一套校验：单次最多 2048 条文本（`llamacpp.MaxEmbedInputs`），所有文本合计不超过 4 MiB（`runtime.MaxEmbedBytes`），与独立 HTTP 端点的 4 MiB 请求体上限一致，原生路径同样受限。宿主在发送前拒绝超限请求，因此它们不会经 gob 与管道复制；子进程收到后还会再校验一次，作为防御纵深。文本按调用方的原样编码（`PrefixPassthrough`）：BGE 的查询指令等模型特定前缀由调用方自行拼接，Infer 不添加。`Pooling` 总是随请求发送；`Dim` 只在编码器-only 模型上发送（其声明宽度在加载时已与 llama.cpp 的输出宽度校验过）。带池化的解码器聊天模型以 llama.cpp 的实际输出宽度为准，GGUF 的 `embedding_length` 可能与之不同，因此不发送 `Dim` 期望；任一项不一致时子进程返回错误，而不是回传形状错误的向量。

**向量传输成本**　一批嵌入的回复是 `n × dim` 个 float32，gob 编码后约为 `4 × n × dim` 字节。bge-small-en-v1.5（dim 384）每条文本约 1.5 KiB，2048 条的上限约 3 MiB。嵌入本身每个原生调用耗时数毫秒到数百毫秒，一次向量复制与 gob 编码的开销可忽略；结果只回传一次，不做流式向量。若将来出现更大维度或批量，可改为分帧或共享内存，当前不需要。

同一监管者也承载 stable-diffusion.cpp 生图实例与 llama.cpp 嵌入调用：帧负载增加 `ImageRequest`/`ImageReply`（PNG 输出，种子用显式 set 标志）与 `EmbedRequest`/`EmbedReply`，进度是 `EventImage` 或空进度帧，生图默认 `HangTimeout` 与 `LoadTimeout` 都是 10 分钟。宿主此时完全不加载 sd.cpp 或 llama.cpp 的嵌入上下文，ggml 不会与其它引擎共享地址空间；同进程混载 llama.cpp 与 sd.cpp 会被 `ggml` 的构建检查拒绝。详见[图像生成的隔离](image.md#隔离)。

**每 token 的 IPC 开销**　流式请求每个 token 产生一到两个事件帧（文本、块增量），每帧一次 gob 编码、一次管道写和一次读，量级为微秒。CPU 上 0.5B 模型每 token 约 10 毫秒以上，开销预计低于 1%。非流式请求只在结束时回传一个结果帧，另外每 250 毫秒最多发一个进度帧供看门狗使用。宿主为每个调用维护无界事件队列，慢回调不会阻塞同一子进程上的其他请求。实测见下文验证。

**崩溃与卡死**

- 子进程退出（信号、非零退出码、管道断开）时，监管者让该子进程上的全部在途请求返回 `ErrWorker`，它包装 `ErrBusy`，HTTP 返回 429 与 `Retry-After`，错误信息含退出原因。随后按指数退避（100 毫秒起，默认上限 30 秒）重启并重新加载模型。运行超过 30 秒后才崩溃会把退避重置为初始值。
- 看门狗定期发送 ping。子进程超过 `HangTimeout`（默认 2 分钟）没有任何回应，或某个在途请求超过该时间没有事件或进度帧，即判为卡死并杀掉子进程，之后同崩溃处理。进度来自请求追踪：预填充的每个分块和每个生成 token。单个原生调用（一次 Decode）超过 `HangTimeout` 会被误判，部署时按最长预填充分块设置。加载调用另受 `LoadTimeout`（默认 10 分钟）约束。
- 重启期间到达的请求等待子进程就绪，受请求上下文约束。重启失败时等待者收到 `ErrWorker`。宿主主动取消时向子进程发送取消帧，等待子进程确认后才释放准入槽，避免宿主放行的新请求在子进程里排队。

**状态与指标**　`Status.Worker` 报告子进程状态（starting、ready、restarting、closed）、PID、崩溃、卡死、重启与重启失败次数和最近一次退出原因。`/metrics` 增加 `tingly_infer_worker_up`、`tingly_infer_worker_crashes_total`、`tingly_infer_worker_hangs_total`、`tingly_infer_worker_restarts_total` 与 `tingly_infer_worker_restart_failures_total`。前缀缓存、会话、KV 卸载和批处理统计来自子进程，随 ping 和每个结果帧更新，因此 Manager 持锁读取状态时不做 IPC。与准入、KV 卸载计数一样，这些计数随每次加载重新开始。

**与管理层的配合**

- 准入在宿主执行，子进程的准入并发数相同，因此不会再次排队。请求计时以宿主为准，预填充、首 token 和解码速率取自子进程并平移到宿主时间线上。
- 自动放置需要空闲显存，宿主不加载 llama.cpp，而是启动一个短命子进程枚举设备。
- 显存预算是宿主进程内的账本，无法跨进程共享。隔离实例在启动子进程前一次性从账本预留权重份额加 `(Parallel+Sessions+PrefixSlots) × deviceContextMiB`，子进程内不再记账。进程内路径按需租用上下文，并在显存压力下回收空闲前缀，隔离模式按最大值静态预留，更保守。预留失败返回 `memory.Pressure`，Manager 照常按设备淘汰空闲模型。
- KV 卸载的宿主内存账本同理：启动前按 `OffloadMiB` 从共享账本整块预留，子进程内的卸载层只受自身预算约束。
- Manager 的 LRU、空闲卸载、热重载对隔离实例与进程内实例相同。卸载即关闭子进程，重载时 `Isolation` 是配置的一部分，改变它会替换实例。
- Metal 自动规划（`OffloadLayers=-2`）使用进程级统一内存账本，暂不支持隔离，配置时拒绝。

**KV 与会话随崩溃丢失**　会话、前缀条目和 KV 卸载层都在子进程内。崩溃后这些状态全部丢失，旧会话句柄返回 `ErrStale`，调用方按新会话重放完整历史。磁盘卸载目录中由崩溃子进程写下的文件不会被新进程复用。

**Windows**　匿名管道句柄经 `AdditionalInheritedHandles` 传给子进程，避免命名管道的命名与 ACL 问题，也不需要 TCP 回环端口。该路径已交叉编译，尚未在 Windows 真机运行。若句柄继承在某些环境受限，可替换为带令牌的 TCP 回环，协议层不变。

**影响**　默认仍是进程内，行为不变。开启隔离后，每个副本多一个进程和一次 llama.cpp 初始化，冷启动和重启变慢；会话与前缀状态随崩溃丢失；显存预算按上限静态预留。带池化元数据的聊天模型在隔离下同时提供对话与嵌入；编码器-only 嵌入模型也可以声明隔离，此时只提供嵌入，Chat 仍返回原有的 `ErrUnsupported`。嵌入方需在 `main` 开头调用 `infer.MaybeRunWorker()`，或用 `Isolation.Command` 指定 tingly-infer 可执行文件，否则启用隔离时报错，避免把宿主程序当成 worker 重新执行。

**验证**　[isolation_test.go](../internal/runtime/isolation_test.go) 用重新执行的测试二进制作为假子进程，覆盖流式中途崩溃（在途请求得到可重试错误，下一请求在重启后成功）、卡死（看门狗杀进程）、取消、会话随崩溃失效、状态与指标中的崩溃计数，以及 Manager 管理的隔离实例。嵌入部分覆盖同一子进程上的对话与嵌入、编码器-only 模型的 Chat 拒绝、嵌入中途崩溃后重启、嵌入卡死、嵌入取消、超限负载在发送前被拒绝且不重启子进程，以及 Manager 的 HTTP 429 与重启后成功；[speech_test.go](../internal/runtime/speech_test.go) 覆盖 whisper 的成功与分段、取消（abort callback）、崩溃重启、编码大小与解码时长限制、策略/后端错误映射，以及 Manager 的 `/v1/audio/transcriptions`；[isolate 包测试](../internal/isolate/isolate_test.go)覆盖令牌握手、帧多路复用与嵌入帧往返。设置 `TINGLY_QWEN` 与 `YZMA_LIB` 时，`TestIsolatedQwen` 比较进程内与隔离模式的贪心输出和每 token 延迟；设置 `TINGLY_EMBED` 与 `YZMA_LIB` 时，`TestRealEmbedIsolated` 用 bge-small-en-v1.5 比较进程内与隔离模式的向量、验证 Chat 拒绝，并杀掉子进程后确认重启后的向量一致。实测数据记录在 [HISTORY.md](../HISTORY.md)。
