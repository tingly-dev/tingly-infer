# llama.cpp 后端

TB 保留现有 SQLite 驱动和 CGO 构建。Infer 动态加载 llama.cpp v1.3.0（构建 b13865），支持 CGO_ENABLED=0：经自持的公共 [llama 包](llama/doc.go) 加载（purego，无需 CGO），使用可信库目录、一次进程级后端初始化和统一的设备、缓存与卸载策略；`-llama-binding` 与 `spec.runtime.llamaBinding` 已删除。
按 [README](README.md) 准备可信库目录。单文件、目录及 TB 原生模式共用[模型适配模块](.design/models.md)，根据 GGUF 元数据选择模板和能力，内置摘要保留原模型 ID，文件名不影响选择。

## 动态库安装

在 Infer 仓库根目录执行。每次选择同一 TARGET，默认跟随本机，macOS 使用 Metal，Windows 和 Linux 使用 CPU。

```sh
task llama:fetch
task llama:check
task start MODEL=.local/qwen.gguf
```

| TARGET | 发行包 | amd64 或 arm64 |
|---|---|---|
| mac、mac:metal、mac:cpu | macOS arm64 后端包（上游自 b13358 起不再发布 macOS x64 归档，仅 arm64） | arm64 |
| win:cpu、linux:cpu | Windows CPU、Ubuntu CPU | 按架构选择 |
| win:amd、linux:amd | Vulkan，选择 AMD 显卡 | 按架构选择 |
| win:cuda、linux:cuda | CUDA 和配套 cudart 两个包 | x64 为 Windows 12.4、Linux 12.8，arm64 为 13.5 |

例如在 Windows AMD 主机分别运行 `task llama:fetch TARGET=win:amd`、`task llama:check TARGET=win:amd`、`task start TARGET=win:amd`。fetch 可跨平台下载，CPU_ARCH 可指定 amd64 或 arm64。check 和 start 只运行本机配置。驱动由系统提供。CUDA 首次下载数百 MiB，解压时还需同时容纳压缩包和动态库。

升级候选版本前运行 `task llama:upgrade-check VERSION=<release>`：工具校验发行摘要、自持绑定的符号、公开头文件声明、结构布局和固定行为基线，可选 `-full` 再跑 e2e 与 1 分钟 soak，全程不改 pin。报告在 `.local/upgrade/<version>/`，详见[升级与兼容](.design/execution.md#升级与兼容)。稳定版标签（如 `v1.3.0`）只带 `nightly-tag.txt`，其中的构建标签（如 `b13865`）才是归档所在与 `VERSION` 应填的值；当前固定 b13865 即 v1.3.0 的构建。

Windows CUDA 的 cudart 发行包名不含构建号，例如 `cudart-llama-bin-win-cuda-12.4-x64.zip`；Linux 则是 `cudart-llama-b13865-bin-ubuntu-cuda-…`。清单由离线命名测试和可选联网检查 `task llama:verify-manifest`（`go run ./script/llama -verify-manifest`）校验，后者对每个归档发 HEAD 比对大小，并按 GitHub release 元数据比对大小与 SHA-256，不下载归档。Windows CUDA 包尚未在真机下载、解压或加载，Windows CUDA 推理待真机验证。

默认路径为 `lib/b13865/<系统>-<架构>-<配置>/`。Task 和 Go 安装器都校验已安装目录，文件集合及 SHA-256 一致时直接跳过，不改动目录。目录存在但校验失败时，安装器先在临时目录准备并校验新副本，再把旧目录在同一父目录原子改名为 `<target>.invalid-<UTC 时间戳>` 并打印路径供检查，最后原子替换；下载或解压失败时旧目录保持原位。同级最多保留两个备份，更旧的会自动删除并打印被删路径。严格部署可传 `-no-repair`，或设置 `LLAMA_NO_REPAIR=1`（`true` 亦可），保持校验失败即拒绝、不移动目录的行为。使用 Task 时用 `LLAMA_NO_REPAIR=1 task llama:fetch`；直接运行安装器时用 `CGO_ENABLED=0 go run ./script/llama -no-repair linux-amd64-cpu`。若旧目录无法改名（例如动态库仍被进程占用），安装器报错退出，需要先停止占用进程。

缺少安装目录时，安装器先检查 `lib/b13865/.archives/` 下同名发行包的字节数与 SHA-256，只下载缺失或损坏的包。离线部署可按[固定清单](internal/llamapack/assets.go)预置归档，CUDA 需同时准备主包与运行库。安装成功后可清理 .archives 释放磁盘空间，不影响已安装的库。task start 不会自动联网。LIB 优先于 YZMA_LIB（沿用的目录环境变量名，不引入 yzma 代码），二者均未指定时采用 auto。手工指定的目录须可信，不使用安装清单校验。没有纯 Go 回退：`LIB=none` 只用于 vdevice 模拟器或非 GGUF 模型，加载 GGUF 会报错。

直接运行 CLI 时可从 Infer 仓库根目录传 `-lib auto`。TB 原生模式继续显式传 TINGLY_INFER_LIB，例如 Apple Silicon 指向 `lib/b13865/darwin-arm64-metal` 的绝对路径，并按需设置 GPU 层数。动态库和模型分别安装，Qwen 示例同样经 llama.cpp 运行。

## whisper.cpp 语音转文字运行库

转写使用 whisper.cpp（固定 `b5907`，`whisper_version()` 为 `1.9.6`），由公共 [`whisper` 包](whisper/doc.go) 经 purego 加载，保持 `CGO_ENABLED=0`。运行库与模型分开安装：

```sh
task whisper:fetch                                  # -> lib/whisper/b5907/<平台>/
task whisper:check
tingly-infer setup --model whisper-small            # 只下载并校验 ggml 权重
task whisper:transcribe MODEL=whisper-small AUDIO=benchmark/media/audio-quick-brown-fox.wav WHISPER_LANG=en TIMING=1
```

`whisper:fetch`（即 `go run ./script/whisper <目标>`）只发布带共享库的 CPU 发行包：

| TARGET | 发行包 | 架构 |
|---|---|---|
| `linux:cpu` | Ubuntu x64 / arm64 | amd64、arm64 |
| `win:cpu` | Windows x64 | amd64 |
| `mac`、`mac:cpu` | 上游不发布共享库，只提供静态 XCFramework | 需按下方命令自建 |

默认目录为 `lib/whisper/b5907/<系统>-<架构>-cpu/`；`-lib` 或 `WHISPER_LIB` 可覆盖，指向包含 `libwhisper` 与 `libggml` 的目录。安装器复用 llama.cpp 的[归档缓存与收据机制](internal/installpack/installpack.go)：按长度与 SHA-256 复用归档，提取 `libwhisper.so*`、`libggml*.so*`（Windows 为 `whisper.dll`、`ggml*.dll`）与 upstream `LICENSE`，保留符号链接链并写入 `.sha256.json`。目录损坏时先改名备份再原子替换；`WHISPER_NO_REPAIR=1` 保持拒绝行为。

whisper.cpp 的 release 构建按需加载 `libggml-cpu-*`，而 `ggml_backend_load_all` 只搜索可执行文件目录与工作目录。`whisper.Load` 与 `sdcpp` 一样解析 `ggml_backend_load_all_from_path` 并从库目录注册后端，所以不需要设置 `GGML_BACKEND_PATH`。whisper.cpp 自带一份 ggml，与 llama.cpp/sd.cpp 的构建不同；`ggml.Guard` 会拒绝同一进程混载，需要并存时把转写放进独立进程。

macOS 没有预编译共享库。用固定提交构建，再把 dylib 放到同一目录并补 `@loader_path` rpath：

```sh
git clone https://github.com/ggml-org/whisper.cpp
cd whisper.cpp && git checkout 5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_SHARED=ON \
      -DWHISPER_BUILD_EXAMPLES=OFF -DGGML_METAL=ON
cmake --build build -j
mkdir -p ../lib/whisper/b5907/darwin-arm64-cpu
cp build/src/libwhisper*.dylib build/ggml/src/libggml*.dylib ../lib/whisper/b5907/darwin-arm64-cpu/
for f in ../lib/whisper/b5907/darwin-arm64-cpu/*.dylib; do
    install_name_tool -add_rpath @loader_path "$f"
done
WHISPER_LIB=lib/whisper/b5907/darwin-arm64-cpu task whisper:transcribe MODEL=whisper-small AUDIO=...
```

该路径尚未在 macOS 真机验证。CUDA/Metal 加速需要与 b5907 匹配的自建库；预编译包只有 CPU 后端。模型是 legacy ggml `.bin`（`catalog/models.yaml` 固定 `ggerganov/whisper.cpp` 提交与摘要），也可传 `WHISPER_MODEL` 或 `-model` 指向任意兼容文件。第一阶段只提供 CLI，没有服务配置或 HTTP 转写端点，设计与实测见[语音转文字](.design/audio.md)。

## M7 新增权重

| 模型 ID | 权重来源 | Linux amd64 CPU 验收 |
|---|---|---|
| smollm2-135m-instruct-q8-0 | [SmolLM2 135M Q8_0](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf) | 流式文本。采用 libllama 的 smollm 分词，只有模板控制段解析特殊标记。未开放工具 |
| qwen2.5-0.5b-instruct-q4-k-m | [Qwen2.5 0.5B Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) | 工具调用、结果回传及流式文本，与 Q8_0 分开注册 |
| inkling-2-mini-iq2-xxs | [Inkling 2 Mini 准备说明](GUIDE.md#inkling-2-mini-文本实验) | 512 token 窗口、单并发，验证单个强制工具调用。自动工具选择未验收 |

继续支持原有 Qwen2.5、Qwen3、Qwen3.5 三个 Q8_0 权重。前两项新增权重只在 llama 后端识别。
在 Infer 仓库根目录设置 YZMA_LIB、TINGLY_SMOL、TINGLY_QWEN_Q4 和 TINGLY_INKLING 为对应目录或文件的绝对路径后复验，未配置权重的用例会跳过。

```sh
CGO_ENABLED=0 go test -timeout 15m -count=1 -v -run '^TestLlama(Smol|Tools|InklingTool)$' ./internal/runtime
```

## GPU 卸载

GPU 能力取决于加载的 GGML 动态库与本机驱动。CPU 发行包不包含 CUDA 等 GPU 后端。
选择和 b13865 匹配的 GPU 发行包，校验来源和散列，将整套库放到专用目录。
自持 `llama` 绑定会从该目录加载原生插件，禁止使用用户上传路径。进程启动后切换库需要重启。
Infer 本身不需要 cuda 或 metal 构建标签，设备由所选动态库决定。

在 Infer 仓库根目录执行。示例中的 CUDA0 必须替换成实际枚举到的设备名。

```sh
CGO_ENABLED=0 go build -o tingly-infer ./cmd/tingly-infer
./tingly-infer -lib "$YZMA_LIB" -list-devices
./tingly-infer -backend llama -lib "$YZMA_LIB" -model "$TINGLY_QWEN" \
  -devices CUDA0 -offload-layers 12
```

| Worker 参数 | TB 启动环境 | 语义 |
|---|---|---|
| -lib | TINGLY_INFER_LIB | 可信 llama.cpp 动态库目录 |
| -offload-layers | TINGLY_INFER_OFFLOAD_LAYERS | -2 [Metal 自动规划](.design/metal.md)，0 CPU，-1 请求所有层，1 至 65535 请求指定层数 |
| -devices | TINGLY_INFER_DEVICES | 精确匹配设备名，省略时选第一个本机 GPU。按需加载模式（-lazy、-keep-alive、-models、-config）省略时按空闲显存自动选卡。指定设备需要非零层数 |
| -split-mode | 未开放 | 多卡切分方式，layer（默认）、row、tensor 或 auto。row 由 llama.cpp 按行切分矩阵，只在 SYCL 后端实现，CUDA 等其他后端回退 layer 并在 placement.reason 说明；tensor 是 llama.cpp 张量并行 |
| -device-mib | TINGLY_INFER_VRAM_MIB（TB v0.2.0 的旧名） | 单设备预留上限，和下一项同时指定 |
| -device-context-mib | TINGLY_INFER_VRAM_CONTEXT_MIB（同上） | 每序列 KV 与工作区估值，见[预算及调度](.design/resources.md) |
| -device-limits | 未开放 | 逐设备覆盖 -device-mib，如 `CUDA1=12000,local/ggml/0000:02:00.0=8000`，键为稳定设备 ID 或引擎名 |
| -parallel / -batch | TINGLY_INFER_PARALLEL / TINGLY_INFER_BATCH | 并发槽数和批处理开关，默认 1 和 false |
| -kv-type | 未开放 | KV 缓存类型 f16（默认）、q8_0 或 q4_0；量化 V 缓存要求 flash attention，见 [KV 量化](.design/resources.md#kv-量化) |

LoRA 适配器没有独立的 worker 参数：在 YAML 或 JSON 清单的 `adapters` 中声明，随实例加载一次，请求用 `adapter` 与 `adapter_scale` 选择，见[LoRA 适配器](GUIDE.md#lora-适配器)与[模型适配](.design/models.md#lora-适配器)。

TB 原生模式在 [注册及启动](NATIVE.md) 两步均提供环境变量。例如在同一个 shell 执行以下设置，再运行 infer connect --native 和 start。

```sh
export TINGLY_INFER_LIB="$YZMA_LIB"
export TINGLY_INFER_OFFLOAD_LAYERS=-1
export TINGLY_INFER_DEVICES=CUDA0
```

默认选择单个独显或集成 GPU，显式指定多个设备时启用分层，开启 KQV 和算子卸载。默认单并发。支持多序列的模型可用 -batch -parallel 2 启用动态批处理。
找不到设备或模型加载失败时返回错误，不重试 CPU。单个目录内各模型独立分配资源，显存不足时优先减少层数、上下文或加载的模型数量。
CPU 模式需同时取消设备、比例和层数设置。

### 复验与边界

- 独立服务的 /healthz 提供 devices、offload_layers_requested。原生模式使用启动日志和 Runtime.Offload()。resident 是遗留字段，不能据此判断 llama.cpp 的卸载情况。
- 这些字段表示选中的设备和请求层数。实际分配取决于 GGML，检查加载日志中的 offloaded 层数、设备缓冲区和硬件监控。部分算子可能仍由 CPU 执行。采样与工具约束仍在 Go 侧。
- GPU 主机上设置 YZMA_LIB、TINGLY_QWEN 和 TINGLY_INFER_DEVICES 后运行下列测试。未指定设备时仅验证设备缺失和拒绝路径。硬件测试需确认实际层数后，再以相同模型、提示和上下文对比 CPU 的首 token 延迟、生成速度和显存峰值。

```sh
CGO_ENABLED=0 go test -count=1 -v -run '^TestLlamaDeviceCheckpoint$' ./internal/runtime
```

执行以下基准可比较 CPU 与指定 GPU。未设置设备名时只测 CPU。
每个样本包含上下文初始化、预填充和最多 48 个输出 token，排除权重加载。
ms/first-text 记录首段可见文本延迟，output-tok/s 以整次请求耗时计算。

```sh
CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkLlamaChat$' -benchtime=5x ./internal/runtime
```

## Apple Silicon 上的 Metal

llama.cpp 通过自持 `llama` 绑定加载支持 Metal 的 macOS arm64 库。将 YZMA_LIB 指向可信的 b13865 发行包内包含 libllama.dylib 的目录，保留配套 GGML 动态库与 Metal 资源。
Metal 由所选动态库提供，不需要 `-tags metal`，`-backend` 保持 auto 或 llama。

在 Infer 仓库根目录执行以下命令，不需要设置环境变量：`task llama:fetch` 把 Metal 库装到 `lib/b13865/darwin-arm64-metal`，`task live:fetch` 用 `tingly-infer setup` 把测试模型拉进默认 HF 缓存和 `~/.tingly-infer/models/`，live 测试经 `internal/testassets` 自动找到它们（见[真实模型测试](.design/setup.md#真实模型测试live-tests)）。

```sh
task llama:fetch && task llama:check
task live:fetch
CGO_ENABLED=0 go run ./cmd/tingly-infer -lib auto -list-devices
CGO_ENABLED=0 go test -count=1 -v -run '^TestAutoMetalPrefix$' ./internal/runtime
```

b13865 的 Metal 后端注册名为 MTL。复制第一列实际设备名，例如 MTL0。使用 Task 时运行 `task llama:check TARGET=mac`，默认自动选择，无需手填设备名。

```sh
TINGLY_INFER_DEVICES=MTL0 CGO_ENABLED=0 go test -count=1 -v -run '^TestLlamaDeviceCheckpoint$' ./internal/runtime
CGO_ENABLED=0 go run ./cmd/tingly-infer -model ~/.tingly-infer/models/qwen2.5-0.5b/model.gguf -devices MTL0 -offload-layers -1
```

TB 原生模式可设置 TINGLY_INFER_DEVICES、TINGLY_INFER_OFFLOAD_LAYERS、TINGLY_INFER_MODEL 和 TINGLY_INFER_LIB 四个环境变量，按 [原生接入](NATIVE.md) 注册并启动，无需启动独立进程。
Apple Silicon 使用统一内存，设备枚举显示的内存值不能视为独占显存。验证时检查 llama.cpp 的 Metal 初始化、实际卸载层数和活动监视器的 GPU 历史记录。
当前已用 CGO_ENABLED=0 交叉编译 darwin/arm64 的 Infer 命令与测试程序，Metal 真机推理待验证。

## 多卡分层

先用 `task llama:check TARGET=linux:cuda` 确认本地设备名。以下示例按 3 比 2 请求分层，运行库需包含对应 GPU 后端。

```sh
task start TARGET=linux:cuda MODEL=/models/chat.gguf -- \
  -devices CUDA0,CUDA1 -split 3,2 -offload-layers -1 \
  -device-mib 16000 -device-context-mib 1024
```

Go 调用对应 `CPUOptions{Backend:"llama", Library:lib, Devices:"CUDA0,CUDA1", Split:"3,2", OffloadLayers:-1}`。设备顺序决定比例顺序，省略比例时均分。设备必须属于同一后端。只指定一张卡时省略比例。自动 Metal 规划仍限单卡。预算数值仅作示例，按每卡上限及上下文峰值调整。分层可扩大单个模型的容量，实际层分布、显存和速度需在目标硬件验证。

追加 `-split-mode tensor`（YAML 为 placement.splitMode: tensor，Go 为 SplitMode:"tensor"）改用 llama.cpp 的张量并行；`-split-mode row` 使用按行切分，比例数组含义不变，但 llama.cpp 只在 SYCL 后端提供 split buffer，CUDA 等其他后端会回退为 layer 并在 `placement.reason` 写明原因，不会在加载时失败。Infer 只选择 llama.cpp 已有的模式，不自行实现张量并行。行切分的速度依赖卡间带宽和后端实现，尚未实测。

在有双卡的目标主机上，可用真实 Qwen2.5 Q8_0 验收。检查日志中每张卡的模型缓冲区和 KV 分配，并对照驱动报告确认分层。测试检查设备选择与生成结果，实际分布需要另行核实。

```sh
YZMA_LIB="$PWD/lib/b13865/linux-amd64-cuda" TINGLY_QWEN="$PWD/.local/qwen.gguf" \
  TINGLY_INFER_DEVICES=CUDA0,CUDA1 TINGLY_INFER_SPLIT=3,2 \
  CGO_ENABLED=0 go test -v -count=1 -run '^TestLlamaDeviceCheckpoint$' ./internal/runtime
```
