# 图像生成：经 purego 加载 stable-diffusion.cpp

用户目标（2026-12-15）：支持生图模型，首个目标是 Qwen-Image。本主题记录上游事实、引擎决策、生图模型接入现有管理层的方式、第一阶段原型的实测结果和后续阶段计划。任务状态统一记在[路线图](roadmap.md)。

约束沿用[纯 Go 路径的定位](execution.md#纯-go-路径的定位)和协议方向：

- Infer 负责管理层，包括模型生命周期、准入、调度、设备与内存预算、隔离和指标。
- 计算交给成熟引擎，不在 Go 中编写扩散模型的计算图。
- 部署时不使用 CGO，也不使用 Python。
- TB 负责网关与对外协议。Infer 提供原生 Go API，最多附带一个供开发使用的薄 HTTP 端点。

## 上游事实

核对日期 2026-12-15。上游支持、构建成功与本机实测分开记录。

### stable-diffusion.cpp 版本与 Qwen-Image 支持

[leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)（下称 sd.cpp）基于 GGML 实现，MIT 许可（[LICENSE](https://github.com/leejet/stable-diffusion.cpp/blob/master/LICENSE)）。发行版命名为 `master-<序号>-<短提交号>`，基本每合并一个提交就发布一次，发行说明为空，也不附校验和。

| 事实 | 版本 | 来源 |
|---|---|---|
| 首次支持 Qwen-Image | PR #851，提交 `aa68b87`，发行版 `master-317-aa68b87`（2025-10-12） | [提交](https://github.com/leejet/stable-diffusion.cpp/commit/aa68b875b93e8cdeb7dec34235d1a202859f592f) |
| 首次支持 Qwen-Image-Edit（含 mmproj 视觉编码器） | PR #877，提交 `c64994d`，发行版 `master-322-c64994d`（2025-10-13） | [提交](https://github.com/leejet/stable-diffusion.cpp/commit/c64994dc1d261755f54e3dd435cdedd06d905cb3) |
| 现行文档覆盖 Edit、Edit-2509、Edit-2511 和 Qwen-Image 2.1（文本编码器为 Qwen3-VL-8B） | master | [qwen_image.md](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/qwen_image.md)、[qwen_image_edit.md](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/qwen_image_edit.md)、[qwen_image_2.1.md](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/qwen_image_2.1.md) |
| C API 改为不透明选项（破坏性变更，不提供兼容层） | PR #2365，提交 `532d2c1`（2026-11-15） | [c_api.md](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/c_api.md#migration) |
| 本次原型使用的版本 | `master-1247-bb5af6a`（2026-12-14），`sd_commit()` 返回 `bb5af6a`，`sd_version()` 返回 `unknown` | [releases](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1247-bb5af6a) |

Qwen-Image 是约 20.4B 参数的 MMDiT 模型（Hugging Face safetensors 合计 20,430,401,088 个参数），Apache-2.0 许可。下表日期取自 Hugging Face 仓库的创建时间，官方公告日期可能略有出入。

| 仓库 | 创建日期 |
|---|---|
| [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) | 2025-08-02 |
| Qwen-Image-Edit | 2025-08-17 |
| Qwen-Image-Edit-2509 | 2025-09-22 |
| Qwen-Image-Edit-2511 | 2025-12-17 |

文本编码器 [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) 约 8.29B 参数，同为 Apache-2.0。QuantStack 和 mradermacher 的 GGUF 转换仓库未单独核对许可。

### Qwen-Image 所需文件

sd.cpp 把 Qwen-Image 拆成三个组件加载：DiT、作为文本编码器的 LLM 和 VAE。Edit 系列还需要参考图，2509 以后另加视觉编码器（mmproj）。文档给出的命令行如下：

```sh
sd-cli --diffusion-model qwen-image-Q8_0.gguf --vae qwen_image_vae.safetensors \
  --llm Qwen2.5-VL-7B-Instruct-Q8_0.gguf -p "..." --cfg-scale 2.5 \
  --sampling-method euler --flow-shift 3 -H 1024 -W 1024 --offload-to-cpu
```

上面几个参数对应 C API 的上下文键 `diffusion_model_path`、`llm_path`、`vae_path`，以及生成键 `sample.guidance.txt_cfg`、`sample.method`、`sample.flow_shift`。Edit-2509 另加 `llm_vision_path`。Edit-2511 需要设置 `model_args=qwen_image_zero_cond_t=true`，否则画质下降。

DiT 的 GGUF 来自 [QuantStack/Qwen-Image-GGUF](https://huggingface.co/QuantStack/Qwen-Image-GGUF)，文件名为 `Qwen_Image-<量化>.gguf`。该仓库没有 BF16 或 F16 的 GGUF。

| 量化 | Q2_K | Q3_K_M | Q4_0 | Q4_K_M | Q5_K_M | Q6_K | Q8_0 |
|---|---|---|---|---|---|---|---|
| 文件大小 (GB) | 7.06 | 9.68 | 11.85 | 13.07 | 14.93 | 16.82 | 21.76 |

safetensors 版本见 [Comfy-Org/Qwen-Image](https://huggingface.co/Comfy-Org/Qwen-Image)：bf16 为 40.86 GB，fp8_e4m3fn 为 20.43 GB。Edit 的同名仓库（QuantStack/Qwen-Image-Edit-GGUF、-Edit-2509-GGUF）大小相同。

文本编码器的 GGUF 来自 [mradermacher/Qwen2.5-VL-7B-Instruct-GGUF](https://huggingface.co/mradermacher/Qwen2.5-VL-7B-Instruct-GGUF)：

| 量化 | Q4_K_M | Q5_K_M | Q6_K | Q8_0 | f16 | mmproj Q8_0 / f16 |
|---|---|---|---|---|---|---|
| 文件大小 (GB) | 4.68 | 5.44 | 6.25 | 8.10 | 15.24 | 0.85 / 1.35 |

safetensors 版本为 `qwen_2.5_vl_7b.safetensors`，16.58 GB。VAE 使用 `qwen_image_vae.safetensors`，0.254 GB（Comfy-Org），QuantStack 另有 `VAE/Qwen_Image-VAE.safetensors`。

### 内存估算（未实测）

上游 Qwen 文档没有给出各量化的显存数字，只建议加 `--offload-to-cpu`。master 支持分段执行：用 `max_vram` 限制显存后，装不下的模型按段换入（[performance.md](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/performance.md)）。下表是本文的估算，假设权重与文件大小相当，另加 1024×1024 生成时的激活与 VAE 工作区，按约 2 到 4 GB 计。第三阶段在 GPU 上实测后替换这些数字。

| DiT + 文本编码器 | 权重合计 | 全部驻留显存（估） | 建议 |
|---|---|---|---|
| Q4_K_M + Q4_K_M | 13.1 + 4.7 + 0.25 ≈ 18 GB | 约 20–22 GB | 24 GB 卡全驻留 |
| Q8_0 + Q8_0 | 21.8 + 8.1 + 0.25 ≈ 30 GB | 约 32–34 GB | 40/48 GB 卡；24 GB 卡需 `max_vram` 分段，或把文本编码器放到 CPU |
| Q2_K + Q4_K_M | 7.1 + 4.7 + 0.25 ≈ 12 GB | 约 14–16 GB | 16 GB 卡，画质损失需评估 |

文本编码器只在每个请求开始时运行一次，适合用 `params_backend` 或分段执行放在 CPU 或主机内存。DiT 每步都要运行，应优先驻留显存。

### 预编译构建

发行版 `master-1247-bb5af6a` 的附件均包含共享库，不只有可执行文件：

| 平台 | 附件 | 大小 | 内容 |
|---|---|---|---|
| Linux x86_64 CPU | `sd-master-bb5af6a-bin-Linux-Ubuntu-24.04-x86_64.zip` | 35.4 MB | `libstable-diffusion.so`（53 MB，RUNPATH `$ORIGIN`）、`libggml*.so`、按 CPU 指令集区分的 `libggml-cpu-*.so`（动态加载）、libwebp/libwebm、`sd-cli`、`sd-server` |
| Linux Vulkan | `…-x86_64-vulkan.zip` | 46.0 MB | CPU 包内容另加 `libggml-vulkan.so` |
| Linux ROCm 10.1 | `…-x86_64-rocm-10.1.0.zip` | 340 MB | 未展开 |
| macOS arm64（Metal） | `sd-master-bb5af6a-bin-Darwin-macOS-26.7.3-arm64.zip` | 48.6 MB | `libstable-diffusion.dylib`（127 MB） |
| Windows CPU / Vulkan | `…-win-cpu-x64.zip` / `…-win-vulkan-x64.zip` | 20.7 / 32.7 MB | `stable-diffusion.dll`、`ggml*.dll` |
| Windows CUDA 12 | `…-win-cuda12-x64.zip`，另需 `cudart-sd-bin-win-cu12-x64.zip` | 444 + 563 MB | 未展开 |

没有 Linux CUDA、Linux arm64 和 macOS x86_64 的预编译包。Linux 上使用 CUDA 需要自行用 `-DSD_CUDA=ON` 构建共享库，这与 llama.cpp 的[动态库安装](execution.md#动态库安装与发现)不同。

### C API

头文件为 [include/stable-diffusion.h](https://github.com/leejet/stable-diffusion.cpp/blob/master/include/stable-diffusion.h)，参数键见 [c_api.md](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/c_api.md#keys)。自 PR #2365 起，参数结构体全部改为不透明对象，按字符串键设置，不再有 `sd_ctx_params_t`、`sd_img_gen_params_t`、`new_sd_ctx` 和 `generate_image`。这对 FFI 有利：除只读的进度事件外，不需要复刻任何 C 结构体布局，上游新增参数只是新增键。

| 用途 | 函数 |
|---|---|
| 选项 | `sd_ctx_opt_create`、`sd_img_gen_opt_create`、`sd_opt_set_{bool,int,float,string,tensor,tensors,...}`、`sd_opt_unset`、`sd_opt_free`。setter 返回 `sd_status_t`：未知键、类型不符、越界都会在设置时被拒绝 |
| 上下文 | `sd_ctx_create(opt, &ctx)`、`sd_ctx_free`。组件在首次生成时延迟加载，模型文件错误可能直到第一次生成才暴露。`run_once` 让每次生成后释放组件 |
| 生成 | `sd_generate_image(ctx, opt, &result)`。张数由 `batch_count` 决定。每个上下文同一时间只能运行一个生成 |
| 结果 | `sd_result_get_image_count`、`sd_result_get_image` 返回 U8 张量，形状为 `[C,W,H]`，通道交错；`sd_result_get_generation_info` 返回实际执行的 DGL 程序；`sd_result_free` 释放结果 |
| 进度 | `sd_ctx_set_progress_callback(ctx, cb, userdata, options)`，只能在空闲时注册。回调在执行线程上同步运行，事件为 `{stage, detail, unit, completed, total, stage_data}`。`sampling` 阶段每完成一个逻辑步报告一次，`stage_data` 指向 `{sample_pass, step_seconds, ...}` |
| 取消 | `sd_cancel_generation(ctx, SD_CANCEL_ALL / SD_CANCEL_NEW_LATENTS / SD_CANCEL_RESET)`。全部取消时返回 `SD_STATUS_CANCELLED` 且没有结果；`NEW_LATENTS` 完成当前图后跳过批内剩余图，返回已完成的部分。头文件没有写明线程安全，但它就是为跨线程调用设计的，本机原型已从另一个 goroutine 调用验证。上游没有 abort 回调 |
| 日志 | `sd_set_log_callback(cb, data, use_output_thread)`，作用于整个进程 |
| 设备与诊断 | `sd_list_devices`、`sd_device_memory(name, &free, &total)`、`sd_get_system_info`、`sd_version`、`sd_commit`、`sd_get_last_error`（线程局部） |

## 决策：经 purego 动态加载 stable-diffusion.cpp

**问题**　Infer 需要运行 Qwen-Image 这类扩散模型。约束是：不用 CGO，部署时不用 Python，不在 Go 中编写模型图，跨 CPU、CUDA、Metal、Vulkan 复用成熟内核。

| 方案 | 评价 |
|---|---|
| **sd.cpp 共享库，经 purego 加载（采用）** | GGML 内核与 llama.cpp 同源，已支持 Qwen-Image 和 Edit 系列，以及 SD1.x/2.x/XL/3.x、FLUX、Wan、Z-Image 等。官方发行版带共享库，C API 是稳定的不透明键值接口。Infer 继续以 CGO_ENABLED=0 构建，与自持 `llama` 绑定加载 llama.cpp 的方式一致 |
| Python diffusers 或 ComfyUI 作为旁路服务 | 模型覆盖最全，但部署时需要 Python 和 PyTorch（数 GB），违反无 Python 约束。进程外 HTTP 还会让准入、显存预算和取消都退化成黑盒 |
| 纯 Go 实现 | 需要逐架构编写 DiT、VAE 和文本编码器，与[不做逐架构工作](execution.md#纯-go-路径的定位)的原则冲突，原则上否决 |
| 调用 `sd-server` 或 `sd-cli` 子进程 | 不需要 FFI，但进度、取消和错误只能解析文本或 HTTP。每次请求都要重新加载组件（CLI），或者 server 自带的调度与 Infer 的管理层重叠。保留为 FFI 不可用平台的退路 |

**选择**　采用第一种：新增 [sdcpp](../sdcpp/sdcpp.go)，用 purego 的 Dlopen 和 RegisterLibFunc 绑定不透明选项 API。只绑定 master 的新接口，缺少新符号的旧版本在加载时被拒绝，不维护两套结构体布局。

**代价**

- 上游迭代快，C API 在 2026-11 发生过破坏性变更。需要固定发行版和文件摘要，升级时运行真实库测试。
- 没有 Linux CUDA 预编译包，需要自行构建并维护摘要。
- 原生崩溃会带走宿主进程，所以生图实例可以放进隔离子进程，见下文。
- 进度回调和日志回调各占一个 purego 回调槽（槽位从不释放，至少 2000 个），全进程共享，按 userdata 分派。

**验证**　[sdcpp_test.go](../sdcpp/sdcpp_test.go) 用假库覆盖选项映射、进度、随机种子、取消与 RESET、忙碌拒绝、错误映射和资源释放。[real_test.go](../sdcpp/real_test.go) 在设置 `TINGLY_SD_LIB` 和 `TINGLY_SD_MODEL` 时加载真实库生成图片，结果见[原型实测](#原型实测)。

### 绑定细节

- 加载后调用 `ggml_backend_load_all_from_path(库目录)`。发行版的 CPU、Vulkan 等后端以 `libggml-cpu-*.so` 形式动态加载，ggml 默认只搜索可执行文件目录和工作目录，否则会报 “No devices found”。该符号通过 sd 库句柄解析：Unix 上 dlsym 会搜索依赖树，因此注册到 sd.cpp 实际链接的那份 ggml。原型中曾把解压成普通文件（而非符号链接）的 `libggml.so` 当作第二份 ggml 打开，结果后端注册到了错误的实例。安装器保留归档中的符号链接（`internal/sdcpppack`，由 `script/sdcpp` 与公共 `setup` 共用），绑定也从不按路径再次 dlopen `libggml.so`。
- 上下文以 `eager_load=true` 创建，随后调用 `sd_ctx_set_model_options_for_generation(..., SD_RESULT_IMAGE)` 做一次预热探测。探测约 30 毫秒，校验模型家族与组件可读性，损坏或不支持的组件在加载阶段返回错误，而不是拖到第一个请求。本版本在 `sd_ctx_create` 与探测阶段都不会把权重读入内存，权重仍在首次生成时载入；因此 `preload` 的生图模型额外执行一次 1 步、模型默认尺寸的预热生成，把权重真正驻留。探测（含预热）结果记录在 `ImageStatus.Probe`，`/healthz` 可见。
- Load 先把路径转为绝对路径，Windows 的 `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` 要求如此。后端目录只在注册成功后才记为已完成，失败时下次 Load 重试。
- 字符串参数由 purego 复制为临时 C 字符串。上游的 setter 会复制字符串，所以不需要固定 Go 内存。
- 结果像素在 `sd_result_free` 之前复制到 Go 内存，并校验张量类型、秩和字节数。
- `Context.Generate` 在原生调用期间持有执行锁，并发调用返回 ErrBusy，排队交给准入层。取消时由 watcher goroutine 调用 `SD_CANCEL_ALL`，并且每 100 毫秒重发一次，直到原生调用返回。这样即使取消落在调用开始之前，而上游在开始时清除了标志，取消也不会丢失。原生调用返回后先等 watcher 退出，再用 `SD_CANCEL_RESET` 清除迟到的取消，避免它误伤下一次生成。
- 未指定种子时，由 Go 端生成随机种子并通过 Result.Seed 返回，保证可以复现。

### 进程内共存

llama.cpp（自持 `llama` 绑定）和 sd.cpp 各自携带一份 ggml。Linux 动态链接器按 SONAME 共享已加载的库：先加载的一方如果已经带入了 `libggml.so.1` 或 `libggml-base.so.1`，后加载的一方会复用这份不同版本的 ggml，导致 ABI 不一致，表现可能是崩溃或静默错误。

现在由 `ggml` 在加载时强制检查：两个引擎各自目录下的 ggml 核心库（`libggml.so` / `libggml.dylib` / `ggml.dll`）按 SHA-256 标识，同一进程内只允许同一份构建。不同构建（或无法确认，例如静态链接进引擎）时加载失败，错误信息要求把生图模型放进 worker（`isolation: worker`）。注册表是进程级的，所以隔离子进程只加载自己的引擎，不受宿主影响。这样宿主进程不会同时映射两份 ggml，生图默认推荐的隔离模式也自然满足该约束。

## 接入管理层（第二阶段设计）

### 模型描述与身份

生图模型由多个文件组成。ModelConfig 增加可选的 `Image *ImageModel`，与 `Path` 互斥：

```go
type ImageModel struct {
    Diffusion   string // DiT 或单文件 checkpoint（SD/SDXL 用 model_path）
    TextEncoder string // llm_path，Qwen-Image 为 Qwen2.5-VL-7B
    Vision      string // 可选 llm_vision_path（Edit-2509 及以后）
    VAE         string
    Extra       map[string]string // 白名单内的上下文键，如 model_args
    Defaults    ImageDefaults     // steps、cfg、flow_shift、sampler、尺寸上限
}
```

- **身份**：每个组件各自计算 SHA-256，再按角色与顺序计算组合摘要 `sha256("diffusion:"+d1+"\ntext:"+d2+"\nvision:"+d3+"\nvae:"+d4)`。模型 ID 由配置给出；未给出时从组合摘要派生 `image-<前 12 位>`。和 GGUF 文本模型一样，文件名不提供可信身份，热重载按组合摘要判定替换。冷启动前重新核对全部组件的摘要。
- **元数据**：GGUF 组件读取 `general.architecture` 和张量类型，用于能力声明和显存估算。safetensors 组件只读头部 JSON，上限 100 MB，复用[模糊测试](fuzzing.md)中的有界读取策略。`sd_get_model_version_name` 在首次加载后补充到 Status。
- **能力**：`Capabilities.Image` 声明 txt2img 和 edit（需要 `ref_images`）、最大尺寸和最大张数。文本接口调用生图模型时，返回与现有能力拒绝路径相同的错误，反之亦然。

### 生命周期、预算与放置

- Manager 的按需加载、空闲卸载、LRU、预热、副本和热重载对生图实例不变，实例就是一个 sd.cpp 上下文加一个可选的子进程。sd.cpp 的组件在首次生成时才真正加载，因此 Manager 的加载步骤在创建上下文后设置 `eager_load=true` 并执行一次预热探测（`sd_ctx_set_model_options_for_generation(..., SD_RESULT_IMAGE)`），让 “loading” 状态覆盖探测与校验，加载失败也能在冷启动时报告。`preload` 的模型再执行一次 1 步生成，让权重在启动时驻留，而不是拖到第一个请求。
- **显存预算**：沿用[按设备预留](resources.md#按设备预留显存)的账本。估算方法：DiT 文件大小 + 放在该设备上的编码器大小 + VAE 大小 + 工作区，工作区按 `width×height` 线性外推，初值取实测前的保守值 4 GB/百万像素。估算值同时作为 `max_vram` 传给 sd.cpp，使其分段执行不越过账本。隔离模式按静态上限一次性预留，与[隔离](isolation.md#决策每个副本一个子进程匿名管道加令牌复用内部类型)一致。
- **自动放置**：复用[自动选卡](resources.md#自动选卡与实测校准)。设备空闲量由短命子进程经 `sd_list_devices` 和 `sd_device_memory` 枚举，宿主不加载原生库。默认规则是 DiT 放在空闲最多的 GPU，文本编码器在显存不足时经 `params_backend` 放到 CPU。

### 准入、优先级与取消

- 默认每个实例 Parallel=1，一次只运行一个生成任务，对应 sd.cpp 的单上下文约束。等待队列沿用 Queue 和 QueueTimeout，默认 4 个等待名额。并发需求用副本扩展。
- 优先级复用准入队列的优先级排序。正在执行的任务不被抢占，因为扩散步之间无法挂起和恢复状态。
- 请求上下文取消时调用 `SD_CANCEL_ALL`，等原生调用返回后才归还准入槽。原型实测 CPU 上约 4 秒返回，粒度是一个采样步加上 VAE 解码。这个延迟计入看门狗时限。
- 单次请求的张数上限（默认 4）和尺寸上限（默认 1024×1024，宽高按 16 对齐）在准入前校验，超限返回 ErrPolicy（HTTP 400），不进入原生调用。

### 进度事件

`ImageRequest.OnProgress` 接收 `ImageProgress{Stage, Step, Steps, Pass, StepSeconds}`。sampling 事件逐步上报，加载和 VAE 阶段按上游 stage 原样透传。隔离模式下进度事件走现有 `OpEvent` 帧，同时充当看门狗进度：每个采样步都算一次进度，所以 `HangTimeout` 只需覆盖最慢的单步和 VAE 解码。生图实例默认 10 分钟，Qwen-Image 在 CPU 上单步可能超过 2 分钟。

### 隔离

生图实例可以配置 `isolation: worker`（模型级或进程级，YAML 与 JSON 都支持），复用[故障隔离](isolation.md)的监管者。默认仍为进程内，避免要求未调用 `MaybeRunWorker` 的嵌入方改动；同一进程内再加载 llama.cpp 会被上面的 ggml 构建检查拒绝并提示改为隔离。原因有三：

1. 原生扩散库在显存不足、模型文件损坏或驱动异常时可能 abort。
2. 进程内与 llama.cpp 的 ggml 冲突，见上一节。
3. 卸载时退出子进程能确定地归还显存和主机内存，不依赖 sd.cpp 释放缓存的行为。

实现：

- 协议层新增 `ImageRequest` 和 `ImageReply` 两种帧负载。请求携带宿主已解析的尺寸、步数、CFG、采样器与种子，`SeedSet` 显式区分“零种子”和“随机”，避免 [isolation-wire-fields](isolation.md) 记录的指针归零问题。回复携带 PNG 字节、宽高与实际种子，宿主不再解码重编码。
- 进度事件走 `OpEvent` 的 `EventImage`（stage、step/steps、pass、step 秒数），既驱动 `ImageRequest.OnProgress`，也充当看门狗进度。没有独立的心跳定时器，卡死的原生调用不会被伪造的 tick 掩盖。
- 因为有进度事件但没有逐 token 输出，生图 worker 的默认 `HangTimeout` 是 10 分钟，需覆盖最慢的单个采样步加 VAE 解码；`LoadTimeout` 沿用 10 分钟。
- 宿主在准入后一次性按上限预留整块显存预算，卸载时归还；`max_vram` 仍交给子进程。请求计数保留在宿主，所以空闲卸载关闭子进程后指标不重置。
- 子进程加载前重新核对每个组件摘要与组合摘要；探测失败的错误帧携带结构化 `ImageProbe`，宿主把结果写进 `ManagedStatus.Probe`，`/healthz` 能看到冷启动失败原因。
- 崩溃、卡死与取消按[故障隔离](isolation.md)处理：在途请求得到 `ErrWorker`（HTTP 429 可重试），监管者按退避重启并重新加载模型，下一个请求成功。

### 指标

沿用 `model`/`replica` 标签，新增：

- `tingly_infer_image_requests_total{outcome}`
- `tingly_infer_image_images_total`
- `tingly_infer_image_steps_total`
- `tingly_infer_image_megapixels_total`
- `tingly_infer_image_queue_wait_seconds`（直方图）
- `tingly_infer_image_load_wait_seconds`（直方图）
- `tingly_infer_image_context_seconds`（直方图）
- `tingly_infer_image_sampling_seconds`（直方图，按请求聚合）
- `tingly_infer_image_vae_seconds`（直方图）
- `tingly_infer_image_step_seconds`（直方图，逐步分布）
- `tingly_infer_image_duration_seconds`（直方图，含编码与 VAE）

生命周期、准入、隔离和放置指标不变。提示词与种子不进入标签。请求级阶段与 ring 记录见[请求追踪](observability.md#请求追踪与-debugrequests)。

### 原生 Go API

```go
type ImageRequest struct {
    Prompt, NegativePrompt string
    Width, Height, Steps   int     // 零值取模型默认
    CFG, FlowShift         float64 // 零值取模型默认
    Seed                   *int64  // nil 随机，结果回报
    Sampler, Scheduler     string
    Count                  int     // 默认 1
    InitImage              []byte  // PNG/JPEG，img2img
    Mask                   []byte  // PNG/JPEG，白色或透明区域重绘，需 InitImage
    Strength               float64 // (0,1]，零值取 0.75，需 InitImage
    Priority               int
    Identity               Identity      // 仅用于计量与审计
    OnProgress             func(ImageProgress)
}
type ImageResult struct {
    Images []GeneratedImage // PNG []byte、Width、Height
    Seed   int64
    Usage  ImageUsage       // Images、Steps、Megapixels、QueueWait、Duration
}
func (m *Manager) GenerateImage(ctx context.Context, id string, req ImageRequest) (ImageResult, error)
func (r *Runtime) GenerateImage(ctx context.Context, req ImageRequest) (ImageResult, error)
```

错误沿用现有哨兵：队列满返回 ErrBusy，子进程不可用返回 ErrWorker，参数超出策略返回 ErrPolicy，对文本模型调用返回 ErrUnsupported，关闭后返回 ErrClosed。取消返回包装了 `ctx.Err()` 的错误。

### 独立开发端点与 TB 映射

- 独立服务开放 `POST /v1/images/generations`，采用 OpenAI 的形状：`model`、`prompt`、`n`、`size`（"WxH"）、`response_format` 只接受 `b64_json`（不提供 URL 存储）。扩展字段 `negative_prompt`、`steps`、`cfg_scale`、`seed`、`sampler` 放在请求体顶层，未知字段拒绝。返回 `{created, data:[{b64_json, revised_prompt:null}], usage}`，复用现有鉴权、请求超时和错误对象，不做流式进度。编辑端点 `/v1/images/edits` 见[图像编辑](#图像编辑img2img-与局部重绘2026-12-15)。
- TB 映射：Anthropic Messages 没有生图接口，TB 的原生 provider 直接调用 `Manager.GenerateImage`。对外有两种暴露方式，由 TB 决定：
  1. OpenAI 兼容的 `/v1/images/generations` 和 `/v1/images/edits`，字段一一映射。
  2. 在 Anthropic Messages 中把生图作为 TB 托管的工具（例如 `generate_image`）。模型发出 `tool_use` 后，TB 调用 GenerateImage，再把结果作为 `tool_result` 中的 image 内容块（base64 PNG）返回。这是 TB 的网关功能，Infer 不感知。

## 模型供给

生图模型由多个组件文件组成，来源分散在多个 GGUF 仓库。`script/image` 把固定清单（仓库、提交、文件、大小、SHA-256）落实成本地布局，并经 `internal/modelfetch` 复用 [hfcache](../hfcache) 完成解析、校验与发布；`task image:fetch`、`task image:check` 与 `task image:list` 只做清单、落盘与校验，不实现第二套下载逻辑。

### 本地布局

```text
.local/image/<model>/
  model.gguf          # 单文件 checkpoint（sd-turbo 使用 model_path）
  dit.gguf            # DiT，对应 diffusion_model_path
  text-encoder.gguf   # llm_path（Qwen2.5-VL-7B）
  vae.safetensors     # vae_path
  manifest.json       # 角色、仓库、提交、仓库内路径、本地名、大小、SHA-256
```

`manifest.json` 记录本次落盘的上游来源，`image:check` 会把它与代码内清单逐项比对，防止旧文件配上新清单。根目录可用 `IMAGE_DIR`/`-dir` 改，目录名与文件名固定；管理层按角色取路径，不写死仓库文件名。

### 固定清单

| 模型 | 组件 | 上游（固定提交） | 权重合计 | 硬件 |
|---|---|---|---|---|
| `sd-turbo`（默认） | `model.gguf` | `Green-Sky/SD-Turbo-GGUF` `19a31586` | 1.9 GiB | CPU |
| `qwen-image-q2-k` | `dit.gguf` + `text-encoder.gguf` + `vae.safetensors` | `QuantStack/Qwen-Image-GGUF` `257f261f`、`mradermacher/Qwen2.5-VL-7B-Instruct-GGUF` `cfa2baa0` | 11.2 GiB | GPU，16 GB 起 |
| `qwen-image-q4-k-m` | 同上，DiT 为 Q4_K_M | 同上 | 16.8 GiB | GPU，24 GB |
| `qwen-image-edit-q4-k-m` | 同上，DiT 来自 Edit 仓库 | `QuantStack/Qwen-Image-Edit-GGUF` `acab6f9f`，文本编码器与 VAE 同上 | 16.8 GiB | GPU，24 GB，需参考图 |

文本编码器统一为 `Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf`（4.4 GiB）；VAE 为 `VAE/Qwen_Image-VAE.safetensors`（242 MiB，位于仓库子目录）。Qwen-Image 的 DiT 没有 F16/BF16 GGUF，Q2_K 与 Q4_K_M 是显存和画质的两个折中，显存估算见[内存估算](#内存估算未实测)。默认只取 `sd-turbo`，Qwen 条目必须显式指定 `IMAGE_MODEL`，避免普通测试拉取十几 GiB。

### 命令

```sh
task image:fetch                          # SD-Turbo -> .local/image/sd-turbo
task image:check                          # 离线校验文件、摘要与 manifest.json
task image:list                           # 列出条目、文件与大小
task image:fetch IMAGE_MODEL=qwen-image-q4-k-m
```

- **镜像站**：`HF_ENDPOINT=https://hf-mirror.com` 对 `hfcache` 的全部请求生效（元数据、tree、resolve、blob 重定向）；也可用 `IMAGE_ENDPOINT`/`-endpoint`。指回 huggingface.co 的重定向与分页链接会被改写到镜像；若改写会回到刚发出请求的同一 URL（镜像把请求转发给上游），则直接跟随上游，避免自环。CDN 主机保持直连。
- **token**：`HF_TOKEN`，或 `~/.huggingface/token`；只发送给配置的端点主机，不写日志。
- **离线**：`IMAGE_OFFLINE=1` 或 `HF_HUB_OFFLINE=1`。离线时依次查本地布局、`IMAGE_SOURCE` 与 HF 缓存；缺文件时明确报错，并列出搜索过的缓存根与 `-source` 用法。
- **复用本机文件**：`IMAGE_SOURCE=<目录或文件>`（多个用 `:` 分隔）按大小与 SHA-256 命中后硬链接进布局，跨文件系统时复制。目录只扫描一层，不做全盘检索。
- **缓存与续传**：下载一律经 `internal/modelfetch` 调用 `hfcache`，写入标准 hub 缓存（`HF_HUB_CACHE`、`HF_HOME/hub`、XDG 缓存、`~/.cache/huggingface/hub`）的 blob，支持 Range 续传、LFS 摘要校验和并发锁；缓存中摘要不符的条目会被删除并重新下载（离线时只报错）。同一文件系统上布局中的文件是指向缓存或来源的硬链接，不重复占盘，跨文件系统时则复制一份。
- **批量下载**：待下载的组件先按 `repo`+`revision` 分组，每组一次 `modelfetch.FetchMany` 调用，因此同一仓库的 DiT 与 VAE 共享一次元数据/文件树查询并按 `hfcache` 的并发一起下载；不同仓库的组（文本编码器与 DiT/VAE）同时进行。每组先暂存并校验全部文件，再逐个改名到位；下载或校验失败会取消其他组且不落任何目标。改名阶段若个别文件失败，已改名的组件保留（被替换的旧文件已覆盖），命令以非零退出并清理该组剩余暂存文件。
- **失败处理**：任一文件大小或摘要不符即失败；写入先落到临时文件，校验后原子改名，布局中不会留下半成品。
- **子目录**：上游把 VAE 放在 `VAE/` 下。为此 `hfcache.Download` 接受仓库内相对子路径（仍拒绝 `..`、绝对路径和反斜杠），快照与符号链接保持相对布局，见 [hfcache](../hfcache)。

### 与管理层对接

第二阶段 `ImageModel` 的路径直接指向上述文件：单文件模型（SD/SDXL Turbo）只填 `Diffusion`（sd.cpp 的 `model_path`），Qwen-Image 填 `Diffusion`、`TextEncoder`、`VAE`（`diffusion_model_path`、`llm_path`、`vae_path`）；YAML 对应 `spec.models[].image` 的 `diffusion`、`textEncoder`、`vae` 字段，`vision` 留给 Edit-2509 及以后。组合摘要按角色和顺序计算，因此布局位置可换、下载来源可换，模型身份只由文件内容决定。供给不绑定 Manager：`serve` 通过 YAML/flag 接收路径，`image:fetch` 只保证默认根目录下有一组校验过的文件。

### 本机验证（2026-12-15）

- `task image:fetch IMAGE_OFFLINE=1 IMAGE_SOURCE=library/.cache/models/sd-turbo`：命中已有文件，硬链接到 `.local/image/sd-turbo/model.gguf`，SHA-256 与清单一致，未联网。
- 再次 `task image:fetch IMAGE_OFFLINE=1`：报告 `cache hit (local layout)`。
- `task image:check`：`OK model.gguf diffusion 1.9 GiB`，退出码 0。
- 把布局复制到临时目录并把 `model.gguf` 截断到 1 KiB 后运行 `image:check`：`FAIL model.gguf diffusion size 1024, want 2023745376`，退出码非 0；真实文件未改动。
- `HF_ENDPOINT=https://hf-mirror.com` 下载 Qwen-Image VAE（仓库子目录、242 MiB）：镜像 308 转发到上游后客户端跟随而不再自环，落盘 blob 的 SHA-256 与清单一致，快照符号链接指向 `../../../blobs/<digest>`。
- `script/image` 的单元测试覆盖本地来源复用、损坏文件替换、离线缺文件、HF 缓存离线命中、`manifest.json` 缺失/过期和子目录路径；`hfcache` 新增子路径下载、离线命中与镜像转发重定向的测试。

## 原型实测

2026-12-15，Linux x86_64，Intel Xeon E5-2698 v4（ggml 选择了 `libggml-cpu-haswell.so`），16 线程，CGO_ENABLED=0。使用 sd.cpp `master-1247-bb5af6a` 官方 Linux CPU 包（zip SHA-256 `4324c505189a32cffefe0317af798e6f03a172d2ae577b7bf573b9c1bde2d690`）。权重为 [Green-Sky/SD-Turbo-GGUF](https://huggingface.co/Green-Sky/SD-Turbo-GGUF) 的 `sd_turbo-f16-q8_0.gguf`（2,023,745,376 字节，SHA-256 `d50be765…1580`）。本地 HF 缓存中原先没有生图模型，这次是下载后按摘要校验的。

| 项目 | 结果 |
|---|---|
| 512×512，1 步，CFG 1，euler_a，seed 42 | 22.9 秒，含首次组件加载；收到 2 个 sampling 事件（0/1、1/1）；输出为符合提示词的猫图 |
| 20 步生成，第 1 步后取消 | 4.2 秒后返回 `SD_STATUS_CANCELLED`（“DGL run cancelled”），错误同时匹配 `context.Canceled` |
| 取消后复用同一上下文 | 256×256 生成成功 |

纯生成耗时与加载耗时没有分开测量，进程内存峰值也未记录，两者在第二阶段的 bench 中补上。命令：

```sh
TINGLY_SD_LIB=<解压目录> TINGLY_SD_MODEL=<sd_turbo-f16-q8_0.gguf> TINGLY_SD_OUT=cat.png \
  CGO_ENABLED=0 go test -count=1 -v -run TestRealGenerate ./sdcpp
```

## 第二阶段实测：Manager 进程内接入（2026-12-15）

第二阶段先落地进程内部分：生图实例复用 Manager 的按需加载、空闲卸载、LRU、预热、热重载、副本与准入，不复制一套生命周期。原生 Go API（`Runtime.GenerateImage`、`Manager.GenerateImage`）、OpenAI 风格的开发端点与 YAML/JSON 配置同时可用。隔离帧、看门狗、安装器与 Qwen-Image GPU 验证仍按下表和路线图推进。

**模型描述与身份**

- `ModelConfig.Image *ImageModel` 与 `Path` 互斥。`ImageModel` 给出 `diffusion`（单文件 checkpoint 或 DiT）、`textEncoder`、`vision`、`vae`、`library`、设备键、`threads`、`flashAttention`、`extra` 和 `defaults`。
- 每个组件流式计算完整 SHA-256；组合摘要为 `sha256("diffusion:<d>\ntext:<d>\nvision:<d>\nvae:<d>")`。未给 ID 时派生 `image-<组合摘要前 12 位>`。热重载比较组合摘要与配置，冷启动前重新核对全部组件。`PinnedOnly` 只接受内置组合摘要清单（当前为空）。
- 组件头部解析是描述性的：GGUF 读取 `general.architecture`，safetensors 读取有界头部 JSON；无法解析不改变身份，也不代替原生加载校验。

**生命周期、预算与准入**

- 一个实例是一个 sd.cpp 上下文，默认 `Parallel=1`；等待队列默认 4、超时 10 秒，可用 `queue`/`queueTimeout` 覆盖。并发放给副本，不共享上下文。
- 估算 = 组件文件大小 + `workingSetMiBPerMegapixel`（默认 4096）× 最大准入像素数（`maxWidth×maxHeight`），因此账本和 `max_vram` 覆盖任何被接受的请求，而不是只覆盖默认尺寸。配置了共享设备账本且能确定设备名时，加载前按估算原子预留，卸载归还；估算同时作为 `max_vram`（显式配置优先）交给 sd.cpp。`ImageStatus` 报告 `estimated_mib` 与 `measured_mib`。
- sd.cpp 的组件在首次生成时才真正加载，因此“创建上下文”不能覆盖权重加载。本阶段在加载时记录 RSS 基线，在第一次成功生成返回后测量 `measured_mib`；失败或取消不更新它。预热探测（`eager_load`/`sd_ctx_set_model_options_for_generation`）在本阶段尚未绑定，下一节已补齐，加载失败仍可能推迟到首次请求。
- 请求在准入前校验：提示词非空，宽高 16 对齐且不超过模型上限，步数 1–1000，张数不超过上限；越界返回 `ErrPolicy`。取消由请求上下文触发 `sd_cancel_generation`，原生调用返回后才归还准入槽。

**指标与端点**

新增 `tingly_infer_image_requests_total{outcome}`、`image_images_total`、`image_steps_total`、`image_megapixels_total`、`image_queue_wait_seconds`、`image_load_wait_seconds`、`image_context_seconds`、`image_sampling_seconds`、`image_vae_seconds`、`image_step_seconds`、`image_duration_seconds`，以及 `image_estimated_bytes`、`image_measured_bytes`。标签仍只有 `model`/`replica`，提示词与种子不入标签。

- `Runtime.GenerateImage(ctx, ImageRequest) (ImageResult, error)`：提示词、反向提示词、尺寸、步数、CFG、flow shift、种子、采样器、调度器、张数与逐步进度回调。
- `Manager.GenerateImage(ctx, id, req)` 走同一批准入和租约；文本模型返回 `ErrUnsupported`，反之 `Chat` 也不会运行生图模型。
- 独立服务开放 `POST /v1/images/generations`，只接受 `response_format=b64_json`（`url` 与未知字段返回 400），返回 `{created, data:[{b64_json}], usage}`。`/v1/models` 同时列出文本与生图模型，`/healthz` 给出估算与实测。该端点仅供开发；TB 的原生 provider 直接调 `Manager.GenerateImage`，对外网关由 TB 负责。

**实测**

同上一节的 Linux x86_64 CPU 与资产。`TINGLY_SD_LIB=<解压目录> TINGLY_SD_MODEL=<sd_turbo-f16-q8_0.gguf>`，经 `NewManager` 而非直接调用绑定：

```sh
TINGLY_SD_LIB=… TINGLY_SD_MODEL=… TINGLY_SD_OUT=manager.png \
  CGO_ENABLED=0 go test -count=1 -v -run TestRealImageManager ./internal/runtime
```

| 项目 | 结果 |
|---|---|
| 256×256、1 步、CFG 1、euler_a、seed 42 | 成功出图；从首次请求到返回 13.9 秒，其中原生生成 6.34 秒（含首次组件加载），采样 1 步合计 1.01 秒 |
| 显存/内存估算 | 2198 MiB（权重 1930 + 256×256 工作区 268；测试把 `maxWidth/maxHeight` 设为 256，使预留与实测同尺寸）；首次成功生成后 RSS 实测增长 2020 MiB |
| 空闲卸载 | `KeepAlive=2s`，请求结束后实例回到 `registered`，`unloads=1`，原生上下文被释放 |
| 加载策略 | 启动时 `registered`，首个请求才加载；请求结束为 `idle` |

**本阶段未包含**

隔离子进程与 `ImageRequest`/`ImageReply` 帧、看门狗、崩溃重启、生图实例的自动选卡与实测校准、`script/sdcpp` 安装器、ggml SONAME 冲突检测、Edit/参考图、GPU Qwen-Image 验证。其中隔离、安装器、SONAME 检查、预热探测与图像编辑（见[后文](#图像编辑img2img-与局部重绘2026-12-15)）已在后续落地；自动选卡与 GPU Qwen-Image 验证仍按路线图推进。

## 第二阶段实测：隔离、安装器与预热（2026-12-15）

本节完成路线图中的隔离与安装行。生图模型现在可以配置 `isolation: worker`，sd.cpp 上下文与 ggml 只存在于子进程；同进程混载 llama.cpp 与 sd.cpp 会被 ggml 构建检查拒绝。

**隔离 worker**

- 协商、监管与重启复用 [故障隔离](isolation.md) 的 `internal/isolate`：子进程重新执行同一二进制，匿名管道加令牌，gob 帧多路复用。新增 `ImageRequest`/`ImageReply` 与 `EventImage` 进度。
- 宿主先做默认值与准入校验，再按上限预留整块显存预算；子进程只执行一次原生调用，卸载即关闭子进程。
- 生图 worker 默认 `HangTimeout=10m`，`LoadTimeout=10m`：最慢的采样步与 VAE 解码都可能超过文本默认的 2 分钟。进度只来自原生回调，不额外发心跳。
- 子进程加载前重新核对组件摘要与组合摘要；探测失败的错误帧带结构化 `ImageProbe`，宿主写入 `ManagedStatus.Probe`。

**安装器与 SONAME**

- `task sdcpp:fetch`（`script/sdcpp`，底层 `internal/sdcpppack`，公共 `setup` 同源）安装固定发行版 `master-1247-bb5af6a` 到 `lib/sdcpp/<version>/<target>/`，每个归档固定大小与 SHA-256，优先复用版本目录旁 `.archives/` 中校验通过的压缩包，先解压到同级临时目录再原子改名。`-check` 校验已安装目录；归档内是符号链接时按链接重建，不当成副本。
- 目前固定 Linux CPU/Vulkan、macOS arm64 与 Windows CPU/Vulkan。上游没有 Linux CUDA 与 Linux arm64 预编译包；Linux CUDA 需自行构建。
- `ggml` 在加载 llama.cpp 或 sd.cpp 前按 SHA-256 标识其目录下的 ggml 核心库。同一进程只允许同一份构建；不同构建或无法确认（静态链接）时加载失败，错误提示改用 `isolation: worker`。注册表是进程级的，隔离子进程各有一份。

**预热探测**

- 上下文以 `eager_load=true` 创建并调用 `sd_ctx_set_model_options_for_generation(..., SD_RESULT_IMAGE)`。探测校验模型家族与组件可读性，损坏文件在冷启动时报错（实测 6 毫秒失败），但不把权重读入内存。
- `preload` 的模型在探测后额外执行一次 1 步、默认尺寸的生成，把权重真正载入；代价在启动时支付，首个请求不再承担加载。非 preload 的模型仍在首个请求时加载。
- 探测（含预热）结果在 `ImageStatus.Probe`（state、耗时、错误、时间），随 `/healthz` 的 `models.<id>.runtime.image.probe` 暴露；失败时另见同一模型的 `probe` 与 `load_error` 字段。`MeasuredMiB` 取加载后观察到的最大的 RSS 增长（mmap 页面在生成时大量驻留）。RSS 在 Linux 读 `/proc/self/statm`，在 macOS 经 purego 调用 libSystem 的 `proc_pid_rusage`（`RUSAGE_INFO_V2` 的 `ri_resident_size`）读取；两者都不可用时 `measured_mib` 保持 0。

**实测**

同一台 Linux x86_64 CPU 与 SD-Turbo 资产。用安装器装入 `lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu`，经 `Manager` 的隔离子进程生成：

```sh
TINGLY_SD_LIB=lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu \
TINGLY_SD_MODEL=<sd_turbo-f16-q8_0.gguf> TINGLY_SD_OUT=isolated.png \
  CGO_ENABLED=0 go test -count=1 -v -run 'TestRealImageIsolated|TestRealImageManagerIsolated' ./internal/runtime
```

| 项目 | 结果 |
|---|---|
| 256×256、1 步、CFG 1、euler_a、seed 42，`isolation: worker` | 成功出图；原生生成 6.4 秒；预热探测 32 毫秒；子进程 RSS 增长 2098 MiB（宿主估算 2198 MiB） |
| 杀掉子进程后的下一个请求 | 监管者计 `crashes=1`、`restarts=1`；重启并重新加载后成功出图，从请求到返回 14.4 秒 |
| 进程内对照 | 生成 6.4 秒，测得 2097 MiB，与隔离模式一致 |
| 损坏组件 | 预热探测在加载阶段失败（6 毫秒，`cannot read model family`），没有拖延到首个请求 |
| 管理路径 | `Manager` 接受 `isolation: worker` 的生图模型；`Runtime.Worker` 为 ready，`Probe.State=ok`；`KeepAlive` 到期后关闭子进程并回到 `registered` |
| `preload` 预热 | 启动加载 21.1 秒（含组件摘要重算与 6.5 秒探测+预热生成），权重驻留 2096 MiB；首个请求 5.6 秒，不再包含加载 |
| 测试 | 假子进程覆盖崩溃重启、卡死看门狗、取消、探测失败与摘要变化；`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过 |

## 图像编辑：img2img 与局部重绘（2026-12-15）

本分支把 sd.cpp 的 init image、strength 与 mask 接入既有生图路径，Infer 由此覆盖编辑与局部重绘，而不只是文生图。生命周期、准入、取消、隔离与追踪复用同一套实现，显存估算不变。

### 上游参数与语义

固定版本 `master-1247-bb5af6a` 在 `src/api/options.cpp` 中登记了三个生成键；张量形状由 `image_view` 校验：

| 键 | 类型 | 说明 |
|---|---|---|
| `init_image` | tensor | U8 `[channels,width,height]`，channels 1..4。`image.dgl` 用 `fit_canvas` 把它缩放到请求的 `width×height`，再 VAE 编码为起点 |
| `strength` | float | 0..1，库默认 0.75。`slice_sigmas_by_strength` 只执行尾部这一段采样，值越小越接近原图 |
| `mask_image` | tensor | U8 `[1,width,height]`，经 `tensor::threshold(.5)` 二值化；白色区域重绘、黑色保留。需要 `init_image`，否则 `image_inpaint` 拒绝 |

`image_inpaint` 对非 inpaint 模型也成立：它把 mask 转成采样器的 `denoise_mask`，按像素混合，所以 SD-Turbo 这类普通模型也能做局部重绘，只是缺少 inpaint 专用模型的填充质量。mask 与 init image 都按输出尺寸缩放，不要求与输入同尺寸。

### 绑定与原生 API

- `sdcpp.Request` 增加 `InitImage []byte`、`Mask []byte`、`Strength float64`。`Context.Generate` 用 Go 标准库解码 PNG/JPEG：init image 转 3 通道 RGB，mask 转 1 通道灰度；再经 `sd_tensor_create` 与 `sd_opt_set_tensor` 设置。setter 成功后 option 持有张量，临时句柄立即 `sd_tensor_free`。
- init image 含 alpha 时按白底合成；mask 逐像素判断：alpha 小于 255 时取反 alpha（透明=重绘，OpenAI 约定），否则取亮度（白色=重绘）。逐像素规则避免一个抗锯齿像素翻转整张亮度 mask。
- `ImageRequest` 增加同名三个字段。`Count > 1` 与 init image 同时出现时返回 `ErrPolicy`（HTTP 400）；`Mask` 或 `Strength` 没有 init image 同样拒绝。
- 尺寸：两个都省略时按 init image 长宽比缩放到模型 `MaxWidth`/`MaxHeight` 内并向下对齐到 16 像素；只省略一边时，另一边按图像比例推出、限制在模型上限并 16 对齐。显式尺寸仍按 16 对齐与模型上限校验。这样默认 512×512 不会把任意长宽比拉伸，超过上限的照片自动缩小而不会以一个调用方从未提供的尺寸报错。
- `Strength` 为零时显式取 0.75，并写入追踪与隔离帧；非零必须在 (0,1]。
- 单个 init image 和单个 mask 各上限 16 MiB（`server.MaxImageInputBytes`），超限是 `ErrPolicy`，HTTP 为 413；multipart 请求体上限为两者之和加 1 MiB。
- 编码字节数不能约束解码后的内存，因此绑定在解码前先读头部：单边最多 8192 像素、总像素最多 16,777,216（约 4096×4096）。超限按 `ErrInvalidImage` 拒绝，避免几 KB 的伪造 PNG 头部让进程分配数 GB。
- 解码失败、非 PNG/JPEG、mask 缺 init image 都包装 `sdcpp.ErrInvalidImage`，运行层映射为 `ErrPolicy` 并返回 400；只有真正的加载或生成失败才是 500。
- 隔离子进程：`isolate.ImageRequest` 携带 `InitImage`、`Mask`、`Strength` 的原始编码字节，子进程解码后交给同一绑定。宿主在过帧前完成 16 MiB 校验，避免大帧进入管道。

### HTTP 开发端点

`POST /v1/images/edits` 采用 OpenAI 的 multipart 形状，复用同一 `ImageRun`：

- 字段：`image`（必填）、`mask`（可选）、`prompt`（必填）、`model`、`n`、`size`、`response_format`、`negative_prompt`、`steps`、`cfg_scale`、`flow_shift`、`seed`、`sampler`、`scheduler`、`strength`。
- `n` 只能为 1；`response_format` 只接受 `b64_json`；未知字段、重复字段、空文件、非法 multipart 都是 400；超过单图上限是 413。
- 返回与 `/v1/images/generations` 相同：`{created, data:[{b64_json, revised_prompt:null}], usage}`。`/v1/images/generations` 不变；TB 仍负责生产网关。

### 追踪、进度与取消

- `Sample` 增加 `init_image`、`inpaint`、`strength`（只含布尔与数字，不含图像字节）；`Manager.GenerateImage` 在路由前的记录与运行层规范化后的记录都会写入。
- 取消仍走 `sd_cancel_generation`；init image 的 VAE 编码发生在首个 `sampling` 事件之前，计入 `context_ms`。mask 的潜空间处理与逐步采样一样受取消约束。
- 阶段直方图与显存估算不变：估算仍为组件大小 + `workingSetMiBPerMegapixel × maxWidth×maxHeight`，编辑请求不额外预留。

### 实测与测试

2026-12-15，同一台 Linux x86_64 CPU、sd.cpp `master-1247-bb5af6a` 与 SD-Turbo Q8_0。256×256、2 步、CFG 1、euler_a、seed 42，经 `Manager` 在进程内运行：

```sh
TINGLY_SD_LIB=lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu \
TINGLY_SD_MODEL=<sd_turbo-f16-q8_0.gguf> TINGLY_SD_EDIT_DIR=library/outputs/add-image-to-image-editing \
  CGO_ENABLED=0 go test -count=1 -v -run TestRealImageManagerEdit ./internal/runtime
```

| 步骤 | 结果 |
|---|---|
| `01-txt2img` 基线 | 首次请求 14.5 秒（含加载），原生生成 7.13 秒 |
| `02-img2img`，strength 0.5、提示词改为红狐 | 8.75 秒；输出与基线不同，构图沿用原图 |
| `03-inpaint`，中心 64×64 白色 mask、strength 0.75、提示词红球 | 8.38 秒；中心区域被重绘，桌面与背景保留 |

三张 PNG 保存在 `library/outputs/add-image-to-image-editing/`。测试同时验证 PNG 尺寸、非纯色输出和 img2img 结果与基线不同。

- 假库测试覆盖编码后的 init/mask 映射为 `[3,W,H]`/`[1,W,H]` 张量、strength、句柄释放、缺 init 与坏图错误，以及解码前的尺寸/像素上限。
- 运行层测试覆盖尺寸派生（含超限缩放与单边比例）、count>1、mask/strength 无 init、16 MiB 上限、坏图映射到 `ErrPolicy`，以及参数到达引擎。
- 隔离测试由假子进程确认 init/mask/strength 跨越 worker 帧；追踪测试确认 `init_image`/`inpaint`/`strength` 进入 `Sample` 且 ring 不含图像字节。
- HTTP 测试覆盖 multipart 成功、`n`/strength/response_format/未知字段/缺 image/重复字段/非 multipart 拒绝与 16 MiB 上限。
- `CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过。

**本阶段未包含**：Qwen-Image-Edit 的 `ref_images` 多参考图（需要视觉编码器与 GPU 验证）、mask 的羽化/膨胀控制、inpaint 专用模型的画质对比。这些留给 GPU 阶段。

## 分阶段计划

| 阶段 | 内容 | 验收 | 硬件 |
|---|---|---|---|
| 1 设计与原型 | 上游事实、引擎决策、管理层设计；sdcpp 绑定与假库测试；CPU 生成一张图 | `CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过；SD-Turbo 实测成功 | 无 |
| 1.5 模型供给（本次） | 固定清单与本地布局；`script/image` 与 `task image:fetch`/`image:check`/`image:list`；复用 `hfcache`（HF 缓存优先、镜像站、token、续传、离线）；SD-Turbo 为默认，Qwen-Image/Edit 需显式选择 | 离线复用并校验 SD-Turbo 摘要；`image:check` 拒绝截断副本；`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过 | 无 |
| 2a 管理层集成（进程内） | ImageModel 多文件描述与组合摘要；Manager 加载、卸载、LRU、预热与热重载；显存估算与 `max_vram`；准入与取消；指标；`GenerateImage` 原生 API；`/v1/images/generations`；YAML/JSON `image` 配置 | 假引擎覆盖加载失败、取消、排队、预算拒绝与淘汰；SD-Turbo 经 Manager 在 CPU 上端到端出图并证明空闲卸载；HTTP 字段与错误测试；`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过 | 无（CPU） |
| 2b 隔离与安装（本次） | 生图隔离子进程、`ImageRequest`/`ImageReply` 帧与看门狗、崩溃重启；`script/sdcpp` 安装器（固定版本与摘要、保留符号链接）；SONAME 冲突检测；预热探测 | 假子进程覆盖崩溃重启、卡死与取消；真实 SD-Turbo 经 worker 出图，杀掉子进程后下一请求成功（crashes=1 restarts=1）；安装器离线复用并在干净目录可复现；探测在损坏组件上加载期失败 | 无（CPU） |
| 2c 图像编辑（本次） | img2img 与局部重绘：`InitImage`/`Strength`/`Mask` 的绑定、准入与隔离帧；尺寸从 init image 派生；单图 16 MiB 上限；`/v1/images/edits` multipart；追踪字段 | 假库/运行层/隔离/HTTP 测试覆盖参数、上限与错误；真实 SD-Turbo 256×256 基线、strength 0.5 的 img2img 与一次 mask 重绘，记录耗时并保存 PNG；`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过，见[图像编辑](#图像编辑img2img-与局部重绘2026-12-15) | 无（CPU） |
| 3 Qwen-Image GPU 验证 | Qwen-Image Q4_K_M 与 Q8_0（+ Qwen2.5-VL-7B Q8_0、VAE）在 CUDA 上加载生成，记录各阶段显存峰值并校准估算；`max_vram` 分段与编码器放 CPU 的取舍；Edit-2509 参考图；Vulkan 与 Metal 抽查 | 1024×1024、20 步出图正常；显存实测与估算差异写入 HISTORY；取消与崩溃恢复在 GPU 上成立 | 至少一张 24 GB NVIDIA 卡（Q4_K_M 全驻留），Q8_0 全驻留需 40/48 GB；主机内存 ≥ 64 GB；Linux CUDA 需自建 sd.cpp 共享库。Metal 需 32 GB 以上统一内存的 Apple Silicon |

## 未验证与风险

- 显存表是估算值，需要第三阶段实测。本机 256×256 SD-Turbo 的估算比 RSS 增长高约 4%–5%（2198 对约 2097–2110 MiB）。
- 显存使用 mmap，页面在首次生成时才大量驻留，因此 `MeasuredMiB` 是加载后观察到的最大的 RSS 增长，而不是加载完成瞬间的值。
- 生图实例默认仍是进程内。同一进程同时加载 llama.cpp 与 sd.cpp 会被 ggml 构建检查拒绝（错误提示改用 `isolation: worker`），但仅部署生图或仅部署文本的进程不受影响。是否把默认改为隔离留给后续配置决策。真实测试同理：同一测试进程同时设置 `YZMA_LIB` 与 `TINGLY_SD_LIB` 时，进程内用例会撞上该检查；隔离用例不受影响，因为 sd.cpp 在子进程。按引擎分别运行即可。
- `sd_cancel_generation` 的线程安全性头文件未写明，本机原型的跨 goroutine 调用正常。
- Windows 的 LoadLibraryEx 路径已交叉编译通过 vet，未在 Windows 真机运行。macOS 的 dylib 与 Metal 未运行。安装器的符号链接重建在 Windows 需要相应权限；上游 Windows 包不含符号链接。
