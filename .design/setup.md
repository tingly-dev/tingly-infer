# 首次运行：资源脚手架、setup 与 doctor

分发后的二进制用户没有源码树、`task` 或 Go 工具链。`tingly-infer setup` 把“装运行时、拉一个模型、写服务配置”合并成一次可重复执行的命令；`tingly-infer doctor` 用一次离线检查回答“现在能不能跑、缺什么、怎么补”。

嵌入式宿主（Tingly Box）以前只能调用 CLI 或重复脚本下载逻辑。公共包 [`setup`](../setup/doc.go) 把这些资源操作抽成可编程 API：同一份模型目录、Hugging Face 缓存和固定版本运行库，既服务 CLI、脚本，也供 TB 在进程内调用；不新增 HTTP 路由，也不引入已推迟的后端/引擎契约包。

## 模型目录

`catalog/models.yaml` 是随二进制嵌入的短名到模型文件的映射，公共包 `catalog` 负责解析与校验。每个条目固定仓库提交、文件路径、字节数和 SHA-256，并标注许可证、硬件类别（`cpu`、`embedding`、`vision`、`audio`、`image`、`speech`、`mlx`；`gpu` 预留给需要独显的条目）以及 `min_ram_gib`/`recommended_ram_gib` 主机内存指引（默认上下文的权重、KV、工作区与系统余量，见[模型目录与内存指引](models.md#本地模型目录与内存指引)）。默认条目是 `qwen2.5-0.5b`；3–4B Q4_K_M 条目面向 16 GB 机器，`qwen3-8b` 面向 32 GB 机器。

校验拒绝会移动的引用：`revision` 必须是完整的 40 位小写提交，`sha256` 必须是 64 位小写十六进制，名字必须唯一且只能是小写字母、数字、`.`、`_`、`-`，RAM 指引必须为正且推荐值不低于最低值。`go test ./catalog` 固定这些规则，也拒绝重复名字、未知硬件类别、未知字段和会逃出模型目录的 `dest`。

`mlx` 条目是 Hugging Face safetensors 目录（`mlx-qwen2.5-0.5b`、`mlx-qwen3-0.6b`、`mlx-smollm2-135m`），由 Go MLX 图在 macOS arm64 上服务。每个文件单独固定：`config` 角色的 `config.json`、`weights` 角色的 `model*.safetensors`、`tokenizer` 角色的 `tokenizer.json` 与 `tokenizer_config.json`；`dest` 必须等于仓库文件名，所有文件必须来自同一提交，`config`/`tokenizer` 角色只允许出现在 `mlx` 条目。固定的提交与 `script/mlxexport/refs` 中 mlxgo 对齐参考相同（`go test ./catalog` 检查）。非 LFS 小文件在 HF 文件树里只有 git blob id，SHA-256 按文件内容计算；本次从共享 HF 缓存中先按 git blob id 校验内容再求 SHA-256，并与文件树的大小核对。

刷新条目的方法写在 `models.yaml` 顶部：从 Hugging Face API 读取仓库提交和文件树的 LFS 大小与 oid，更新后运行 `go test ./catalog`。不要把 `revision` 指向 `main`。

## 运行时解析与目录布局

`setup.PlanRuntime` 按目标平台解析固定版本的原生运行库。`Host.Profile` 取 `cpu`、`metal`、`amd` 或 `cuda`，空值见下文“GPU Profile 探测”；`llama`/`whisper`/`sdcpp` 使用 `GOOS-GOARCH-Profile` 三元组，MLX 使用 `darwin-arm64`。没有固定构建的平台返回 `Supported=false` 与原因，并写入 `ModelPlan.Warnings`，不阻断模型文件安装。

| 运行时 | 固定版本 | 平台目标 | 布局（相对 `Options.LibDir`） | 说明 |
|---|---|---|---|---|
| `llama` | llama.cpp `b13865` | linux/windows amd64/arm64 × cpu/amd/cuda；darwin arm64 × cpu/metal | `<version>/<target>` | 主库 `libllama.so` / `libllama.dylib` / `llama.dll`；上游已停发 darwin-amd64 |
| `whisper` | whisper.cpp `b5907` | linux amd64/arm64 cpu；windows amd64 cpu | `whisper/<version>/<target>` | macOS 只有静态 XCFramework，需按 `whisperpack.DarwinMessage` 自建 |
| `sdcpp` | stable-diffusion.cpp `master-1247-bb5af6a` | linux amd64 cpu/amd；darwin arm64 cpu/metal；windows amd64 cpu/amd | `sdcpp/<version>/<target>` | 主库 `libstable-diffusion` 系列 |
| `mlx` | MLX `0.33.0` / mlx-c `3a68346` + 0.33.0 补丁 | darwin arm64（macOS 15+） | `mlx/<version>/darwin-arm64` | `libmlx.dylib`、`mlx.metallib` 来自固定 wheel；`libmlxc.dylib` 从固定提交构建或由调用方提供 |

模型硬件类别到运行时的映射：`speech` → `whisper`，`image` → `sdcpp`，`mlx` → `mlx`，其余 → `llama`。`RuntimePlan.Required` 标记模型不能缺少的运行时：每个模型的运行时都是必需的（2026-12-27 起没有纯 Go 回退，`cpu`/`embedding` 的 `llama` 也不例外）：`Doctor` 把缺失、过期记为错误，`Result.ModelConfig` 在缺少 `llama` 时对所有 GGUF 模型报错，损坏的安装始终报错。`mlx` 条目在 darwin/arm64 以外的主机上，`Plan` 把 MLX 运行时标为不受支持并写入警告，`Ensure` 仍会安装模型文件，但 `Result.ModelConfig` 报错（缺 MLX 运行时）。不带目录条目时仍可用 `PlanRuntime(RuntimeMLX, host)` 与 `EnsureRuntime` 单独安装运行时。

安装目录布局沿用现有约定：模型在 `<Dir>/models/<短名>/<dest>`；运行库在 `<LibDir>/...`，默认 `LibDir = <Dir>/lib`。各运行库的归档缓存在其版本目录旁的 `.archives/`，安装成功后写入 `.sha256.json` 收据（MLX 另有 `install.json` 记录 MLX 版本与 mlx-c 来源）。脚本 `task llama:fetch`、`task whisper:fetch`、`task sdcpp:fetch`、`task mlx:fetch` 从仓库根运行（`Dir="."`）时得到的仍是 `lib/<kind>/<version>/<target>` 树。

## 公共 setup API

[`setup`](../setup/doc.go) 是资源脚手架门面；导出签名只使用标准库、`catalog`、根包 `infer` 与 `setup` 自己的类型，不暴露 `internal/...` 类型。

```go
type Host struct {
	GOOS, GOARCH, Profile string // Profile "" = detect; "cpu" forces CPU
	ProfileDetected       bool
	TotalRAM, AvailableRAM uint64
	RAMKnown              bool
	Devices               []infer.Device // pre-install probe, or RuntimeDevices
}
type ModelPlan struct { /* … */ RAM catalog.RAMFit; Device DeviceFit; Fit Fit; /* … */ }
type DeviceFit struct {
	Level infer.FitLevel; Placement infer.Placement; Devices []infer.Device
	NeedMiB, OfferMiB uint64; Estimated bool; Reason string
}
type Fit struct { Level infer.FitLevel; Verdict FitVerdict; Summary string } // ok, slow, tight, insufficient, unknown

func DetectHost() Host
func RuntimeDevices(lib string) ([]infer.Device, error)
func (r *Result) DeviceFit(host Host) (DeviceFit, error)
func Plan(ctx context.Context, modelName string, host Host) (*ModelPlan, error)
func PlanFromCatalog(ctx context.Context, cat *catalog.Catalog, modelName string, host Host) (*ModelPlan, error)
func PlanRuntime(kind Runtime, host Host) (RuntimePlan, error)

func Ensure(ctx context.Context, plan *ModelPlan, opts Options) (*Result, error)
func EnsureRuntime(ctx context.Context, rt RuntimePlan, opts Options) (RuntimeResult, error)
func Doctor(ctx context.Context, plan *ModelPlan, opts Options) (*Report, error)
func CheckRuntime(rt RuntimePlan, opts Options) RuntimeStatus
func Remove(ctx context.Context, plan *ModelPlan, opts Options) ([]string, error)
func DefaultDir() (string, error)

func (r *Result) ModelConfig(id string) (infer.ModelConfig, error)
func (r *Result) Runtime(kind Runtime) (RuntimeResult, bool)
func (r *Result) RuntimeDir(kind Runtime) string
```

- **GPU Profile 探测**：`Host.Profile` 为空表示探测，显式值是手动覆盖（`cpu` 强制只用 CPU）。只探测运行中的平台，且不加载任何原生库（系统探测方案 (b)，见[多设备 §10](multi-gpu.md#10-开放问题)已关闭的原问题 7）：Linux/Windows 上 `nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,memory.free`（3 秒超时）成功即为 `cuda` 并给出逐卡显存与 PCI 总线号；Linux 只有 NVIDIA 驱动（`/proc/driver/nvidia/version`）或 Windows 只有 `nvcuda.dll` 时为 `cuda` 但显存未知；Linux amdgpu sysfs 中厂商 `0x1002` 且独立显存 ≥ 2 GiB 的卡选 `amd`（Vulkan 构建），读取 `mem_info_vram_total/used`；Apple Silicon 选 `metal`，设备按 Metal 推荐工作集（llama.cpp 报告的 MTL0 显存）估算：≤ 36 GB 约统一内存的 2/3（32 GB → 21.3 GiB），更大时 3/4 **[推断，macOS 缺省]**。探测到的 Profile 只有在存在固定 llama.cpp 运行库时才采用，否则回到 `cpu`。为其他平台规划时空 Profile 为 `cpu`，darwin/arm64 为 `metal`。whisper.cpp 与 stable-diffusion.cpp 没有对应 GPU 构建时回退到同平台的 CPU 构建，GPU 主机上语音与生图仍可安装。预探测的设备名（`CUDA0`、`Vulkan0`、`MTL0`）只是标签，运行库编号可能不同；ID 使用 PCI 总线号（`CUDA/0000:01:00.0`）。
- **设备适配**：`ModelPlan.Device` 用与 Manager 相同的规划器（[internal/placement](../internal/placement/placement.go)）在 `Host.Devices` 上给出档位与推荐放置（设备、比例、GPU 层数），顺序为单卡 → 同后端多卡 → 部分卸载 → CPU。安装前没有 GGUF 头，需求取权重文件大小、投影整份、KV 按权重 1/8（64 MiB–1 GiB）的余量、一份 256 MiB 工作区，`Estimated` 为真；层数未知时部分卸载给出 `Fraction`、`OffloadLayers` 为 0。MLX 与生图只允许单设备、不部分卸载，放不下时为 CPU；语音恒为 CPU。安装后 `Result.DeviceFit` 读 GGUF 头按默认窗口精确计算（与 `plan` 命令、Manager 同一组函数），可配合 `RuntimeDevices`（进程内加载已安装的 llama.cpp 枚举，得到准确引擎名与空闲量）使用。最终放置仍在加载时决定。
- **合并判定**：`ModelPlan.Fit` 把 RAM 与显存合成一个结论供模型卡显示：`device`/`multi-device` → `ok`（RAM 不足时 `tight`，权重加载时经主机内存）；`offload` → `slow`（RAM 不足时 `insufficient`）；`cpu` → 按 RAM 判定，GPU 主机上的 `ok` 降为 `slow`；`insufficient` → `insufficient`；显存未知时沿用 RAM 判定。部分卸载门槛（开放问题 10）暂不设，任何至少一层可卸载的情况都算 `offload`。
- `Plan`/`PlanFromCatalog` 无网络、无文件写入：返回固定的 `FilePlan`（角色、相对 `Dir` 的路径、仓库/提交/路径/大小/SHA-256）、`RuntimePlan`（版本、目标、相对 `LibDir` 目录、资产清单、是否受支持及原因、是否必需）、`RAM` 判定与警告；不受支持时警告同时带上 `Note`（如 macOS whisper 的自建指引）。零值 `Host` 探测当前机器（含内存与 GPU）。主机内存在 Linux 上读 `/proc/meminfo`；在 macOS 上与内存压力探针共用 `memory.ReadDarwin`（sysctl `hw.memsize` 与 free+inactive+speculative 页，页计数缺失时回退到 `vm_stat`），读不到时只报总量，`AvailableRAM` 为 0，表示未知（2026-12-28 之前 macOS 一直走这条路，Mac 上的 RAM 判定因此只看总量）。Apple GPU 没有 PCI 总线号，设备 ID 用名字派生的 `local/host/mtl0`，与运行期的 `local/ggml/mtl0` 回退一致；显式 `Host` 便于测试与跨平台规划。
- `Ensure` 幂等：已存在且摘要匹配的文件/运行库直接复用并发 `present` 事件，不联网；缺失文件经 `modelfetch`/`hfcache` 按 HF 缓存布局下载，已有摘要不符的文件报 `ErrDigestMismatch` 并拒绝覆盖；不完整下载通过 Range 续传；运行库使用暂存目录与收据，损坏副本先轮转再重装（`Options.NoRepair` 可关闭修复）。`Context` 取消会中止下载/解压并保留可续传部分；同一运行库目标与同一归档分别以锁文件串行化，并发安装只会执行一次，跳过项的结果目录留空。
- `Options` 包含 `Dir`、`LibDir`、`CacheDir`、`Endpoint`、`Offline`、`Concurrency`、`NoRepair`、`SkipRuntimes`、`HTTPClient`、`MLX{MlxC,Venv}` 与 `Progress func(Event)`。`Offline` 对模型文件与运行库归档同时禁止网络，只使用已校验的本地缓存，缺失时返回包装 `ErrOffline` 的错误。图片/动画进度使用 `hfcache.Options.OnBytes` 的字节回调，事件在回调侧串行化。
- `Doctor` 离线核对模型文件 SHA-256 与运行库收据，状态为 `present`、`missing`、`mismatch`、`invalid`、`outdated`（存在旧版本目录但缺少固定版本）或 `unsupported`；模型文件缺失/不符/损坏、必需运行库缺失/过期/损坏以及任何损坏的运行库安装进入 `Errors`；`mlx` 条目的文件全部校验通过后，`Doctor` 还离线解析该目录（`model.ResolveMLX` 推导计划、分词器与模板，`mlxgo.CheckPlan` 确认 Go 图实现了该家族），不能服务的目录进入 `Errors`；CPU/嵌入模型缺失或过期的 llama 与不支持的平台进入 `Warnings`，RAM 判定同 CLI 分级。`CheckRuntime` 是同一逻辑的单运行库版本，供脚本 `-check` 使用。
- `Remove` 只删除 `Plan` 声明的模型文件（含已空的模型目录），删除前检查路径不会逃出 `Dir`；运行库目录被同一 `LibDir` 下所有模型共享，默认保留，只有 `Options.RemoveRuntimes` 显式开启时才一并删除。它不碰 HF 缓存，也不删除模型目录中的非受管文件。
- `Result.ModelConfig` 把安装结果映射为 `infer.ModelConfig`：文本/嵌入/多模态填 `Path`、`CPUOptions.Library` 与 `MMProj`，并按已安装 llama 运行库的 Profile 请求 GPU 卸载：`cuda`/`amd` 为 `OffloadLayers: -1`（交给 Manager 自动放置，含部分卸载与 CPU 降级），`metal` 为 `infer.AutoMetal`，`cpu` 为 0；调用方可改回 0 强制 CPU；没有 llama 运行时的模型 `ModelConfig` 报错（不再回退 GoInfer）；MLX 填 `Path`=模型目录（`Result.Dir`）与 `CPUOptions{Backend: infer.BackendMLX, Library: <MLX 运行时目录>}`；语音填 `Speech.Path`/`Library`；图像填 `Image.Diffusion`/`Library` 及文本编码器/VAE/视觉组件。生命周期（`Preload`、`KeepAlive`、副本）仍由调用方设置。

考虑过的方案：(a) 让 TB 调用 CLI 或脚本——跨进程、进度与取消难传，且脚本在二进制分发中不存在；(b) 只公开 `hfcache`/`catalog` 并让 TB 自己拼装——重复摘要校验、覆盖策略与运行库布局，容易分叉；(c) 放入已推迟的后端/引擎契约包——该包仍待用户决定，不在本任务创建。因此选择独立 `setup` 包，内部调用既有 `hfcache`、`modelfetch` 与运行库 pack。

安装器只有一份实现：归档下载（Range 续传、超时/取消、进度、大小与 SHA-256 校验）和暂存/收据/修复轮转在 `internal/installpack`；`internal/llamapack`、`internal/whisperpack`、`internal/sdcpppack`、`internal/mlxpack` 各自持有固定清单与解包/构建规则；`setup` 只编排计划、事件与结果。`script/llama`、`script/whisper`、`script/sdcpp`、`script/mlx` 改为 `setup` 的薄适配（保留 `-verify-manifest`/`-package` 等开发开关）；`cmd/tingly-infer setup` 也改为调用 `setup`，不再直接持有安装/下载逻辑。

## setup

```sh
tingly-infer setup                         # 默认 qwen2.5-0.5b，目录 ~/.tingly-infer
tingly-infer setup --model smollm2-135m --dir /opt/infer --yes
HF_ENDPOINT=https://hf-mirror.com tingly-infer setup --model qwen3-0.6b
tingly-infer setup --offline --model qwen2.5-0.5b   # 只用本地缓存（模型与运行库归档）
tingly-infer setup --no-lib --json                  # 不装原生运行库，输出机器可读报告
tingly-infer setup --model qwen3-4b --dry-run       # 只看模型、文件与 RAM 指引，不下载不写盘
tingly-infer setup --profile auto --dry-run         # 探测 GPU Profile，打印 gpu 行（设备、PCI ID、空闲量与合并判定）
```

步骤固定为：用 `setup.PlanFromCatalog` 生成计划；用 `setup.Ensure` 安装或校验条目所需的原生运行库（llama.cpp、whisper.cpp 或 stable-diffusion.cpp）；经 HF 缓存把模型拉到 `<dir>/models/<短名>/`；写 `<dir>/service.yaml`；在本机运行 `plan`；打印可复制的 `serve` 与 `curl` 命令。

- 安装目录来自 `--dir`、`TINGLY_INFER_DIR` 或 `~/.tingly-infer`。`service.yaml` 里的模型路径相对配置文件，运行时库写绝对路径，因此可以在任意工作目录启动。
- `--endpoint` 只影响本次下载；不写进配置。下载失败的错误会点名 `HF_ENDPOINT`、`HF_HUB_CACHE` 和 `--offline` 三个补救方向。
- 已有且摘要一致的文件视为“present”，不会重新下载；摘要不一致时报错并要求先移走文件，绝不覆盖。第二次运行只做校验，不联网。
- 已有且内容相同的 `service.yaml` 保留；内容不同则报错，避免覆盖手工修改。`--no-config` 只拉模型和运行库，不写也不比较 `service.yaml`、不运行 `plan`，用于在同一目录追加模型（`task live:fetch` 依赖它）。
- 图像条目安装 stable-diffusion.cpp 运行时（支持矩阵见上表）并把绝对库目录写进 `image.library`；平台不受支持时警告并省略该字段。语音条目安装 whisper.cpp 运行时，不写 `service.yaml`、不运行 `plan`，打印带 `TINGLY_INFER_DIR` 与 `WHISPER_LIB` 的 `task whisper:transcribe` 命令；`--no-lib` 时打印警告。
- `mlx` 条目（darwin/arm64）安装 MLX 运行时与模型目录，但不写 `service.yaml`：服务配置还没有选择 mlx 后端的字段，写出的配置会把 GGUF 路径指向 safetensors 文件。命令打印警告，说明 MLX 经 Go API（`setup.Ensure` → `Result.ModelConfig` → `infer.NewManager`）服务。
- `--profile` 默认取构建时的 Profile（Taskfile 的 `PROFILE`，普通构建为 `cpu`），`auto` 交给 `setup` 探测。GPU Profile 时头部多一行 `gpu`，JSON 多一个 `device` 对象（profile、detected、devices、level、placement、verdict、summary）；装了 GPU llama 运行库时 `service.yaml` 的 `runtime` 写入与 `Result.ModelConfig` 相同的 `offloadLayers`（cuda/amd `-1`，metal `-2`）。
- `--json` 输出稳定报告（`ok`、`dry_run`、`model`、`ram`、`runtime`、`files`、`config`、`commands`、`plan`、`warnings`，GPU 时另有 `device`）。交互确认只在标准输入是终端且没有 `--yes` 时出现。
- 头部 `memory` 行比较主机内存与目录指引（“needs about N GiB RAM (M GiB recommended); you have X total, Y available”）；低于最低或推荐值时记入警告。`--dry-run` 不安装运行时、不下载、不建目录、不写配置，用 `setup.CheckRuntime` 判断运行库是否已存在，只报告将执行的动作和 RAM 指引。

## 分发入口

`install.sh` 装完只打印下一步：`tingly-infer setup --yes`、`tingly-infer doctor`，以及无网络时的 `bundle export`／`bundle import`。安装器不再给出手写的 `-lib/-model` 示例，避免和目录里的默认条目分叉。

`cpu` 镜像在构建期执行 `tingly-infer setup --yes --model smollm2-135m --dir /data`：运行库、权重和 `/data/service.yaml` 都由同一条目录路径产生，镜像里不再保留单独的 pull 配置。`DEMO_MODEL` 构建参数可以换目录条目。

## doctor

```sh
tingly-infer doctor
tingly-infer doctor --dir /opt/infer --json
tingly-infer doctor --config /etc/tingly/inference.yaml
```

一次检查：二进制与 `GOOS/GOARCH/profile`；llama.cpp 绑定版本（用 `llama.Check` 校验运行期 `llama_version()` 与绑定期望的 `1.3.0-dev` 一致，并核对绑定头版本 `b13865` 与安装清单 pin 相同）；模型文件是否存在且摘要匹配；服务配置能否解析；端口是否可用；空闲磁盘和主机内存是否覆盖权重、KV 与工作区；配置模型匹配目录条目时按 `min_ram_gib`/`recommended_ram_gib` 输出 `ram` 检查；以及显卡情况（没有 GPU 时明确写“未检测到 GPU”）。`plan` 在匹配目录条目时同样输出 `memory:` 行。

分级：配置解析失败、模型缺失、摘要不符、运行时版本不匹配、内存不够总容量、磁盘不够是错误；端口被占用、可用内存偏紧、缺少 llama.cpp、模型类别通常需要 GPU 是警告；信息项不改变退出码。只有错误返回非零，警告以 `ok with warnings` 结束。

没有配置、没有网络也能运行：缺少 `service.yaml` 只给警告，仍检查目录、运行时、端口、磁盘、内存和 GPU。所有需要联网的动作都不在 `doctor` 里；它只读本地文件和已安装的库。`setup.Doctor` 提供同一类离线状态（文件摘要、运行库收据与过期运行库），供 TB 的模型管理界面直接调用。

## TB 接入

TB 的本地 provider 配置只需要保存目录短名（如 `qwen2.5-0.5b`）与可选目录；其余由 Infer 推导：

```go
plan, err := setup.Plan(ctx, catalogName, setup.Host{Profile: profile})
if err != nil {
	return err
}
res, err := setup.Ensure(ctx, plan, setup.Options{
	Dir:      tbModelDir,
	Endpoint: mirrorEndpoint, // 空值沿用 HF_ENDPOINT
	Progress: func(ev setup.Event) { tbProgress(ev) },
})
if err != nil {
	if errors.Is(err, setup.ErrOffline) { /* 提示缓存/镜像 */ }
	return err
}
cfg, err := res.ModelConfig("local-chat")
if err != nil {
	return err
}
cfg.Preload = true
m, err := infer.NewManager([]infer.ModelConfig{cfg}, 1)
```

TB 侧需要做的改动（本仓库不改 tingly-box）：

1. 本地 provider 配置从“绝对 GGUF 路径 + lib 目录”改为（或新增）目录短名、`Profile`（空=自动探测，或 cpu/metal/amd/cuda 手动覆盖）与可选缓存/镜像设置；启动本地模型前用 `setup.Plan`/`Ensure` 准备资源。空 Profile 现在真正探测：CUDA 主机会下载约 800 MB 的 CUDA 运行库（含 cudart），需要在安装对话框里说明；不想要时传 `cpu`。
2. 把 `Event` 映射到下载/安装进度界面（`Stage` + `Action` + `Done`/`Total`）；用户取消时取消传给 `Ensure` 的 `context`，下次重试会续传。
3. 把 `ErrOffline`、`ErrDigestMismatch`、`ErrSizeMismatch` 映射为可操作提示（切换镜像、检查缓存、移走被篡改文件），不要自动覆盖已有文件。
4. 用 `Result.ModelConfig("local-chat")` 构造 `infer.ModelConfig`，保留 TB 自己的生命周期策略（`Preload`、`KeepAlive`、副本、隔离设置）；设备/后端切换时用新的 `Host.Profile` 重新 `Plan` 与 `Ensure`。
5. 模型管理界面用 `setup.Doctor`/`Report` 显示“已安装/缺失/过期/损坏/不支持”，用 `Remove` 提供卸载；HF 缓存清理仍交给 `huggingface-cli` 或 TB 自己的缓存策略。
6. 删除对 `script/llama`、`script/whisper`、`script/sdcpp` 等脚本的 shell 调用；失败路径保留 `setup` 返回的错误链。
7. 模型卡只显示 `plan.Fit.Verdict`（`ok` 可运行、`slow` 较慢、`tight` 内存紧张、`insufficient` 内存不足、`unknown`）与 `plan.Fit.Summary`；安装对话框在 `plan.Device.Level` 为 `multi-device`/`offload` 时加一行说明（“将使用 2 张显卡”“部分在 CPU 上运行”）。`Placement` 的比例与层数不进 UI。
8. 不要再自己设置 `OffloadLayers`/`Devices`：`ModelConfig` 已按运行库请求 GPU；Manager 在加载时放置。

### MLX（tingly-infer-mlx）

TB 内置的 `tingly-infer-mlx` provider 走同一流程，只换目录短名；`Result.ModelConfig` 返回 mlx 后端配置，Manager 照常服务 Chat、流式与工具调用：

```go
plan, err := setup.Plan(ctx, "mlx-qwen2.5-0.5b", setup.Host{}) // 或 mlx-qwen3-0.6b、mlx-smollm2-135m
res, err := setup.Ensure(ctx, plan, setup.Options{Dir: tbModelDir, Progress: tbProgress})
cfg, err := res.ModelConfig("tingly-infer-mlx")
// cfg.Path = <Dir>/models/mlx-qwen2.5-0.5b
// cfg.Options = infer.CPUOptions{Backend: infer.BackendMLX, Library: <Dir>/lib/mlx/0.33.0/darwin-arm64}
m, err := infer.NewManager([]infer.ModelConfig{cfg}, 1)
res2, err := m.Chat(ctx, "tingly-infer-mlx", msgs, opts, emit)
```

- 只在 darwin/arm64 上可用：其他平台 `Plan` 给出运行时不受支持的警告，`ModelConfig` 报错；手工构造的 mlx 配置在 `NewManager`/`ValidateModel`/`Open` 处返回包装 `infer.ErrUnsupported` 的错误。TB 应在非 Apple Silicon 主机上隐藏或禁用该 provider。
- 每个实例只持有一个 KV：要求 `Parallel=1`、`Sessions=0`、`PrefixSlots=0`、不批处理；并发用 `Replicas`（每个副本各加载一份权重）。`CPUOptions.MLXDevice` 取 `gpu`（默认，Metal）或 `cpu`。
- MLX 运行时安装时 `libmlxc.dylib` 从固定 mlx-c 提交构建（需要 Xcode 命令行工具与 cmake），或通过 `Options.MLX.MlxC` 指定预构建文件。

## 真实模型测试（live tests）

live 测试默认使用 `setup` 的结果，不需要任何环境变量（2026-12-28 决策：用户要求“都用默认 hf cache，不要特殊指定”）。`internal/testassets` 按下列顺序解析每个资源，绝不下载：

1. 历来的环境变量（`TINGLY_QWEN`、`YZMA_LIB`、`MLX_GO_MODELS` 等），设置即优先；
2. 模型：目录条目的固定文件，先查 `<TINGLY_INFER_DIR|~/.tingly-infer>/models/<短名>/<dest>`，再按固定 revision 离线查默认 HF 缓存（`HF_HUB_CACHE`、`HF_HOME/hub`、`XDG_CACHE_HOME/huggingface/hub`、`~/.cache/huggingface/hub`），字节数须与目录一致；运行库：仓库 `lib/`（`task llama:fetch` 等），再查 `~/.tingly-infer/lib`（`setup`），按主机 Profile 顺序（Apple Silicon 为 metal、cpu；其余为 cpu、cuda、amd、vulkan），llama.cpp 目录还要通过 `llamapack.Verify`；
3. 都没有时 `testassets.Skip` 跳过，并为消息中每个缺失变量给出目录名与 `tingly-infer setup --model <名>` 命令。

| 变量 | 默认来源 |
|---|---|
| `TINGLY_QWEN`、`TINGLY_MODEL`、`LLAMART_MODEL` | `qwen2.5-0.5b` |
| `TINGLY_QWEN3` | `qwen3-0.6b` |
| `TINGLY_SMOL` | `smollm2-135m` |
| `TINGLY_EMBED` | `bge-small` |
| `TINGLY_VLM` / `TINGLY_MMPROJ` | `smolvlm-256m` 权重 / projector |
| `TINGLY_AUDIO` / `TINGLY_AUDIO_MMPROJ` | `lfm2-audio` 权重 / projector |
| `TINGLY_SD_MODEL` | `sd-turbo` |
| `WHISPER_MODEL` | `whisper-small` |
| `TINGLY_GGUF_FILES` | 以上能解析到的全部 GGUF |
| `YZMA_LIB`、`LLAMA_LIB` | `lib/b13865/<os>-<arch>-<profile>`，再 `~/.tingly-infer/lib/...`；两者任一显式设置都优先 |
| `WHISPER_LIB`、`TINGLY_SD_LIB` | `lib/whisper/...`、`lib/sdcpp/...`，再 `~/.tingly-infer/lib/...` |
| `MLX_LIB` | `lib/mlx/0.33.0/darwin-arm64/libmlxc.dylib`（`task mlx:fetch`），再 `~/.tingly-infer/lib/mlx/...` |
| `MLX_GO_MODELS` | 第一个含目录 MLX 快照的默认 HF 缓存根 |

没有目录条目、仍只认环境变量的：`TINGLY_QWEN_Q4`、`TINGLY_SMOL_Q4`、`TINGLY_QWEN35`、`TINGLY_LORA`（本地转换的适配器）、`TINGLY_INKLING`、`TINGLY_HY_MT`、`TINGLY_COMPLETION`、`TINGLY_WHISPER_MODEL`（asrbench 自己按目录名解析）、`MLX_PERF_*`、`MLX_ORACLE_*`，以及重型基准的开关（`TINGLY_ASR_LIVE`、`TINGLY_EVALPERF_LIVE`、`TINGLY_LIMIT_LIVE`、`TINGLY_STRESS`、`TINGLY_BATCH_LOAD`）。`catalog/mlx_test.go` 属于 `catalog` 包自身，不能导入 `testassets`（循环依赖），仍只认 `MLX_GO_MODELS`。

`TestAutoMetalPrefix` 在 darwin/arm64 上默认运行（`TINGLY_TEST_METAL=0` 关闭），其他平台要 `TINGLY_TEST_METAL=1`。

```sh
task live:fetch            # setup --no-config 拉 qwen2.5-0.5b qwen3-0.6b smollm2-135m bge-small smolvlm-256m（PROFILE=auto）；Apple Silicon 另拉 mlx-* 并 task mlx:fetch
task live:test             # 零环境变量跑 live 测试；PKGS=、RUN=、TIMEOUT= 可覆盖；TestRealImage* 单独一个进程（sd.cpp 与 llama.cpp 的 ggml 不能同进程加载）
```

`script/check` 给子命令设置 `TINGLY_TEST_ASSETS=env`：快速检查里的 `go test ./...` 只认显式环境变量，不因本机缓存了模型就跑 live 测试，结果与 CI 一致。

## 验证

- `go test ./setup`：平台解析矩阵（llama/whisper/sdcpp/mlx 的支持目标、版本与相对目录）；模型计划与 RAM 警告；假 HF Hub 上的下载、字节进度、摘要不符、已有文件不覆盖、离线缓存命中/缺失、取消后 Range 续传；假运行库归档与 `EnsureRuntime`、修复与 `NoRepair`；`Doctor` 的 present/missing/mismatch/invalid/outdated/unsupported；`Remove` 只删受管资源与路径逃逸拒绝；`Result.ModelConfig` 的文本/视觉/语音/图像/MLX 分支；`mlx_test.go` 用合成 MLX 目录（`internal/model/mlxfixture`）覆盖 MLX 计划的运行时矩阵、假 Hub 上的目录安装与幂等、`ModelConfig` 的 mlx 配置和 Doctor 对不可服务目录的报错；`example_test.go` 的目录名 → Ensure → ModelConfig/Manager 示例。
- `go test ./internal/installpack`：归档缓存复用、Range 续传、短响应重试、取消保留部分文件、离线拒绝、进度单调、暂存安装与损坏轮转。
- `go test ./internal/llamapack ./internal/whisperpack ./internal/sdcpppack ./internal/mlxpack`：清单、解包、符号链接、收据、修复与缓存。
- `go test ./hfcache ./internal/modelfetch`：`OnBytes` 字节进度、原有续传/并发/离线/镜像测试。
- `go test ./cmd/tingly-infer`：`setup` 用内存 Hub 和临时目录跑两遍，证明第二次零下载、零网络、配置不变；`--dry-run` 不下载、不安装、不写盘并输出 RAM 指引；`plan` 与 `doctor` 的 RAM 指引、分级、JSON 与无配置路径。
- `go test ./internal/testassets`：临时 HF 缓存与安装目录上的解析顺序（字节数不符不认、安装目录优先、环境变量优先、`TINGLY_TEST_ASSETS=env`）、每个变量都对应目录里的固定文件、跳过提示只匹配完整变量名。
- 主机实测：`CGO_ENABLED=0 go run ./script/check all` 与 darwin/windows 交叉构建；Linux 上以全新目录 `Ensure` `qwen2.5-0.5b` + llama.cpp `b13368` 后 `infer.Open` 完成一次 chat（结果见 HISTORY.md）。
