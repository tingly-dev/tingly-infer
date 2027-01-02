# 计算后端与硬件边界

## 实现选择

Infer 复用成熟引擎的模型计算图和算子。平台按请求准入，llama.cpp 还可按解码步骤合批，当前没有接管 GGML 计算图或逐算子分派。新的后端需要向 [generation.Model](../internal/generation/chat.go) 提供输入编码、词表大小和逐 token 解码函数，再通过 [newEndpoint](../internal/runtime/control.go) 接入准入、能力和释放逻辑。

| 路径 | 执行责任 | 主要限制 |
|---|---|---|
| [TinyStories](../internal/backend/stories/transformer.go) | Go 实现矩阵向量乘、RMSNorm、旋转编码、带 KV 的注意力和前向循环 | 独立参考路径，用于逐层数值调试，只有单轮贪心文本 |
| [llama.cpp](../internal/backend/llamacpp/own.go) | 自持 [llama 绑定](../llama/doc.go) 调用 libllama 加载权重、建图并 Decode。Go 逐批预填充，取最后一行 logits、施加语法约束并用 GoInfer 库的采样器选择下一 token | 默认每次请求创建独立 context，显式会话可复用，[动态批处理](resources.md)共享多序列 context。借用的 logits 在下一次 Decode 之前消费。取消发生在批次或生成步骤之间 |
| [llama.cpp 嵌入](../internal/backend/llamacpp/own.go) | 同一 Model 的 embeddings 上下文：按 GGUF 自带的 pooling 配置，一次调用解码整个文本批次，每个序列取一条池化向量并做 L2 归一化 | 单独实现 [backend.Embedder](../internal/backend/engine.go)，不需要聊天模板；编码器模型走 llama_encode，解码器嵌入模型走 llama_decode。每次原生调用新建 context，按实际 n_ctx（至少 256 位置/序列）计入设备账本；`BatchTokens` 限制每次调用的 token 数，超过 llama.cpp 的 256 序列或 8192 位置上限时拆成多次调用 |

[model.go](../internal/backend/stories/model.go) 保留 TinyStories 的权重和分词文件校验。正式后端（llama.cpp，实验性的 MLX 与 vdevice 模拟引擎另文说明）共用[模型描述和适配器](models.md)。所有 GGUF 文本模型都由 llama.cpp 执行，不再有纯 Go 后端；GoInfer 后端的移除原因和代价见[移除 GoInfer CPU 后端](#移除-goinfer-cpu-后端2026-12-27)，更早的纯 Go 覆盖边界见[纯 Go 路径的定位](#纯-go-路径的定位)。具体文件及验证范围见 [LLAMA.md](../LLAMA.md)。

嵌入模型由 [model/inspect.go](../internal/model/inspect.go) 读取 `general.architecture`、`<arch>.pooling_type` 与 `<arch>.embedding_length`。只有 mean、cls、last 三种池化进入嵌入路径；none 与 rank 分别属于逐 token 输出和分类头。声明宽度与 `token_embd.weight` 第一维不一致时在识别阶段拒绝，加载后还会用 `llama_model_n_embd_out` 和上下文实际 pooling 再校验一次。编码器架构（如 BERT 系列）或没有解码器张量的模型不加载 Go 分词器，也不需要聊天模板，因此 Spec.Tokens 为空，只实现 Embed 调用路径；Chat 在入口处以 `ErrUnsupported` 拒绝。带池化元数据的解码器聊天模型同时开放 Chat 和 Embed，未声明池化的聊天模型对 Embed 返回同一错误。离开进程的隔离 worker 通过 `EmbedRequest`/`EmbedReply` 承载嵌入：带池化的聊天模型在隔离下同时提供聊天与嵌入，编码器-only 模型可以声明隔离并只提供嵌入（Chat 仍按原错误拒绝），见[故障隔离](isolation.md)。

## 量化与设备

- 量化由 GGUF 文件本身决定（Q8_0、Q4_K_M 等），llama.cpp 使用原始权重布局，不做加载期重量化；`-quant` 与 `CPUOptions.Quant`（w8a8、w4a8、w4a8-head4）随 GoInfer 后端删除。KV 量化见[资源](resources.md#kv-量化)。
- 设备由所选 llama.cpp 运行库与 `-devices`、`-offload-layers` 决定，没有 CUDA/Metal 构建标签，`-backend` 只接受 auto、llama、mlx。
- llama.cpp 同一进程固定一个可信库目录。函数表在进程内存续，模型由 ModelFree 释放，上下文由 Free 释放。原生库存在 ABI 和进程级崩溃风险。
- [GPU 选择与卸载](../internal/backend/llamacpp/devices.go) 枚举本机 GPU 和集成 GPU，排除 RPC。默认 CPU，显式请求时将有序设备列表传给 GGML，多卡使用分层模式，设备与比例数组固定到加载结束。非零层数打开 KQV 和算子卸载。实际驻留、设备支持的算子、缓冲分配仍由 GGML 决定。自持 `llama` 绑定按名称映射到自己的设备句柄并写入模型参数，见[设备与卸载绑定](#设备与卸载绑定2026-12-16)。

## 构建和验收

Infer 独立模块使用 Go 1.26，CGO_ENABLED=0 可构建，llama 模式还需本机动态库。TB 沿用原 SQLite 驱动与 CGO，原生接入使用根目录 [native.work](https://github.com/tingly-dev/tingly-box/blob/f32110db0ad477ade8661d8a9557d77b70c0c165/native.work) 和 infer 标签。
[切分校验测试](../internal/backend/llamacpp/split_test.go)和[设备测试及基准](../internal/runtime/llama_device_test.go) 包含设备选择、缺失拒绝、可选真机生成和 CPU/GPU 基准。Linux CPU 已验证。darwin/arm64 交叉编译与设备参数检查不能证明 Metal 加速。CUDA、Metal、Vulkan、ROCm 的实际性能和覆盖均需目标机器验证。

## Task 平台构建

[Taskfile](../Taskfile.yml) 将目标系统、CPU 架构、设备配置分开。原生默认宿主架构，交叉构建默认 macOS arm64、Windows 和 Linux amd64。CPU_ARCH 可指定 amd64 或 arm64。输出到 .local/bin/系统-架构-设备/，Windows 使用 .exe。start 在构建前检查宿主系统和架构。

所有配置均使用 CGO_ENABLED=0。链接参数 main.deviceProfile 设置启动默认值，普通 go build 保持 CPU 默认值。GPU 配置通过 [profile.go](../profile/profile.go) 在自持 `llama` 绑定枚举的本地设备中按后端和可选的精确设备名选择，随后复用已有 GPU 卸载、预算和调度。多卡时可用 -list-devices 和 -devices 指定。Vulkan 的厂商匹配依赖设备描述，无法识别时拒绝启动。-offload-layers 0 可显式关闭卸载。

产物只含 Go 程序，权重、驱动、llama.cpp 动态库由部署环境提供。Linux amd64 上已交叉构建 Windows amd64 和 macOS arm64 并验证文件格式。实际运行验证覆盖 Linux CPU、无 GPU 时拒绝 AMD 配置、Qwen2.5 问答和本地服务健康检查。其他平台及 GPU 仍需真机验证。

[script/check](../script/check/main.go) 是 CI 与本地共用的检查入口。`go run ./script/check build`（`task check:build`，加宿主测试为 `task check:platforms`）把平台差异固定成矩阵：linux/amd64、linux/arm64、darwin/arm64、windows/amd64 四个目标均在 CGO_ENABLED=0 下先 `go build ./cmd/... ./script/...`，再 `go vet ./...`，最后 `go vet -tags mlxspike ./...`；`--tests` 随后在本机跑 `go test ./...` 与 `go test -run XXX -tags mlxspike ./...`。每个目标打印执行的确切命令，首个失败立即停止并输出完整日志，`--targets` 或 `TARGETS` 可临时改目标列表。旧的 [platforms.sh](../script/check/platforms.sh) 只是该子命令的兼容包装。发布工作流的 test job 逐个调用 `script/check fmt`、`generated`、`tidy`、`docs`、`vet`、`cross`、`test`；`go run ./script/check all` 在本地按同一顺序跑快速集并汇总，说明见 [script/check/README.md](../script/check/README.md)。其中 `cross` 是快速集中的单项非 Unix 编译守卫：以 `CGO_ENABLED=0 GOOS=windows GOARCH=amd64` 执行 `go build ./cmd/... ./script/...` 与 `go vet ./...`（含 `-tags mlxspike`），覆盖宿主平台的 vet/test 看不到的 `!unix` 构建标签文件（例如 `script/limit/signal_other.go`）；随后以 `CGO_ENABLED=0 GOOS=darwin GOARCH=arm64` 执行 `go vet ./...`，连同测试文件一起检查 darwin 专属代码（mlx、apple、Metal 加载器），曾有仅在 darwin 测试构建中出现的 import cycle（`mlx` → `internal/testassets` → `internal/mlxpack` → `mlx`）在 Linux CI 上漏过；完整四目标矩阵仍由慢速 `build` 负责。矩阵在 Linux 主机上只证明能交叉编译和类型检查，不能替代目标机器上的加载、运行与 GPU 验证。

内循环使用 [script/check](../script/check/main.go) 的 `changed` 模式（`task check:changed`，即 `go run ./script/check changed`）：默认以 `origin/main`、`main`、`master`、`FETCH_HEAD` 中与 `HEAD` 的 merge-base 最新者为基线，取 `git diff`（含已提交分支改动、暂存、未暂存）与未跟踪非忽略文件，也可用 `--base <ref>` 或显式包目录/文件路径指定范围。Go 文件映射到所属包，包内资源与 `testdata` 映射到最近的上层包，仅对这些包运行 `fmt`（只检查改动的 Go 文件）、`tidy`、`vet`（含 `-tags mlxspike`）、`cross`（windows/amd64 vet，含 mlxspike；darwin/arm64 vet）与 `test`（共享夹具/源文件夹具同时加入消费包：`internal/evalreport/testdata` 加 `./cmd/tingly-infer`，`internal/llamapack` 加 `./script/llamaupgrade`）；Markdown 变更运行 `docs`，其中 `eval/README.md` 还会映射到 `./internal/eval`（其 suite 表测试会核对 `eval/suites` 与 `eval/baselines`），`testdata` 下的 Markdown 与任何被删除或改名移走路径也运行 `docs` 以捕获断链；生成器输入与产物（`internal/notices`、`internal/licenses`、`script/notices`、`script/licenses`、`script/llamagen`、`llama/headers`、`llama/surface.yaml`、`llama/bindings_gen.go`、`THIRD_PARTY_LICENSES.txt`、`THIRD_PARTY_NOTICES.md`、两个 README 的 notice 区段）运行 `generated`，`Taskfile.yml` 运行 `generated` 与 `docs`；窄化运行不运行 `eval`、`race`、`build`、`release`（回退完整快速集时与 `all` 相同，包含 `eval`）。无法安全缩小范围时（非 git 工作区、找不到基线、没有检测到变更、`go.mod`/`go.sum`/`go.work`/`go.work.sum` 变更、改动包的目录被删除、路径无法归类）自动回退到完整快速集 `all`，退出码语义不变；显式参数错误按用法错误退出 2。开发主机实测（Go 1.27.3，linux/amd64，单次运行；除标注外为热缓存）：`all` 首次 41.8 s、热缓存 24.2 s（均 8/8 通过）；单包 `changed ./internal/observe` 约 1.3 s，仅文档变更约 2.7 s，README 变更（generated+docs）约 4.1 s，本类改动集（`script/check`+文档+`Taskfile.yml`）约 9.6 s；提交前与 CI 仍使用 `all` 或各原子子命令。

矩阵首次运行时发现 `-tags mlxspike` 的 spike 代码（[mlxfn](../script/mlxfn/main.go)、[mlxexport/runner](../script/mlxexport/runner/mlx.go)）直接调用 `purego.Dlopen`，而 [purego](https://github.com/ebitengine/purego) 只在 darwin、freebsd、linux、netbsd 提供该符号，Windows 交叉 vet 因此失败。修复是把这些文件改成与 purego 相同的平台约束（`mlxspike && (darwin || freebsd || linux || netbsd) && !android`），Windows 上整包跳过而不是编译占位实现；已发布的 [mlx](../mlx/dl_windows.go) 有自己的 Windows 加载器，不受影响。

## 动态库安装与发现

[安装库](../internal/llamapack/install.go) 在宿主机执行，按 Task 的系统、架构、设备三元组查[固定发行清单](../internal/llamapack/assets.go)。升级时同步核对 llama.cpp ABI、版本、GitHub release 的文件名、字节数与 SHA-256。CUDA 还需配套运行库。下载的每个归档都先检查长度与摘要，再提取原生依赖、Metal 资源和许可证到同一临时目录。版本化库的别名用目录内硬链接还原。全部成功后原子改名到 lib/b13865/ 对应目录，失败清理临时目录。Git 忽略 lib/。

清单测试从三元组推导发行包名并校验每个归档的 URL、大小和摘要，离线即可发现拼写错误；Windows 的 cudart 名称不含构建号，测试单独覆盖这一差异。可选联网检查 `task llama:verify-manifest`（`go run ./script/llama -verify-manifest`）对每个归档发 HEAD 比对大小，并用 GitHub release 元数据比对大小与 SHA-256，不下载归档。单元测试只校验固定清单，不联网。

Task 的 status 调用 `go run ./script/llama -check <target>`，只校验本地安装。直接运行安装器时也执行相同校验。目录存在但校验失败时，安装器先在临时目录准备并校验新副本，再把旧目录在同一父目录原子改名为 `<target>.invalid-<UTC 时间戳>`，打印路径后原子替换，并只保留两个备份（[installpack](../internal/installpack/installpack.go)）；下载或解压失败时旧目录保持原位。`-no-repair` 或 `LLAMA_NO_REPAIR=1` 保持拒绝行为，校验通过的目录不做任何写入。sd.cpp 安装器共用该逻辑，环境变量为 `SDCPP_NO_REPAIR`；whisper.cpp 安装器同样共用，环境变量为 `WHISPER_NO_REPAIR`，安装目录为 `lib/whisper/<版本>/<平台>/`，只发布 Linux x64/arm64 与 Windows x64 的 CPU 共享库，macOS 从固定源码构建，见 [LLAMA.md](../LLAMA.md#whispercpp-语音转文字运行库)。安装目录不存在时按发行文件名复用 `lib/b13865/.archives/` 中长度和 SHA-256 均匹配的普通文件。新下载先写入同目录临时文件，校验并关闭成功后再改名。macOS CPU 和 Metal 可共用同一归档，CUDA 每个归档独立判断。

[目录校验](../internal/llamapack/pack.go) 在本地写入 .sha256.json。重复 fetch、自动发现和检查均校验文件集合及各文件摘要，避免意外增删或损坏插件。该清单无法防御有权同时修改目录和清单的用户，lib/ 应由部署者独占写权限。显式 LIB 路径保留原有信任边界。整套库缺失或校验失败都直接报错，不再回退到纯 Go；需要无库运行时只能用 `-vdevice` 模拟器。检查任务通过自持 `llama` 绑定加载库并复用设备匹配逻辑，无需加载模型，不代表已实测 GPU 推理。

Linux amd64 已实测本机 CPU 包下载、重复校验、设备检查和 task start 自动加载 Qwen2.5 Q4。另验证 macOS arm64 Metal、Windows x64 CPU 和 Vulkan 包的下载与解压。上游自 b13358 起不再发布 macOS x64 归档，b13368 清单随之移除 `darwin-amd64-cpu` 与 `darwin-amd64-metal`；macOS arm64 仍同时提供 CPU 与 Metal 配置。Windows x64 CUDA 的主包与 cudart 名称已对照 b13865 release 元数据确认（CUDA 12.4），但尚未在 Windows CUDA 真机下载、解压或加载；CUDA 推理与非 Linux 设备加载待真机验证。


### Metal 设备识别

b13865 的 libggml-metal 仍以 MTL 作为 GGML_METAL_NAME（设备名形如 MTL0；上游 `ggml/src/ggml-metal/ggml-metal.cpp` 与 b13368 逐字节相同，b13865 macOS arm64 发行包的 libggml-metal.dylib 字符串中也能读到 `MTL`；Metal 真机加载待验收）。CLI 将后端注册名 MTL 和 Metal 都匹配到 metal 配置，设备 ID 保持原样，供精确选择和卸载使用。没有本地 GPU 时单独报错，匹配失败时列出设备和注册名。回归测试覆盖默认、显式、跨后端拒绝及空列表。

## 升级与兼容

版本仍固定在 [llamapack.Version](../internal/llamapack/pack.go)（当前 b13865，即 llama.cpp v1.3.0 的发行构建），但升级不再靠人工比对。[升级检查工具](../script/llamaupgrade/main.go) 以候选发行版为输入，证明“能否移动 pin”，全程不改固定版本：

> **稳定版标签与构建标签**　llama.cpp 的非预发布版本标签（`vX.Y.Z`）只发布一个 `nightly-tag.txt` 资产，里面写着该版本的 nightly 构建标签（例如 v1.3.0 → b13865）；带归档的发布资产在构建标签下。安装清单与 `llama:upgrade-check VERSION` 都取构建标签，因为下载地址与归档文件名使用该标签。对 `vX.Y.Z` 直接运行检查会在发行产物门槛报 `NO-GO`（缺少归档），这不是 ABI 结论。

```sh
task llama:upgrade-check VERSION=b13865          # 符号、签名、布局、行为基线
task llama:upgrade-check VERSION=b13865 -- -full # 另外运行 task e2e 与 1 分钟 soak
```

报告写到 `.local/upgrade/<version>/report.md` 与同目录 `report.json`，结论为 `GO`、`GO-WITH-CAVEATS`、`NO-GO`（退出码 2）。工具自身错误（清单缺失、写报告失败等）以退出码 1 结束且不生成报告。任何未执行或无法完成的检查（无 C++ 编译器、头文件缺失、未跑集成、`-symbols-only`）都会降级为 `GO-WITH-CAVEATS`；无法检查的候选库按 `NO-GO` 处理。`-symbols-only` 只下载并比对符号，适合网络受限时先做粗筛；`-dir` 直接使用已解压的候选目录，跳过下载。

**1. 发行产物**　工具按目标三元组复用[安装清单](../internal/llamapack/assets.go) 的归档名，在 GitHub release 中查找同名资产。摘要优先使用 release 资产自带的 `sha256:` digest；发行页没有摘要时必须传 `--sha256`，两者同时存在则必须一致。大小与 SHA-256 都匹配才发布到临时文件并解压。归档改名或拆分按 `NO-GO` 报告，并列出可用文件名；这时先更新 `internal/llamapack/assets.go` 与安装器测试，再重跑。

**2. 符号**　[符号清单](../script/llamaupgrade/manifest/symbols.json) 是提交在仓库里的 required/optional 符号集合；自持绑定的 [surface.yaml](../llama/surface.yaml) 中声明的符号会并入 required。工具用 `nm -D`（Linux）、`nm -gU`（macOS）或 `dumpbin /exports`（Windows）提取候选库导出，逐库比较 required 缺失、新增绑定前缀符号和 optional 缺失。required 缺失是硬失败；optional 只在**固定库本来导出过**时才算回归。清单不再从第三方模块生成：切换绑定后它冻结为静态契约，升级候选库时按报告人工审阅 diff。

**3. 签名**　按 tag 拉取 `llama.h`、`mtmd.h`、`mtmd-helper.h`、`ggml.h`、`ggml-backend.h` 及编译所需头文件，先用 surface 记录的 SHA-256 核对固定头文件是否与自持绑定一致，剥离注释与预处理行后按 `;` 取声明语句，归一化空白并逐符号比较。任何差异都按签名变更报告；报告同时列出扫描头文件中没有声明的 required 符号，便于发现声明搬到了别处。

**4. 结构布局**　选择编译探针而不是文本解析：C++ 探针包含候选头文件，打印自持绑定按值填充的结构体（surface 中的参数、batch、mtmd input 结构会并入字段表）的 `sizeof` 和 `offsetof`，与固定头文件的探针结果逐项比较；固定头文件的探针结果还必须与 surface 记录的 size/offset 一致，否则说明绑定清单过期。布局偏移是 ABI 事实，文本比较只能提示人工复核；字段被删除或被移动时探针编译失败本身就是可报告的结论。`mtmd.h` 无条件包含 C++ 标准库，所以探针必须用 C++ 编译器（`CXX` 或 `c++`/`g++`/`clang++`），这是**仅开发工具**的依赖，`CGO_ENABLED=0` 构建不受影响。没有编译器时结论降级为人工复核。探针编译的是候选发行版头文件，属于可信边界之外的内容，只在开发机运行。

**4.5 自持绑定**　工具在子进程中以普通部署的方式调用 [llama.Check](../llama/llama.go)：解析全部绑定符号、校验 `llama_version()`、从候选目录加载 ggml 后端插件。用子进程是为了让绑定的 `llama_backend_init`/`free` 不影响后面的行为探测。绑定拒绝候选库即 `NO-GO`；`-symbols-only` 不运行这一步。符号清单与绑定 surface 分别校验：清单是冻结的静态契约，绑定另有独立的符号表和版本字符串，升级后两者都必须通过。

**5. 行为基线**　复用仓库对拍套件的[基线 JSON](../benchmark/baseline/parity.json)：升级检查以空 `Pin` 运行 [benchmark/parity.yaml](../benchmark/parity.yaml)，把十二个用例按 chat、embedding、vision、audio 分组汇总，逐用例比较贪心 token、首步 logits、嵌入向量与媒体输出（容差取套件配置）。权重摘要不同则按对拍规则跳过，避免换模型冒充回归。任一用例失败或报错记阻断，跳过记 caveat。基线由 `task parity:record` 在固定库上录制；行为基线与 `bench` 基线是两套东西，后者仍按[评测](benchmarks.md)记录。

**6. 集成门槛**　`-full` 用候选库作为 `YZMA_LIB` 运行 `task e2e` 和 `task soak -- -duration 1m`，环境里沿用 `TINGLY_QWEN`、`TINGLY_EMBED`、`TINGLY_VLM`、`TINGLY_MMPROJ`。不传 `-full` 时报告打印可直接复制的完整命令，结论记为 caveat。

**结果（2026-12-16）**　固定版 b13171 全项通过：317 个 required 符号、317 条声明、97 个布局值、自持绑定加载通过、聊天/嵌入/视觉基线与录制值完全一致，结论 `GO`；b13358（同日晚间发行）同样 0 符号缺失、0 声明变化、0 布局变化，行为逐 token 一致，仅因未跑集成门槛记为 `GO-WITH-CAVEATS`。两次都不改动 pin。

**结果（2026-12-18，升级到 v1.2.0 / b13368）**　v1.2.0 的稳定标签本身只有 `nightly-tag.txt`（指向 b13368，与 v1.2.0 同一提交），对 `VERSION=v1.2.0` 检查在发行产物门槛报 `NO-GO`。改用 b13368 后首次检查因绑定仍要求 `llama_version()="1.1.1-dev"` 且两个 mtmd helper 结构体变大而报 `NO-GO`：`sizeof(mtmd_helper_video_init_params)` 40→48（新增 `no_pixel_aspect`），`sizeof(mtmd_helper_init_opt)` 40→56（新增 `audio_resample_sinc`）；0 个 required 符号缺失、317 条声明无变化。更新头文件、重新生成绑定与 surface（库版本 `1.2.0-dev`）并更新安装清单后复检：0 符号缺失、0 声明变化、122 个布局值无变化、绑定加载通过、十二项对拍基线逐值一致（重录后除 `pin`/`created` 外无 diff），`-full` 的 e2e（默认资产 16 pass/3 skip/0 fail）与 1 分钟 soak 通过，显式导出音频与生图资产后完整 e2e 19/19 pass，结论 `GO`。同一次升级因上游不再发布 macOS x64 归档而移除 darwin-amd64 目标；`darwin-arm64` 保留。

**结果（2027-01-02，升级到 v1.3.0 / b13865）**　v1.3.0 的稳定标签同样只有 `nightly-tag.txt`（指向 b13865，与 v1.3.0 同一提交 `f1abd29b`）。b13865 首次检查在绑定门槛报 `NO-GO`：`llama_version()` 变为 `1.3.0-dev`；`llama_context_params` 由 176 增至 200 字节（新增 `type_act`、`moe_cache_host_size`、`kv_offload_dir`，后续字段偏移整体后移）；符号清单把 `ggml_backend_dev_buffer_type`、`ggml_backend_dev_get_props` 从错误的 `ggml` 库归到实际导出的 `ggml-base` 库（`surfaceLibrary` 的启发式曾把它们并入 `libggml.so`，在固定版 b13368 上也会误报）；0 个 required 符号缺失、319 条声明无变化。更新五个头文件、重新生成绑定与 surface（库版本 `1.3.0-dev`）并更新安装清单与符号清单后复检：0 符号缺失、0 声明变化、175 个布局值无变化、绑定加载通过、十二项对拍基线逐值一致（重录后仅 `pin`/`created` 变化），`-full` 的 e2e（默认资产 16 pass/3 skip/0 fail；显式导出音频后 17 pass/2 skip，仅 sd.cpp 库未安装）与 1 分钟 soak 通过，结论 `GO`；另对 macOS arm64 Metal 归档做符号检查（0 个 required 缺失，`GO-WITH-CAVEATS` 仅因未跑绑定/布局/行为）。eval 质量套件（smoke/text/json/tools/thinking/embed/lora/vision/audio/ocr，10 套件）全部通过且 0 个输出变化，并用 `--record-baseline eval/baselines` 重录为 `llama-b13865`（另加 OCR 的 Qwen3-VL-2B；Qwen2.5-VL-3B 未在本机缓存，保留 `b13368`），重跑 `--compare` 选中精确版本、无 `note:`；`tensorUnsupported` 按 b13865 源码同步为 51 个架构（新增 quark、hy_v4_next_dfly、glm-loop、nemochonk）。

移动 pin 的后续步骤：重新运行 `-full`，更新 `internal/llamapack.Version`、`internal/llamapack/assets.go` 的文件名/大小/摘要、[升级工具的目标表](../script/llamaupgrade/release.go)与 `LLAMA.md`，并运行模板一致性测试（`go test ./script/llamaupgrade`）防止两张表漂移；移动 pin 后用 `task parity:record` 重录 [benchmark/baseline/parity.json](../benchmark/baseline/parity.json)，并以 `git diff` 对照旧基线审阅每一项变化；在[路线图](roadmap.md)同一 PR 内更新对应行。

**限制**　绑定 surface 的符号与静态符号清单分别校验；`-surface` 可指向其他清单。交叉目标只做符号检查，绑定与行为门槛记为 caveat；头文件缺失同样降级为 caveat，只有摘要不一致或布局变化才是阻断项。工具在宿主目标上运行，`-pin-lib` 默认选 `lib/<pin>/` 下本机 OS/架构的已安装 profile（优先 cpu，也可由 `YZMA_LIB` 覆盖），交叉目标只能做符号检查；布局偏移与 logits 数值与平台/CPU 相关；声明解析覆盖公开头文件中的函数声明，不覆盖宏生成的 ABI 细节；`-symbols-only` 与 `-dir` 不验证发行摘要。Windows 需要 `dumpbin`。

## 后端职责

由 Infer 管理推理，计算交给可替换后端。

**背景**　模型构图和量化算子迭代快。逐个用 Go 重写会让每种新架构都依赖自研实现，完整托管给外部服务又会分散资源控制。

**决策**　对 Go 调用方保留 Runtime 和 Backend。Infer 判断模型能力、执行准入、调度、取消和计量。自持 `llama` 绑定在进程内加载 llama.cpp 处理 GGUF 构图和解码（2026-12-27 起这是唯一的 GGUF 文本后端）。Infer 可关闭 CGO 构建。

**影响**　部署端无需 Python。llama.cpp 仍需要匹配的动态库，进程内加载时原生故障会终止宿主进程。需要故障隔离时为模型开启 `Isolation`，每个副本在受监管的子进程中运行 llama.cpp，见[故障隔离](isolation.md)。

**验证**　运行 `CGO_ENABLED=0 go test ./...`（无原生库时由 vdevice 模拟引擎覆盖），另用真实权重验证 llama.cpp。交叉构建不能证明 GPU 可用。

## 纯 Go 路径的定位

> 状态：2026-12-27 被[移除 GoInfer CPU 后端](#移除-goinfer-cpu-后端2026-12-27)取代。下文保留当时的探测与决策：纯 Go 回退不再存在，但“不为纯 Go 增加逐架构代码”“分词器由自持包提供”的结论仍成立。

llama.cpp 是通用计算路径，纯 Go 只作已支持模型在无动态库时的回退。

**背景**　[models.md](models.md) 中 smollm2 与 llama3 适配器依赖 libllama 编码，SmolLM2 Q8_0 与 Qwen2.5 Q4_K_M 也只对 llama 开放。为评估能否把这些模型移到纯 Go，在 Linux amd64 CPU、GoInfer v0.27.0、CGO_ENABLED=0 条件下用真实权重做了探测。

**现状**

| 环节 | 纯 Go 现状 | 不做逐架构工作无法解决的部分 |
|---|---|---|
| 解码 | decoder.Load 可加载 llama 和 qwen2 架构的 Q8_0 与 Q4_K_M GGUF，w8a8 和 w4a8 均可贪心生成。SmolLM2 135M Q4_K_M 与 Qwen2.5 0.5B Q4_K_M 均回答 Paris。K 量化在加载时重量化，不保留 GGUF 原始布局 | 每种新架构的构图、注意力变体和专家布局都需要 GoInfer 逐一实现。Inkling 等现有支持也是逐个适配的结果 |
| 输入编码 | 模型层使用自持公共包 [tokenizer](models.md#分词一致性)（2026-12-19 起）：GGUF 与 `tokenizer.json` 两条加载路径，预分词器注册表覆盖 qwen2、llama-bpe、smollm 等；GoInfer 后端接收预编码 id。此前依赖 GoInfer 内置名单，例如 llama-bpe、qwen2、qwen35、inkling2 | 未知 `tokenizer.ggml.pre` 或不支持的 `Split` 正则通过 `PreTokenizerDecline` 显式拒绝编码，由 llama.cpp 承担；新增预分词族需要补充注册表与 HF 参考，不对未知切分静默回退 |
| 模板与适配 | Qwen 系列和 Inkling 由适配器开放 Go 编码 | 真实 Llama 3 GGUF 内嵌 Jinja，走通用模板分支，该分支只对 Qwen 开放 Go 编码。开放给其他架构需要逐族验证 |

在 Infer 内用 tokenizer.json 重述 smollm 的切分曾被认为属于逐个预分词族的补丁，因此最初未合入；2026-12-19 的[自持分词器包](models.md#分词一致性)把预分词器做成注册表，Qwen2.5、Qwen3 与 SmolLM2 的参考均为 43/43（32 文本 + 11 聊天），llama3 以合成夹具与 tokenizer-only 真实参考验证。为保持 llama.cpp 对拍零回归，SmolLM2 与 llama3 的适配器路由仍保留 `NativeTokenizer`/`LlamaOnly`，纯 Go 后端覆盖范围暂不扩大。Qwen2.5 Q4_K_M 原先只是固定摘要沿用了旧的 llama 限制，GoInfer 无需新增代码即可执行，该限制已解除，ID 和固定摘要准入不变。

**决策**　通用路径由 llama.cpp 承担，经自持 `llama` 绑定动态加载，Infer 自身仍以 CGO_ENABLED=0 构建。纯 Go 只服务已支持的模型，在没有动态库时作为回退，包括当前的 TinyStories、Qwen2.5、Qwen3、Qwen3.5 和 Inkling。不再为纯 Go 路径增加逐架构或逐量化的执行代码；分词器作为跨后端的公共能力由自持 `tokenizer` 包提供，不再依赖 GoInfer 的预分词名单与上游 issue。新模型默认交给 llama.cpp，按[适配规则](models.md#适配规则)与自持分词器注册表逐步开放。

**影响**　部署方需要动态库才能使用 SmolLM2、Llama 3 等新模型（其原生编码路由保持不变）。纯 Go 覆盖面的计算部分仍随 GoInfer 上游扩展，Infer 不维护分叉；分词一致性问题可在自持包内独立修复与验证。

**验证**　探测用 decoder.Load 与当时 GoInfer 分词器直接调用，记录见 [HISTORY.md](../HISTORY.md)。自持分词器由 `CGO_ENABLED=0 go test ./tokenizer`、`TestTokenizerConformance`（Qwen2.5、Qwen3、SmolLM2 43/43）与 `TestTokenizerJSONConformance`（大模型 tokenizer-only 参考）验证，见[模型分词一致性](models.md#分词一致性)。

## 移除 GoInfer CPU 后端（2026-12-27）

**背景**　GoInfer 后端既不被 TB 接入路径使用，也不在 MVP 范围内（TB 经 llama.cpp 与 MLX 提供模型），却要长期维护一套与 llama.cpp 并行的加载、量化、批处理和 CUDA/Metal 代码。更重要的是，GoInfer 与它依赖的 aikit 要求更高的 Go 版本，连同 `gocudrv` 等库依赖，使 Infer 无法降到 TB 使用的 Go 1.26。去掉这些依赖是计划中的三条工作线之一：A 移除 GoInfer 后端（本节），其余两条以自有实现替换仍在使用的 GoInfer 采样、对话、约束、分词包与 aikit 的 GGUF 读取，之后统一到 Go 1.26。该计划文档在仓库之外，这里只记录结论。

**决策**　删除 `internal/backend/goinfer` 与 `internal/runtime/cpu.go`，并删除公开 API `infer.CPU`、`OpenCPU`、`OpenCPUWithOptions`、`CompiledBackends`、`runtime.CPU`、`CPUOptions.Quant` 与 `model.Spec.NativeExperts`。`CPUOptions.Backend` 只接受 ""/auto（即 llama.cpp）、llama、mlx；cpu、cuda、metal 视为未知取值。CLI 删除 `-quant`、`-list-backends`，`-backend` 默认 auto；单个 GGUF 或 `-model-dir` 未给 `-lib` 时解析 `-lib auto`（托管的 `lib/` 包），缺失则明确报错，`-lib none` 加 GGUF 同样报错。评测删除 `--backend`、`--quant` 与 `cpu` 引擎，goinfer-cpu 基线和性能报告一并删除；`bench:backends` 只测 llama。**不保留纯 Go 回退**：运行 GGUF 要么有 llama.cpp 库，要么用 vdevice 模拟引擎（`-vdevice`，`internal/backend/sim`，无需原生库）。CI 与无原生库的测试使用模拟引擎，需要真实权重的测试在没有 YZMA_LIB 时跳过。TinyStories 参考模型（`infer.Load`）从未使用 GoInfer，保持不变。GoInfer 的 `decoder` 采样类型、`chat`、`constrain`、`tokenizer` 与 aikit 的 `gguf` 仍是 Go 依赖，由另外两条工作线替换；`model.Info.LlamaOnly` 暂时保留，但所有 GGUF 现在都走 llama.cpp。

**代价**　没有原生库就不能做真实推理，开箱示例（`example:qwen`、`serve:qwen`、`agent:qwen`）与 `script/e2e` 的文本步骤都要先 `task llama:fetch`；GoInfer 的 CUDA 与 Metal 路径、加载期 W8A8/W4A8 量化和 Inkling 的原生专家路径（NativeExperts）一并消失，Inkling 现在只能走 llama.cpp；README 与 [HISTORY](../HISTORY.md) 中的 GoInfer 对比数字成为历史记录，不再能复现。

**验证**　`CGO_ENABLED=0 go test ./...` 通过；在 llama.cpp b13368 CPU 上用 Qwen2.5-0.5B Q8_0/Q4_K_M、Qwen3-0.6B 与 SmolLM2 真实权重运行 runtime 的实机测试（TestQwenCheckpoint、TestQwen3Checkpoint、TestThinkingBudgetLive、TestCacheControlLive、TestOpenAICheckpoint、TestSessionCheckpoint、TestParallelCheckpoint、TestQwenQ4、TestLlamaSmol、TestToolCheckpoint、TestReplicaCacheLocalityLive、TestContextOverflowLive）全部通过，`script/check eval` 的 smoke 套件在 llama.cpp 上 4/4。记录见 [HISTORY](../HISTORY.md)。

## MLX 后端（重新评估 2026-12-15）

**早期决策**　Apple MLX 曾不作为第二计算后端。Apple Silicon 上 MLX 可能比 llama.cpp Metal 更快，但当时判断它需要在 Go 中按架构编写模型代码，还要引入 GGUF 之外的第二种权重格式，因此不采用。

**验证**　Metal 真机验收待硬件，内容为 [TestAutoMetalPrefix](metal.md) 以及 CPU 与 Metal 的 `task bench` 对比。

**重新评估（2026-12-15）**　结论已改变：采用 Go 侧模型图 + mlx-c，而不是 Python 预导出或外部 server。`mlx` 用 purego 绑定 mlx-c，`mlx/plan` 从 config 与权重头生成归一化计划，`mlxgo` 在 Go 里构建 qwen2、llama、qwen3 图，并已用真实权重与 mlx-lm 对齐。`task mlx:fetch` 供给固定的 macOS arm64 运行时，`task eval ENGINE=mlx` 供真机评测。尚未接入 Manager 与服务入口，`serve:mlx` 仍是提议；是否为默认路径取决于 Mac 真机对比。受监管外部引擎（`mlx_lm.server_v2`）保留为备选，见 [MLX 接入](mlx.md)。

## 动态库复用

分两层校验并复用 llama.cpp 安装包。

**背景**　安装目录已有本地清单，但旧安装器会丢弃归档。切换 macOS CPU 和 Metal，或 CUDA 的第二个包下载失败时，重复下载成本高。

**决策**　Task status 和 Go 安装入口均校验目标目录的文件集合与 SHA-256。未安装时按版本和发行文件名复用归档，命中要求长度和固定 SHA-256 一致。新包通过校验后才发布。已安装目录异常则报错并保留现场。

**影响**　完整安装可离线复用。缓存多占一份压缩包空间，清理后不影响已安装目录。目录清单由本机生成，部署者需控制写权限。

**验证**　运行 `go test ./internal/llamapack`。按[安装指南](../LLAMA.md#动态库安装)预置归档，禁用网络后连续执行两次 `task llama:fetch`，第二次应显示 up to date。

`whisper` 绑定共用同一个 [`ggml.Guard`](../ggml/ggml.go)：whisper.cpp 自带一份 ggml，与 llama.cpp、stable-diffusion.cpp 的构建不同，同进程混载会被拒绝。需要同时提供转写与其它引擎时，应把转写放进独立进程，见[语音转文字](audio.md#abi-与移植)。

> **历史记录**　以下各节按时间顺序记录 2026-12-16 的绑定迁移与对拍过程。设备、嵌入、媒体与 KV 小节描述的绑定实现仍是当前路径；文中“默认 yzma”“回滚到 yzma”及与 yzma 的 A/B 对照是当时的中间状态，已被[一步切换到自持绑定](#一步切换到自持绑定2026-12-16)取代。当前唯一实现是自持 `llama` 包。

## 自持 llama.cpp 绑定（2026-12-16）

**背景**　llama 路径经 yzma v1.35.0 调用 libllama，第三方绑定把可用的 llama.cpp 版本锁在它支持的范围；用户决定把依赖转为自持，以测试基线和工具驱动升级。

**决策**　新增公共包 [llama](../llama/doc.go)（仓库根目录，规则同 [hfcache](../hfcache/doc.go)）。[script/llamagen](../script/llamagen/main.go) 解析固定 b13865 的 `llama.h`、`ggml.h`、`ggml-backend.h`、`mtmd.h` 与 `mtmd-helper.h`，只生成清单声明的子集；[surface.yaml](../llama/surface.yaml) 记录符号签名哈希、按值结构体的字段偏移与大小、枚举值、头文件 SHA-256 和库版本，并用 `library: mtmd` 标出必须绑定到 `libmtmd` 的符号。生成代码用 purego 显式 dlopen 调用方给出的路径，加载时一次性解析全部符号并校验 `llama_version()` 等于清单记录的 `1.3.0-dev`。本 PR 只覆盖文本冒烟（模型与上下文生命周期、分词、批处理、解码、logits、采样链、KV 序列操作、设备枚举），不改现有调用点；迁移经 `internal` 适配器逐步进行。按值结构体最大 200 字节（当前 `llama_context_params`），purego 升级到 v0.11.3（32 个 syscall 槽）。

**影响**　公共包只依赖标准库和 purego，可被外部 Go 模块引用；llama 库路径必须显式给出，不查找系统路径或环境变量（调用后的 GGML 后端注册仍可能读取 `GGML_BACKEND_PATH`）。错误可经 `errors.Is/As` 区分缺符号、版本不符、未加载和已关闭句柄，缺符号时一次列出全部缺失名称。结构布局无法在运行时校验，因此清单记录头文件摘要与布局，换版本必须重新生成并审阅清单 diff。生成器不展开 `#if` 条件分支，所选声明必须位于无条件代码；不翻译联合体、位域、内联函数指针字段或匿名嵌套聚合，选中时直接报错。purego 只在 linux/darwin amd64/arm64 上支持按值结构体，其他平台 `New` 返回 `ErrUnsupportedPlatform`，交叉构建不受影响。本 PR 未迁移调用点，yzma 仍是现网路径。

**验证**　生成器 golden、清单 diff 与结构布局测试；`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task build:matrix` 通过。b13171 CPU 库 + Qwen2.5-0.5B Q8_0 上冒烟程序的 argmax 为 271；同库同模型下 yzma 路径 argmax 一致，logits 最大绝对差为 0。见 [llama/doc.go](../llama/doc.go)、[surface.yaml](../llama/surface.yaml) 与[冒烟程序](../script/llamart-smoke/main.go)。

## 绑定迁移基线

依赖转自持以测试基线为前提。迁移期用同一份内部引擎契约让 yzma 与自持 `llama` 包逐项比较贪心 token、logits、embedding、图像回答和适配器效果。2026-12-16 一步切换后 yzma 已删除，契约保留：`task parity` 现在把自持绑定与提交在 `benchmark/baseline/parity.json` 的参考输出比较，`task parity:record` 显式重录。

**背景**　直接替换 Go 绑定会同时改变符号加载、结构布局和数值路径，仅靠单元测试无法证明行为不变。

**决策**　先固定后端契约和对拍矩阵，再迁移实现。契约只包含模型加载、分词、预填充/解码、logits、向量、mtmd 媒体、适配器和 KV 序列操作，不改变现有公开类型。

**影响**　迁移失败的用例会指出第一个分歧阶段，而不是整段输出不同。对拍覆盖 CPU、单序列、短输出，不替代性能与并发回归。

**验证**　运行 `task parity`；A 对 A 必须全部通过，人为偏移或忽略适配器必须被报告为失败。用例、容差和跳过规则见[后端对拍](parity.md)。自持绑定现已覆盖文本、embedding、媒体、适配器、聊天模板渲染与分层 KV 卸载；`surface.yaml` 没有剩余 followup。

## 迁移门禁（2026-12-16）

自持 `llamart` 已接入对拍 harness，文本路径与 yzma 逐位一致。切换任何生产调用点之前，必须先在目标平台跑通门禁清单。

**门禁**　`task parity` 用 [parity-llamart.yaml](../benchmark/parity.yaml) 执行与默认清单相同的用例，A 为 yzma、B 为自持绑定。清单的 `required` 列表固定下列用例：它们必须执行且 pass，变成 skip 即记为失败；logits 与 embedding 容差收紧到 `1e-6`（基线 logits `1e-2`、embedding `1e-3`），`qwen25-logits`、`qwen25-prefix`、`qwen25-offload`、`qwen25-kv-q8` 的 `max_abs` 当前为 0：

| 用例 | 覆盖 |
| --- | --- |
| qwen25-logits | 模型加载、分词、预填充、logits |
| qwen25-chat | 生产模板、采样器、流式文本 |
| qwen25-tools | 工具声明与调用解析 |
| qwen25-prefix | KV 序列截断与重放 |
| qwen25-offload | 前缀 KV 拷出、源上下文关闭、恢复进新会话并重放尾部 |
| qwen25-kv-q8 | 量化 KV 上下文参数 |
| qwen3-thinking-on / qwen3-thinking-off | 第二模型族与 reasoning 渲染 |
| bge-embed | encoder-only 模型、`llama_encode`、池化序列向量 |
| smolvlm-vision | mtmd 投影加载、图像分块、helper eval 与贪心回答 |
| qwen25-lora | 适配器加载、metadata getter、scale 1 生效与 scale 0 等于基座 |
| lfm2-audio | mtmd 音频投影、WAV 解码/重采样、音频分块与贪心回答 |

`lfm2-audio` 现在也列入 required：权重与 mmproj 按摘要固定并从本机 Hugging Face 缓存解析，WAV 样本随仓库提交，因此只有在资产确实缺失时才会 skip，且 skip 记为门禁失败。

**结果**　2026-12-16，Linux amd64 CPU、Go 1.27.3、llama.cpp b13171、Qwen2.5-0.5B Q8_0、Qwen3-0.6B Q8_0、bge-small-en-v1.5 Q8_0、SmolVLM-256M Q8_0、astrotrust LoRA（r=8）与 LFM2-Audio-1.5B Q8_0 上十二项 pass、零 fail；`qwen25-logits`、`qwen25-prefix`、`qwen25-offload`、`qwen25-kv-q8`、`bge-embed` 与 `qwen25-lora` 的 logits/向量 `max_abs=0`。音频权重与 mmproj 从本机 Hugging Face 缓存按固定摘要解析，WAV 随仓库提交。逐用例数值见[当前基线](parity.md#当前基线2027-01-02)。

**剩余表面绑定**　四项表面按以下方式接入：

- **embeddings**：生成器新增 `llama_model_n_embd_out`、`llama_get_embeddings_seq`、`llama_get_embeddings` 和 `llama_encode`；[llama](../llama/llama.go) 暴露 `Model.NEmbdOut`、`Context.Encode`、`Context.EmbeddingsSeq`/`Embeddings`，`ContextParams` 增加 `PoolingType`。`llamart` 用 `llama_encode` 跑 encoder-only 检查点，其余模型仍用 `llama_decode`。
- **adapters**：生成 `llama_adapter_lora_init/free`、`llama_set_adapters_lora` 和四个 metadata getter；[llama](../llama/llama.go) 增加 `Adapter`（含 `MetaCount`/`MetaKey`/`MetaValue`/`MetaValueAt`）与 `Context.SetAdapters`。适配器持有模型引用，`Free` 顺序不再依赖调用方。
- **mtmd**：生成器支持 `library: mtmd` 分组，把 `mtmd_*` 符号绑定到同目录的 `libmtmd.so`/`.dylib` 而不是 `libllama`；`mtmd-helper.h` 加入固定头文件（SHA-256 `be9102…c3d10`）。[mtmd.go](../llama/mtmd.go) 暴露 `Library.MTMD`、`Projector`、`Bitmap`、`Chunks`/`Chunk` 与 `EvalChunks`，图像经 helper 解码，音频经纯 Go WAV 解码后 `BitmapFromAudio`，与 yzma 路径一致。mtmd 结构体与句柄名加 `mtmd` 前缀，避免与 `llama_*` 同名镜像冲突。
- **chat-template**：生成 `llama_chat_builtin_templates`、`llama_chat_apply_template`、`llama_model_chat_template`，并绑定 `llama_chat_message` 结构；[chat.go](../llama/chat.go) 提供静态/动态名单、带缓冲区增长的渲染与默认/命名模板读取。适配器把 GGUF 声明的内置名选为 `renderer=llama`，`llamart` 用绑定实现 `NativeRender`；未注册名字在识别阶段报错。当前固定的检查点都内嵌 Jinja，因此该表面由合成 GGUF 与全名单对拍覆盖。

**工具调用**　门禁在这里发现并修掉了一个真实分歧。yzma 的 parity 适配器起初没有像生产加载器那样打开 `NativeGrammar`，因此旧门禁并没有比较原生 grammar；修正后，同一 auto 工具用例从 17 对 19 个 token 失败。绑定补齐 `llama_sampler_init_grammar`、`llama_sampler_init_grammar_lazy_patterns`、`llama_sampler_apply` 与 `llama_token_data(_array)` 后用例通过，`llama/parity_test.go` 另用固定 grammar 逐位比较 masking 后的 logits。

**剩余表面与计划**　[surface.yaml](../llama/surface.yaml) 的 `followups` 已清空：`chat-template` 的三项符号（`llama_chat_builtin_templates`、`llama_chat_apply_template`、`llama_model_chat_template`）已绑定。生成器为此增加了 `go_params` 位置覆盖，只允许把 `const char*` 参数改成 `*byte`，因为 `llama_model_chat_template` 用 NULL 表示“默认模板”，而 purego 的 string 参数永远传有效指针。公共包在 [llama/chat.go](../llama/chat.go) 暴露静态的 `BuiltinChatTemplates`/`IsBuiltinChatTemplate`（识别阶段无需加载库）、动态的 `Library.ChatBuiltinTemplates`（Open 时复核）、带缓冲区增长的 `Library.ChatApplyTemplate` 和 `Model.ChatTemplate`。适配器选择把 GGUF 中声明的内置名当作 `renderer=llama`，未注册的名字在识别阶段报错；`own` 生产适配器与 `llamart` 都用新接口实现 `NativeRender`，不再因该表面拒绝或 skip。当前矩阵中的模型都内嵌 Jinja，没有触发这一项的检查点，因此逐字节一致性与缓冲区增长由 [chat_test.go](../llama/chat_test.go) 的合成 GGUF 和全名单对拍证明，详见[模板](templates.md#内置-renderer-的验证范围)。其余调用点迁移必须限定在自身已证明的表面内。

**接入方式**　迁移在 `internal` 适配器内进行，保持 yzma 可用；一次性替换同时改变符号加载、结构布局和数值路径，无法用对拍定位分歧。每次切换后重跑 `task parity` 与 `CGO_ENABLED=0 go test ./...`。

## 文本聊天路径迁移（2026-12-16）

**决策（当时）**　生产 llama.cpp 文本聊天路径增加绑定选择，默认不变：`CPUOptions.LlamaBinding`（CLI `-llama-binding`，YAML `spec.runtime.llamaBinding`，`backend.Config.LlamaBinding`）取 `yzma`（当时默认）或 `own`。`own` 使用公共 [llama 包](../llama/doc.go) 的内部适配器 [own.go](../internal/backend/llamacpp/own.go)，不改变生成层、模板、工具解析或协议。该选择器已在一步切换中删除。

**覆盖范围**　模型加载、分词、分块预填充与逐步解码、logits、goinfers 采样交接、取消、原生 grammar（含惰性触发）、会话与自动前缀的 KV 序列操作、动态批处理、流式，以及声明 llama.cpp 内置名的 GGUF 提示渲染（`llama_chat_builtin_templates` 核对名字，`llama_chat_apply_template` 渲染）。适配器逐步对齐 yzma 的 `decodeLlama`：同样的 256 token 分块、持久化上下文最后一位单独重放以取得 logits、同样的共享 batch 行映射。

**共存与单次加载**　两个绑定可在同一进程 A/B。`initNative` 用一个互斥量固定库目录，并以 `ready` 标记 llama.cpp 后端只初始化一次：先加载的绑定执行 `llama_backend_init` 与 `ggml_backend_load_all_from_path`，后加载的绑定通过 `llama.Options.SkipBackendInit` 只解析符号；`ggml.Guard` 仍记录该目录，阻止另一个不同 ggml 构建进入进程。dlopen 对同一文件返回同一映射，符号表各自独立。隔离 worker 通过现有 JSON 配置携带 `LlamaBinding`，子进程按同一路径加载。

**迁移时的 yzma 表面**　本节记录的是迁移当时的状态：mmproj 媒体、模型级与请求级 LoRA、嵌入（含声明 pooling 的聊天模型）、KV 分层卸载。这些表面随后都已迁到自持绑定（见[设备与卸载绑定](#设备与卸载绑定2026-12-16)、[嵌入、适配器与媒体迁移](#嵌入适配器与媒体迁移2026-12-16)与[KV 分层卸载迁移](#kv-分层卸载迁移2026-12-16)）。

**验证**　Linux amd64 CPU、Go 1.27.0、b13171、Qwen2.5-0.5B Q8_0。`task parity` 七项文本用例仍全部 pass，`qwen25-logits`/`prefix`/`kv-q8` 的 `max_abs=0`。直接 A/B（[own_live_test.go](../internal/backend/llamacpp/own_live_test.go)）先加载 own 再加载 yzma：同一 14 token 提示、32 个贪心 token 完全相同，预填充与每一步 logits 最大绝对差为 0。生产路径（[runtime own_live_test.go](../internal/runtime/own_live_test.go)）32 token 提示下 own 与 yzma 的文本和用量一致；会话与自动前缀分别复用 58 token；`Parallel=3, Batch=true` 两个后台请求合批 6 步；隔离 worker 输出与进程内一致。`task e2e -- -only chat,chat-stream,tools,thinking,kv -llama-binding=own` 5/5 pass，`-only serve -llama-binding=own` 通过 YAML 启动并完成一次聊天；1 分钟 soak（`-llama-binding own -kv-offload-mib 0`）VERDICT PASS，goroutine 与 fd 回到基线，会话在 TTL 后归零，失败率 0。`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task build:matrix`、`task docs:check` 通过。

**当时的回滚**　默认路径未变；删除开关或设为 `yzma`（YAML）并重启即可。热重载改变 `llamaBinding` 会替换模型实例（`reflect.DeepEqual` 比较配置），不会原地切换。

**限制**　设备与卸载表面已补齐，own 与 yzma 共用运行时解析后的设备、切分、层数与 VRAM 预算，见[设备与卸载绑定](#设备与卸载绑定2026-12-16)。GPU 上的 own 仍未在真机验收：CPU 主机只能验证设备枚举和缺卡时的明确失败。浮点一致性依赖同一 libllama、同一线程数与相同批形状，与对拍门禁的前提相同。

## 设备与卸载绑定（2026-12-16）

**背景**　自持 `llama` 绑定原先只加载 CPU，own 路径拒绝非零 `offload-layers`。公共包没有设备列表、张量切分和显存读数，既无法复现 yzma 的选卡语义，又可能让 llama.cpp 默认铺满所有可见设备。

**决策**　[surface.yaml](../llama/surface.yaml) 增加 `ggml_backend_dev_memory`、`ggml_backend_dev_backend_reg`、`ggml_backend_reg_name`、`llama_max_devices`、`llama_n_ctx_seq` 和 `llama_n_seq_max`；`llama_model_params` 的 `devices`、`main_gpu`、`tensor_split`、`n_gpu_layers`、`split_mode`、`load_mode` 已由生成器镜像。b13171 用 `enum llama_load_mode` 取代旧的 `use_mmap`/`use_mlock` 布尔字段，因此公开 API 暴露 `LoadMode`（mmap、mlock、两者、direct I/O、auto）。[llama.Device](../llama/llama.go) 带名称、后端、类型和空闲/总量快照，`Device.Memory` 刷新读数；`ModelParams.Devices` 接收同一 `Library.Devices()` 返回的设备，`TensorSplit` 在加载时校验并补齐到 `llama_max_devices()`，两者在 FFI 调用期间固定。设备句柄不属于本库或为空时返回 `ErrBadParam`。枚举 RPC 设备时跳过内存查询，避免按设备枚举触发网络往返。

**own 路径**　[runtime 选项解析](../internal/runtime/options.go) 不再拒绝 own 的 GPU 选项；[own.go](../internal/backend/llamacpp/own.go) 把自动选卡、Metal 规划、`-devices`、`-split`、`-split-mode`、`-offload-layers` 和 `-device-mib` 解析出的名称映射到本库句柄：只接受 GPU/IGPU 且排除 RPC，拒绝跨后端混选，单卡 `SplitModeNone`，多卡 layer/tensor 并把比例交给张量切分（row 只在 SYCL 上生效，其他后端回退 layer 并记录原因）；`MainGPU` 固定为 0。显存账本按同样的比例逐卡扣费，加载前后各读一次空闲量写入 `engine.Memory`，因此 `Status.placement` 与 yzma 一致。`offload-layers=0` 明确清空设备与切分并关闭 KQV/算子卸载；非零层数打开两者，与 yzma 相同。设备不存在、设备不是 GPU 或库只有 CPU 时在加载前报 `... found no GPU device ...` / `... no matching local llama GPU ...`。创建 context 后与 yzma 一样核对 `llama_n_seq_max`/`llama_n_ctx_seq`，设备放不下请求窗口时拒绝而不是越过可用 KV 解码。

**影响**　设备选择、切分和预算仍由 Infer 的放置与账本代码决定，两个绑定看到同一进程内注册的设备。隔离 worker 沿用现有探测与显式设备传递。公共包的 `Devices`/`Device.Memory`/`ModelParams` 是新增导出面，外部模块可直接使用；设备快照是驱动读数，不是分配记录。RPC 设备在两个绑定上都被排除。

**验证**　CPU 主机（b13171 linux-amd64-cpu）：`TestDevicesSurface` 枚举到设备 0 `CPU (CPU, cpu) free=265764175872 total=265764175872`；`TestOwnDeviceEnumerationLive` 走生产初始化器得到同一设备，并在该库只有 CPU 时确认 `GPU offload requested, but the own llama binding found no local GPU device; this library exposes CPU only`。`TestSelectOwnDevices`/`TestApplyOwnPlacement` 覆盖名称顺序、默认首卡、CPU/RPC/未知设备拒绝、单卡不切分、多卡 layer/tensor 与 SYCL 上的 row；`TestLlamaExplicitCPULayers` 覆盖 `-offload-layers 0`。own 的 CPU A/B、会话/前缀、批处理、隔离与 e2e 全部保持通过（`max_abs=0`）。真实 GPU 上的加载、驻留、输出与吞吐未验收；目标机器命令见 [GUIDE](../GUIDE.md#llamacpp-后端)。

**当时的回滚**　默认仍是 yzma；own 的 GPU 参数与 yzma 同源，删除 `-llama-binding own` 即回到原路径。绑定内部若需禁用卸载，设 `-offload-layers 0`。

## 嵌入、适配器与媒体迁移（2026-12-16）

**决策**　把生产 `own` 路径剩下的三个调用面接到已经由对拍门禁证明的公共 [llama 包](../llama/doc.go)：池化嵌入、LoRA 适配器与 mtmd 媒体。当时 yzma 仍是默认与回退；本节完成时 own 只剩 KV offload 需要 yzma，该项已由[下一节](#kv-分层卸载迁移2026-12-16)迁移。设备放置与卸载见上一节，内建模板渲染见[迁移门禁](#迁移门禁2026-12-16)。

**嵌入**　[own_embed.go](../internal/backend/llamacpp/own_embed.go) 与 yzma 的 `Embed` 逐条对齐：`add_special=true` 分词、`BatchTokens` 限制每次原生调用、256 序列与 8192 位置的切分、encoder-only 检查点走 `Encode`、读取上下文实际 pooling 后再取每序列池化向量并做 L2 归一化。公共绑定新增 `llama_pooling_type` 与 `Context.PoolingType`，所以 pooling 不匹配仍在原生调用前报错。聊天模型声明 pooling 时同时提供 Chat 与 Embed；encoder-only 检查点只提供 Embed，隔离 worker 沿用既有 `EmbedRequest`/`EmbedReply` 帧。

**适配器**　[own_lora.go](../internal/backend/llamacpp/own_lora.go) 复用 `inspectLoRA` 的 digest、`general.type`/`adapter.type`、基础架构与块号校验，再调用 `Library.LoadAdapter`；关闭时先释放适配器再释放模型。请求级选择沿用 yzma 的规则：带适配器的请求不进入共享 batch，而是用私有 KV 上下文并在回滚后 `SetAdapters`；scale 0 等价于基础权重。前缀缓存与会话的适配器/scale 变体键在运行时层，绑定无关，保持不变。

**媒体**　[own_media.go](../internal/backend/llamacpp/own_media.go) 镜像 yzma 的 `decodeMedia`：加载 mtmd 投影、检查 vision/audio、图像经新的 `mtmd_helper_bitmap_init_from_buf` 绑定从内存解码、音频按投影采样率重采样、按顺序构建文本/图像/音频部分并用 `mtmd_tokenize_from_parts`（新绑定）保留每个文本部分的 `parse_special` 语义，随后 `mtmd_helper_eval_chunks` 与逐步解码。媒体请求总是释放并重建上下文、不记录 token、返回 `cached=0`，因此和 yzma 一样绕过前缀缓存。模型实例内用一把锁串行 mtmd tokenize 与 eval（`mtmd_tokenize_from_parts` 没有文档化的线程安全保证）；媒体上下文只按其分块设置 `n_batch`，同一会话的后续文本请求在提交更大分块前会重建上下文，两条绑定都覆盖了这一点。媒体模板使用检查点的原生 `tokenizer.chat_template`，经 #87 绑定的 `Library.ChatApplyTemplate`/`Model.ChatTemplate` 渲染（模板名为 NULL 时取默认模板）；文本聊天仍用适配器模板。实测两种路径的媒体提示逐字节一致。

**生成器**　`script/llamagen` 增加 `unsigned char*` 参数支持（内存位图绑定需要），沿用 #87 的 `go_params` 位置覆盖与 `mtmd_input_part` 布局；`llama/surface.yaml` 的 `followups` 保持清空。

**验证**　Linux amd64 CPU、Go 1.27.0、b13171、Qwen2.5-0.5B/Qwen3-0.6B Q8_0、bge-small-en-v1.5 Q8_0、SmolVLM-256M Q8_0 与 astrotrust LoRA。`task parity` 10 pass、0 fail、1 skip（`lfm2-audio` 缺资产），其中 bge-embed 与 qwen25-lora 的向量/logits `max_abs=0`，smolvlm-vision 回答一致。`task e2e -- -only embeddings,vision,audio,lora -llama-binding=own` 3 pass、1 skip（音频资产未固定）、0 fail；embeddings 与 yzma 同为 dim=384、相近 0.882/无关 0.332，vision 回答 `"Red."`，LoRA 适配器改变输出且 scale 0 等于基础权重。当时新增的 `own_surfaces_live_test.go` 用生产加载器做 A/B（该文件随 yzma 一步切换删除，覆盖改由 parity 基线承担）：嵌入逐分量相等、适配器文本相同、视觉提示 token 与回答逐字相同。文本子集 `task e2e -- -only chat,chat-stream,tools,thinking,kv -llama-binding=own` 仍 5/5。1 分钟混合负载 soak（`-llama-binding own -embed-model bge -sessions 0 -kv-offload-mib 0`）VERDICT PASS：250 请求、0 失败、0 server error，goroutine 与 fd 回到基线。`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task build:matrix`、`task docs:check` 通过。

**限制**　GPU 设备放置与卸载已由上一节覆盖，但尚未在真机验收。本地没有 LFM2-Audio 权重与投影，音频用例按资产缺失 skip；own 与 yzma 的音频路径共用同一 `EvalChunks`/分块代码，但仍需在有资产的主机上补一次实测。KV offload 不在本节的限制内，已由[下一节](#kv-分层卸载迁移2026-12-16)迁移。

## KV 分层卸载迁移（2026-12-16）

**背景**　[分层 KV 卸载](prefix.md#分层-kv-卸载)把因槽满或显存回收而淘汰的前缀/会话 KV 暂存到主机内存或磁盘，命中时恢复。它的保存与恢复一直只由 yzma 的 `StateSeqGetData`/`StateSeqSetData` 提供，`own` 在选项解析阶段被拒绝。迁移完嵌入、适配器、媒体与设备放置后，这是 yzma 的最后一个调用面。

**绑定补齐**　[surface.yaml](../llama/surface.yaml) 增加五个符号：`llama_state_seq_get_size`、`llama_state_seq_get_data`、`llama_state_seq_set_data`、`llama_memory_seq_pos_max` 与 `llama_memory_clear`。公共包新增 `Context.StateSeqSize`、`Context.StateSeqGetData`、`Context.StateSeqSetData`、`Memory.SeqPosMax` 与 `Memory.Clear`。与 C 声明一致，状态缓冲区是 `uint8_t*`，Go 侧以 `[]byte` 传入，生成器无需额外覆盖。

**复用而非分叉**　[own_kv.go](../internal/backend/llamacpp/own_kv.go) 的 `ownKV` 实现与 yzma 相同的 `cache.Offloader`：负载前缀是 `sha256(指纹)`，恢复前校验前缀，位置数用 `MemorySeqPosMax` 核对。运行时层一行未改：指纹（模型摘要、后端、量化、设备、GPU 层数与切分、窗口、KV 类型）、隔离键、RAM/磁盘预算、进程主机账本、LRU、覆盖去重、写盘协程、占位、指标和 `Forget*` 删除路径全部共用。`Runtime` 选项不再拒绝 `own` 的 `OffloadMiB`/`OffloadDiskMiB`/`OffloadDir`。

**保留的保证**　恢复仍然延迟到 decode 时：`Restore` 只把负载挂在新状态上，创建 context（需要显存租约）后由 `applyPending` 调用 `StateSeqSetData` 并核对位置；失败时调用分层传入的 `failed` 回调计入 `restore_failures` 并清空序列，请求退回冷预填充而不是报错。`release`/`Dispose` 一并丢弃未应用的负载，避免媒体重建上下文时恢复过期状态。指纹摘要、负载 SHA-256、磁盘文件头与“读取不越过预期长度”的校验都在运行时层，未变。

**验证**　Linux amd64 CPU、Go 1.27.0、b13171、Qwen2.5-0.5B Q8_0，694 token 提示、单前缀槽、`-kv-offload-mib 256`；每条绑定跑主机层与强制写盘两次，每次冷算后由另一范围挤出、恢复再重复。own 主机层：冷算 3.96 s，恢复 0.44 s，复用 693/694 token，`Restores=3`、`RestoreFailures=0`；own 强制写盘：冷算 3.60 s，恢复 0.55 s，`Spills=2`。同机 yzma 主机层冷算 3.61 s、恢复 0.40 s，写盘恢复 0.52 s；两者输出与复用计数一致。[对拍门禁](parity.md#当前基线2027-01-02)新增 `qwen25-offload`：前缀 KV 拷出后关闭源上下文，恢复进新会话再重放尾部，恢复后的 logits 在两条绑定间逐位相同（`max_abs=0`，`task parity` 11 pass、1 skip）。`TestOffloadRestore` 的 `llama-host`/`llama-disk` 子测试覆盖上述耗时与计数；`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task build:matrix`、`task docs:check` 通过。

**限制**　GPU 上的卸载仍未在真机验收：CPU 主机的状态拷贝只覆盖 host 记忆体路径，设备后端由 llama.cpp 内部处理。跨绑定共用同一指纹，但两条绑定各自的实例使用独立的 `kv-*` 子目录，不会读到对方的文件；若运维把同一目录分配给两个进程，仍是未定义行为（既有约束）。

## 一步切换到自持绑定（2026-12-16）

**决策**　按用户指示（"我建议一步到位切换，SSOT"），取消"默认 auto → GPU 真机验收 → 删除 yzma"的分阶段计划，直接删除第三方绑定与选择器。自持公共 [llama](../llama/doc.go) 包成为唯一实现：`-llama-binding`、`spec.runtime.llamaBinding`、`CPUOptions.LlamaBinding`/`backend.Config.LlamaBinding` 全部移除，旧配置以 `removed: the self-owned llama binding is the only implementation` 失败。`go.mod`/`go.sum` 不再包含 `github.com/hybridgroup/yzma`。

**删除范围**　`internal/backend/llamacpp` 的 yzma 引擎、批处理、设备句柄、KV、LoRA、mtmd 与 parity 适配器删除；只保留共享的纯逻辑（`embedGroup`、`normalize`、LoRA GGUF 校验、`LayerRatios`、分割模式、媒体上限）并移到 `helpers.go`/`devices.go`，生产加载只剩 `Load` → `loadOwn`。`llama/parity_test.go`、`llama/chat_test.go` 的 yzma 半边删除或改为固定 golden；`script/e2e`/`script/soak` 去掉 `-llama-binding`；`script/llamaupgrade` 的行为段改为复用 parity 基线，`-emit-manifest` 随 yzma 模块定位一起删除。

**基线**　[benchmark/baseline/parity.json](../benchmark/baseline/parity.json) 记录贪心 token、文本/工具调用、logits 摘要、embedding 向量、媒体回答、前缀复用与卸载恢复结果和模型/投影摘要。`benchmark/parity.yaml` 的 `engines` 为 `{a: baseline, b: llamart}`，`required` 固定全部十二项（含 `lfm2-audio`）。详见[后端基线](parity.md)。

**验证**　Linux amd64 CPU、Go 1.27.0、b13171、Qwen2.5-0.5B/Qwen3-0.6B Q8_0、bge-small-en-v1.5 Q8_0、SmolVLM-256M Q8_0 与 astrotrust LoRA：`task parity:record` 11 pass/1 skip（音频资产未固定），随后 `task parity` 11 pass/1 skip；`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task build:matrix`、`task docs:check` 通过；完整 `task e2e` 与 1 分钟 soak 通过。GPU 路径未在真机验收，首次验收命令见 [yzma 退役记录](yzma-retirement.md#剩余风险必须真机验收)。

**残余**　环境变量 `YZMA_LIB` 作为运维目录名保留（也可用 `-lib`/`spec.runtime.library`）；`HISTORY.md` 中切换前的记录保留原叙述。

## 发行包与容器

发行包只含不依赖 CGO 的 Go 程序；容器负责把运行库和小模型放到可复现的位置。两者共用同一份构建产物和模型清单，避免“本地能跑、发布后少文件”。

**背景**　最终用户需要先编译才能运行，或者手工寻找匹配平台的动态库和权重。容器镜像与安装脚本各自复制一套逻辑时，版本、摘要和目录布局很容易分叉。

**决策**　[发布脚本](../script/release/main.go) 交叉构建 `linux/amd64`、`linux/arm64`、`darwin/arm64`、`windows/amd64`，用 `-ldflags -X main.version` 写入版本、提交和构建时间，输出归档、`SHA256SUMS` 和 `manifest.json`；每个归档重新解压并核对摘要，宿主平台还要执行 `--version`。归档显式写入文件权限，因此 Windows 主机也能产出可执行的 Unix 归档。macOS arm64 沿用 `task build` 的默认 metal 配置，其余目标为 cpu。镜像标签不能直接使用 SemVer 版本（Docker 标签语法不允许 `+`），所以发布脚本同时是版本到标签的唯一映射：转小写、把 `+` 换成 `_`（其他非法字符由版本校验直接拒绝），并用 `-print-docker-tag` 输出同一结果；CI 在归档和镜像之前用它解析标签，无法映射的版本在 `version` 任务直接失败，归档名和二进制仍保留原始版本。`install.sh` 解析 GitHub release，先校验摘要再安装到 `$PREFIX/bin`，默认拒绝 root；安装完成后的输出直接指向 `tingly-infer setup --yes`、`tingly-infer doctor` 和离线 `bundle import`，不再给出手写的 `-lib/-model` 示例。容器使用多阶段 `Dockerfile`，`slim` 只含二进制，`cpu` 额外内置固定 llama.cpp CPU 运行库与 SmolLM2 135M Q8_0，并在构建期用 `setup --yes --model smollm2-135m --dir /data` 一并生成 `/data/service.yaml`，因此模型与摘要只有目录一个来源；两者以 uid 65532 运行，`/data` 存放模型与运行库，`HEALTHCHECK` 访问排空层的 `/readyz`，设置了 `TINGLY_INFER_API_KEY` 时同时携带 bearer。服务新增 `-host`（或 `TINGLY_INFER_HOST`）以在容器内绑定 `0.0.0.0`，否则仍只监听回环。发布工作流中的第三方 action 固定在完整提交 SHA（发布任务持有 `packages: write` 与 `contents: write`，可变的版本标签一旦被上游改写就会执行未经审查的代码），`.github/dependabot.yml` 每周为 `github-actions` 与 `gomod` 成组提交次要/补丁更新，SHA 旁保留版本注释。

**影响**　发布产物不含权重和动态库，下载体积保持在几十 MiB；`cpu` 镜像约数百 MiB 并需要构建阶段联网。`/readyz` 由既有的排空包装层提供，本次不再新增路由，现有部署不受影响。安装脚本依赖 GitHub 或镜像站提供相同布局，镜像站通过 `BASE_URL` 指定。Windows 归档为 zip，需要 `unzip`。

**验证**　`task release` 在 Linux amd64 生成四个归档，重新解压后摘要一致，宿主归档执行 `--version` 得到写入的版本；`task docs:check`、`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过。`install.sh` 用本地文件服务模拟 release，验证摘要校验、拒绝 root 与安装路径，并确认安装后的输出只引导到 `setup`／`doctor`／`bundle import`。`cpu` 镜像重建后，`setup` 生成的 `/data/service.yaml` 在可用的 Docker 守护进程上以只读根文件系统启动，`/readyz` 返回 200 并完成一次聊天请求；跨平台镜像构建与 GPU 镜像不在本次验收范围。操作步骤见 [RELEASE.md](../RELEASE.md)。
