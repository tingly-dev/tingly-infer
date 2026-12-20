# 评测框架与模型基线

```text
YAML 套件（用例 + 检查） ─┐
                           ├→ 进程内 Runtime / HTTP worker → 逐用例检查 → 表格 + JSON 报告
已提交基线 JSON + 指纹  ──┘                                      ↓
                                                       阈值比较 → 失败退出码
```

[评测包](../internal/eval) 把“模型是否按预期回答问题、输出结构化 JSON、正确调用工具”做成可重复的回归检查。它和 [基准比较](benchmarks.md) 的分工不同：评测关注输出正确性与能力回归，基准关注延迟与吞吐；[后端对拍](parity.md) 关注两个 llama.cpp 绑定之间的数值一致。

## 评测什么

- `text`：中英文问答、算术、改写和指令遵循。
- `json`：`response_format` 约束下的 JSON 输出，以及 JSON Schema 校验和字段值检查。
- `tools`：单次/多次工具调用、required/forced/auto 三种模式、按声明的 `parameters` JSON Schema 校验返回参数（可拒绝多余键与 schema 回显），以及畸形工具 schema、非法 tool_choice、重名工具等拒绝路径。
- 其他套件（thinking、embed、LoRA、vision、audio、image）使用同一套 YAML 格式：消息块（text/image/audio）、`options.stop`、`options.thinking_budget`、`adapter`/`adapter_scale`、`kind: embed|image` 已由框架提供。
- `smoke`：4 个跨 text/json/tools 的快速用例，供 `script/check eval` 使用。

不做的部分（明确范围外）：主观质量或 LLM-as-judge 打分、任意脚本执行、延迟/吞吐测量、TB 网关协议与并发压力（分别由基准、网关测试和压力套件覆盖）、无固定摘要的在线模型下载（复用 `hfcache` 本地缓存与 `setup` 安装目录；统一入口只会自动获取 catalog 固定版本/大小/SHA-256 的条目或 MLX 参考锁定的提交）、数据中心规模服务。

## 套件格式与检查

完整字段说明和示例见 [`eval/README.md`](../eval/README.md)。要点：

- 套件文件 `eval/suites/<name>.yaml`，顶层 `suite`、`version: 1`、`models`（别名 `model_hint`）、`cases`。加载严格校验字段名与取值，未知字段、未知检查类型和缺失必填项都会指出文件、用例 id、检查名和字段。
- 用例 `{id, tags, kind, messages, options, checks}`。`kind` 默认 `chat`，也支持 `embed`（`texts`）和 `image`（`prompt`/尺寸/步数）。
- 消息 `content` 可以是字符串或块列表：`{type: text, text}`、`{type: image, path}`、`{type: audio, path}`；路径相对仓库根目录、禁止绝对路径和 `..`、运行时读取、单个媒体块上限 8 MiB（与运行时 `media.DefaultMax*Bytes` 一致）。进程内映射到 `infer.Message.Blocks`，HTTP 模式映射为 `image_url` data URI 和 `input_audio`。`models.audio_env` 指定一个环境变量，其值为仓库相对路径，会覆盖套件内所有音频块路径（用于指向本地录音）；环境变量未设置或为空时使用块内路径。
- 检查类型是封闭集合，不执行任意代码：`exact`、`contains`（`value` 必须非空）、`regex`、`json_schema`（内联 schema 子集）、`tool_call`（工具名 + 参数子集；可选 `validate_schema: true` 用同一声明式 JSON Schema 校验该工具名的每个返回调用——包括合法调用后的第二个同名调用，以及畸形/非对象参数，不能只验证第一个匹配调用就通过，且至少一个同名调用满足期望参数子集；`additionalProperties: false` 的封闭 schema 拒绝未声明键与 schema 回显；可用 `strict_args: true` 显式要求封闭世界，即使 schema 未关闭 `additionalProperties` 也拒绝未在 `properties` 中声明的键（但未约束子树不检查键：缺少 `items` 的数组、`items` 或属性为布尔 `true`/空 schema `{}`（含空 `properties: {}` 或 `minItems`/`minProperties`/`minLength` 为 0 等无效下界）、以及含未约束 `allOf`/`anyOf`/`oneOf` 分支的组合子，与 `validate_schema` 一致允许任意嵌套键）；字段未开启时保持原有子集语义不变，声明缺失、参数 schema 缺失或未知关键字在加载时报错）、`numeric`（target + tolerance）、`max_tokens`（finish_reason 与 token 数上下界）、`seed_hash`（重复运行输出哈希一致）。每个检查都有人类可读的 `name`，同一用例内唯一。`json_schema` 的对象 schema 可从 `json` 代码块或散文中的完整 JSON 值提取，提取时按根 schema 实际接受的顶层形状过滤（`type`/`enum`/`const`/组合子收紧形状，先出现的错误形状容器整体跳过、不误取数组内嵌对象或字符串内文本；围栏内解码成功但形状不符或被字段过滤拒绝的值会跳过并继续扫描后续散文/围栏，不会中断扫描；围栏内不是单一完整 JSON 的畸形/截断内容与闭合围栏之后的文本分开扫描，围栏内未闭合容器不会吞掉后续有效值；字段路径首段为数字时可接受数组根或对象根（数组索引或对象键，如 `0.value`），第一个容器缺少该字段时继续扫描后续容器，非数字路径仍在首个匹配容器停止，否则期望对象根；未闭合但语法上是合法 JSON 前缀的截断容器不进入，散文中像 JSON 的畸形容器也不会进入畸形容器内结构嵌套的子容器，以数字/点号、空格、引号片段/未闭合引号、全角冒号或其他开括号起始且后跟 JSON 形态值（数字需为完整数字形态而非散文中的数字词）的畸形对象键仍视作容器尝试而不提取其中嵌套值（后跟普通散文词或 `1 item` 这类散文数字的散落 `{` 仍跳过并继续寻找后续有效值），仅跳过非 JSON 的散落 `{`/`[` 或在字符串状态吞入的后续容器起点恢复（如引号内的杂散括号）；标量与其他非对象 schema（整数、字符串、数组、标量枚举/组合等，以及未声明 `type` 且仅有标量/数组关键字的未定型根 schema 如 `{minLength: 5}`/`{items: ...}` 和仅有 `not` 的根 schema；组合子分支中的此类未定型节点仍按可接受形状参与联合过滤）要求整段 trim 后的输出本身就是一个完整 JSON 值，因此 `42 because ...`、`{minLength: 5}` 从散文/围栏取数组或带围栏的标量输出不能通过；显式同时接受容器与标量的联合 schema 中围栏/散文提取只用于对象/数组候选，标量候选仍要求整段输出，带围栏标量一致拒绝。schema 数值类型（`type: integer`）、数值上下界与 `enum`/`const`/`uniqueItems` 用结构化精确十进制比较（符号、有效数字、十进制指数；任意精度且不展开十的幂，`1e999999999` 这类指数不会丢精度或分配巨大整数），超出 float64 范围的数字（如 `1e400`）不会被静默放过；schema 整数关键字（`minItems`/`maxItems`/`minLength`/`maxLength`/`minProperties`/`maxProperties`）也按精确十进制解析，`1e2` 等精确整数接受，分数、负数或超界值拒绝并给出 `out of range` 诊断；套件 YAML 中的 schema 数字（`json_schema` 检查、`options.response_format.schema` 与 `options.tools[].function.parameters`）按原始数字字面量转为 JSON 而非经 float64 往返，长小数与超大指数原样送入校验器（带引号标量仍为字符串）；`numeric` 无 `field` 时只在独立数字 token 中选择（不在 ASCII 字母/数字/下划线之后、不是 `GPT-4` 这类连字符名称后缀、也不是 `1.2.3` 这类点分版本的一部分；允许 `42ms`/`3.5s` 这类单位后缀和前导小数点 `.5`，句末点号/省略号后紧跟的数字（`Result.42`、`...42`）仍取点后数字，但拒绝 `0x2A`/`-0b101`/`0o17` 进制前缀、`1e` 不完整指数和 `2nd` 序数）：显式 `answer`/`答案` 提示（含 `final_answer`/`answer_value` 下划线标签）优先于次级 `result`/`results`/`total`/`结果` 提示（含 `total_count`，排除 `subtotal` 等标识符内部），因此末尾的 `Total time: 3` 不会覆盖 `The answer is 42`。提示后的数字查找限定在提示所在句内，后续句的数字不会满足前面的提示（如 `Result is unknown. 10 - 8 = 2` 不会取 10，而回落到等式并取 2）；纯标签分隔（如 `Answer:\n42`、`Answer:\nThe value is 42`）以及小数/常见缩写点（如 `.5`、`approx. 42`）不视作句界，但 `no.` 等普通句末词仍算句界。次级词提示与等式提示从右到左处理：词提示之后同一句内仍有独立数字时取第一个独立 token；否则等式提示（`equals`/`=`/`等于`，排除 `>=`/`!=`/`==` 等比较运算）取独立数字较少的一侧（并列取右侧；句末标点界定两侧，逗号/冒号只界定右侧）作为结果，因此 `17 + 25 = 42` 与 `42 = 6 * 7` 都取 42；逗号/冒号或左括号后带说明性文字（ASCII 或 CJK 字母均算说明文字，如 `42 (check: 10 - 8 = 2)`、`42, and note 1 + 1 = 2`、`总计 42（检查：10 - 8 = 2）`）的解释性子句中的等式取该子句前最后一个独立数字（子句前没有数字时回落到正常两侧选择，如 `（检查 10 - 8 = 2）` 取 2）；同一句内后出现的等式提示可胜过前面的次级词提示，不同句的等式不会覆盖前面句子的答案。都没有时取第一个独立 token；这样推理后的最终答案胜出，不被模型名里的数字、答案后的括号补充/单位换算或末尾无数字的提示词干扰；选中的溢出字面量及有 `field` 时超出 float64 范围的数字/数字字符串给出 `out of range` 范围错误而不是误报“找不到数字”或“不是数字”。有 `field` 时按 JSON 路径取值。`numeric` 拒绝非有限值：`NaN`/`Inf` 字符串与溢出数字失败，套件里的 `target`/`tolerance` 与 `options.temperature` 也必须是有限数。
- 拒绝路径用 `expect_error: <substring>` 表达：请求必须报错且错误消息包含该子串（不区分大小写），否则用例失败。
- `options.stop` 接受字符串或至多 4 个非空字符串，映射到 `ChatOptions.Stop` 和 HTTP 的 `stop`。
- `options.thinking_budget`：**0 表示关闭思考；正数表示启用思考并设置该 token 预算**，映射为 `EnableThinking = budget > 0`、`ThinkingBudget = budget`。HTTP worker 只有 `enable_thinking` 没有预算字段，正预算在 `--http` 下直接报错而不是静默丢弃。
- `options.adapter` / `adapter_scale` 映射到 `ChatOptions.Adapter` / `AdapterScale`；设置 `adapter` 而未给 `adapter_scale` 时默认 1，`0` 等价基础模型。适配器由 `models.adapter_env` 指向的 GGUF 在加载时注册进 `CPUOptions.Adapters`，并对读取到的文件计算 SHA-256 固定摘要（与 LoRA 实机测试相同）。`adapter_env` 未设置或为空时套件以明确原因跳过（退出码 0，报告含 `skipped`/`skip_reason`），不是加载错误；变量设置但文件不存在才是错误。`models.projector_env` 与 `models.adapter_env` 对 catalog、直接路径和 `env:VAR` 模型同样生效；直接路径/环境变量模型只有在其大小与 SHA-256 匹配套件 `catalog` 指向的模型时，才在未设置 `projector_env` 时回退到该 catalog 的已安装/缓存投影器，其他模型只用显式 `projector_env`。
- 未显式设置时默认 `temperature: 0`、`seed: 42`、`max_tokens: 64`；HTTP 请求也始终发送固定 seed，保证重复运行确定。JSON Schema 检查器支持确定性子集，未知关键字（如 `format`、`$ref`）在加载时拒绝，避免静默忽略约束。

## 运行与执行路径

统一入口是 `tingly-infer eval`，薄任务面是 `task eval`（另有 `task eval:record`、`task eval:report`、`task check:eval`；旧的 `task eval:perf` 与 `task bench:mlx` 保留为一行转发别名）。`task eval` 的变量映射到 Go 参数：`SUITE`（默认 `all`，可为逗号列表、`perf` 性能单独跑或 `none`）、`ENGINE`（`auto`/`cpu`/`llama`/`metal`/`sdcpp`/`mlx`）、`MODEL`、`PERF=1`、`REPORT=md|csv|json|table`、`OUT`、`PERF_COMPARE`、`PULL=0`、`OFFLINE=1`、`DRY_RUN=1`、`PROFILE`、`LIB` 和 MLX 变量；`--backend cpu|llama` 保留为 `--engine` 的兼容别名。平台差异、库路径、模型路径和任务条件全部在 Go 编排器 [`internal/evalrun`](../internal/evalrun) 中处理，Taskfile 不做 shell 条件分支。

- **平台与运行时库解析**：按 `GOOS/GOARCH` 生成目标（如 `linux-amd64-cpu`、`darwin-arm64-metal`），在 `lib/<llama tag>/<target>`、`lib/sdcpp/<version>/<target>`、`lib/mlx/<version>/darwin-arm64` 中查找已安装并校验 receipt 的库；`LIB`/`LLAMA_LIB`/`YZMA_LIB`/`INFER_LIB`、`SDCPP_LIB`、`MLX_LIB` 可显式覆盖。llama.cpp 在 macOS arm64 优先 Metal、其余默认 CPU，`PROFILE=cpu` 可在 Mac 上选择 llama.cpp CPU；`ENGINE=metal` 明确要求 Metal，在不支持的平台上给出清晰原因。缺失的固定运行时在 `PULL=1`（默认）且非离线时自动安装（llama.cpp 走内部安装器，sd.cpp/MLX 走固定脚本），`OFFLINE=1`/`PULL=0` 时绝不下载并给出对应 `*:fetch` 任务或 `--library`/`LIB` 提示。
- **套件到引擎与模型的解析**：`ENGINE=auto` 按套件内容和 catalog 硬件类别选择引擎，而不依赖套件名：`kind: image` 或图像 catalog 模型走 `sdcpp`；embedding/vision/audio catalog 模型、`kind: embed`、`projector_env`/`adapter_env` 或媒体块走 `llama`；其余走 GoInfer CPU（`cpu`）。显式 `ENGINE` 只运行兼容套件，其余套件在表格与 JSON 中以原因跳过（例如 `requested ENGINE=cpu`）。省略 `--model` 时每个套件使用自己的 `models.catalog`，性能轨迹使用 catalog 默认模型；`--suite all` 因此可以一条命令跑完本机适用的文本、嵌入、多模态和图像套件。模型解析顺序为套件 `env` 提示 → 安装目录 → 离线 HF 缓存 → 允许拉取时按 catalog 固定版本/大小/SHA-256 通过 `hfcache`/`modelfetch` 下载到安装目录（遵守 `HF_ENDPOINT` 与缓存设置）；不存在的模型/库/引擎导致该套件跳过，全部无法运行时退出码 3（`no suite could run: ...`），而 `adapter_env` 未设置这类有意跳过保持退出码 0。`--http` 下不拉取本地资产，只做可选的离线身份补充。
- **性能与 MLX 轨迹**：`--perf` 或 `--suite perf` 复用 `internal/evalperf` 并以同样的模型/库解析构建参数；`auto` 沿用原语义（已安装可用 llama.cpp 时用 llama，否则 GoInfer CPU），显式 `cpu`/`llama`/`metal` 固定引擎并在允许时准备库。`ENGINE=mlx` 跳过质量套件并调用既有 `internal/backend/mlxgo` `TestPerformance`（`MLX_DEVICE=gpu|cpu`，输出沿用 `artifact.PerfOutputPath` 的统一版本化路径 `eval/perf/<model>.<hardware>-mlx-<version>-<threads>t.json` 与 `tingly-infer/bench-mlx-v1` 自描述元数据，`OUT`/`MLX_OUT` 可覆盖）；MLX 仓库必须有精确 revision（提交参考 `script/mlxexport/refs` 或 `REVISION=<commit>`）才会自动下载，未锁定且开启拉取时直接拒绝。`--report md|csv|json` 在运行后复用 `evalreport` 渲染只读基线对比报告；`--dry-run` 只打印解析出的套件/模型/引擎/库计划，不下载不运行。
- **默认进程内执行**：复用生产路径 `Runtime.Chat` / `Runtime.Embed` / `Runtime.GenerateImage`；带投影器或 LoRA 适配器的模型自动使用 llama 后端，`sdcpp` 引擎需要 stable-diffusion.cpp 目录或共享库文件。每个套件只按自己的 `models` 提示解析模型、投影器和适配器；解析出相同配置（路径、投影器、适配器、后端、窗口）的套件共享同一个已加载引擎，适配器或投影器不同的套件使用各自隔离的实例。直接路径或 `env:VAR` 的图像模型通过文件头识别（GGUF 无 `general.architecture` 或 `sd*`/`stable-diffusion*`/扩散模型系列架构，或 safetensors），从而打开图像运行时而不是文本运行时。
- **选择与跳过规则**：`--suite all` 配合 `--model X` 时，catalog 指向其他模型的套件会被跳过并给出原因（报告中 `skipped: true` 与 `skip_reason`），不会拿 X 去跑；路径/环境变量模型若大小与 SHA-256 匹配某个 catalog 主文件，则视为该 catalog 模型。显式指定套件名时不会因 catalog 不同而跳过，但仍会因所请求引擎或必需库不可用而跳过并给出原因。
- **HTTP 模式**：`--http` 走 worker 的 OpenAI 兼容路由（`/v1/models`、`/v1/chat/completions`、`/v1/embeddings`、`/v1/images/generations`），设置了 `TINGLY_INFER_API_KEY` 时附带 Bearer 凭据。每个套件解析本地补充指纹（模型/投影器/适配器摘要与量化）前都会清空共享 `HTTPEngine` 的上一套件身份；某个套件本地解析未命中（如 worker 服务的是本地没有的模型 ID，或未安装的 catalog 模型）时仍继续运行，指纹省略本地摘要且不会继承前一个套件的身份或 hints。但显式本地覆盖（`adapter_env`/`projector_env` 指向不可读文件，`env:VAR`/环境变量模型未设置或指向不可读文件，或显式模型文件路径不存在）解析失败属于操作错误，不吞掉：按不可用退出码 3 报错并点明变量或文件（其他覆盖错误如适配器哈希失败退 1）。`--http` 不能与 `--engine`/`--profile`/`--library`/`--quant`/`--context`/性能参数组合。
- **输出**：stdout 表格（suite、passed/total、通过率、按 tag 统计），失败用例的检查明细（含 `expect_error` 失败），比较时打印逐用例 delta；`--json` 写 `tingly-infer/eval-report-v1` 信封。`--json -` 时 stdout 只有 JSON 文档，表格、基线录制提示、跳过提示、解析/准备日志、性能与报告输出等所有诊断行都写到 stderr，避免破坏 JSON。退出码：0 成功（含有意跳过与录制），1 普通运行有用例失败 / 比较越过阈值 / 运行错误（如模型文件损坏），2 用法错误，3 模型不可解析、缺少所需的 llama.cpp / stable-diffusion.cpp / MLX 运行时或本机没有可运行套件。

## 基线与指纹

基线保存在 `eval/baselines/<suite>.<model>.<engine>-<version>.json`，包含分数摘要（含 tag 与硬检查计数）、逐用例结果（各检查结果、输出预览与哈希）和指纹：`model_sha256`、`quant`、`engine`、`engine_version`、`runtime_version`、`config` 快照（模式、后端、默认温度/seed/max_tokens、count、上下文等）、`hardware`（CPU 型号、核数、内存、GPU 或 `none`）、`os`、`date`；多模态模型可附带 `projector_sha256`、`adapter_sha256`。指纹类型与 eval-perf、bench-mlx、bench JSONL 共用 [`internal/artifact`](../internal/artifact/artifact.go)，新录制的基线还会写入可选自描述字段 `model_name`、`model_family`、`os_version`、`arch`、`go_version`、`module_version`；旧基线缺少这些字段仍可读取和比较（见[自描述产物](benchmarks.md#自描述产物统一元数据)）。主机检测经共享探针，macOS 上同样能记录 CPU、内存与系统版本。

文件名必须能直接区分引擎版本（用户决定，2026-12-18）：`<engine>-<version>` 中 `goinfer-cpu` 取构建内 GoInfer 模块版本（`go.mod`，如 `v0.27.0`），`llama` 取 llama.cpp 发布/构建 tag（如 `b13171`、`b13368`），`sdcpp` 取 stable-diffusion.cpp 版本/提交或固定发布 tag（`master-1247-bb5af6a`），`http` 服务端未暴露版本时记为 `unknown`。硬件、OS、量化与运行配置留在指纹而不是文件名：它们跨机器变化且只作告警，而引擎版本是升级后必须保留历史对比的维度；键做安全字符清洗并保持简短。录制到目录时写入版本化文件名，新引擎版本生成新文件而不覆盖旧版本；显式 `.json` 路径仍写指定文件（按可运行套件数判断：只有一个可运行套件时即使另有被跳过的套件也写该文件，不会把 `.json` 路径当成目录；`--baseline` 的单套件限制同样只计可运行套件）。默认 `--compare` 解析顺序：1) 当前引擎与版本的精确文件；2) 同套件同模型按 `date` 最近录制的版本化基线，优先同引擎，其次其他引擎；3) 旧的未版本化 `<suite>.<model>.json`。走 2/3 时打印 `note:` 行点明缺失键与所选文件/版本，指纹告警同时报告 `engine_version` 不一致；无匹配则失败并给出期望路径。已有基线已于 2026-12-18 迁移为版本化文件名：GoInfer CPU 为 `goinfer-cpu-v0.27.0`，旧 llama 基线保留为 `llama-b13171` 并在旁边新增 `embed.bge-small.llama-b13368.json`，图像为 `sdcpp-master-1247-bb5af6a`。升级引擎后重新录制到 `eval/baselines` 即可并存，再用 `eval-report` 比较新旧文件。性能报告同样在文件名（`eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json`）与指纹 `engine_version` 中区分引擎版本，`eval-report` 的性能表头也输出 `engine_version`；已有性能报告已按相同规则迁移（GoInfer `v0.27.0`、llama.cpp `b13171`）。

用户决定（2026-12-17）：基线可以提交，按当前机器生成并写清配置，未来同样处理。因此指纹记录的是一次具体运行的可复现实验配置：同一模型、量化、引擎、引擎版本、运行时版本、配置与硬件。指纹缺失或不一致（含旧基线没有指纹）只打印 `warning:` 并写入 `fingerprint_warnings`，**不阻止运行或比较**；比较忽略 `date`。缺失字段告警只针对该运行类型有意义的字段：文本 GGUF 引擎（`goinfer-cpu`、`llama`）要求 `quant`；图像（`sdcpp`）与 HTTP worker 基线允许空 `quant`，HTTP 的 `model_sha256`/`quant` 属于可选本地补充信息，只在双方都有值时比较差异。图像（`sdcpp`）指纹的 `config` 也只记录适用于图像种类的字段（`mode`、`engine`、`count`、`default_seed`），不记录 `backend`/`compute_quant`/`context` 与聊天默认参数，避免无关字段造成虚假匹配告警。重录基线是一次需要审阅的代码变更（像改测试一样看 diff）。

## 基线对比报告

`tingly-infer eval-report`（`task eval:report`）是只读报表命令：输入任意多个已提交或临时的质量基线（`tingly-infer/eval-baseline-v1`）、性能报告（`tingly-infer/eval-perf-v1`）、MLX 基准报告（`tingly-infer/bench-mlx-v1`，也兼容无 schema 的旧 MLX bench JSON 并在输出中标注 legacy）与分词器基准报告（`tingly-infer/tokenizer-bench-v1`），按顶层 `schema` 自动识别类型，输出终端对齐表格（`table`）、Markdown（`md`）、CSV 或 JSON（`tingly-infer/eval-comparison-v1`）。`--format auto`（默认）在 stdout 为交互终端时选 `table`，管道/重定向或 `--out` 时选 `md`，因此屏幕可读且脚本输出仍是 Markdown；显式 `--format` 始终生效。无 `--files` 时默认扫描 `eval/baselines/*.json` 与 `eval/perf/*.json`（版本化基线同样被 `*.json` 覆盖；MLX bench 默认也写在这里）；`--files` 支持重复与逗号分隔的路径/通配符，`--label NAME=路径|通配符` 或按输入顺序的位置标签给列/行命名，未标注时取包含版本的文件名词干，`--out` 写入文件，`--cases` 把质量表切换为按套件分组的逐用例 pass/fail 矩阵（用例 id 取并集，缺失为 `-`）。质量表新增引擎版本列（Markdown 为 `engine version`、终端为 `engine ver`、CSV 为 `engine_version`、JSON 为 `engine_version`），便于并排比较同一套件/模型的旧版与新版引擎基线；例如 `--files 'eval/baselines/embed.bge-small.*.json' --label before=...b13171.json --label after=...b13368.json`。MLX 基准以 `## MLX benchmarks` 段落显示模型/仓库/revision/家族/量化、引擎与版本、运行时、系统版本、硬件与 loadavg、config，并按提示长度给出 TTFT、prefill/decode 吞吐与峰值内存指标。分词器基准以 `## Tokenizer benchmarks` 段落显示语料摘要、模型/引擎/版本/运行时、硬件与 loadavg、config、各后端状态与 parity 计数、备注，并按 `tokenizer.<后端>.<指标>`（语料汇总的 encode/decode 吞吐、ns/token 与 Go 分配/token）并排列出各基线；JSON 在 `tokenizer` 字段给出标签、指纹、模型、语料、后端汇总与指标，CSV 要求单一类型时可单独输出分词器表。

选择与约束：

- 只读，不重写原始基线 JSON，不添加时间戳；输出按（标签，套件，模型，文件）确定性排序，重复标签在所有表格与 CSV 中加 `#2` 后缀（JSON 同时保留原始 `label` 与唯一 `column`）。
- 终端 `table` 格式：质量表以对齐列显示标签、套件、模型、passed/total、通过率、硬检查、引擎、引擎版本、量化、后端、上下文，每行下方缩进显示文件、OS/硬件与排序 tags；`--cases` 输出对齐的按套件用例矩阵；性能表列宽对齐，表头元信息保留。Markdown `md` 适合粘贴到 issue/文档，CSV 适合表格工具，JSON 供脚本使用。
- 质量表每个基线文件一行：标签、文件、套件、模型、OS、硬件摘要、引擎、引擎版本、量化、后端、上下文、passed/total、通过率、硬检查 passed/total 与按 tag 排序的计数。`--cases` 的行按套件与用例 id 排序，列只含该套件的基线（CSV 为单个 `suite,case,...` 有效矩阵，跨套件基线填 `-`）。
- 性能表以指标为行（复用 `evalperf.Report.Metrics()` 的冷启动、TTFT 16/128/1024、解码、RSS、模型切换、并发退化、缓存收益、磁盘与稳定性）、所选性能基线为列，单元格为 `中位数 (最小-最大) 单位`，无重复时只显示中位数；毫秒行任一基线中位数 ≥1000ms 时整行换算为秒并在 unit 列标明。Markdown 表前给出每条基线的模型、引擎、量化、运行时、OS、日期、硬件、loadavg 与 config 行，指纹含新可选字段时另起 `metadata:` 行（`model_name`、`model_revision`、`model_family`、`os_version`、`arch`、`go_version`、`module_version`）；JSON 保留指纹、模型信息与全部原始指标数值。
- MLX 基准表列出加载耗时与按 prompt token 数的 TTFT、prefill/decode 吞吐、MLX 峰值与 RSS 峰值（单样本 n=1），Markdown/终端表头给出模型、引擎版本、系统版本、硬件、loadavg 与 config；JSON 在 `bench` 字段并列，保留指纹、模型信息与全部指标。
- 分词器基准表以每个后端一行语料汇总指标（encode/decode tok/s 与 ns/token，Go 后端附加 allocs/token 与 B/token），Markdown/终端表头给出语料摘要、模型、引擎/版本/运行时、硬件、loadavg、config、后端状态/parity 与备注；JSON 在 `tokenizer` 字段并列，保留指纹、模型、语料、后端汇总与全部指标。
- 同一调用混合多类时终端表格与 Markdown 拆分为质量、性能、MLX 基准与分词器基准各段，JSON 的 `quality`/`perf`/`bench`/`tokenizer` 字段并列；CSV 每个文件只容纳一张表，混合两类及以上直接报错并提示用 `--files` 选择单一类型或改用 md/json，保证输出始终是单一有效 CSV（标准表头与一致列数）。
- 格式错误、未知或缺失 schema 的文件直接报错并指出文件路径；通配符无匹配也报错。CSV 使用标准库 `encoding/csv` 保证转义与稳定列序。

验证：`internal/evalreport` 覆盖质量表与用例并集/缺失、两条性能基线的中位数与波动及 ms/s 换算、MLX 基准（含旧 M2 Max 格式）加载与 md/table/csv/json 输出、分词器基准（`tingly-infer/tokenizer-bench-v1`）加载与 md/table/csv/json 输出、md/csv/json 快照、通配符展开与标签分配、格式错误/未知 schema 报错、混合类型拆分与输入顺序无关的确定性；`cmd/tingly-infer` 覆盖默认发现、`--files`/`--label`/`--format`/`--out`/`--cases` 与退出码。`script/check all` 运行全部测试与文档检查。

## 阈值

`--compare` 使用固定阈值，不按套件配置：

1. 硬检查（`json_schema`、`tool_call`）必须保持 100%：基线中通过的硬检查必须继续通过；删除硬检查或改变其类型同样越界；硬检查通过数量不得下降；基线硬检查为 100% 时当前运行也必须 100%。基线没有任何硬检查也不能绕过该门控：若当前运行包含硬检查且有失败（未达 100%），比较失败并报 `baseline has no hard checks; current hard checks must be 100%`。
2. 其他检查通过 pass 数门控：只有套件通过用例数下降才失败；新增失败用例若未减少通过数不单独失败。
3. 输出哈希变化会被报告（`output changes N` 与逐用例标记），但不触发失败；指纹告警同理。

比较仍打印改进、回归、新增、缺失用例和检查状态变化。跳过（skip）的套件不参与比较或基线写入。

## 留出规则

仓库中的套件是公开的回归套件，可以公开修改并显式重录基线；基线如实记录模型在该配置下的结果（包括失败）。不能用“基线有失败”作为放宽检查的理由。评估未参与调参的模型或配置时原样运行并报告；私有留出提示词在发布前不进入仓库，需要新能力时新增用例 id，而不是修改旧用例以推高分数。

## 检查集成与验证

- `script/check eval` 运行 `eval/suites/smoke.yaml`，模型来自 `TINGLY_EVAL_MODEL`、`TINGLY_QWEN` 或 `qwen2.5-0.5b`（缓存/安装目录）。本机实测约 7 秒（含 `go run` 编译与模型加载），因此加入 `all` 快速集；没有本地权重时该检查报告 SKIP（`all` 以退出码 3 结束并说明原因），CI 的 `test` 作业仍逐个调用各检查。`script/check` 文档与 `Taskfile.yml` 同步列出 `eval`、`check:eval`。
- 统一入口与解析器测试（`internal/evalrun`）：用伪平台（Linux/macOS、CPU/Metal/MLX/SD）、伪环境变量与伪安装器覆盖自动引擎分类、macOS Metal 优先与 `PROFILE=cpu`、缺失库/模型的自动安装与离线/`PULL=0` 拒绝、`DRY_RUN` 不下载不安装、`ENGINE=` 变体与跳过原因、性能轨迹引擎选择、MLX 固定提交/拒绝未锁定仓库/仅 macOS arm64、HTTP 不拉取与 catalog 不匹配跳过；`internal/eval` 另有固定 catalog 文件的自动拉取、dry-run、离线与 `HF_HUB_OFFLINE` 测试；`cmd/tingly-infer` 覆盖统一 dry-run 计划、`--suite perf`、`--report` 与离线不可用退出码。原有单元测试覆盖：八类检查的通过与失败路径（含 `contains` 空值拒绝、`numeric` 拒绝 NaN/Inf、`tool_call` 的 `validate_schema`/`strict_args` 通过/多余键/schema 回显/类型错误/缺少必填/开放 schema 封闭校验/无 `items` 数组及布尔 `true`/`{}` 未约束子树放行/加载错误/多次同名调用逐一校验）、JSON Schema 子集校验器与对象/标量提取规则（含先数组后对象、按 schema 接受形状过滤、围栏错误形状/被拒值后继续扫描及畸形围栏分开扫描、未定型关键字与 not-only schema 整段校验与组合子形状、混合联合 schema 拒绝带围栏标量、截断与畸形容器及畸形对象键（含点号/引号/全角冒号/未闭合引号）内嵌值和引号内字符串值不提取、非 JSON 散落括号及字符串状态吞入括号的恢复、数字首段字段读取对象键（含 `0.value`）或数组索引并在缺失时继续扫描后续容器）、YAML schema 原始数字保真（精确小数上下界、`1e400`/超大指数、带引号数字字符串、前导零/八进制/正号/`5.e400` 等 YAML 数字形态、`<<` 合并键与覆盖优先级、重复键拒绝、别名展开预算、`response_format.schema` 原始 JSON 与 null/布尔 schema 形态）、越界数字的任意精度十进制上下界/枚举/唯一性/整数判断（含 2^53 附近边界、长小数、`1e400` 与超大指数）、`numeric` 独立数字提取（模型名、单位后缀、前导小数点与句末点号/省略号、等式两侧、显式答案优先于 total、下划线标签、提示限定同句与标签换行/缩写点、中英文解释性等式含括号回落、比较运算、负数进制字面量与溢出范围错误）与 schema 尾随 token 拒绝、套件 YAML 严格校验（未知检查类型、未知字段、非有限 numeric 参数与 temperature、媒体块路径与尺寸、hint/adapter）、进程内与 HTTP 执行（含 fake HTTP server 的请求载荷与错误路径、跨套件 identity 重置）、`seed_hash` 重复与 `-count`、embed/image 观测、图像模型路径识别、路径/env 模型的 projector/adapter/audio_env 提示、直接路径图像模型与缺失库退出码 3（含各平台 llama 库文件名）、基线录制/比较/阈值越界（含零硬检查基线门控）、按运行类型适用的指纹告警与图像指纹 config 字段、CLI 退出码与跳过逻辑（含 `--suite all` 的 catalog 不匹配跳过与 `--json -` 纯 stdout）、`eval/README.md` 套件表与文件一致性。版本化基线命名与默认解析（精确版本、同引擎旧版、跨引擎最新、旧未版本化回退、缺失报错）、`engine_version` 指纹告警与报告列也有单元测试覆盖。
- 本机基线使用 GoInfer CPU（`--backend cpu --quant auto`，Q8_0 权重，Linux x86_64，80 核 Xeon E5-2698 v4，248 GiB 内存）录制：`text` 19/20、`json` 11/12、`tools` 20/20、`smoke` 4/4；再次运行 `--compare` 输出全部 OK 且 `output changes 0`。SmolLM2-135M 仅支持 llama 后端，未用 GoInfer CPU 录制。
