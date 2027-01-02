# Tingly Infer 实验记录

早期记录保留当时的 TB 提交号，部分早于变基。拆分时以[逐提交对照表](.design/commits.md)为准。当前运行方式见 [README](README.md)，
技术取舍见 [DESIGN](DESIGN.md)。后续实验请追加记录，保留原有测量条件。

| 日期 | 提交 | 验证范围 |
| --- | --- | --- |
| 2026-12-12 | `6f6158838` | M0，TinyStories 纯 Go 前向计算，llama.cpp 对照后端加载 Qwen2.5 |
| 2026-12-12 | `c436fcc54` | M1，GoInfer CPU 接入 Qwen2.5，多轮对话、采样、SSE 与 Box 客户端回归 |
| 2026-12-13 | `0ac8dfa62` | M2，摘要识别 Qwen3-0.6B，按请求启用思考，验证输出截断 |
| 2026-12-13 | `9df45a30c` | M2，双模型并行、目录重载、失败回滚、在途请求排空 |
| 2026-12-15 | 本分支 | 优雅排空、就绪探针、SIGTERM 时序与强制退出；音频输入（mtmd） |
| 2026-12-15 | 本分支 | 端到端冒烟矩阵（script/e2e、task e2e）：19/19 通过 |
| 2026-12-15 | 本分支 | 旧补全 `/v1/completions`（Raw 绕过模板）与嵌入重排 `/v1/rerank` |
| 2026-12-16 | 本分支 | 工具调用重放的分词一致性（Qwen2.5 / Qwen3 42/42） |
| 2026-12-16 | 本分支 | 自持绑定聊天模板渲染：合成 GGUF 与全名单对 yzma 逐字节一致 |
| 2026-12-16 | 本分支 | 冷启动：摘要与解析重叠、信任目录摘要缓存、组件并行、惰性分词器；记录前后对比 |
| 2026-12-16 | 本分支 | 分层 KV 卸载迁到自持绑定：恢复 logits 逐位一致，694 token 恢复 0.44 s / 重算 3.96 s |
| 2026-12-16 | 本分支 | 引擎横向对比 `task bench:backends`：yzma / own / GoInfer CPU 基线（5 轮，128/1022 token） |
| 2026-12-16 | 本分支 | hfcache 分片并行下载：默认 4 路上限 16，假服务器 3.3×，真实网络受总带宽限制 |
| 2026-12-16 | 本分支 | 音频对拍转正：LFM2-Audio 权重/投影从缓存解析，WAV 入库；12/12 pass |
| 2026-12-16 | 本分支 | 发行包与容器：四平台归档 + SHA256SUMS/manifest、install.sh、slim/cpu 镜像冒烟 |
| 2026-12-16 | 本分支 | 安装器衔接 setup/doctor/bundle；cpu 镜像改由 setup 从目录生成配置与下载计划，重建后冒烟通过 |
| 2026-12-17 | 本分支 | 本地性能评测 `task eval:perf`：独立 `internal/evalperf`，基线写入 `eval/perf/`，含指纹、阈值比较与真实机测量 |
| 2026-12-18 | 本分支 | 操作系统内存压力响应：探针、滞回/节流策略、空闲模型 LRU 卸载与前缀/offload 回收、健康检查与指标 |
| 2026-12-18 | 本分支 | llama.cpp 升级到 v1.2.0（b13368）：upgrade-check `GO`，对拍逐值一致，e2e/soak/eval 通过 |
| 2026-12-19 | 本分支 | 纯 Go MP3 解码：`input_audio` format `mp3`、`audio/mpeg`、参考 PCM 容差与 fuzz、LFM2-Audio 实测 |
| 2026-12-19 | 本分支 | 自持纯 Go 分词器（公共 `tokenizer` 包）：Qwen2.5/Qwen3/SmolLM2 参考 42/42，llama3 合成夹具 15/15；模型层/模板/生成层/MLX 脚本迁移 |
| 2026-12-20 | 本分支 | 分词器大模型覆盖（无权重）：Qwen2.5-7B、Qwen3-8B、Qwen3.5-27B、Llama-3.1-8B、Gemma-3-27B、Mistral-Small-3.1-24B 的 tokenizer-only 参考 id+decode 一致；新增 Qwen3.5 组合记号预分词与 Gemma SPM Split 校验、`task tokenizer:fetch`/`tokenizer:conformance` |
| 2026-12-27 | 本分支 | 自研 `internal/chat` 取代 `goinfer/chat`：census 金样全量一致，五个评测套件对基线输出变化 0 |
| 2026-12-28 | 本分支 | 工作流 G：删除 GoInfer/aikit 依赖，go 行降为 1.26；上游行为录为 testdata，check all、交叉构建、race、真机冒烟、limit（含 vdevice）通过 |
| 2026-12-21 | 本分支 | 语音转文字：whisper.cpp b5907 的 purego `whisper` 绑定、`script/whisper` 安装器、catalog `speech` 模型与 `task whisper:transcribe`；CPU 实测 small 模型转写夹具 |
| 2026-12-21 | 本分支 | OCR（Qwen2.5-VL-3B）：目录条目、`task ocr`、`ocr` 套件 8/8 与 CPU 基线；640×360 单图编码 6.9 s、推理 12–16 s |
| 2026-12-22 | 本分支 | OCR 轻量化：Qwen3-VL-2B Q8_0 8/8、64 s / 2.7 GiB 取代 3B 成为默认（3B 131 s / 4.4 GiB）；评估 HunyuanOCR（8/8 但许可限制）、LightOnOCR-2（4/8）、GLM-OCR（模板不可解析）、PaddleOCR-VL/dots.ocr/DeepSeek-OCR/Qianfan-OCR（更重或需布局运行时）、GOT-OCR2/PP-OCRv5（无 llama.cpp 路径） |
| 2026-12-22 | 本分支 | OCR 轻量化（GLM-OCR）：Jinja 沙箱通用支持 `macro`（64 层深度预算）与字面量哨兵前缀；新增 `glm-ocr`（Q8_0 + Q8_0 投影，MIT）并设为 OCR 默认；同套件 8/8、63 s / 1.6 GiB（Qwen3 64 s / 2.7 GiB，3B 131 s / 4.4 GiB） |
| 2026-12-26 | 本分支 | 逐层设备需求：GGUF 张量表逐层权重、输出头与输入层，按 llama.cpp 层分配求部分卸载深度与多卡份额；本地 4 个 GGUF 张量字节与文件数据段一致 |
| 2026-12-26 | 本分支 | vdevice V4：多机故障（node-leave/join、partition）、跨节点流水线、`vdevice predict` 与 `vdevice calibrate`；M2 Max CPU 基线校准后解码误差 0%、TTFT −18%..0% |
| 2026-12-27 | 本分支 | 多卡模拟与 plan 修正：MoE 只读路由专家、PCIe 归约经主机中转、plan 逐卡行扣主机专家、`vdevice predict` 显存检查与专家/KV 参数、单 GGUF 在 vdevice 上自动放置、`mac-m2max-32g`（含拟合 disk） |
| 2026-12-27 | 本分支 | 多卡后续：真机单 GGUF 不加 `-keep-alive` 也自动放置；`plan -vdevice` 检查模拟主机内存、纯 CPU profile 按 CPU 计划；32 GB Mac 的 Metal 预算改为 21.3 GiB（profile 与 setup 探测） |
| 2026-12-27 | 本分支 | 移除 GoInfer CPU 后端：不再有纯 Go 推理回退，GGUF 只走 llama.cpp，无原生库时用 vdevice 模拟引擎；llama.cpp b13368 CPU 真实权重实机测试通过，`script/check eval` smoke 4/4 |
| 2026-12-27 | 本分支 | chat 渲染修正移入 `internal/chat`：Qwen3 关闭思考的历史轮按原文渲染、ChatML 空 content 工具调用不再多换行；删除适配层补丁，census 65 个用例按差异更新，评测输出变化 0 |
| 2026-12-28 | 本分支 | 平台验证 `task validate`（`script/validate`）：预设自动探测，单一 Markdown/JSON 报告；linux-cpu 16 pass/11 skip，vdevice 13 pass/14 skip |
| 2026-12-29 | 本分支 | 实机测试与 eval 确定性化：回显提示 + `echo` 宽松检查，`script/evalmargin` 量近乎平局；text 20/20、json 12/12、thinking 20/20，validate 已知问题清空 |
| 2026-12-29 | 本分支 | `task validate STEPS=live-test RUN=...` 单独复验指定 live 测试；报告里每个失败测试各自附断言行 |
| 2027-01-02 | 本分支 | llama.cpp 升级到 v1.3.0（b13865）：upgrade-check `GO`，对拍逐值一致，eval 10 套件 0 输出变化，e2e（含音频）/soak/live 测试通过 |


## 2027-01-02 · llama.cpp 升级到 v1.3.0（b13865）

稳定标签 v1.3.0 的 `nightly-tag.txt` 指向 b13865（标签目标提交 `f1abd29b`）。Linux amd64 CPU、Go 1.26.12、CGO_ENABLED=0：

- 首次 `task llama:upgrade-check VERSION=b13865` 报 `NO-GO`：`llama_version()` 变为 `1.3.0-dev`；`llama_context_params` 176→200 字节（新增 `type_act`、`moe_cache_host_size`、`kv_offload_dir`，之后字段偏移后移）；符号清单把 `ggml_backend_dev_buffer_type`、`ggml_backend_dev_get_props` 误归到 `ggml` 库（surface 启发式，固定版 b13368 也会同样误报），实际由 `ggml-base` 导出。319 条声明无变化、0 个 required 符号缺失。
- 更新五个头文件（`llama.h`、`ggml.h`、`ggml-backend.h`、`mtmd.h`、`mtmd-helper.h`）、重新生成 `llama/surface.yaml` 与 `llama/bindings_gen.go`（库版本 `1.3.0-dev`），更新 `llamapack` 版本与 14 个目标的归档大小/SHA-256，符号清单 pin 改为 b13865 并把两个 ggml 符号归到 `ggml-base`。`task llama:verify-manifest` 校验 18 个归档通过；`script/check generated`（含 `llamagen -check`）通过。
- 按 b13865 源码把 `tensorUnsupported` 同步为 `llm_arch_supports_sm_tensor` 的 51 个架构（新增 `quark`、`hy_v4_next_dfly`、`glm-loop`、`nemochonk`）；自持分词器的 GGUF `deepseek-llm` 预分词组合同步 b13865（数字逐位切分，不再用 `\p{N}+` 分组，与 HF pipeline 一致）。投机解码复核仍无公共 C ABI（`libllama.so` 只新增 `llama_model_n_embd_nextn`，`libllama-common.so` 的 202 个 `common_speculative` 导出仍为 C++ 修饰名），见 [.design/speculative.md](.design/speculative.md)。
- 复检：`task llama:upgrade-check VERSION=b13865 -- -full` => `GO`（0 符号缺失、0 声明变化、175 个布局值无变化、绑定加载通过、12 项对拍一致；e2e 默认资产 16 pass/3 skip/0 fail，显式导出音频后 17 pass/2 skip（仅缺 sd.cpp 库），1 分钟 soak PASS）。
- 对拍基线重录后仅 `pin`/`created` 变化，12 个用例 token、logits、向量与媒体输出逐值一致。eval 质量套件 `smoke,text,json,tools,thinking,embed,lora,vision,audio,ocr`（`--offline --compare`）全部通过，相对 b13368/b13171 基线 0 个输出变化；已重录为 `llama-b13865`（10 个默认套件 + OCR Qwen3-VL-2B，逐用例结果与旧基线一致；Qwen2.5-VL-3B 未在本机缓存，保留 b13368），重跑 `--compare` 选中精确版本且无 `note:`。
- live 测试（`. ./internal/runtime ./internal/backend/llamacpp ./llama ./gguf ./internal/chat ./internal/grammar ./internal/sampling ./internal/gbnf ./internal/model ./setup`，`-skip TestRealImage`）全包通过，runtime 469.9 s。macOS arm64 Metal 归档可解压并写入收据，`libggml-metal.dylib` 含 `MTL`；用升级工具交叉做符号检查 0 个 required 缺失。真机 Metal 推理待 Mac 验收。
- `CGO_ENABLED=0 go run ./script/check all`、`script/check build`、`script/check docs` 通过。验证中发现一个既有问题（未在本次改动）：上游 b13368 与 b13865 都只有 SYCL 和 Hexagon 实现 `ggml_backend_split_buffer_type`，而规划器 `rowBackends` 仍接受 CUDA。

## 2026-12-29 · lazy grammar 在 Mac 上未生效的定位

Mac（#236 之后）`TestLlamaAutoLazyGrammarReliability` 的 6 个非法调用（含 `"units":"kilo"`）与本机强制让原生 grammar 安装失败时（临时注入，未提交）的输出逐字相同，包括 JSON 冒号后的空格，而 llama.cpp grammar 只产生紧凑 JSON。所以 Mac 上 grammar 没有约束这些调用：要么没装上，要么没触发，要么 mask 没生效。这不是设备数值差异：grammar 在 CPU 上按 token 文本工作，数值只能改变模型选哪个合法 token，不能产生违反枚举或范围的受约束调用。`days` 的 1..14 和 `units` 枚举是 grammar 承诺的约束（本机 lazy 10/10 合法），测试没有比 grammar 更严。

本机无法复现 Mac 的原因。新增 `llama` 包的 `TestLazyToolGrammarLive`：用固定文本逐 token 驱动 lazy grammar，不依赖模型生成，分别检查安装、触发前不约束、`<tool_call>` 后激活、`days` 范围与 `units` 枚举，本机 0.7 s 通过，Mac 上会指出失败的那一步。可靠性测试改为先报告 `grammar_failures`；普通提示里模型开始调用工具时（本机 "Name two primary colors." 也会）不再比较文本，但 lazy 运行仍必须成功。

## 2026-12-29 · 实机测试与 eval 确定性化

起因：Mac（M2 Max，Metal，main `558cfd9`）`task validate` 的 live 测试 `TestQwen3Checkpoint`、`TestRealEmbed`、`TestLlamaAutoLazyGrammarReliability` 失败，eval 有 4 个“已知”未通过。原则见 [评测](.design/eval.md)“确定性用例”。在这台主机（Xeon E5-2698 v4，llama.cpp b13368 CPU）上：

- `go run ./script/evalmargin`（新）对纯文本用例带 logprobs 重跑，报告所选 token 与次优 token 的最小差距。判定相关的近乎平局：`en-qa-animal` "aa"/"rr" 0.17 nat，`json-bool` false/true 0.32 nat，`json-capital-zh` 中国/中华人民 0.63 nat，`off-colours-en` yellow/green 0.16 nat，`off-add-zh` "+"/" +" 0.12 nat（EOS 约 0.4 nat），实机测试「只回答数字：一加一等于几？」的 2/两 0.94 nat。回显提示「只回复数字 2，不要输出其他内容。」在 Qwen3-0.6B 上领先 16.4 nat，Qwen2.5-0.5B 上 4.4 nat。
- 改写后 eval：smoke 4/4、text 20/20、json 12/12、tools 20/20、thinking 20/20（text/json/thinking 基线用 go1.27.0 在 `lib/b13368/linux-amd64-cpu` 重录）；`script/validate` 的 `KnownCaseMisses`/`KnownCrossHostMisses` 清空。
- `TestRealEmbed`：本机 300 句分批与单句逐位一致（1-cosine 0，8 个位置都测过），Mac 不一致属于内核随批形状变化的浮点舍入，不是批处理 bug；改为 1-cosine ≤ 1e-3 且必须比邻居（1-cosine 0.12–0.2）更近，并打印实测值。
- `TestLlamaAutoLazyGrammarReliability` 本机通过（lazy 10/10 合法，无 grammar 4/10）。Mac 报告被截断，看不到失败行；测试改为逐提示比较：无 grammar 时模型开始调用的每个提示，lazy 运行都必须给出合法调用；每个 lazy 调用都必须合法，至少一半提示产生调用；不再要求小模型对 10 个提示都决定调用。失败信息写明是哪一条。
- live 测试全部包（含 runtime 477 s）通过，`check all` 8/8 通过。

## 2026-12-28 · 平台验证 task validate

原来检查配置的 `task validate CONFIG=...` 改名为 `task validate:config`。`task validate`（`script/validate`）把一台机器的完整验证收敛为一条命令，输出一份报告 `validate-out/validate-report.<host>.<commit>.md/.json`，设计见 [平台验证](.design/validation.md)。在这台主机上运行（Xeon E5-2698 v4，80 线程，与其他线程共享，无 GPU），未设置 TINGLY_*、YZMA_LIB、MLX_* 环境变量，main 为 `6385c11` 加本改动：

- 自动选择 `linux-cpu` 预设：PASS，16 pass、0 fail、11 skip（多卡项和 MLX 不适用），用时 17m14s。
  - 各步耗时：check all 34s，live 测试 8m40s，TB 路径冒烟 9.3s，服务冒烟 4.4s，质量 eval 1m11s，图像 eval 5m31s（含首次安装 sd.cpp CPU 运行库），性能 eval 50s。
  - eval 通过率：smoke 4/4、tools 20/20、text 19/20、json 11/12、thinking 19/20、image 8/8。
  - 解码 54.5 tok/s（qwen2.5-0.5b Q8_0）；`vdevice calibrate`（cpu-laptop-16g）与 predict（51.3 tok/s）通过。
- `task validate PROFILE=vdevice`：PASS，13 pass、14 skip。
  - 在 `2x-rtx4090-pcie4` 上，serve 与 layer、row、tensor 切分（CUDA0 572 MiB + CUDA1 672 MiB）、KV 放主机内存、部分卸载、自动切分计划都通过；
  - `eval-perf -vdevice` 模拟解码 462.7 tok/s；
  - predict：2x-rtx4090 1022.8 tok/s、rtx4060 278.9 tok/s、M2 Max 410.1 tok/s、CPU 笔记本 51.3 tok/s。


第二轮（同日，用户反馈"常规输出太多，只要看有问题的"）：终端每步只打一行，不适用的步骤合并成一行，失败时最多打 15 行摘录；`go test` 改用 `-json`；报告开头先列需要处理的问题，已知问题单独列出，执行过的步骤放一张表，其余细节都放进 JSON。前后对比（这台机器，不含 task 自己打印的首行）：

| 运行 | 终端行数 | 报告行数 |
|---|---|---|
| `PROFILE=vdevice` | 45 → 18 | 352 → 35 |
| linux-cpu `QUICK=1` | 45 → 17 | 336 → 33 |

`--steps eval` 的结果：smoke 4/4、tools 20/20、text 19/20、json 11/12、thinking 19/20、image 8/8，结论 PASS。`json-bool`、`en-qa-animal`、`on-budget-48-add-zh` 和 Go 版本指纹差异列为 4 条已知问题。live 测试把 `TestRealImage*` 拆到单独的进程里跑：本机装有 sd.cpp 后，这些测试和 llama.cpp 测试在同一进程中会触发 ggml 冲突保护；拆分后 1032 pass、0 fail。

## 2026-12-27 · chat 渲染修正移入 internal/chat

`internal/chat` 直接修正从上游继承的两处渲染差异，删除 `internal/model/adapter.go` 中对应的补丁（`captureQwen3OffSuffix`/`qwen3OffSuffix` 与 `dropEmptyToolCallNewline`）。`Spec.RenderPrompt` 只调用请求模板的 `RenderToolsSegments`。

- **Qwen3 关闭思考的历史**　`histQwen3` 与思考模式无关：assistant 历史轮只在带 reasoning 或作为最后一条 user 查询之后的末轮（`loop.last` 预填）时写 `<think>` 骨架，关闭思考只在生成提示后追加闭合骨架。删除 `histQwen3Think`。末轮预填在开启思考时现在也写骨架（与 HF 一致，请求校验本不接受末轮 assistant）。
- **ChatML 工具调用换行**　`renderChatMLTools` 的非历史分支只在 content 非空或前面已有调用时于 `<tool_call>` 前写换行，与两条分支合并为一段代码。适用于所有 `chatml`/`mellum2` 模板，包括 `<tool_call>` 不是特殊 token 的词表（旧补丁按 segment 匹配，不覆盖这类词表）。

census 金样逐条更新，不重新录制：65 个用例，分两类且全部由脚本核对为仅含该类差异。56 个是 `think=asis` 下 `tool_call_result`/`two_tool_results` 的 `assistant\n\n` → `assistant\n`（24 个来源）；9 个是 Qwen3（qwen3-0.6b bf16/fp8、qwen3-4b 模板）`think=off` 下 `multi_turn`、`tool_call_result`、`tool_loop_then_user` 去掉历史轮的空骨架。

HF 对照：`script/chat/hf_census_parity.py` 用 jinja2 按 transformers 的方式渲染各来源自带模板，比较系统轮之后的历史。250 个可渲染用例中与 HF 一致的从 81 变为 113，变化的用例无一从一致变为不一致；仍不一致的是 Go 渲染近似的模板（Qwen3.5 Hermes 与原生 XML、无工具支持的 Qwen2.5-VL/LFM2.5-VL、`asis` 下丢弃 reasoning 等既有差异）。`TestTokenizerConformance`（真实 GGUF，HF 参考）Qwen2.5-0.5B、Qwen3-0.6B、SmolLM2-135M 各 43/43。

评测：在 #216 的分支头（GoInfer CPU 尚未移除，`--compare --offline` 对比当时的 goinfer-cpu 基线）smoke 4→4、json 11→11、tools 20→20、thinking（Qwen3-0.6B）20→20、text 19→19，输出变化均为 0。变基到移除 GoInfer 后的 main，在 llama.cpp b13368 CPU 上 smoke 4/4、tools 20/20（Qwen2.5-0.5B Q8_0，main 上已无这两个套件的基线）；thinking（Qwen3-0.6B Q8_0）17/20，与未改动的 main 失败用例与输出完全相同（单轮用例，不涉及本次渲染变化）。

## 2026-12-27 · 移除 GoInfer CPU 后端

**目的**　GoInfer 后端既不被 TB 使用也不在 MVP 内，却与 aikit 和 `gocudrv` 一起阻止 Infer 降到 Go 1.26；这是“去掉 goinfer/aikit 并统一到 Go 1.26”计划的工作线 A。决策、代价与保留的依赖见[移除 GoInfer CPU 后端](.design/execution.md#移除-goinfer-cpu-后端2026-12-27)。

**变更**　删除 `internal/backend/goinfer` 与 `internal/runtime/cpu.go`，以及公开的 `infer.CPU`、`OpenCPU`、`OpenCPUWithOptions`、`CompiledBackends`、`CPUOptions.Quant`、`model.Spec.NativeExperts`；`-backend` 只接受 auto/llama/mlx，CLI 删除 `-quant` 与 `-list-backends`；`eval` 删除 `--backend`/`--quant` 与 `cpu` 引擎，goinfer-cpu 基线与性能报告一并删除；`bench:backends` 只测 llama；`script/limit`、`script/e2e`、`script/agent`、`example:qwen`、`serve:qwen` 改走 llama.cpp 或 vdevice 模拟引擎。goinfer 的采样、对话、约束、分词包与 aikit 的 GGUF 读取仍是依赖，由其余工作线替换。

**验证**　`CGO_ENABLED=0 go test ./...` 通过（无原生库的部分由模拟引擎覆盖）。真实权重在 llama.cpp b13368 CPU 上运行：Qwen2.5-0.5B Q8_0 与 Q4_K_M、Qwen3-0.6B、SmolLM2；runtime 的实机测试 TestQwenCheckpoint、TestQwen3Checkpoint、TestThinkingBudgetLive、TestCacheControlLive、TestOpenAICheckpoint、TestSessionCheckpoint、TestParallelCheckpoint、TestQwenQ4、TestLlamaSmol、TestToolCheckpoint、TestReplicaCacheLocalityLive、TestContextOverflowLive 全部通过；`script/check eval` 的 smoke 套件在 llama.cpp 上 4/4。text、json、tools、thinking 套件暂无当前基线，等下一次 llama.cpp 录制补上，不伪造。

**限制**　没有原生库就不能真实推理；以往的 GoInfer CPU 数字（本文件较早的条目、README 的对比表曾引用）保留为历史记录，不能再复现。

## 2026-12-27 · 多卡后续：单模型自动放置、主机内存、Metal 预算

**单模型自动放置**　`runtime.Open`（`tingly-infer -model x.gguf -lib ...`，不加 `-keep-alive`）在 llama 全部卸载且未指定设备时调用 Manager 的规划器（单卡、多卡、专家档、部分卸载、CPU），候选限于设备 profile 匹配的卡（`CPUOptions.AutoDevices`）；之前整模型放到 profile 的第一张卡，放不下就 OOM。`-model-dir` 与显式 `-devices` 不变。`TestOpenPlacesOnRealDevices` 用假设备列表覆盖（本机无 GPU，真卡待验收）。

**plan 主机内存**　`plan -vdevice` 的 RAM 指引与检查用模拟主机：每副本主机占用（纯 CPU 为整个实例，否则为留在主机的权重与 KV）超过模拟主机可用内存时 `fits:false`、`limited_by: host memory`。`cpu-laptop-16g`（12 GiB 可用）上 17 GiB 的 30B-A3B 形状现在报放不下（之前“fits (budget unknown)”）。真机只给 RAM 指引，不改退出码。`TestPlanHostMemoryOnCPUProfile`。

**Metal 预算**　32 GB Mac 的 Metal 推荐工作集约为统一内存的 2/3（21.3 GiB）。`mac-m2pro-32g` 由 24 GiB 改为 21845 MiB（`mac-m2max-32g` 已是）；`setup` 的 Apple 探测 ≤ 36 GB 用 2/3、更大用 3/4 **[推断，macOS 缺省]**。`TestMetalWorkingSet` 检查所有 ≤ 36 GB 的 Mac profile；vdevice 金样中 `mac-m2pro-32g` 的 offer 由 22118 变为 19660 MiB。

## 2026-12-27 · 多卡模拟与 plan 修正

**目的**　修正结果报告（项目输出 `infer/multi-gpu-results.md` §4）发现的模拟器与 `plan` 问题。设计见 [vdevice §6.3](.design/vdevice.md) 与 [multi-gpu §7](.design/multi-gpu.md)。

**模拟器代价模型**（均为模型数字，不是实测；`go test ./internal/backend/sim -run 'TestTensorSplitCost|TestMoEReadsRoutedExperts' -v`）：

| 场景 | 修正前 | 修正后 |
| --- | --- | --- |
| tensor/layer 单流解码，7B 级 Q4，PCIe（2×4090） | 1.7–1.9× | 1.09× |
| 同上，NVLink（2×3090） | 1.7–1.9× | 1.80× |
| tensor/layer，32B 级 Q4，PCIe / NVLink | 1.7–1.9× / 同 | 1.37× / 1.89× |
| 30B-A3B 形状（128 选 8）在 4090 上解码 | ≈ 稠密（~37 tok/s） | 282 tok/s（同尺寸稠密 38） |
| 同一形状在 4060 8 GB：专家档 / 部分卸载 17 层 / 纯 CPU | 专家档最慢 | 34.2 / 26.6 / 19.6 tok/s |

PCIe 每次归约按两次经主机拷贝加 30 µs 同步、NVLink 一次拷贝加 4 µs **[推断]**，等真机 row/tensor 数据再校准。

**plan**　逐卡行与 fits 结论扣除主机上的专家（专家档与显式 `-cpu-experts`），`placement.host_mib` 在所有档位都含嵌入层、主机专家与主机 KV；修正前 30B-A3B 在 `rtx4060-8g-32g` 上报整个模型 18 GB 在卡上、`does not fit`。

**profile**　用户的 M2 Max 是 32 GB（MLX 报告 `ram_bytes` 34359738368），`mac-m2max-64g` 改名 `mac-m2max-32g`，Metal 可用 21.3 GiB，加入 `vdevice calibrate` 拟合的 `disk: 154MB/s`：加载预测 4387.7 ms 对实测中位 4397.6 ms（修正前 337.9 ms，−92%）。这个 disk 值是一次冷、一次热 Open 的中位数折算，包含 Open 的全部开销。

**验证**　`CGO_ENABLED=0 go run ./script/check all`、交叉构建、`CGO_ENABLED=1 go test -race` 相关包；每项修正都有回归测试（`TestTensorSplitCost`、`TestMoEReadsRoutedExperts`、`TestPlanHostExperts`、`TestVDevicePredictFit`、`TestSingleModelSimPlacement`），vdevice 金样随 profile 改名重新生成。

## 2026-12-26 · vdevice 校准与多机（V4）

**目的**　让模拟时序可以对齐真实测量，并为多机设计提供测试台。设计见 [vdevice §9.4](.design/vdevice.md)。

**校准**　`tingly-infer vdevice calibrate mac-m2max-64g -from eval/perf/qwen2.5-0.5b.apple-m2-max-llama-b13368-8t.json -model <Qwen2.5-0.5B Q8_0>`（llama.cpp b13368，M2 Max 8 线程 CPU）。CPU 峰值按 400 GB/s、4 TFLOPS **[推断]**，拟合出 `cpuEfficiency` 内存 0.237、算力 0.552，写入内置 profile `mac-m2max-64g`。

| 测量 | 拟合前误差 | 拟合后误差 |
| --- | --- | --- |
| 解码 tok/s | +195% | 0% |
| TTFT 130 token | — | 0% |
| TTFT 1024 token | — | −11% |
| TTFT 21 token | — | −18%（开销主导，不参与拟合） |

拟合前按缺省 1 TFLOPS 时算力效率出现 221%，工具截到 1 并提示峰值偏低，因此 profile 改用 4 TFLOPS。GPU/多卡校准待真机 eval-perf 报告。

**预测**　`vdevice predict`（Qwen2.5-0.5B Q8_0，单请求）：`4x-mac-studio-tb5` 上 1/2/4 台 Mac 层流水线 812.7/806.1/793.1 tok/s（只多出每 token 的 TB 跳转，不会更快）；`2x-rtx3090-nvlink` 上 layer 956.8、tensor 1501.4、row 1233.0 tok/s。均为模型数字，不是实测。

**验证**　`go run ./script/check all`、`CGO_ENABLED=1 go test -race` 相关包；节点故障、分区下跨节点 `Occupy` 失败、合成测量拟合回原效率均有单测。

## 2026-12-26 · 逐层设备需求（多设备缺口 5）

**目的**　设备需求不再按文件大小均摊，改为读 GGUF 张量表的逐层大小，供部分卸载深度与多卡比例使用。设计见[逐层估算](.design/resources.md#逐层估算)。

**本地张量表核对**（`TINGLY_QWEN=<gguf> CGO_ENABLED=0 go test ./internal/model -run TestReadWeightsReal -v`，权重在共享缓存 `library/.cache/models`）：

| 模型 | 文件字节 | 输入层（主机） | 输出层 | 第 0 层（注意力 / FFN / 其他） | 张量合计 | 差（头部） |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Qwen2.5-0.5B Q8_0（绑定） | 675,710,816 | 144,643,072 | 144,646,656 | 1,954,304 / 13,891,584 / 7,168 | 669,763,072 | 5.7 MiB |
| Qwen2.5-0.5B Q4_K_M | 491,400,032 | 93,592,576 | 144,646,656 | 1,309,184 / 9,567,488 / 7,168 | 485,452,288 | 5.7 MiB |
| Qwen3-0.6B Q8_0（绑定） | 639,446,688 | 165,306,368 | 165,310,464 | 6,685,696 / 10,027,008 / 8,192 | 633,495,552 | 5.7 MiB |
| SmolLM2-135M Q4_K_M（绑定） | 105,454,432 | 30,081,024 | 30,083,328 | 649,728 / 1,942,272 / 4,608 | 103,668,480 | 1.7 MiB |

差值是 GGUF 头（词表等元数据），说明每个张量字节都被归类。Qwen2.5-0.5B Q8_0 全部卸载时设备权重为 501 MiB（输出层 + 24 层；绑定输出头由 llama.cpp 复制到输出层），原文件大小估算为 645 MiB；词嵌入 138 MiB 留在主机。计算缓冲区估算 4 B × 512 × (151936 + 4·896 + 2·4864) = 323 MiB/上下文（原固定 256 MiB）。

**规划**　vdevice `2x-rtx4090-pcie4` 上的 70B 级 Q4 表（80 层 × 560 MiB、1.1 GiB 输出头、4096 上下文）：部分卸载 74/81 层，比例 21421:21241，份额 21783/21197 MiB，主机 4944 MiB（`TestExactDemandOnVDeviceProfile`）。

**未验证**　实卡 `measured_mib` 与估算的偏差（尤其计算缓冲区与 flash attention 是否开启）、滑窗与混合层 KV。用户多卡机器上的命令见[多设备 §7](.design/multi-gpu.md#7-风险与验证)。
## 2026-12-21 · 语音转文字（whisper.cpp）

Linux amd64，Go 1.27.3，CGO_ENABLED=0，共享主机（80 逻辑核，负载波动）。运行库为 whisper.cpp b5907
（`whisper_version()` = 1.9.6）Ubuntu x64 CPU 包，模型为 `ggerganov/whisper.cpp` 的 `ggml-small.bin`
（487,601,967 B，SHA-256 `1be3a9b2…`），输入为仓库内 `benchmark/media/audio-quick-brown-fox.wav`
（16 kHz 单声道 PCM16，2.965 s）。

`task whisper:fetch` 离线复用已缓存的归档并校验收据；`go test ./whisper` 在
`WHISPER_LIB=lib/whisper/b5907/linux-amd64-cpu`、`WHISPER_MODEL=…/model.bin` 下加载并转写：

- 输出 `The quick brown fox jumps over the lazy dog.`（1 段，0.00–2.96 s，语言 `en`）。
- 贪心解码连续两次的分段文本与时间完全一致。
- `task whisper:transcribe ... WHISPER_LANG=en TIMING=1`：墙钟约 7.3 s，原生 encode 6.45 s、decode 14 ms、sample 11 ms、batch 20 ms；
  `/usr/bin/time -v` 峰值 RSS 约 727 MiB（4 线程，库默认）。
- 不指定语言时自动检测多做一次编码，墙钟约 13.0 s。

whisper.cpp 的 `whisper_full` 在 amd64 System V 上按值传递 304 字节的 `whisper_full_params`，超过 purego
的栈参数上限；绑定用 `full_sysv_amd64.s` 经 `runtime.cgocall` 构造调用栈，arm64/Windows 仍走 purego。
结构体偏移由固定头文件的 `offsetof` 对照，见 `.design/audio.md`。峰值内存与耗时随主机负载波动，以上只作量级参考。

## 2026-12-22 · OCR 轻量化（Qwen3-VL-2B）

Linux amd64，Go 1.27.3，CGO_ENABLED=0，llama.cpp b13368（`lib/b13368/linux-amd64-cpu`），
Xeon E5-2698 v4 主机，无 GPU，共享 loadavg 5–16（每次运行记录在基线的
`fingerprint.hardware.loadavg_*`）。目标是在不新增引擎、不引入 ONNX/Python 的前提下找更轻的
OCR 路线。同一套 `eval/suites/ocr.yaml`（三张 640×360 提交图片、8 个用例）实测：

| 模型 | 权重 + 投影 | 通过 | 9 次请求合计 | 峰值 RSS | 备注 |
|---|---:|---:|---:|---:|---|
| Qwen3-VL-2B Q8_0 | 1.83 + 0.45 GB | 8/8 | 64 s | 2.7 GiB | 新默认，Apache-2.0 |
| Qwen2.5-VL-3B Q4_K_M | 1.93 + 0.84 GB | 8/8 | 131 s | 4.4 GiB | 备选，基线保留 |
| HunyuanOCR Q8_0 | 0.58 + 0.73 GB | 8/8 | 65 s | 1.8 GiB | 最轻，但 Tencent 许可排除 EU/UK/韩国并附 AUP |
| LightOnOCR-2-1B Q8_0 | 0.64 + 0.45 GB | 4/8 | 69 s | 1.7 GiB | 总是整页 markdown/HTML，字段问答失败 |
| GLM-OCR Q8_0 | 0.95 + 0.48 GB | 加载失败 | — | — | 当日模板不可解析；见下方 GLM-OCR 小节，当日修复后 8/8 |

Qwen3-VL-2B 与 3B 的内容断言完全一致（英文/中文转写、编号、金额、日期、表格 CSV 与数量），
8 用例合计 prompt token 从 2578 降到 1946（单次请求 322 → 243），时间与内存约减半。HunyuanOCR 的字段问答同样给出
`A-1024`、`42.50`、`2026-12-21`、`3`，是许可证可接受时最省的选择；因为 Territory 限制不能
作为面向所有用户的默认，所以只记录在[候选对比](.design/models.md#ocr-入口glm-ocr--qwen3-vl--qwen25-vl)，
不进入 catalog。PaddleOCR-VL 的 GGUF 是识别子模型，整页流程需要 PP-DocLayoutV4；dots.ocr、
DeepSeek-OCR、Qianfan-OCR 的权重+投影都超过基线；GOT-OCR2.0 没有 llama.cpp 架构/投影且
继承非商业研究许可；PP-OCRv5 需要 ONNX/Paddle 运行时。

目录新增 `qwen3-vl-2b`（`ggml-org/Qwen3-VL-2B-Instruct-GGUF@ea6a1105`，Q8_0 权重
1,834,427,296 B，SHA-256 `b7802e29…3c39`；Q8_0 投影 445,053,056 B，SHA-256
`69066c8f…9e7b`；Apache-2.0），`task ocr:fetch`/`task ocr`/`ocr` 套件默认切到它；旧基线
`eval/baselines/ocr.qwen2.5-vl-3b.llama-b13368.json` 保留，新基线为
`eval/baselines/ocr.qwen3-vl-2b.llama-b13368.json`。

验证：`CGO_ENABLED=0 go run ./script/check all`；`task eval SUITE=ocr`（8/8）与
`task eval SUITE=ocr COMPARE=1`；见[OCR 入口](.design/models.md#ocr-入口glm-ocr--qwen3-vl--qwen25-vl)与
[套件说明](eval/suites/README.md)。

## 2026-12-22 · OCR 轻量化（GLM-OCR）

承接同日 Qwen3-VL-2B 小节：GLM-OCR 此前在打开模型时报 Jinja 编译失败。复现后确认真正
阻塞不是开头的字面量 `[gMASK]<sop>`（gonja 会原样解析并保留），而是模板定义了
`visible_text` 宏，而沙箱当时只开放 if/for/set/with/raw/filter/break/continue。修复是通用
的：Jinja 沙箱允许 `macro`，所有宏调用共享每程序 64 层深度预算，递归宏返回渲染错误而不是
栈溢出；字面量前缀与宏都没有按模型名特判。单元测试 `TestSentinelPrefixAndMacro` 与
`TestMacroRecursionBounded` 覆盖这两点，见[模板](.design/templates.md)与[模糊测试](.design/fuzzing.md)。

同一主机与套件的实测（loadavg 4–16，记录在基线的 `fingerprint.hardware.loadavg_*`）：

| 模型 | 权重 + 投影 | 通过 | 用例耗时之和 | 峰值 RSS |
|---|---:|---:|---:|---:|
| GLM-OCR Q8_0 | 0.95 + 0.48 GB | 8/8 | 63 s | 1.6 GiB |
| Qwen3-VL-2B Q8_0 | 1.83 + 0.45 GB | 8/8 | 64 s | 2.7 GiB |
| Qwen2.5-VL-3B Q4_K_M | 1.93 + 0.84 GB | 8/8 | 131 s | 4.4 GiB |

GLM-OCR 在字段问答上同样给出 `A-1024`、`42.50`、`2026-12-21`、`3`，中文收据与表格也通过；
相比 Qwen3-VL-2B 权重小 37%、峰值 RSS 低 42%、速度相当，且为 MIT。它是专用 OCR 模型，
非 OCR 的通用图片问答仍用 `qwen3-vl-2b`。目录新增 `glm-ocr`
（`ggml-org/GLM-OCR-GGUF@65a42de1`，Q8_0 权重 950,433,408 B，SHA-256 `45bc244a…50b1`；
Q8_0 投影 484,403,648 B，SHA-256 `9c4b58e3…141f`；MIT），`task ocr:fetch`/`task ocr`/`ocr`
套件默认切到它；Qwen3-VL-2B 与 Qwen2.5-VL-3B 的条目和基线保留，新基线为
`eval/baselines/ocr.glm-ocr.llama-b13368.json`。

验证：`CGO_ENABLED=0 go run ./script/check all`；`task eval SUITE=ocr COMPARE=1`（8/8、0 输出
变化）；`task ocr` 用默认 GLM-OCR 读取三张夹具；见[OCR 入口](.design/models.md#ocr-入口glm-ocr--qwen3-vl--qwen25-vl)与
[套件说明](eval/suites/README.md)。

## 2026-12-21 · OCR（Qwen2.5-VL-3B）

Linux amd64，Go 1.27，CGO_ENABLED=0，llama.cpp b13368（`lib/b13368/linux-amd64-cpu`），
Xeon E5-2698 v4 主机，无 GPU。OCR/文档理解接入 Qwen2.5-VL-3B-Instruct：`catalog/models.yaml`
新增 `qwen2.5-vl-3b`（`ggml-org/Qwen2.5-VL-3B-Instruct-GGUF@5037fcf1`，Q4_K_M 1,929,901,056 B，
SHA-256 `d02fe9b6…6c12`；Q8_0 投影 844,757,728 B，SHA-256 `980c9b2f…b904`；Apache-2.0）。
下载经 `task ocr:fetch`/hfcache，两个摘要均与目录一致。`task ocr IMAGE=...` 用
`CPUOptions.MMProj` 打开权重与投影，经 `Runtime.Chat` 发送一条图片+提示词消息；复用已有
mtmd 路径，没有新增引擎或逐架构代码。

单张 640×360 图片的 CPU 实测：mtmd 编码 6.9 s，7 个图像解码批次合计约 4.8 s，推理总计
约 12–16 s（上下文 2048，输出 1–49 token）。`eval/suites/ocr.yaml` 8/8 通过：英文发票逐字
转写、编号/金额/日期字段、中文收据逐字转写与订单号、表格 CSV 与数量；基线
`eval/baselines/ocr.qwen2.5-vl-3b.llama-b13368.json`（prompt 322 token 含 299 图像嵌入，
转录 49 token）。中文收据的“收据/订单编号/键盘/谢谢惠顾”与 A-1024、42.50 均正确识别。
限制：3B 通用 VLM 在 CPU 上适合小图和低频任务，批量或低延迟需要 CUDA/Metal/Vulkan；它是
通用视觉语言模型而不是版面分析引擎，模糊扫描可能补出合理但错误的字段，套件因此断言
标识符与数字而非逐字版面。GOT-OCR2.0 未采用：它更小，但 Qwen2.5-VL 已是 mtmd 的稳定
路径，中文与文档问答能力更广。

验证：`CGO_ENABLED=0 go run ./script/check all`；`task eval SUITE=ocr`（8/8）与
`task eval SUITE=ocr COMPARE=1`；见[OCR 入口](.design/models.md#ocr-入口glm-ocr--qwen3-vl--qwen25-vl)与
[套件说明](eval/suites/README.md)。

## 2026-12-20 · 分词器大模型覆盖（无权重）

Linux amd64，Go 1.27.3，CGO_ENABLED=0，`tokenizers` 0.23.2。大模型分词一致性不再依赖 GGUF 权重：
`internal/model/testdata/tokenizer/assets.json` 固定每个代表模型的 HF 仓库、40 位提交 revision、仅
`tokenizer.json`/`tokenizer_config.json`（Mistral 另含 `chat_template.jinja`）及 SHA-256，并记录
`covers` 同文件变体；`script/tokenizer/fetch`（`task tokenizer:fetch`）经 `hfcache` 只取这些小文件，
支持 `HF_ENDPOINT`/`HF_HUB_CACHE`/`HF_HUB_OFFLINE`。`TestTokenizerJSONConformance` 从缓存离线解析、
校验摘要并直接 `tokenizer.Load(dir)`，逐 id 与 HF 解码文本对照；未缓存目标明确跳过。
语料新增 `unicode/combining`（NFC 后残留的 Devanagari/泰文/非组合记号），42→43 用例全部参考重生成，
每个用例新增 `decoded` 与 `chat_declined`。`tokenizer` 实现 Qwen3.5 的 `[\p{L}\p{M}]+` 预分词变体，
并校验 Gemma 的 SPM `Split{" "}` `MergedWithPrevious` 预分词，未知 SPM 节点显式拒绝。
结果：GGUF 路径 Qwen2.5-0.5B、Qwen3-0.6B、SmolLM2-135M 43/43；tokenizer-only 路径 Qwen2.5-7B
（覆盖 14B/32B/72B）、Qwen3-8B（覆盖 4B/14B/32B/30B-A3B/235B-A22B）、Qwen3.5-27B（覆盖 9B/35B-A3B）
43/43；Llama-3.1-8B 42/42 + 1 个并行工具聊天模板 decline（覆盖 Llama-3.3-70B）；Gemma-3-27B 38/38 + 5 个
tool 角色 decline；Mistral-Small-3.1-24B 32/32 文本 + 11 个 v13 模板 decline。id 与 decode 均逐例一致。
验证：`CGO_ENABLED=0 go run ./script/check all`、带本地权重的 `TestTokenizerConformance`
（三模型 43/43）与 `task tokenizer:conformance`（六个 tokenizer-only 参考，id 与 decode 均一致）。
## 2026-12-19 · 自持纯 Go 分词器

Linux amd64 CPU，Go 1.27.3，CGO_ENABLED=0。新增公共根包 [tokenizer](tokenizer/doc.go)（不引用 `internal/...`，只依赖标准库与
`golang.org/x/text/unicode/norm`）：从 GGUF 内嵌元数据（有界流式读取，不触碰权重）或 Hugging Face `tokenizer.json`
读取词表、合并表、归一化与预分词设置，支持 byte-level BPE（GPT-2/Qwen/SmolLM2/Llama-3）与 SentencePiece
byte-fallback BPE（`<0xNN>` 字节回退、分数优先合并）、`added_tokens` 最长匹配与 lstrip/rstrip、NFC/NFKC/NFD/NFKD、
`Segment` 控制标记隔离（`EncodeSegments`/`SetContentMarkers`）、`Decode`/`DecodePiece`/`TokenText`/`NewStream`
（跨 token 不完整 UTF-8 保持）。预分词器注册表覆盖 qwen2/qwen35、llama-bpe/llama3、smollm、gpt-2、gpt-4o、
inkling2、flint、mellum2、dbrx、tekken；未知 `tokenizer.ggml.pre`、无法识别的 `Split` 正则/节点或归一化器设置
`PreTokenizerDecline()` 并让 `Encode`/`EncodeSegments` 返回 `ErrUnsupportedPreTokenizer`，仍可解码，不回退到错误的
cl100k 切分。

集成：`internal/model.Spec.Tokens` 改为 `*tokenizer.Tokenizer`（解析、`AttachTokens`、模板 BOS/EOS 与标记准备），
`internal/generation` 的提示编码、停止 ID、`TokenText` 语法掩码与流式解码，以及 `script/mlxexport/runner`、
`script/mlxfn` 都改用自持包。GoInfer decoder 接收预编码 id；llama.cpp 原生编码保持不变，SmolLM2 与 llama3
适配器仍保留 `NativeTokenizer`/`LlamaOnly` 路由，对拍与评测零回归。

一致性（本地 GGUF + 提交参考，`tokenizers` 0.23.2）：Qwen2.5-0.5B-Instruct Q8_0、Qwen3-0.6B Q8_0、
SmolLM2-135M-Instruct Q8_0 均为 42/42 逐 id 一致（31 文本 + 11 聊天）；SmolLM2 参考重新生成时仅
`require_llama_encoding` 由 true 改为 false，其余 id 不变；其适配器仅文本，工具重放跳过 Go 渲染对比但仍比较
参考渲染文本 id。Llama-3 本机无完整 HF 文件，[tokenizer/testdata/llama3-bpe](tokenizer/testdata/llama3-bpe)
提交合成夹具与 15 个 `tokenizers` 参考用例（cl100k 3 位数字上限、无归一化、`ignore_merges`、特殊 token），
`tokenizer.json` 与等价 GGUF（`tokenizer.ggml.pre="llama-bpe"`）两条路径均 15/15 一致，由
[script/tokenizer/llama3_fixture.py](script/tokenizer/llama3_fixture.py) 复现。Qwen2.5 Q8_0 上 100 KiB 中英混合
提示（约 2.64 万 token）单次编码 24.7 ms（共享主机，仅作量级记录）。包内单元测试覆盖 Unicode/NFC、空白、
lstrip/rstrip、分段防注入、流式 UTF-8、SPM 字节回退/分数合并、decode-only 拒绝与错误输入。

验证：`CGO_ENABLED=0 go test ./...`、带本地权重的 `TINGLY_QWEN=... TINGLY_QWEN3=... TINGLY_SMOL_Q8=... go test -count=1 -run TestTokenizerConformance -v ./internal/model`
（三模型 42/42）以及 `CGO_ENABLED=0 go run ./script/check all` 通过。

## 2026-12-19 · 纯 Go MP3 解码

Linux amd64 CPU，Go 1.27，CGO_ENABLED=0。`internal/media` 新增纯 Go MP3 解码（[mp3.go](internal/media/mp3.go)），
引入固定版本 `github.com/hajimehoshi/go-mp3` v0.3.4（Apache-2.0，约 2.7k 行，源自 PDMP3，无 CGO、无运行时依赖），
并登记到 `internal/notices/components.json`、`THIRD_PARTY_NOTICES.md` 与 `THIRD_PARTY_LICENSES.txt`。
OpenAI `input_audio.format` 接受 `wav`/`mp3`（`mpeg` 为别名），原生 audio 块接受 `audio/wav` 与 `audio/mpeg`
（含 `audio/mp3` 别名），解码为单声道 float32 后复用原有线性重采样。WAV 路径行为不变；MP3 支持
MPEG-1/2 Layer III，跳过 ID3v2 与前导杂字节，立体声按平均下混；MPEG-2.5、Layer I/II 与 free-bitrate 拒绝，
AAC 明确返回不支持。编码后 8 MiB、解码后 1670 万采样（64 MiB float32）双重上限：解码前按帧头总长度检查，
流式解码时再次截断；ID3v2 声明长度先按剩余输入校验；尾部 ID3v1/APEv2/附加 ID3v2 元数据剥离，帧链校验跳过前导假同步、损坏间隙与尾部杂字节；损坏帧有 panic 恢复并经 fuzz 覆盖。

参考对照（提交的 `internal/media/testdata/`，ffmpeg 8.0.1 `libmp3lame` 无 Xing 头编码，ffmpeg 解码为 PCM16 参考）：
`fox-16k-mono.mp3`（48,960 采样，16 kHz 单声道）相对参考 RMS 0.76 LSB、峰值 2.00 LSB；
`stereo-44k.mp3`（12,672 采样，44.1 kHz 立体声下混）RMS 0.63 LSB、峰值 3.50 LSB。
测试容差为 RMS ≤ 2 LSB、峰值 ≤ 4 LSB；`-fuzz=FuzzDecodeMP3` 10 秒约 51 万次执行无 panic。
端到端：LFM2-Audio-1.5B Q8_0 + mmproj（llama.cpp b13368）上，`newspaper-10s.wav` 与编码后的
`newspaper-10s.mp3` 经原生 audio 块和 OpenAI `input_audio`（format `mp3`）均回答
`The publisher name of the newspaper is **The New York Times**.`（`TestAudioLive` 的 wav/mp3 子测试通过）。既有 `eval --suite audio --compare` 仍为 13/13 pass、0 output changes（对 `llama-b13171` 基线，引擎版本指纹差异按预期告警）。
`CGO_ENABLED=0 go run ./script/check all` 通过；AAC 评估后保留在路线图，见[音频输入](.design/generation.md#音频输入)。
后续修正：MPEG-2.5 帧头在扫描阶段直接拒绝并返回明确的版本错误（新增 11025 Hz `mpeg25-11025.mp3` fixture 验证，
前导假 MPEG-2.5 帧链会被跳过而不是抢占真实流）；单帧回退只接受整段数据起始处的单个帧，避免不支持格式的
载荷中随机同步字被当作起始帧。MPEG-2 帧长改用 ISO 的 `72*bitrate/rate+padding`；go-mp3 v0.3.4 会把带 padding
且未填充帧长为偶数的 MPEG-2 帧少算 1 字节而破坏位池解码，此类流现在明确拒绝（`mpeg2-22050-16k-padded.mp3`），
不再输出错误 PCM。


## 2026-12-18 · llama.cpp 升级到 v1.2.0（b13368）

Linux amd64 CPU，Go 1.27.3，CGO_ENABLED=0。GitHub 上最新非预发布标签为 v1.2.0（2026-12-16），
其发行页只有 `nightly-tag.txt`，指向同提交的 nightly 构建 b13368；归档发布在 b13368 下。
对 `VERSION=v1.2.0` 运行升级检查在发行产物门槛报 `NO-GO`（缺少归档），对 b13368 首次检查报
`NO-GO`：绑定仍要求 `llama_version()="1.1.1-dev"`（候选为 `1.2.0-dev`），且
`mtmd_helper_video_init_params` 40→48、`mtmd_helper_init_opt` 40→56；0 符号缺失、317 条声明无变化。
重新收集 b13368 公共头文件、`script/llamagen -update` 重新生成绑定与 surface 并更新
`internal/llamapack` 清单与版本后，`task llama:upgrade-check VERSION=b13368 -- -full` 结论 `GO`：
0 符号缺失、0 声明变化、122 个布局值无变化、绑定加载通过、12 项对拍逐值一致；升级检查 `-full`
（默认未导出音频与生图资产）的 e2e 16 pass/3 skip/0 fail、1 分钟 soak PASS，另显式导出
LFM2-Audio 与 sd.cpp 资产后 `task e2e` 19/19 pass。
`task parity:record` 重录后相对 b13171 基线除 `pin`/`created` 外无 diff（贪心 token、logits、向量均相同）。
上游不再发布 macOS x64 归档，清单移除 `darwin-amd64-cpu`/`darwin-amd64-metal`；`darwin-arm64` 保留，
Metal 常量仍为 MTL（从 arm64 发行 dylib 字符串确认，真机未验收）。`llama_chat_apply_template`
的 command-r/llama3 渲染在 b13171 与 b13368 都裁掉消息首尾空白，既有长提示测试改用以非空白结尾的载荷。
独立 `task soak -- -duration 1m`（VERDICT PASS，goroutine/fd 回基线，0 失败）、
`go run ./script/check all`、`task build:matrix`、`task docs:check` 通过；
`task eval` 的 smoke/text/json/tools/thinking 与 llama 多模态 embed/lora/vision/audio、sd.cpp image
全部对比通过、0 output changes。sdcpp 保持 master-1247-bb5af6a，无需升级：它携带独立 ggml 构建，`ggml.Guard`
仍按 `libggml.so` 的 SHA-256 拒绝与 llama.cpp 同进程混载（隔离 worker 路径不受影响）。

## 2026-12-17 · 本地性能评测轨道与基线

Linux amd64 CPU，Go 1.27.3，CGO_ENABLED=0，GoInfer v0.27.0（纯 Go CPU）。
Qwen2.5-0.5B Instruct Q8_0（`ca59ca7f…844e`，644.4 MiB），2048 上下文，greedy，
8 线程，重复 3 次（1024 提示 2 次，冷切换 2 次），前缀缓存 2 槽，并发 1/2/4 各 2 轮，
稳定性 6 秒。共享主机 loadavg 23.89/28.86/20.50 → 24.98/27.57/20.68，报告把
起止 loadavg 和 `shared_host` 写进指纹，只作溯源，不参与可比性判定。

新增 `tingly-infer eval-perf`（`task eval:perf`，[实现](internal/evalperf/measure.go)）和
`eval/perf/qwen2.5-0.5b.xeon-e5-2698-v4-goinfer-cpu-v0.27.0-8t.json` 基线。约 82 秒完成全部维度：

| 维度 | 结果（中位数，范围） |
|---|---:|
| 冷启动 order-to-ready | 3.69 s（3.11–4.27 s） |
| 模型切换 热/冷 | 0.16 s / 4.29 s |
| TTFT 16 / 128 / 1024 目标 token | 127 ms / 743 ms / 6.44 s |
| 解码 | 48.9 tok/s（48.1–49.2） |
| 常驻 RSS / 进程峰值 | 1245 MiB / 1656 MiB |
| 并发 2 / 4 TTFT 退化 | +81.2% / +230.3% |
| 同一提示缓存收益 | 97.2%（879 → 24.8 ms） |
| system 提示缓存收益 | 87.1%（813 → 105 ms） |
| 短时稳定性 | 20 次请求 0 错误，RSS 增长 8.1 MiB |

16 token 目标在 Qwen ChatML 模板下无法达到：system/user 框架加最短长生成提示实测
21 token，报告同时记录目标与实测值，不把框架算作提示内容。另外，2048 上下文下
8192 位置预算不允许同时开 `parallel=4` 和前缀槽，所以并发用主运行时，缓存命中用
独立的 `parallel=1 + 2 前缀槽` 实例并在主运行时内存快照之后才打开。单元测试覆盖阈值、
统计、序列化/解析、指纹形状与不匹配警告；`TestLiveMeasurement` 由
`TINGLY_EVALPERF_LIVE=1` 门控。`CGO_ENABLED=0 go test ./...`、`go vet ./...`、
`task docs:check`、`task check:generated` 通过；llama.cpp b13171 路径用缩减参数验证过
（引擎与 KV 指标正常），基线以 GoInfer CPU 记录。

## 2026-12-16 · 音频对拍用例转正

Linux amd64 CPU，Go 1.27.3，CGO_ENABLED=0，llama.cpp b13171，yzma v1.35.0。
LFM2-Audio-1.5B Q8_0 权重（`adbe4997…e214`）与音频 mmproj
（`e6f0d0c7…af65f`）此前只在 `~/.cache/huggingface/hub`，对拍清单却只读
`TINGLY_AUDIO`，因此在完整机器上仍然 skip。

清单路径现在支持 `${VAR:-fallback}` 和 `hf://<org>/<name>/<file>?sha256=…`：
后者只读本机 Hugging Face 缓存（离线，不下载），并校验固定摘要；缓存命中时
`task parity` 不需要导出音频变量，`TINGLY_AUDIO`、
`TINGLY_AUDIO_MMPROJ`、`TINGLY_AUDIO_FILE` 仍可覆盖默认值。WAV 换成仓库内
94,958 B 的合成语音 `benchmark/media/audio-quick-brown-fox.wav`
（"the quick brown fox jumps over the lazy dog"，16 kHz 单声道 PCM16），
由 ffmpeg 的 `flite` 滤镜生成，无外部依赖。

媒体提示此前按普通文本分词，`<|im_start|>` 等聊天标记不是一个 token，
再加上 LFM2-Audio 需要自带的 BOS 与 ChatML 结构，直接提示只会得到空串或
重复模板。两个对拍引擎现在都按特殊 token 解析媒体提示（与生产 mtmd 路径
一致），音频用例改用模型自己的 ChatML 提示，`max_tokens=16`。

`task parity`：12 项 required 用例全部 pass、0 skip（含 `qwen25-offload`），两个引擎都转写
出 "The quick brown fox jumps over the lazy dog."；`qwen25-logits`、`prefix`、
`offload`、`kv-q8`、`bge-embed` 与 `qwen25-lora` 的 logits/向量 `max_abs=0`。
`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task docs:check` 通过。未验证 GPU。

| 2026-12-16 | 本分支 | 严格摘要测量：标准库 AVX2 与 sha256-simd 相同，不新增依赖；服务默认复用受信摘要，`-strict-digest` 全量读取 |
| 2026-12-16 | 本分支 | 批量 CLI 下载（`FetchMany`）：同一仓库多文件一次解析，冷缓存 320→90 ms（3.5×），热缓存持平 |
| 2026-12-16 | 本分支 | opt-in 持久摘要缓存：新进程 645 MiB 首次 open 3.05 s → 0.21 s，跨进程命中不重读权重 |
| 2026-12-25 | 本分支 | MLX 经 Manager 服务（`Backend="mlx"`）与 MLX 目录条目；Linux CPU mlx-c 上 SmolLM2-135M-8bit 经 Manager 回答 “The capital of France is Paris.”（37 token 提示首 token 42.6 s，CPU 参考后端），Metal 待 Mac 验证 |
| 2026-12-25 | `v0.2.0` | 发布 v0.2.0：MLX 经 Manager 服务与 MLX 目录条目；用户在 Apple Silicon Mac 上的 Metal 验证（setup → Open → GPU 对话与工具调用、MLX 相关 go test）全部通过 |
| 2026-12-26 | 本分支 | llama.cpp 切分模式 row/tensor/auto：规则版选择（NVLink 同型号→tensor）、架构拒绝名单、`nvidia-smi topo` 链路、sim 并行阶段代价；vdevice 验证，实卡待测 |
| 2026-12-26 | 本分支 | 设备账本按稳定设备 ID（PCI 总线号）计费、逐卡上限与指标，`VRAM*` → `DeviceBudget`/`-device-mib`，CUDA/Vulkan 同卡去重 |
| 2026-12-26 | 本分支 | KV 放主机（`offload_kqv`）：`-kv-placement`、主机记账与 sim 代价；主设备/输出层说明 |
| 2026-12-26 | 本分支 | 多卡验收：`plan -split-mode/-cpu-experts/-kv-placement`、vdevice 拓扑驱动 auto、`task multigpu:plan` 等 |
| 2026-12-26 | 本分支 | MoE 专家下放：`tensor_buft_overrides` 绑定、`-cpu-experts`/`-override-tensor`、部分卸载之前的专家档与主机记账；vdevice 验证，实卡待测 |
| 2026-12-27 | 本分支 | 自研约束解码替换 GoInfer constrain：141 个 schema 等价对拍；json/tools 套件在 GoInfer CPU 与 llama.cpp 上 0 个输出变化 |

## 2026-12-16 · 批量下载 CLI 路径

Linux amd64（80 线程），Go 1.27.3，CGO_ENABLED=0。上一节给 `hfcache` 加了按文件并发，
但 `modelfetch.Fetch`、`task fetch`、`deploy pull` 与 `script/image` 仍逐个文件调用，
多文件仓库拿不到并发。本次新增 `modelfetch.FetchMany`：同一仓库/提交的多个文件只调用
一次 `Resolver.Download`（仓库元数据与文件树只取一次），每文件保留自己的固定 SHA-256
与大小上限；全部文件下载并校验后先暂存在目标目录旁，再逐个原子链接到位，失败则取消
其余文件、回滚本次已放置的目标，不留下半成品。`task fetch` 支持
`FILES=a,b DESTS=x,y`，`deploy pull` 按 `source.repo`/`revision` 分组，`script/image`
把同一仓库的组件（Qwen-Image 的 DiT 与 VAE）合成一组、跨仓库组（文本编码器）并行。

### 可复现测量（假服务器）

[internal/modelfetch/fetch_bench_test.go](internal/modelfetch/fetch_bench_test.go) 构造
7 个文件的仓库：config、tokenizer、tokenizer_config 与 4 个 64 KiB 分片（合计约
262 KiB），每个 `resolve/` 先等 40 ms 再返回，模拟每文件独立延迟。冷缓存每轮都用新的
`HF_HUB_CACHE`；热缓存先预热一次，测量只含发布。`-benchtime=5x`（热缓存另跑
`-benchtime=50x -count=3`）：

| 配置 | 每轮 wall time | 吞吐 | 相对逐文件 |
| --- | --- | --- | --- |
| 冷缓存，逐文件 `Fetch`（变更前） | 323.3 ms | 0.81 MB/s | 1.00× |
| 冷缓存，一次 `FetchMany`（变更后） | 90.6 ms | 2.90 MB/s | 3.57× |
| 热缓存，逐文件 `Fetch`（变更前） | 1.49–2.25 ms | — | 1.00× |
| 热缓存，一次 `FetchMany`（变更后） | 1.35–1.87 ms | — | 噪声内持平 |

冷缓存的 3.57× 来自两点：4 个分片在默认 4 路并发下同时下载（7 个文件分两批），
且 revision/tree 从每文件各一次降为整批一次；串行理论下界约 7×40 = 280 ms，实测
323 ms 与之一致。热缓存没有网络可重叠，批量只省去重复的缓存扫描并少约 20% 分配
（867 → 692 allocs/op），wall time 差异落在噪声内。真实网络受单机总带宽限制时仍可能
如上一节所述没有缩短；批量层的收益是“一次解析 + 并发文件”，不改变总带宽。

### 正确性与失败边界

- 一次批量的每文件结果（`Result.Bytes/Verified`）与总字节和 `hfcache.Result` 一致；
  同一文件发布到多个目标只计一次下载字节。
- 任何目标在联网前已存在即整批拒绝，且不发起请求；已有文件从不覆盖。
- 下载失败或任一文件摘要不符时，批量不发布任何目标（暂存项全部删除），错误通过
  `*modelfetch.FileError` 指名仓库内文件；`deploy pull` 的该组计为全部失败并继续后面
  的组，`script/image` 取消其他组并按原有离线/摘要提示报错。
- 缓存层仍由 `hfcache` 保证：失败不安装快照，已校验 blob 与可续传 `.incomplete`
  留在缓存，重跑继续；批量不改变两个进程不重复下载同一分片的保证。

验证：`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过；`internal/modelfetch` 新增
假服务器测试覆盖一次调用只取一次 revision/tree、分片确实重叠且不超过文件数、
HTTP 404 一个文件时取消兄弟且所有目标都不存在、单文件摘要不符、已存在目标零请求、
离线缺缓存、混合缓存/下载的逐文件来源、部分缓存时陈旧条目的丢弃重下、无上限文件
不被同批上限拒绝，以及 `FetchMany` 对混合仓库/重复目标的拒绝；`deploy pull` 的测试
覆盖同仓库两组件的单次解析，以及离线时逐文件发布缓存中已有的成员。

## 2026-12-16 · 自持绑定的分层 KV 卸载

Linux amd64 CPU，Go 1.27.0，CGO_ENABLED=0，llama.cpp b13171，yzma v1.35.0，
Qwen2.5-0.5B-Instruct Q8_0。单前缀槽、窗口 2048、输出上限 16、贪心解码，
提示 694 token：先以 alice 冷算，再用 bob 的短请求占满唯一的槽把 alice
挤出到分层，然后重复请求 alice。

| 绑定 | 层 | 冷算 | 恢复 | 复用 | 统计 |
| --- | --- | --- | --- | --- | --- |
| own | 主机内存 256 MiB | 3.96 s | 0.44 s | 693/694 | Offloads=4 Restores=3 RestoreFailures=0 |
| own | 强制写盘（主机 1 MiB / 磁盘 512 MiB） | 3.60 s | 0.55 s | 693/694 | Spills=2 Restores=3 RestoreFailures=0 |
| yzma | 主机内存 256 MiB | 3.61 s | 0.40 s | 693/694 | Offloads=4 Restores=3 RestoreFailures=0 |
| yzma | 强制写盘 | 3.19 s | 0.52 s | 693/694 | Spills=2 Restores=3 RestoreFailures=0 |

三次生成的文本逐字一致。耗时是单次主机测量，受其他线程负载影响，不能当作
加速比；同一进程内两条绑定共享一次 llama.cpp 后端初始化。

绑定侧新增 `llama_state_seq_get_size/get_data/set_data`、
`llama_memory_seq_pos_max` 与 `llama_memory_clear`，公共包以
`Context.StateSeq*`、`Memory.SeqPosMax/Clear` 暴露。`ownKV` 实现
`cache.Offloader`，负载仍以指纹摘要开头，恢复延迟到 decode、用
`MemorySeqPosMax` 核对位置，失败计入 `restore_failures` 并退回预填充。
运行时层的指纹、隔离、预算、LRU、写盘协程和指标未改。

对拍门禁新增 `qwen25-offload`：前缀 KV 拷出后关闭源上下文，恢复进新会话
再重放尾部。`task parity` 11 pass、1 skip（`lfm2-audio` 缺资产），
该用例恢复后的 logits 与 yzma 逐位相同（`max_abs=0`），并在比较中要求
精确相等。`TestOffloadRestore` 的四个 llama.cpp 子测试（yzma/own ×
主机/磁盘）全部通过；`CGO_ENABLED=0 go test ./...`、`go vet ./...`、
`task build:matrix`、`task docs:check` 通过。yzma 退役的前置条件与移除顺序
见[退役清单](.design/yzma-retirement.md)。
## 2026-12-16 · 冷启动：重叠摘要、受信摘要缓存与并行组件

Linux amd64 CPU（80 核，AVX2，无 `sha_ni`），Go 1.27，CGO_ENABLED=0，llama.cpp b13171（yzma），热页缓存。固定权重 Qwen2.5-0.5B-Instruct Q8_0（645 MiB）与 SmolLM2-135M-Instruct Q8_0（138 MiB）。每项 9 次取中位数；宿主计时噪声较大（单次可差 ±20%），下表同一次运行内对比。

解析阶段（pre-load，ms）：

| 阶段 | 改前 | 改后（严格） | 改后（缓存命中） |
|---|---:|---:|---:|
| stat + 头部 | 32.0 | 29.0 | 40.4 |
| GGUF 解析 | 68.5 | 75.9 | 79.2 |
| Go 分词器 | 101.5 | 95.0 | 123.6 |
| 模板选择 | 0.3 | 0.2 | 0.2 |
| 整文件摘要 | 2417.6 | 2451.7 | 0 |
| **合计（摘要与解析重叠）** | **2648.4** | **2505.1** | **243.1** |

严格模式把 GGUF 解析与分词器构建放到摘要 goroutine 之外并行执行，总时间从“摘要 + 解析”变为“max(摘要, 解析)”，本机约占 5%。启用 `-digest-cache` 且文件未变化时跳过整文件读取，pre-load 降低约 91%。缓存表各行不可相加：命中时摘要耗时为 0，其余阶段仍在关键路径上。SmolLM2-135M Q8_0 同条件为 857.3 → 749.0 → 82.4 ms（约 −13% / −90%）。

真实加载（Qwen2.5 Q8_0，`infer.Open` + 1 token 请求）：

| 路径 | open | 其中解析 | 其中 native load | 首次请求（建上下文 + 预填 + 1 token） |
|---|---:|---:|---:|---:|
| 严格（两轮） | 3372.7 / 3416.8 ms | ≈ 3000 ms | 543.1 / 318.8 ms | 273.8 / 155.1 ms |
| 缓存命中（第二轮） | 571.1 ms | 250.9 ms | 319.9 ms | 115.1 ms |

两次 `open` 都命中摘要缓存时，整个冷启动从约 3.4 s 降到约 0.57 s（约 −83%），其中解析只剩头部读取、GGUF 解析与分词器。`context_create` 本身约 19 ms，首次请求的其余时间是预填与首个 token。摘要仍是 SHA-256；本机没有 `sha_ni`，`crypto/sha256` 的 AVX2 路径约 250 MB/s，645 MiB 文件本身就要 2.4–3.0 s，这是严格模式无法进一步大幅压缩的原因。摘要缓存默认关闭，严格模式每次读取全部字节，验证保证不变。

测试：`internal/model/digest_test.go` 覆盖命中、非信任目录、大小/mtime/inode 失效、原子替换、缓存关闭逐次重算与严格结果一致；`lazy_test.go` 覆盖内置 renderer 解析不建词表、加载前补齐；`internal/parallel/parallel_test.go` 与现有图像身份测试验证并行摘要与串行结果一致。`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过。设计见[模型身份](.design/models.md#文件身份与信任)与[生命周期](.design/lifecycle.md#按需加载与空闲卸载)。

## 2026-12-16 · 严格摘要：测量、stdlib 决策与默认复用

Linux amd64（Xeon E5-2698 v4 @ 2.2 GHz，80 线程，AVX2，无 `sha_ni`、无 AVX-512），Go 1.27.3，CGO_ENABLED=0。权重 Qwen2.5-0.5B-Instruct Q8_0（644.4 MiB，SHA-256 `ca59ca7f13d0e15a…`）。宿主负载波动大，每项重复 3–5 次取中位数；下表都在同一次运行内对比。

### 纯摘要吞吐

64 MiB、645 MiB 内存缓冲与 645 MiB 文件流式读取，`crypto/sha256` 对照 `github.com/minio/sha256-simd` v1.0.1：

| 场景 | stdlib | sha256-simd | 说明 |
|---|---:|---:|---|
| 64 MiB 内存 | 294.3 MB/s (0.228 s) | 292.9 MB/s (0.229 s) | AVX2 |
| 645 MiB 内存 | 290.9 MB/s (2.325 s) | 292.9 MB/s (2.309 s) | AVX2 |
| 645 MiB 文件 | 280.0 MB/s (2.414 s) | 282.7 MB/s (2.390 s) | 1 MiB 读缓冲，热页缓存 |
| 64 MiB，`GODEBUG=cpu.avx2=off` | 143.5 MB/s | 143.8 MB/s | 证明标准库走 AVX2 |
| arm64 64 MiB（qemu-aarch64 `-cpu max`，模拟） | 21.8 MB/s | 22.8 MB/s | 非真实硬件，只用于确认同一指令路径与摘要一致 |

所有场景两种实现的摘要逐字节相同。标准库在 amd64 按 SHA-NI → AVX2 → 通用实现分派，在 arm64 使用 Armv8 SHA2 指令；`sha256-simd` 是同一类向量实现，没有可测增益。依赖自持方向下新依赖需要强证据，这里没有，因此决定不新增依赖：严格模式的成本是单流 SHA-256 本身，分块链无法并行，645 MiB 就是约 2.3 s。本机没有 SHA-NI 与 AVX-512，无法实测这两条路径；有 SHA-NI 的主机标准库会自动使用。

### 冷启动 open（`infer.Open`，yzma b13171 CPU）

| 路径 | 改前：默认严格 | 改后：默认首次（未命中） | 改后：默认命中 | 改后：`-strict-digest` |
|---|---:|---:|---:|---:|
| 热页缓存 | 2761.5 ms | 2750.6 ms | 459.8 ms | 2761.5 ms |
| 冷页缓存 | 3596.6 ms | — | — | 3596.6 ms |

仅解析（pre-load，不含 native load）：

| 路径 | 合计 | 其中摘要 |
|---|---:|---:|
| 严格 `Resolve`（热页） | 2474.3 ms | 2444.4 ms (273 MB/s) |
| 严格 `Resolve`（冷页） | 3280.6 ms | 3182.5 ms |
| 默认缓存命中 | 207–214 ms | 0 |

服务进程现在默认复用未变化文件的摘要，所以重载与空闲卸载后再加载从约 2.76 s 降到约 0.46 s（约 −83%）；新进程第一次打开仍付 2.4–2.8 s，这是单流 SHA-256 在本机的下限。`-strict-digest` 恢复每次读取全部字节，`-digest-cache` 把复用收窄到显式目录，两者互斥；显式传入空的 `-digest-cache` 仍表示不复用。`-pinned`/`pinnedOnly` 准入始终忽略缓存并读取全部字节（否则原地改写并恢复元数据可以绕过内置摘要白名单），新进程首次打开、隔离 worker 与 `-inspect` 也全量摘要。inode 为 0 的挂载（部分 FUSE/网络文件系统）不使用缓存，避免键退化为大小与 mtime。摘要值没有变化：缓存复用同一个 SHA-256，既有测试逐项比较严格与缓存路径的 ID、模板摘要与组合身份，实测文件摘要与 `sha256sum` 相同。

测试：`TestModelDigestCacheTrustsConfiguredPaths` 覆盖默认缓存的未命中/命中，`TestModelDigestCacheStillInvalidates` 覆盖大小、mtime 与 inode 变化失效，`TestPinnedResolveIgnoresDigestCache` 覆盖 pinned 准入忽略缓存并重新摘要，`TestFileIdentityRejectsZeroInode` 覆盖 inode 为 0 的挂载，`TestDigestCachePolicy` 覆盖默认、严格、显式空目录、目录限定与互斥组合；`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过。设计见[模型身份](.design/models.md#文件身份与信任)。

## 2026-12-16 · opt-in 持久摘要缓存

Linux amd64 CPU，Go 1.27.3，CGO_ENABLED=0。Qwen2.5-0.5B-Instruct Q8_0，
675,710,816 B（约 645 MiB），SHA-256 `ca59ca7f…6844e`。每次测量都是一次新的
`tingly-infer validate --config …` 进程，配置只声明该权重并使用
`runtime.library: none`，因此数字包含读头、解析、分词器与模板选择，只差摘要
路径。主机与其他线程共享，测量前后 loadavg 为 5.48/5.82/8.22 → 6.42/6.04/8.24。

| 路径 | 第 1 次 | 第 2 次 | 第 3 次 | 说明 |
|---|---:|---:|---:|---|
| 改前：无持久缓存（每进程全量摘要） | 3.29 s | 2.77 s | 3.05 s | 默认进程内缓存对新进程无效 |
| `-digest-cache-file`，新文件（未命中） | 3.02 s | 2.55 s | 3.20 s | 摘要后写入缓存 |
| `-digest-cache-file`，命中 | 0.21 s | 0.20 s | 0.21 s | 另两次 0.19 s / 0.27 s；另有一次 2.43 s 的主机负载异常 |

命中时只读取 322 B 的缓存文件，不再读取 645 MiB 权重；中位数从 3.05 s
降到约 0.21 s（约 −93%）。缓存条目记录绝对路径、设备号、inode、大小与
mtime（纳秒），任何一项不符都会重新摘要并覆盖；文件权限 0600，写路径为
同目录临时文件加 rename。`-strict-digest` 不创建、不读取也不写入该文件。

测试：`TestPersistentDigestCacheHitAcrossProcesses` 覆盖跨进程命中与权限，
`TestPersistentDigestCacheMismatchRehashes` 逐项改写设备号、inode、大小、
mtime 与路径，`TestPersistentDigestCacheCorruptFiles` 覆盖垃圾、截断、错误
schema 与超过 1 MiB 的文件，`TestPersistentDigestCacheCapsEntries` 覆盖 4096
条上限，`TestPersistentDigestCacheConcurrentWriters` 覆盖同一文件的并发写入，
`TestPersistentDigestCacheRefusesSymlink` 覆盖符号链接拒绝，
`TestDigestMatchesSHA256Sum` 与系统 `sha256sum` 比较摘要（设置 `TINGLY_QWEN`
时还比较真实权重）。`TestDigestCacheFilePolicy` 覆盖 strict 忽略与配置校验，
`TestDigestCacheMetrics` 覆盖状态与 `/metrics` 计数。`CGO_ENABLED=0 go test
./...`、`go vet ./...`、`task build:matrix` 通过。设计见[模型身份](.design/models.md#文件身份与信任)。

## 2026-12-16 · 后端横向基准（yzma / own / GoInfer CPU）

Linux amd64 CPU，Go 1.27.3，CGO_ENABLED=0，llama.cpp b13171，yzma v1.35.0；
Xeon E5-2698 v4，80 逻辑核，8 线程（GOMAXPROCS=8）。主机由多个线程共享，
运行前后 loadavg 为 6.09/20.78/21.10 → 10.24/16.43/19.38，时间波动明显。

`task bench:backends`（[命令](script/bench/main.go)，[指标实现](internal/bench/backends.go)）
在独立子进程里加载 Qwen2.5-0.5B-Instruct Q8_0（SHA-256 `ca59ca7f…`，上下文 2048），
每个提示预热一次后记录 5 轮，greedy 采样、关闭前缀/会话缓存、固定生成 64 token。
标定后提示为 128 与 1022 token。加载时间为 `Open`；prefill 速率为 prompt_tokens / TTFT；
峰值 RSS 为子进程 `VmHWM`。表内为中位数（最小值-最大值）。

| 引擎 | 加载 s | 峰值 RSS MiB | 128 TTFT ms | 128 prefill tok/s | 128 decode tok/s | 128 wall ms | 1022 TTFT ms | 1022 prefill tok/s | 1022 decode tok/s | 1022 wall ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yzma | 2.90 | 884 | 406 (393-413) | 315 (310-326) | 57.0 (50.3-59.7) | 1512 (1454-1646) | 3281 (3198-3318) | 312 (308-320) | 50.4 (48.6-55.5) | 4456 (4450-4580) |
| own | 3.00 | 932 | 407 (382-1111) | 314 (115-335) | 50.8 (49.3-63.6) | 1665 (1383-2352) | 3255 (3201-3354) | 314 (305-319) | 48.1 (36.1-50.5) | 4568 (4490-5100) |
| cpu | 3.37 | 1287 | 717 (695-727) | 179 (176-184) | 48.1 (44.7-48.8) | 2038 (2025-2158) | 6104 (5985-6360) | 167 (161-171) | 38.3 (37.1-42.5) | 7831 (7617-7864) |

对照：yzma 与自持绑定基本持平。128 token 上 TTFT 均约 407 ms、prefill 约 315 tok/s；
1022 token 上 TTFT 约 3.25-3.28 s、prefill 约 312-314 tok/s。decode 中位数 yzma
（50.4-57.0 tok/s）略高于 own（48.1-50.8 tok/s），但 own 在 128 token 有一次 CPU 争用
离群（TTFT 1.1 s、wall 2.35 s），范围比中位数更能说明共享主机的噪声。GoInfer CPU 的
prefill 慢约 1.8 倍，TTFT 高 0.8-0.9 倍，decode 低 16-25%，峰值 RSS 高约 39-46%；
加载时间 3.37 s 对 2.90-3.00 s。本机共享，正式比较应在固定负载下重复采样。

原始报告：`.local/bench/backends-baseline.json`（git 忽略）。命令：

```sh
task bench:backends MODEL=/path/qwen2.5-0.5b-instruct-q8_0.gguf \
  LIB=$PWD/lib/b13171/linux-amd64-cpu REPS=5 JSON=.local/bench/backends-baseline.json
```

## 2026-12-16 · 并行下载 HF 分片

Linux amd64（80 线程），Go 1.27.3，CGO_ENABLED=0。此前 `hfcache` 按顺序逐个文件下载，
多分片模型的各分片首尾相接。本次加入按文件的有界并发：
`Options.Concurrency` 默认 `DefaultConcurrency = 4`，超过 `MaxConcurrency = 16` 截断，
非正值取默认；单文件内部仍不切分。每个文件保留自己的锁、`.incomplete`、Range 续传和
LFS SHA-256 校验，所有文件成功后才把临时快照原子改名为正式快照。

### 可复现测量（假服务器）

[hfcache/download_bench_test.go](hfcache/download_bench_test.go) 的
`BenchmarkDownloadShards` 构造 12 个文件的模型：config、tokenizer、tokenizer_config、
index 与 8 个 1 MiB 分片（共约 8 MiB）。每个 `resolve/` 响应先等 20 ms，再按 128 KiB
分块、每块 15 ms 发送，模拟每文件独立的延迟与带宽；冷缓存，`-benchtime=3x`：

| 配置 | 每次 Resolve | 吞吐 | 相对串行 | 峰值并发请求 |
| --- | --- | --- | --- | --- |
| 变更前（串行实现，同一 harness） | 1.181 s | 7.10 MB/s | 1.00× | 1 |
| 变更后 `Concurrency=1` | 1.163 s | 7.21 MB/s | 1.02× | 1 |
| 变更后默认（4） | 0.351 s | 23.92 MB/s | 3.31× | 4 |
| 变更后 `Concurrency=16` | 0.192 s | 43.61 MB/s | 6.04× | 12 |

吞吐按 benchmark 的 `SetBytes` 口径（1 MB = 10⁶ B）。文件序列（同一次运行的 start/end）：
串行时严格首尾相接，config 0–20 ms、分片 1 20–147 ms、分片 2 149–277 ms …… 分片 8
923–1051 ms、尾部小文件 1052–1113 ms；默认 4 路时分片 1–4 在 0–21 ms 同时开始、约
131 ms 完成，分片 5–8 在 132–153 ms 开始、约 281 ms 完成，小文件补空槽；16 路时 12 个
文件全部在 0–17 ms 开始，峰值 12（受文件数限制，不是 16）。并发只叠加文件之间。

### 真实网络

2026-12-16 05:29–05:49 UTC，Qwen/Qwen2.5-3B-Instruct，2 个 safetensors 分片
（3,968,658,944 + 2,203,268,048 字节），连同小文件共 6,183,451,098 字节，冷缓存，
官方站（`resolve/` 由 CDN 服务）：

| 配置 | wall time | 吞吐 | 相对串行 |
| --- | --- | --- | --- |
| 串行（变更前） | 9m09.6s | 10.73 MiB/s | 1.00× |
| 默认 4 路（变更后） | 9m47.9s | 10.03 MiB/s | 0.94× |

串行序列：config/generation_config/merges 在 0–1.3 s，分片 1 于 5m51s 完成，
分片 2 于 9m06s 完成，index/tokenizer/tokenizer_config/vocab 在最后 2 s。
并发序列：小文件在 0.7–3.2 s 全部完成，两个分片从约 1 s 起同时下载，分片 2 于
6m32.8s 完成，分片 1 于 9m47.9s 完成。两路合计约 11 MiB/s，与串行单路相同：
本机对外带宽是总量瓶颈，两个连接只是分摊，并行没有缩短下载；真实收益取决于每条
连接是否各自受限（例如镜像限速或 CDN 按连接限速）。本机同时有其他线程在下载权重，
真实数字偏噪声，以本地可复现测量为准。

### 正确性与并发边界

- 失败取消：任一文件失败即取消其余请求，返回原始错误；已校验的 blob 和可续传的
  `.incomplete` 留在缓存，不安装临时或正式快照，也不写 `refs/`。重跑会续传并成功。
- 不重复下载：锁仍是每个 `<sha>--<path>` 一把；两个进程（测试里是两个 resolver）
  并发解析同一仓库时，每个 LFS 分片只发生一次完整请求，另一个在锁后按 blob 名与大小命中。
- 进度：回调在同一个互斥区内串行触发，`Index` 是完成顺序的 1 起计数，`TotalBytes`
  是已完成文件的累计值，因此终端行不会交错，最终值等于 `Result.Bytes`。
- 内存：每个文件仍以 `io.Copy` 流式写盘，并发只增加 4–16 个固定缓冲区；`MaxFileBytes`
  在写前（树大小/响应头）和写入过程中都继续生效。
- 元数据（revision、tree）仍串行；取消发生在进入文件下载前时直接返回
  `context.Canceled`，不会被当成“无文件可下”而安装空快照。
- 内容是 LFS 摘要相同的两个路径共享同一个 blob 与 `.incomplete`，因此除按路径的锁外
  还按摘要加一把锁（先路径后摘要，顺序固定）；并发时只有一个真正下载，两个快照条目
  指向同一已验证 blob。`Logger` 也像 `Progress` 一样串行调用。

本次只改 `hfcache` 层：`internal/modelfetch.Fetch`（`task fetch`、`deploy pull`、
`script/image`）每次调用只请求一个文件，这些命令仍按文件逐个调用，行为与之前相同；
要让它们也并行，需要把同一部署的多个文件合并成一次带文件列表的 `Download`。

验证：`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task docs:check` 通过；
`CGO_ENABLED=1 go test -race ./hfcache` 通过。新增测试覆盖并行请求确实重叠、显式
并发上限与 16 路封顶、单文件失败取消慢速兄弟、失败后重试、进度完整性、两个并发
resolver 不重复下载分片、相同内容分片只下载一次、`Logger` 串行与预取消上下文；
既有测试继续覆盖摘要/大小不符、离线、镜像、续传和锁。

## 2026-12-16 · 自持绑定的聊天模板渲染

Linux amd64 CPU，Go 1.27.0，CGO_ENABLED=0，llama.cpp b13171，yzma v1.35.0。
固定权重 Qwen2.5-0.5B Q8_0、Qwen3-0.6B Q8_0、SmolLM2-135M Q8_0 与
SmolVLM-256M Q8_0 的 `tokenizer.chat_template` 都内嵌 Jinja，文本请求走
GoInfer 结构化模板或 Jinja，没有检查点声明内置 renderer 名。

`llama/chat_test.go` 因此构造一个只含元数据的最小 GGUF，把
`tokenizer.chat_template` 写成 `chatml`：`model.Resolve` 选择
`renderer=llama`，`Program.Segments` 的占位符校验输出与 yzma 的
`ChatApplyTemplate` 逐字节相同。同一测试对 b13171 注册的全部 54 个名称
（普通与约 50 KiB 长提示，覆盖缓冲区增长）比较两个实现，结果全部一致；
`chatml` 的固定文本也逐字核对。`TestModelChatTemplateSurface` 在真实
Qwen2.5 上以 NULL 名称读取默认 Jinja 模板，并确认不存在的命名模板返回空。

未注册的名字（例如 `chatml2`）在识别阶段返回
`unsupported llama.cpp chat template "chatml2"`，不会降级到 Go/Jinja。
生产 `own` 适配器不再拒绝该表面：[own_live_test.go](internal/backend/llamacpp/own_live_test.go)
的 `TestOwnBindingBuiltinTemplateLive` 用 `-llama-template=chatml` 的解析结果
加载 Qwen2.5，断言渲染文本为 ChatML，并让引擎完成 1 个 token 的生成。
审查修正两点：内置 renderer 的输出没有前导 BOS，非 raw 编码改用
`add_special`，与 llama.cpp 服务器一致；占位符重组改为逐条消息允许首尾
空白差异，mistral-v3 的 assistant 裁剪与 gemma 的 system 提示移动都能重建，
纯空白 system 使 gemma 改变结构时仍以明确错误拒绝。
`task parity` 仍为 10 pass、0 fail、1 skip（`TINGLY_AUDIO` 未设置）。
`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task build:matrix`、
`task docs:check`通过。未验证 GPU。

## 2026-12-15 · 旧补全与嵌入重排

Linux amd64，Xeon E5-2698 v4（80 线程），Go 1.27.3，CGO_ENABLED=0，
llama.cpp b13171 CPU。权重来自共享缓存：SmolLM2-135M-Instruct Q8_0
（`TINGLY_COMPLETION`）与 bge-small-en-v1.5 Q8_0（`TINGLY_EMBED`），
`YZMA_LIB` 指向本 worktree 的 `lib/b13171/linux-amd64-cpu`。

### 旧补全

`TestCompletionRawLive`：同一提示 `The capital of France is` 走 Raw 补全与
聊天路径。Raw 只编码 BOS 加提示本身，共 **5** 个 prompt token；聊天模板渲染
ChatML 后为 **35** 个，说明 `/v1/completions` 确实绕过了模板。请求
`max_tokens=8, temperature=0, echo=true` 返回：

```text
The capital of France is Paris. Paris is a city known for
```

echo 前缀与提示逐字一致；字符串提示与单元素数组都返回 200。

### 嵌入重排

`TestRerankLive`：查询 `A man is playing a guitar`，三篇文档经
`/v1/rerank`（bge-small-en-v1.5 Q8_0）返回：

| 排名 | index | relevance_score | 文档 |
| --- | --- | --- | --- |
| 1 | 0 | 0.8688 | A person performs music on a guitar |
| 2 | 2 | 0.5165 | A chef is cooking dinner in a kitchen |
| 3 | 1 | 0.2986 | The stock market fell sharply on Tuesday |

相关句明显高于无关句；`top_n=1` 只返回第一条。分数是余弦相似度，重排不是
cross-encoder，质量与专用 reranker 不同。

### 复查命令

```sh
export YZMA_LIB=$PWD/lib/b13171/linux-amd64-cpu
export TINGLY_COMPLETION=<cache>/SmolLM2-135M-Instruct-Q8_0.gguf
export TINGLY_EMBED=<cache>/bge-small-en-v1.5-q8_0.gguf
CGO_ENABLED=0 go test ./internal/runtime -run 'TestCompletionRawLive|TestRerankLive' -v
```

## 2026-12-15 · 端到端冒烟矩阵

Linux amd64，Xeon E5-2698 v4（80 线程），Go 1.27.3，CGO_ENABLED=0。
运行前后 `/proc/loadavg` 为 2.96 / 5.66，属共享主机的中等负载。
`task e2e` 全量 19 步，2m1.673s，19 通过、0 跳过、0 失败。

| 步骤 | 结果 | 耗时 | 观测 |
| --- | --- | --- | --- |
| chat | PASS | 3.331s | 31 prompt / 7 completion token |
| chat-stream | PASS | 4.016s | 18 个 SSE 帧，finish=length，收到 `[DONE]` |
| tools | PASS | 4.472s | `finish_reason=tool_calls`，`get_weather(city=Paris)` |
| thinking | PASS | 9.425s | 预算 8 生成 72 token；不限额 96 token 且推理更长 |
| replicas | PASS | 6.794s | 2 个副本，第二次同前缀请求命中 84 token，1 次 cache-hit 路由 |
| batch | PASS | 4.754s | 4 项按输入顺序返回，含 usage |
| lora | PASS | 4.557s | 适配器输出与基座不同；scale 0 与基座逐字一致 |
| kv | PASS | 3.109s | `kv=q8_0`，6528 B/token |
| embeddings | PASS | 0.249s | dim=384，相关句余弦 0.882，无关句 0.332 |
| vision | PASS | 3.514s | 128×128 红色方块，回答 `Red.` |
| audio | PASS | 8.139s | 10 秒新闻片段，回答 `The New York Times` |
| image | PASS | 25.743s | 256×256、1 步 SD-Turbo PNG |
| img2img | PASS | 12.880s | strength 0.5、2 步，输出与输入不同 |
| metrics | PASS | 3.490s | 解析 29 个指标族，`tingly_infer_requests_total=1` |
| requests | PASS | 3.471s | 请求环 1 条记录，未包含提示文本 |
| serve | PASS | 7.452s | YAML 双模型（Qwen2.5 + SmolLM2），SIGTERM 退出码 0 |
| drain | PASS | 10.724s | 排空期间新请求被拒绝，进行中的流收到 161 帧和 `[DONE]`，退出码 0 |
| validate | PASS | 5.546s | 双模型服务文件 0 error |
| pull | PASS | 0.007s | `--dry-run` 打印下载计划，无网络无写入 |

权重全部来自共享缓存，未随仓库分发：Qwen2.5-0.5B Instruct Q8_0、
Qwen3-0.6B Q8_0、SmolLM2-135M Q8_0、Qwen2.5-0.5B astrotrust LoRA（r=8）、
bge-small-en-v1.5 Q8_0、SmolVLM-256M-Instruct Q8_0 + mmproj、
LFM2-Audio-1.5B Q8_0 + mmproj、SD-Turbo f16 Q8_0。聊天、工具、思考、
批量、副本、指标和请求环使用 GoInfer CPU；LoRA、KV q8_0、嵌入、视觉和音频
使用 llama.cpp b13171；生图使用 stable-diffusion.cpp master-1247。

**发现**　sd.cpp 与 llama.cpp 各自携带一份 ggml，进程级 ggml 守卫拒绝在同一
进程里加载第二份。先跑 llama 步骤再在进程内加载 sd.cpp 时，生图返回 500
`inference backend failed`；两条生图步骤单独运行时正常。矩阵因此把生图模型
放进独立的 `tingly-infer -config` 子进程（YAML `image` 块），既避开冲突，
也覆盖了配置解析、子进程启动和排空退出。若要同进程共存，需要同一份 ggml
构建，或把两种后端都放进隔离子进程。

### 复查命令

```sh
export TINGLY_QWEN=/path/qwen2.5-0.5b-instruct-q8_0.gguf
export TINGLY_QWEN3=/path/qwen3-0.6b-q8_0.gguf
export TINGLY_SMOLLM=/path/SmolLM2-135M-Instruct-Q8_0.gguf
export TINGLY_LORA=/path/qwen2.5-0.5b-instruct-astrotrust-lora-f32.gguf
export TINGLY_EMBED=/path/bge-small-en-v1.5-q8_0.gguf
export TINGLY_VLM=/path/SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_MMPROJ=/path/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_AUDIO=/path/LFM2-Audio-1.5B-Q8_0.gguf
export TINGLY_AUDIO_MMPROJ=/path/mmproj-LFM2-Audio-1.5B-Q8_0.gguf
export TINGLY_SD_MODEL=/path/sd_turbo-f16-q8_0.gguf
export YZMA_LIB=$PWD/lib/b13171/linux-amd64-cpu
export TINGLY_SD_LIB=$PWD/lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu
task e2e
```

缺少任一文件时对应步骤跳过并打印缺失路径；`task e2e -- --only chat,vision`
只跑选中的步骤，`task e2e -- --list` 列出全部步骤。`CGO_ENABLED=0 go test ./...`
与 `go vet ./...` 通过。

## 2026-12-15 · 优雅排空与进程退出

Linux amd64，Go 1.27.0，CGO_ENABLED=0。GoInfer CPU 加载
`qwen2.5-0.5b-instruct-q4_k_m.gguf`，端口 18994–18996，`-drain-timeout 120s`。
请求 80 tokens 的流式长回答，首帧到达后发信号或调用管理端点。

- SIGTERM：收到信号时已输出 3 个 data 帧。排空让生成继续，客户端收到 83 个
  data 帧、`finish_reason: length` 和 `[DONE]`，curl 退出码 0，排空耗时 2.674s，
  进程日志为 `drained in 2.674s, exiting`，退出码 0。
- `POST /admin/drain?grace=120s`：`/readyz` 由 200 变为 503；新聊天请求返回
  503 与 `Retry-After: 1`；在途流仍完整收到 83 个 data 帧和 `[DONE]`；
  响应 `status=drained, drained=true, inflight=0`。之后 `/readyz` 保持 503，
  SIGTERM 后退出码 0。
- 强制路径：`-drain-timeout 0s` 下在流中发 SIGTERM，日志记录
  `drain grace 0s exceeded: canceled 1 in-flight requests` 与强制退出，退出码 1，
  流被连接关闭截断，进程未挂起。
- `CGO_ENABLED=0 go test ./...`、`go vet ./...` 与针对排空测试的
  `CGO_ENABLED=1 go test -race` 通过。假后端覆盖慢流完成、503 与 Retry-After、
  abort 取消、就绪与健康分工、bearer 鉴权、宽限期内的信号退出和超时强制退出。

## 2026-12-13 · M2

Linux amd64，CPU 配额 4 核，16 GiB 内存上限。Go 1.27.0，GoInfer v0.27.0，
int8int8 直接加载。权重为官方 Q8_0。未随仓库分发。

- Qwen3 单轮测试使用“只回答数字：1+1等于几？”。默认模式生成 7 tokens 后停止。
  开启思考，预算 2 时返回 length 和空文本，预算 256 时生成 206 tokens，
  返回可见答案 2 后停止。这里只验证模板、预算与输出处理。
- 独立进程从 Qwen2.5 启动，加入 Qwen3 后通过 SIGHUP 重载。Box 客户端的普通与
  SSE 请求均通过。两个模型并行回答“中国的首都是哪里？请简短回答。”，均答出北京。
  此时 /proc 中进程 VmHWM 为 1,395,228 KiB（约 1.33 GiB），包含加载过程。
  短请求的进程峰值不能代表满上下文或持续并发的内存需求。
- 损坏文件触发重载失败，两个原有模型仍列在 /v1/models 中。移除损坏文件及 Qwen2.5 后
  再次重载，Qwen2.5 请求返回 404，Qwen3 继续答出北京。SIGTERM 后退出码为 0。
- 自动化覆盖重复权重、部分加载失败清理及 SSE 排空。竞态检测仅运行目录、回滚和
  流式准入相关测试。网关验证范围为 internal/client，尚未经过完整鉴权与路由链路。

### 复查命令

在 Infer 仓库根目录按 README 准备权重。设置 TINGLY_QWEN、TINGLY_QWEN3、
TINGLY_INFER_ASSETS 和 YZMA_LIB，缺少对应变量时真实模型用例会跳过。
可选对照构建需要 README 中指定版本的原生库。竞态检测需要本机 C 工具链。

```sh
CGO_ENABLED=0 go test -count=1 -v ./...
CGO_ENABLED=0 go test -count=1 -tags gguf ./...
CGO_ENABLED=0 go vet ./...
CGO_ENABLED=0 go vet -tags gguf ./...
CGO_ENABLED=1 go test -race -run 'TestDirectorySwap|TestDirectoryRejects|TestPrepare|TestStreamAdmission' .
```

下一步优先记录长上下文内存曲线与 P95 延迟，再决定 KV 复用和有界队列策略。
Qwen3.5 与完整 Inkling 权重仍待验收。

## M3 · 2026-12-13

| 提交 | 验证范围 |
| --- | --- |
| `7b83bef56` | Qwen3.5-0.8B 社区 Q8_0，中文、算术、重复中文独立请求 |
| `ae02b39f1` | Box 临时配置，真实路由与 OpenAI 工作进程，错误令牌拒绝、普通和流式回答 |
| `d99864f7c` | 并发、等待容量、取消、按模型监控和可选 CPU 批解码 |
| `f91ce8a39` | 工作进程鉴权、按模型与凭证隔离的 KV 会话、用量与前缀实验 |
| `f5f7a050a` | 请求截止时间覆盖排队和生成 |
| `9fdc9577c` | 单次长输入样本不输出百分位数 |
| `663541486` | Inkling 2 Mini 社区低比特权重、文本回答通道和真实生成 |
| `f78bf0046` | Qwen3.5 续聊与改写末轮的状态一致性 |
| `0d8023797` | 修复网关遗漏的独立流式用量事件，验证别名和用量禁用开关 |

### Qwen2.5 前缀与并发

Linux amd64，Xeon Platinum 8573C，4 核配额，Go 1.27，CGO_ENABLED=0。
固定 Q8_0，模型已加载，重复相同输入。计时包括模板、编码、预填充和生成一个 token，
不含 HTTP、排队和加载。每组先执行一次带缓存的基准请求，再交替运行无缓存和复用请求。
相同输入几乎完全命中前缀，是有利于缓存的特例。

| 输入 / 复用 | 对数 | 无缓存 | 复用 | Go 堆快照 |
| --- | --- | --- | --- | --- |
| 128 / 127 | 30 | 中位 572.06 ms，P95 720.64 ms | 中位 67.99 ms，P95 89.16 ms | 1119 MiB |
| 1056 / 1055 | 1 | 5.303 s | 84.35 ms | 841 MiB |
| 3032 / 3031 | 1 | 31.20 s | 299.55 ms | 1098 MiB |

最后一组与 Inkling 加载部分重叠。长输入只有单次观测，Go HeapAlloc 是采样时的堆占用，
不能推导 KV 字节数或进程峰值。另一次真实会话测试复用 38/39 tokens，回答一致。

两路并发各生成 32 tokens，独立执行 2.410 s，批解码 2.445 s。
合并 31 步共 62 tokens，贪心输出一致。仅一次对照，当前没有收益证据，保留默认关闭。

在 Infer 仓库根目录按 README 设置 TINGLY_QWEN 后单独执行，避免其他推理作业干扰。

```sh
TINGLY_PROFILE=1 CGO_ENABLED=0 go test -count=1 -timeout 10m -run '^TestPrefixProfile$' -v .
CGO_ENABLED=0 go test -count=1 -run '^TestParallelCheckpoint$' -v .
CGO_ENABLED=1 go test -race -run 'TestWorkerAuth|TestHTTPDeadline|TestBoundedQueue|TestValidateCapacity|TestSessionOwnership|TestDirectorySwap|TestStreamAdmission|TestPrepareRollback' ./...
```

### 混合注意力与专家模型

Qwen3.5-0.8B 逐次对比使用会话与全新解码的回答、生成长度和结束原因。
首问 21 tokens，续聊 47 tokens 复用 23，替换最后一个问题后 47 tokens 复用 0。
三次结果与独立计算相同。改写历史允许退回重新计算，不能假设共享文本必然命中。

Inkling 2 Mini 使用 README 指定的 26.4B 参数社区量化文件，在 16 GiB 级 CPU 环境
独立运行。输入 28 tokens，生成 2 tokens，结果恰为数字 2，回调拼接相同，结束原因为 stop。
两次含校验及加载分别耗时 126.47 s、123.81 s。第二次以一秒间隔采样 /proc 中
VmHWM，最后一次读到 5,923,472 KiB，退出前最后一秒可能漏采。GoInfer 预估
加载预算 8.87 GiB。文件映射页可回收，短输入观测不能作为最低部署内存。
没有验证原版混合精度、图像、GPU、长文或任务准确率。

### 网关联调和验证范围

工作进程启用测试密钥 local，用临时 Box 配置将 local-chat 路由至 Qwen2.5。
错误模型令牌返回 401。修复前网关已计算用量，但提前跳过 choices 为空的尾部事件。
修复后普通和 SSE 文本一致，include_usage 请求只收到一条用量，合计与普通响应相同，
随后收到 [DONE]。内部协议测试还覆盖禁用输出时保留内部计量。此修复适用于
Box 的 OpenAI Chat 透传路径，未改变跨协议转换逻辑。

infer 默认及 gguf 构建均通过测试和 vet。三款 Qwen 使用真实权重，Inkling 单独执行。
新增的 Qwen3.5 会话测试单独复跑通过。竞态检测仅覆盖上列调度、鉴权和生命周期用例。
根模块运行 internal/protocol/stream 包与 README 的真实网关用例，未跑根仓库全量测试。

## M4 · 2026-12-13

| 提交 | 改动 |
| --- | --- |
| `4a2cb3ab7` | W8A8、W4A8 与 4 位输出表的算子选择和真实模型基准 |
| `aa03cde1f` | 可选 CUDA / Metal 后端、驻留检查与设备测试 |
| `347ce7bfd` | 禁用 GPU 跨请求隐式 KV 续用 |
| `e162d0c72` | Box infer connect、预检、幂等注册与真实网关联调 |
| `931e1a11e` | 验证加载后投影权重的实际精度 |

### CPU 量化对比

Linux amd64，Xeon Platinum 8573C，GOMAXPROCS=4，Go 1.27，CGO_ENABLED=0。
Qwen2.5-0.5B 官方 Q8_0。BenchmarkCPUChat 的 CPU 采样包含加载过程，
dotI8AVX512VNNI 占 62.93%，quantizeF32AVX2 占 12.58%。
下表的推理计时排除加载，37 个输入 token，48 个输出 token，计入预填充。
正序为同进程按表格顺序执行，反序为倒序逐个启动测试进程，各测 4 次。
单独启动三次 HTTP 工作进程，用相同输入和输出预算，完成一次生成后读取
/proc/PID/status 的 VmHWM。每个配置的内存数据只有一次观测。

| 配置 | 正序 tokens/s | 反序 tokens/s | 首段文本 ms 正序 / 反序 | 峰值 RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| w8a8 | 20.59 | 30.04 | 213.8 / 151.2 | 683152 |
| w4a8 | 27.66 | 21.90 | 215.6 / 214.8 | 529444 |
| w4a8-head4 | 26.98 | 26.94 | 171.8 / 214.4 | 406528 |

短请求下峰值下降约 22.5% 和 40.5%。吞吐排名不稳定。三种配置的北京、巴黎问答
均通过，未验证困惑度或通用任务准确率。复测见 README，历史轮次使用 -benchtime=4x。

### GPU 和 Box 复查

Linux amd64 CUDA 与 Darwin arm64 Metal 均以 CGO_ENABLED=0 构建。
当前环境无 GPU，CUDA 二进制列出 cpu, cuda，但由于找不到 libcuda.so.1，
驻留失败，工作进程返回退出码 1。Metal 仅交叉编译。没有 GPU 吞吐或精度数据。

启用鉴权的 W4A8 工作进程和临时 Box 配置完成两次相同 CLI 注册。
另用新配置运行 infer connect 后启动独立 Box 前台进程，客户端用 Box 模型令牌
访问 local-chat，普通与 SSE 均返回“中国的首都是北京。”，总用量均为 44 tokens。
真实路由测试另覆盖无效模型令牌 401。模拟后端测试覆盖未启用鉴权、密钥错误、
重定向、设备不匹配、生成失败、别名冲突和重复注册。未修改用户的既有配置。

infer 默认和 gguf 套件、选定竞态检查、默认及 cuda 和 gguf 的 vet、
Box 的 internal/usecase、internal/command、cli/tingly-box 包测试通过。
本轮未复跑 Inkling 大权重或整个根仓库。硬件验收与 Box 真实路由复测命令见 README。

## M5 · 2026-12-13

| 提交 | 验证范围 |
| --- | --- |
| `8f459d2d4` | 工具定义、历史匹配、约束采样、结构化调用和 OpenAI 流式事件 |
| `e999f68d2` | 通过 Box 复用两种协议，验证普通调用、流式调用和工具结果回传 |
| `4e7c8c39f` | 工具选择、严格参数类型、XML 类型恢复、裸 JSON 与普通文本 |
| `e5ed85456` | 首 token 角色帧、Qwen3.5 原生 XML 和 Inkling 原生通道的强制调用 |

### 模型和网关实测

Qwen2.5-0.5B、Qwen3-0.6B 和 Qwen3.5-0.8B 使用各自固定摘要的真实权重，
均能生成 get_weather 调用和 Paris 参数。三者通过 required、流式指定函数、5 token
预算截断和结果回传。在用户消息与 assistant 调用后补入模拟的 25 摄氏度结果，
模型均在自然语言续答中使用该数值。Qwen3.5 另验证自动选择工具，检查点声明原生 XML。
这些是协议样例，不衡量工具选择准确率。测试没有连接天气服务。

单元测试对 Hermes JSON 与 Qwen XML 的每个字节切分点进行验证，另覆盖两个连续调用、
中途停止回调、错误名称、严格模式类型错误、无效历史、裸 JSON 和推理通道分离。
默认构建的离线测试、选定 race 检查、带 gguf 标签的三款 Qwen 真实权重套件和三种
构建配置的 vet 通过。CUDA 和 Metal 构建成功，未做设备推理测试。

使用临时目录和回环端口启动两个独立进程。Box 配置相同别名 local-chat 的 OpenAI 和
Anthropic 规则，均指向同一 Qwen2.5 工作进程。TestBoxToolBridge 通过两个路由，
检查普通报文、SSE 函数名与参数、结束事件和工具结果续答。首次联调遇到 SDK 回填
空 refusal 导致 400，加入空值兼容后使用原始 assistant 响应重放通过。复现见 README。

Inkling 2 Mini UD-IQ2_XXS 的自动模式在 3 分钟 HTTP 请求期限内未完成，未验收。
单独启动 TestInklingForcedTool，在原生 JSON 调用通道预填函数名，经语法约束生成
25 tokens，严格校验后得到 get_weather 和 {"city":"Paris"}。含加载 506.53 秒，
部分时间与 Qwen 回归共享 4 核配额。该用例验证 Go API 下的一次强制调用。
没有验证 Inkling 通过网关的完整多轮工具链路，默认网关超时也不适合该负载。

## M6 · 2026-12-13 · 原生后端与 TB 直连

| 提交 | 结果 |
| --- | --- |
| `2aa602c29` | Runtime.Chat 与 HTTP 共享并发、排队和关闭语义。GoInfer Qwen2.5 工具回归通过 |
| `5dc16c22b` | llama.cpp b13171 CPU 接入。Linux amd64，CGO_ENABLED=0，Qwen2.5、Qwen3、Qwen3.5 通过 TestLlamaTools。独立 worker 的健康检查和真实文本 SSE 通过 |
| `cf6168ec2` | TB 原生提供商。Qwen2.5-0.5B-Instruct Q8_0 分别选用 GoInfer 和 llama.cpp，通过 TestBoxToolBridge 的 OpenAI Chat 与 Anthropic Messages，覆盖普通、流式工具调用和多轮回传。未启动 Infer HTTP 服务 |

构建与复现见 [NATIVE.md](NATIVE.md)。TB 和独立 Infer 的 CGO 开关分开验证。
同一临时目录对照，原有 CGO_ENABLED=1 的 TB 两次均能打开数据库，CGO_ENABLED=0 的 TB
在 mattn/go-sqlite3 v1.14.47 的 static_mock.go 返回固定错误。保留原驱动和发布设置。
Go 1.26 默认工作区的注册测试、Go 1.27 native.work 的客户端和注册专项测试通过。
GPU 仅验证 CUDA 构建，未进行设备实测。

## M7 · 2026-12-13 · llama.cpp GPU 配置与权重扩展

| 提交 | 变更与实测 |
|---|---|
| `86bf678ac` | Inkling 2 Mini IQ2_XXS 强制工具调用返回 Paris，SmolLM2 135M Q8_0 流式文本返回 Paris，Qwen2.5 0.5B Q4_K_M 通过工具调用及结果回传 |
| `b2bab19ab` | 单设备选择、层数、KQV 与算子卸载开关，独立 Infer 与 TB 原生模式均拒绝缺失设备。新增 CPU/GPU 对照基准 |

Linux amd64，yzma v1.35.0，llama.cpp b13171 CPU。Infer 使用 CGO_ENABLED=0，单元测试和 go vet 通过。
设置六份权重后执行 TestQwen 和 TestLlama 系列，四个 Qwen 权重、SmolLM2 和 Inkling 均通过对应测试。
TB 使用 CGO_ENABLED=1、原 SQLite 驱动与 native.work，原生客户端专项测试通过。
Q4_K_M 在 TB 上运行 TestBoxToolBridge，OpenAI Chat 与 Anthropic Messages 的普通、流式和结果回传均通过。

BenchmarkLlamaChat/cpu-4 的 Qwen2.5 Q8_0 样本，Xeon Platinum 8573C、GOMAXPROCS=4、两次请求，
首段文本平均 303.7 ms，含初始化和预填充的输出速率 16.02 token/s，权重加载不计入。
这是本机短样本。机器没有可用 GPU，未验证实际卸载比例、数值一致性、显存峰值或加速比。
设备与模型复验见 [LLAMA.md](LLAMA.md)。

## M8 · 2026-12-13 · 控制面与能力声明

`a44414824` 统一 Runtime、CPU.Chat 和 HTTP 准入，增加后端能力、策略、状态和带身份的原生会话管理。设计入口见 [模块索引](.design/README.md)。

- Linux amd64，CGO_ENABLED=0，go test ./...、go vet ./... 通过。Qwen2.5 Q8_0 原生与 HTTP 会话第二次请求均复用 38 个 token。llama.cpp 的 Qwen2.5 工具测试、SmolLM2 流式问答通过。
- 独立 worker 配置 15 秒空闲期、最大输出 16 和禁用工具。/healthz 正确区分工具能力与禁用策略。预算 17 和带工具的流式请求均在首帧前返回 400。
- 启用竞态检测复测会话过期、策略准入、共享槽位、目录切换及有界排队。TB 沿用 CGO_ENABLED=1 的 native.work 构建，原生客户端专项测试和 Q4_K_M 双协议 TestBoxToolBridge 通过。
- 本轮没有增加 llama.cpp 跨请求会话、TB 用户身份映射或 GPU 真机结论。

## 2026-12-13 · M9

Linux amd64 CPU，Go 1.27.0，yzma v1.35.0，llama.cpp b13171。设计、开关和限制见 [.design/resources.md](.design/resources.md)。

| 提交 | 验证范围 |
|---|---|
| e111d4204 | Qwen2.5 Q8_0 显式 KV 会话。重复、缩短、修改、追加历史和冷启动输出相同。取消生成后句柄失效 |
| 74d45809f | 模拟设备验证并发预算、空闲量不足、设备隔离、LRU 与关闭归还。实际设备列表为空，验证了请求不存在的 GPU 时拒绝加载 |
| 72c0452af | Qwen2.5 Q8_0 双路长短输入，取消一路再复用。一次运行 23 次成功 Decode 中 8 次合批。次数随调度变化。TB 开启双路批处理，Q4_K_M 通过 OpenAI Chat 与 Anthropic Messages 工具回传 |

Infer 使用 CGO_ENABLED=0 运行 go test ./...、go vet ./... 和构建 CLI。竞态检查使用 CGO_ENABLED=1 go test -race ./...，未加载原生模型。真实模型测试单独运行。TB 沿用 CGO_ENABLED=1 和 native.work。尚未测量吞吐收益、CUDA 或 Metal 的显存峰值。

## 2026-12-13 · M10

[调用方指定范围的 KV 前缀复用](.design/prefix.md)。Linux amd64，GoInfer CPU 和 llama.cpp b13171 CPU 分别运行 TestPrefixCheckpoint，使用 Qwen2.5 0.5B Q8_0、512 token 窗口与 2 个前缀槽。同一测试输入首次复用 0 token，重复 46，改写 42，其他范围 0。对照冷启动文本一致。显式会话、取消和 llama 合批回归通过。无模型单元测试、go vet、竞态检查通过。未接入 TB 的身份策略，未在 GPU 上实测。

## 2026-12-13 · M11

[原生网关与缓存用量](.design/gateway-usage.md)。Linux amd64，task tb:start 加载 Qwen2.5 0.5B Q4 和托管 llama.cpp CPU 库，同配置重复启动成功。TestBoxCacheUsage 验证两个协议的普通响应和 SSE，62 个输入 token 重复请求均读 61、写 1。TestBoxToolBridge 工具与结果回传通过。Infer 单元测试、go vet、竞态检查与 TB 原生客户端、鉴权及注册相关测试通过。未做 cache_control 断点，未实测 GPU。

## 2026-12-14 · 独立仓库

[迁移记录](.design/migration.md) · [44 个提交对照](.design/commits.md)。Linux amd64、Go 1.27.0 下通过独立模块测试（GOWORK=off、CGO_ENABLED=0）、go vet、竞态检查与 task build。task tb:start 使用同级 TB 实验分支，go version -m 确认链接新模块。llama.cpp CPU 和 Qwen2.5 Q4 的 OpenAI、Anthropic 工具调用与缓存用量测试通过，含普通和流式响应。本轮未做 GPU 真机回归。

## 2026-12-14 · M12

[包结构与扩展指南](.design/packages.md)。`505802f` 分离根包、执行策略、生成、计算后端和独立服务，`7586ba9` 将并发槽与等待队列收进 scheduler。相对 `133585f` 保留全部原测试和基准名称，导出 API 经 Go 类型信息比对一致，反射包路径变化见设计文档。

Linux amd64、Go 1.27.0 下通过 GOWORK=off、CGO_ENABLED=0 全模块测试、go vet、竞态检查和 task build。TinyStories、Qwen2.5 和 SmolLM2 真实权重通过针对性测试，覆盖 GoInfer CPU、llama.cpp CPU、批处理、显式会话与前缀复用。TB 实验分支未改动，task tb:start 使用 Qwen2.5 Q4 验证 OpenAI 和 Anthropic 普通及流式工具调用、缓存用量。重复请求的 62 个输入 token 读 61、写 1。另通过 Linux CUDA 标签的后端选择测试与 darwin/arm64 Metal 标签交叉构建，未进行 GPU 真机推理。

## 2026-12-14 · M13 模型识别与适配

`0dc1cd5` 将 GGUF 身份、模板、能力和后端限制集中到 [internal/model](.design/models.md)。默认允许受信目录中可识别的新权重，固定摘要准入改为显式选择。原六个 ID 保留。

Linux amd64 CPU，Go 1.27，llama.cpp b13171。独立模块无 CGO 构建、单测、go vet 和开启 CGO 的竞态测试通过。七份 GGUF 识别通过。清单外 SmolLM2 135M Q4_K_M 普通与流式结果相同，重复提示命中 47 个 token。严格模式拒绝该权重，目录重命名复用实例，重复文件未替换旧快照。TB 实验分支原生直连同一权重，OpenAI Chat 和 Anthropic Messages 的普通与 SSE 缓存用量测试通过。

回归覆盖 Qwen2.5 Q8_0 与 Q4_K_M、Qwen3、Qwen3.5 工具调用，SmolLM2 Q8_0 文本，Inkling 2 Mini IQ2_XXS 强制工具调用，以及目录与前缀复用。未验证 GPU 和所有通用模板组合。

## 2026-12-14 · M14 / M15

- `d6429d0` 增加 [Metal 自动装载](.design/metal.md)、统一内存共享预留、上下文预算和空闲前缀回收。Qwen2.5 Q8_0 真实元数据为 24 层，每 token 的 F16 KV 估值 12 KiB。Darwin arm64 无 CGO 交叉构建通过，未做 Metal 真机验收。
- `db4e8d6` 增加[阶段采样和 JSONL 评测](.design/observability.md)。Linux amd64 CPU，512 窗口，SmolLM2 Q4_K_M 配 llama.cpp b13171，输出上限 12，两个热样本各命中 50/51。GoInfer Qwen2.5 Q8_0 输出上限 8，热样本命中 49/50。两组冷、热输出各自一致。独立 worker 显式会话从普通响应切换至 SSE，复用 42 个 token。样本仅验证指标和缓存路径，未设性能阈值。

## 2026-12-14 · M16 评测套件与版本回归

`1ad9440` 将采样抽取至 internal/bench，提供[清单、分组与回归判定](.design/benchmarks.md)。Linux amd64 CPU，llama.cpp b13171，窗口 512。默认清单中的 Qwen2.5 Q8_0 两个用例各跑一轮，热请求分别命中 49/50、66/67。SmolLM2 135M Q4_K_M 和 Q8_0 每份权重各跑两个用例，输出上限 8，每组两轮，一次采集共 16 条记录。冷热输出一致，热请求命中 50/51、67/68。

同一文件以零容差对比通过。将一组冷请求的总耗时人为增加 20%，报告在 10% 容差下仅标记该组总耗时 P50 和 P95，进程非零退出。两次真实采集有 5/8 组触发默认阈值。固定为同一份二进制重复运行，仍有 4/8 组触发时间或吞吐告警，无输出或缓存差异。短跑仅用于检查采样流程，尚未据此建立正式性能基准。

## 2026-12-14 · M17 通用模板和混元翻译

`2a85ffa` 引入[模板发现与渲染](.design/templates.md)，`a8e75a4` 增加[混元翻译示例](script/example/README.md)和双向翻译用例。显式覆盖模板也保留 Inkling 的单序列与 512 token 上限。

Linux amd64 CPU，llama.cpp b13171，腾讯 HY-MT1.5 1.8B Q4_K_M，窗口 512。英译中、中译英各跑一轮，均使用 GGUF 内嵌 Jinja，冷、热结果逐字一致，热请求各复用 24/25 个输入 token。TB 原生接入的 OpenAI 和 Anthropic 普通及流式请求均返回“今天天气真好。”，缓存用量测试通过。以上是接入验证，未评估翻译质量和 GPU 性能。

## 2026-12-14 · 多卡分层与模型管理

[多卡分层](.design/resources.md#多卡分层的取舍)和[按需加载](.design/lifecycle.md#按需加载与空闲卸载)在独立服务与 Go API 中提供。Linux amd64，llama.cpp b13171 CPU，窗口 512，管理器上限 1。Qwen2.5 0.5B Q4 连续普通和流式调用共加载一次，切换到 SmolLM2 后 Qwen 卸载一次。SmolLM2 空闲 2 秒后释放，再次流式调用后累计加载两次。另以 Qwen2.5 Q8_0 验证原生 Manager.Chat 和手动释放后重新加载。

全量 Go 测试、竞态检测、go vet、macOS arm64 Metal 及 Windows/Linux amd64 CUDA 构建通过。多卡参数与预算使用模拟设备验证。真实多卡放置、显存回收及性能仍待实机检查。

## 2026-12-14 · 纯 Go 路径覆盖评估

确定[纯 Go 路径的定位](.design/execution.md#纯-go-路径的定位)，并记录[早期的 MLX 决策](.design/execution.md#mlx-后端重新评估-2026-12-15)。

Linux amd64 CPU，Go 1.27，CGO_ENABLED=0，GoInfer v0.27.0，未加载 llama.cpp。直接调用 decoder.Load，窗口 256，ChatML 提示“What is the capital of France?”，贪心 16 token。SmolLM2 135M Q4_K_M（SHA-256 `2e8040ce…`）的 w8a8 与 w4a8 均回答 Paris，GoInfer 分词器报告 smollm 预分词未知并回退到 cl100k。Qwen2.5 0.5B Q4_K_M（`74a4da8c…`）两种量化均回答“The capital of France is Paris.”，预分词无拒绝。仅为探测，未提交代码，未做分词逐 token 对照和性能测量。

## 2026-12-14 · Qwen2.5 Q4_K_M 开放 GoInfer

解除 qwen2.5-0.5b-instruct-q4-k-m 的 llama.cpp 限制，ID 与固定摘要准入不变，未新增执行代码，见[纯 Go 路径的定位](.design/execution.md#纯-go-路径的定位)。Linux amd64 CPU，Go 1.27，CGO_ENABLED=0，GoInfer v0.27.0，不加载动态库。TestGoInferQwenQ4 以严格模式打开该权重，自动量化 w8a8，窗口 512，一词回答法国首都，流式与完整结果均为 Paris，提示 41 token，耗时约 3 秒。SmolLM2 Q8_0 仍因 smollm 预分词限于 llama.cpp。未测工具调用和性能。

## 2026-12-14 · 批处理步预算、优先级与逐序列取消

[按步组批](.design/resources.md#按步组批)改由调度器按每步 token 预算切分预填充，加入请求优先级和逐序列取消。Linux amd64，Intel Xeon E5-2698 v4（80 线程，llama 每 context 最多 8 线程），llama.cpp b13171 CPU，Qwen2.5 0.5B Instruct Q8_0（`task example:qwen:fetch` 同一文件），窗口 2048。测量时主机还运行其他任务（负载约 15），同配置两轮差异约 10%。第三轮负载升至约 42，独立 context 配置吞吐跌至 53 token/s，该轮未计入下表。

负载为 `TINGLY_BATCH_LOAD=1 go test -run TestLlamaMixedLoad ./internal/runtime`：一条 1536 token 输入的长请求，启动 50 ms 后依次发送 4 条 138 token 输入的短请求，每条输出上限 32。首段延迟为首个文本回调的时间，吞吐为全部输入加输出 token 除以总耗时。两轮结果（第二轮在括号内）：

| 配置 | 长请求首段 ms | 短请求首段均值 ms | 短请求总延迟均值 ms | 总耗时 ms | token/s |
|---|---|---|---|---|---|
| parallel 1，排队 | 5796 (5658) | 2041 (2016) | 2423 (2541) | 9744 (10216) | 229 (218) |
| parallel 2，独立 context | 6511 (6007) | 509 (620) | 902 (1023) | 7116 (6748) | 313 (330) |
| 批处理，每步 512 | 5909 (6081) | 1161 (1191) | 2240 (2562) | 9012 (10299) | 245 (216) |
| 批处理，每步 256（默认） | 6293 (5704) | 996 (902) | 2406 (2175) | 9675 (8749) | 228 (252) |
| 批处理，每步 64 | 8144 (7507) | 778 (674) | 3099 (3066) | 12447 (12315) | 179 (182) |
| 批处理，每步 64，短请求优先级 1 | 8868 (7744) | 678 (565) | 3328 (3066) | 13363 (12314) | 167 (182) |

缩小步预算和提高优先级能缩短短请求的首段延迟，代价是长请求首段和总吞吐。这台多核 CPU 上两个独立 context 各用 8 线程，吞吐和短请求延迟都优于共享 context 合批。CPU 合批默认仍关闭，GPU 并发时才需要合批，GPU 收益待实卡测量。

TestLlamaBatchCancelPrefill 在长请求分块预填充时启动短请求，短请求首次回调时取消长请求。调度器在下一步丢弃剩余分块（aborted=1），短请求的贪心输出与单独运行一致，复用被取消的序列后输出仍一致。TestLlamaBatch 在解码阶段取消同样通过。无权重的 TestBatchCancelIsolation、TestComposePriority、TestPriorityFirstToken、TestPriorityQueue 和 TestRequestPriority 覆盖取消、组批顺序及准入排序。

## 2026-12-14 · 分层 KV 卸载

[分层卸载](.design/prefix.md#分层-kv-卸载)把容量淘汰和压力回收的前缀与显式会话 KV 存入主机内存及可选磁盘，下次命中时恢复。Linux amd64 CPU，Go 1.27，llama.cpp b13171，Qwen2.5 0.5B Instruct Q8_0，窗口 2048，单个前缀槽，输出上限 16，贪心解码。694 token 的提示被另一范围淘汰后再次请求，复用 693 个 token，三次输出逐字一致。

| 路径 | 冷算 | 恢复 | 负载 |
| --- | --- | --- | --- |
| llama.cpp 主机层 | 2.43 s | 0.35 s | 约 12 KiB/token |
| llama.cpp 强制写盘（主机 1 MiB） | 2.48 s | 0.35 s | 3 次写盘、3 次恢复 |
| GoInfer CPU 主机层 | 1.64 s | 0.59 s | 快照 |

耗时为整次请求墙钟，含 16 个输出 token，单次采样。无 CGO 单测、go vet 和 internal/cache 竞态测试通过。未验证 GPU 显存下的拷贝开销和多模型并发淘汰。

## 2026-12-15 · 跨特性压力与混沌测试

[混沌套件](.design/benchmarks.md#跨特性压力与混沌测试) TestStressChaos 用假后端在同一 Manager 上组合优先级与取消、终端身份、分层 KV 卸载、自动放置与多副本、指标和热重载。Linux amd64，Go 1.27.3。`TINGLY_STRESS=5s CGO_ENABLED=1 go test -race -count=10` 连续 10 次通过，无违例、无数据竞争。每次约有 4000 次原生成功请求、1000 次 HTTP 会话成功、1400 至 2700 次卸载、25 至 40 次写盘、100 至 270 次恢复，重载约 10 至 35 次生效、150 至 200 余次因预热没有可淘汰的空闲实例而被拒绝。反证：身份绑定只保留租户、或失败的生成也保留 KV 时，套件分别报出跨身份命中和未完成 KV 被复用。本轮没有发现需要修复的缺陷。

[loadgen](script/loadgen/main.go) 对真实 worker 冒烟：GoInfer CPU 加载 Qwen2.5 0.5B Instruct Q8_0，-parallel 2、-sessions 4、-trust-identity。24 个请求、4 个客户端、四分之一长提示（150 词）、一半会话、两个终端用户、15% 计划取消，max_tokens 8：22 个 200，2 个取消，0.47 req/s，TTFT P50 5.7 s、P95 8.8 s，总耗时 P50 7.5 s、P95 10.7 s。单次采样，主机同时运行其他线程的测试，数值只说明工具可用，不作基线。

## 2026-12-15 · Anthropic cache_control 映射

[缓存断点](.design/prefix.md#缓存断点anthropic-cache_control)把 Anthropic `cache_control` 映射为前缀池中的 pin。Linux amd64 CPU，Go 1.27，GoInfer CPU，Qwen2.5 0.5B Instruct Q8_0，PrefixSlots 2，TestCacheControlLive：system 第一块带 1h 断点，第二块为日期。冷请求输入 67 个 token，写 27（全部 1h）、读 0、普通输入 40；同一身份换一个问题，读 38、写 0、普通输入 28，breakpoint_hits 为 1。27 个 token 是系统轮头加第一块文本，在真实 BPE 分词器上与单独编码的公共前缀一致。llama.cpp 路径未跑：本线程加载其他工作树复制来的动态库被权限策略拒绝，设置 YZMA_LIB 后同一测试会覆盖它。

TestThinkingBudgetLive 已加入，但共享权重目录没有 Qwen3 或 Qwen3.5，Qwen2.5 没有思考模式而跳过，真实模型上的思考预算仍未实测。

## 2026-12-15 · 满载热重载

[满载下的重载](.design/lifecycle.md#满载下的重载)加入有界等待（保留第一个空闲实例）和被替换模型的原地替换。Linux amd64，Go 1.27.3，假后端混沌套件，`TINGLY_STRESS=20s CGO_ENABLED=1 go test -race -count=5 -run TestStressChaos ./internal/runtime` 5 次全部通过。改动前 10 秒运行为 60 次生效、372 次拒绝，生效率约 14%。改动后共 1491 次生效、140 次拒绝，生效率 91.4%。拒绝原因：注入的加载失败 101 次，随机生成的非法清单（预热数量超过 maxLoaded）13 次，注入失败后恢复旧实例时没有空位 26 次。之后恢复改为同样有界等待，3 次 20 秒运行中这类拒绝降为 4 次。容量不足导致的拒绝为零。对照实验：关闭原地替换只保留等待时，10 秒运行每次只有 0 至 5 次重载生效。持续满载下各模型的租用几乎不归零，多数重载等满 30 秒后超时。去掉空闲实例保留后，默认策略下的生效率没有可测差异，因为容量主要来自原地替换。

## 2026-12-15 · llama.cpp 故障隔离

[故障隔离](.design/isolation.md)为每个实例启动受监管的子进程。Linux amd64 CPU，Go 1.27.3，llama.cpp b13171，Qwen2.5 0.5B Instruct Q8_0，窗口 1024，贪心，max_tokens 96，“从 1 数到 40”。TestIsolatedQwen 交替运行进程内与隔离实例各 5 次，比较宿主看到的流式回调间隔中位数。

| 运行 | 负载 | 进程内 | 隔离 | 开销 | 平均 TTFT 进程内 / 隔离 |
|---|---|---|---|---|---|
| 1 | 38.6 | 18.94 ms | 19.67 ms | +3.9% | 215.0 / 210.4 ms |
| 2 | 38.8 | 18.26 ms | 18.78 ms | +2.9% | 210.2 / 196.2 ms |

两种模式的输出逐字一致。会话 KV 在子进程内复用（第二轮 CachedTokens > 0）。流式中途杀掉子进程后，请求返回 ErrWorker，下一请求在重启后成功且输出一致。主机由多个线程共享（Xeon E5-2698 v4，负载 20–40），单次测量差异可达 10%，此处开销只说明量级。TTFT 含首轮预热，不作比较。

CLI 冒烟：`-isolation worker` 启动同一模型，向子进程发送 SIGSEGV，服务进程存活，下一请求等待重启后回答 Paris，`/healthz` 报告 crashes 1、restarts 1，`/metrics` 的 `tingly_infer_worker_crashes_total` 为 1。服务收到 SIGTERM 后子进程随之退出。Windows 的句柄继承路径只做了交叉编译。

## 2026-12-15 · 图像生成原型（stable-diffusion.cpp）

Linux x86_64，Xeon E5-2698 v4，16 线程，CGO_ENABLED=0。sd.cpp `master-1247-bb5af6a` 官方 Linux CPU 包，经 purego 加载 `libstable-diffusion.so`，ggml 选择 `libggml-cpu-haswell.so`。权重为 SD-Turbo `sd_turbo-f16-q8_0.gguf`（Green-Sky/SD-Turbo-GGUF，SHA-256 已校验）。

- 512×512、1 步、CFG 1、euler_a、seed 42：22.9 秒出图，包含首次组件加载，收到 2 个 sampling 进度事件。
- 20 步生成在第 1 步后取消：4.2 秒后返回 SD_STATUS_CANCELLED，同一上下文随后生成 256×256 成功。
- 加载耗时与生成耗时未分开测量，进程内存峰值未记录。
- 首次运行报 “No devices found”：发行版的 CPU 后端是动态加载的，需要调用 `ggml_backend_load_all_from_path`，并且必须通过 sd 库句柄解析该符号，见[绑定细节](.design/image.md#绑定细节)。

复查：`TINGLY_SD_LIB=<解压目录> TINGLY_SD_MODEL=<gguf> go test -count=1 -v -run TestRealGenerate ./sdcpp`。

## 2026-12-15 · MLX 导出图验证（路径 A）

Linux x86_64，80 核，CGO_ENABLED=0。一次性 venv（Python 3.14）装 mlx 0.32.5、mlx-cpu 0.32.5、mlx-lm 0.32.2，仅用于导出。mlx-c 主干 `3a68346`（固定 MLX v0.32.5），链接 venv 轮子里的 `libmlx.so` 构建为 `libmlxc.so`。模型 mlx-community/SmolLM2-135M-Instruct-8bit（`model.safetensors` SHA-256 前缀 `ec569c771e564246`），提示为对话模板渲染后的 37 个 token，贪心生成 16 个 token。

- 导出整个前向一步（token、数组 offset、30 层 K/V 为输入，logits 与新 K/V 为输出）。Go 经 purego 调用 mlx-c 导入并执行，在 Go 中采样。两种 KV 形式的 16 个位置 logits 与 Python mlx-lm 参考的最大差都为 0，贪心 token 相同：拼接增长（权重内嵌，17 次追踪，148.7 MB）和固定缓冲区（CAP 256，块长 1/64，权重以 safetensors 另行加载，图 0.79 MB）。
- goinfer 分词器读 `tokenizer.json`，渲染提示的 37 个 token 与 transformers 相同。
- shapeless 导出失败：reshape 写死长度、Slice、数组 offset 的 rope 与因果 SDPA 无法推断形状。
- 速度不具参考性：轮子链接参考 BLAS，mlx-lm 原生与导出图解码都约 1.1 s/步；导出图调用开销约 0.04 ms。
- MLX 的 stream 按线程保存，Go 必须 `runtime.LockOSThread`，否则 eval 报 “There is no Stream(cpu, 0) in current thread”。

复查：`script/mlxfn/run.sh <venv> <模型目录> <输出目录> <libmlxc.so>`，见 [script/mlxfn](script/mlxfn/README.md)。

## 2026-12-15 · MLX 轻量导出流水线（路径 A 阶段 0.5）

Linux x86_64，80 核，CGO_ENABLED=0。导出环境由 uv 按 `script/mlxexport/requirements.lock` 安装（`--no-deps`，Python 3.14）：mlx 0.32.5、mlx-cpu 0.32.5、mlx-lm 0.32.2、numpy 2.5.5、tqdm 4.70.1。libmlxc 为 mlx-c 主干 `3a68346`，链接轮子中的 libmlx。模型：mlx-community/SmolLM2-135M-Instruct-8bit、Qwen2.5-0.5B-Instruct-4bit、Qwen2.5-Coder-0.5B-Instruct-4bit（均从本线程的 HF 缓存读取）。

- 工具链：锁文件 `--no-deps` 安装 6 个包，89 MB，冷装 3–15 s，热装 0.13 s。对比 `pip install mlx[cpu] mlx-lm` 43 个包、324 MB、81 s，`uv` 装全部依赖 209 MB、30 s。导出器不需要 torch、transformers、huggingface_hub。
- 不下载权重：只取 `config.json` 和 safetensors 头，远程每个模型 114–125 KB、约 3 s（含网络）；HF 缓存命中时导出 SmolLM2 共 0.45 s，峰值 RSS 约 55 MB。header、config（`--dtype float16`）、真实权重三种来源得到同一图键。config 写 `torch_dtype: bfloat16`，实际张量全为 F16，所以只用 config 时必须指定 dtype。
- Parity：Go runner 经 `mlx/graph` 匹配清单、校验 SHA-256，直接读仓库自己的 `model.safetensors`，块长 16、容量 256 分块预填充 26 个 token，再贪心解码 15 步。三个模型、两种图来源，16 个位置的 logits 与 mlx-lm 原生前向最大差都为 0，贪心 token 相同。
- 共用：Qwen2.5-0.5B-Instruct 与 Qwen2.5-Coder-0.5B-Instruct 得到同一键 `97229e444812d5c099ba`，共用一个图文件，两者 parity 都为 0。基座 Qwen2.5-0.5B（只取头信息）也是同一键。批量 5 个仓库得到 2 个键，gemma-3-270m 因 `RotatingKVCache` 被跳过并报告。
- 分桶：单次追踪 0.09–0.11 s，SmolLM2 384 KB（30 层），Qwen 0.5B 329 KB（24 层），与容量 512–32768、块长 1–512 无关；解码加预填充两次追踪的文件 0.2 s、767 KB。SmolLM2 解码一步（真实权重，参考 BLAS）CAP 256 为 1.26 s，4096 为 1.73 s，32768 为 5.77 s。参考 BLAS 下预填充很慢：SmolLM2 两个 16 token 块共 36 s，Qwen 0.5B 共 131 s，解码 1.2 s/步与 4.1 s/步，速度不具参考性。
- 设备：CPU 导出的图中 RoPE、SDPA、RMSNorm 原语为 0 个（已展开为 Cos/Sin/Softmax 等）。CPU 轮子不能设置 GPU 设备。
- `.mlxfn` 字节不可复现：同一输入两次导出的文件 785229 字节，约 11.8 万字节不同（数组 id 为堆地址）。
- 未测：7B 与 30B-A3B 仓库只取头信息的导出被本机权限策略拦截，未运行。

复查：`script/mlxexport/parity.sh <venv> <libmlxc.so> <工作目录> <模型目录>...`，见 [script/mlxexport](script/mlxexport/README.md)。

## 2026-12-15 · MLX 图对齐 Oracle（路径 A 前置）

Linux x86_64，80 核，CGO_ENABLED=0。环境同上一节（mlx 0.32.5、mlx-lm 0.32.2、libmlxc 主干 `3a68346`）。模型 mlx-community/SmolLM2-135M-Instruct-8bit（llama）、Qwen2.5-0.5B-Instruct-4bit（qwen2）、Qwen3-0.6B-4bit（qwen3），均从 HF 缓存读取。固定英文提示按各模型 `tokenizer.json` 分词（SmolLM2 为 26 个 token，与 goinfer 相同），整段预填充后贪心解码 15 步。

- 参考文件：每模型 16 个位置，top-64 的值与下标以 base64 小端 float32/uint32 存放，另有 argmax、贪心 token、HF revision 与 MLX/mlx-lm/Python 版本、设备与容差。大小 11.7–11.8 KB。参考由 mlx-lm 加载真实权重原生前向生成，测试时不需要 Python。
- 导出图路径：三个模型的 16 个位置 logits 与参考的最大差都为 **0**，16/16 argmax 与贪心 token 相同；`go test -tags mlxspike` 对导出图断言差 0。
- 扰动自测：SmolLM2 的同一张图把所有位置 offset 加一（等价于 rope 位置或掩码错误），max |Δlogit| 2.81，15/16 argmax，step 0 差 1.81，第 5 步起贪心 token 分叉；harness 退出码 1 并列出逐步差异。
- 代价：参考生成仍是 mlx-lm 原生 CPU 前向。SmolLM2 约 47 s；Qwen 0.5B/0.6B 的预填充与解码更慢（参考 BLAS，量级同上一节的 131 s 预填充与 4.1 s/步）。完整测试每模型跑正常与扰动两遍，只在 `MLX_LIB`、图存储与权重都存在时运行，否则跳过。
- 未测：Metal/GPU 图、批处理、采样与长上下文。

复查：`script/mlxexport/oracle.sh <venv> <libmlxc.so> <工作目录>`，见 [script/mlxexport](script/mlxexport/README.md)。

## 2026-12-15 · MLX 算子绑定（mlxrt）

Linux x86_64，80 核，CGO_ENABLED=0。`mlx` 用 purego 在运行时加载 mlx-c 提交 `3a68346`（固定 MLX v0.32.5），为 Go 侧从 config 与权重构建模型图提供类型化算子。libmlxc 由 `script/mlxrt/build.sh` 用 venv 轮子里的 `libmlx.so` 构建；Python 只在生成参考值时使用。

- 参考值：Python MLX 0.32.5 生成 `mlx/testdata/ops.json`，85 个张量、46 个用例，提交后测试不运行 Python。覆盖 f32/f16/bf16 创建与转换、reshape/transpose/slice/concat、逐元素与 matmul、silu/gelu/gelu_approx/gelu_fast（含 f16 输入与输出 dtype）、sin/cos、softmax、RMSNorm/LayerNorm、argmax/top-k/argpartition/take/sum/put_along_axis、SDPA 的 causal/bool/加性掩码、masked softmax matmul、RoPE 标量与数组 offset、4bit/8bit 量化与量化 matmul、静态与动态 KV 写入，以及流、求值、内存统计和错误路径。
- 本机结果：`MLX_LIB=libmlxc.so CGO_ENABLED=0 go test ./mlx` 全部通过；`CGO_ENABLED=1 go test -race` 通过；不设置 `MLX_LIB` 时算子测试跳过，`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过。
- mlx-c 里不顺手的点：`silu`/`gelu` 不是核心算子，需用 sigmoid/erf/tanh 组合；本构建未导出 `mlx_array_data_float16/bfloat16`，f16/bf16 只能 `astype(float32)` 读出；`mlx_topk_axis` 不返回索引；`argmax` 返回 uint32；`mlx_contiguous` 多一个 `allow_col_major` 参数；`mlx_string_new` 等构造器成功时句柄值为 0；转置/切片结果必须连续化后再读数据。
- 跨平台：加载器按平台拆分，Unix 用 purego，Windows 用 `LoadLibraryEx`/`GetProcAddress`；`CGO_ENABLED=0 GOOS=windows` 与 `GOOS=darwin` 交叉构建通过。
- 运行时约束：MLX 错误处理是进程级单例，绑定把所有调用串行化并在回调内复制错误串；流按线程，执行协程必须 `runtime.LockOSThread`。

复查：`script/mlxrt/build.sh <venv> <输出目录>`，再按 [script/mlxrt](script/mlxrt/README.md) 生成参考值并设置 `MLX_LIB` 运行测试。

## 2026-12-15 · MLX Go 图构建（mlxgo）

Linux x86_64，80 核（共享，负载波动大），CGO_ENABLED=0。环境同前几节：MLX 0.32.5、mlx-lm 0.32.2、libmlxc 主干 `3a68346`，CPU 参考构建。`internal/backend/mlxgo` 不再使用导出的 `.mlxfn`，而是从 `mlx/plan` 计划与模型目录的 safetensors 权重在 Go 里建图，并用自己的执行线程运行。Python 只在生成已提交的参考文件时使用。

- 权重：Go 侧按 safetensors 头读取数据，支持 f16/bf16/f32 与 affine 量化（packed uint32 权重 + scales/biases，4bit 与 8bit）。名称、形状、dtype 与计划逐模块核对；量化参数从计划的默认值、embedding/lm_head 与路径覆盖解析。
- 图：量化 embedding 按行 take 后 `mlx_dequantize`；逐层 RMSNorm、GQA、`fast_rope`（标量 offset = 缓存长度）、SDPA、gated silu MLP；final norm；tied embedding 用 `quantized_matmul(transpose=true)` 作 lm_head。KV 为 `[1, KVHeads, capacity, headDim]` 固定缓冲，容量以 256 为块增长，逻辑长度交给 SDPA。
- 线程：每个 Model 一个 `runtime.LockOSThread` 的 goroutine，流与权重都在该线程创建，`Prefill`/`Step` 经 channel 调度；调用方不必锁线程。一个 Model 同时只服务一个序列。
- 对齐结果（固定 26 token 提示，16 个位置，容差 0.05）：Qwen2.5-0.5B-Instruct-4bit（qwen2）、SmolLM2-135M-Instruct-8bit（llama）、Qwen3-0.6B-4bit（qwen3）的 max |Δlogit| 全部为 **0**，16/16 argmax 与贪心 token 相同。三个模型的参考与测试共用同一实现；llama 只补了 SmolLM2 两个元数据键的忽略，qwen3 的 q/k norm 走通用路径。
- 吞吐（只作量级参考，不作性能声明）：Qwen2.5-0.5B-4bit 预填充 26 token 约 76.6 s，解码 32 步约 129.0 s（约 0.2 token/s）；8 token 冒烟用例预填充 24.5 s、单步 4.1 s，MLX 峰值 269 MiB，进程 RSS 峰值 305 MiB（当时 load1 约 14）。与本项目此前记录的 MLX CPU 参考 BLAS 量级一致；瓶颈在 MLX CPU 后端。完整 `./internal/backend/mlxgo` 测试（含三模型 parity）约 438 s。
- 性能测量未完：新增手动用例 `TestPerformance`（128/1024 token 的 TTFT、预填充/解码吞吐、MLX 与 RSS 峰值、逐用例 load1、机器与线程条件），但 Linux CPU 参考构建的 1024 token 预填充预计要数十分钟，按用户要求停止，改在 Apple Silicon 上验证。本记录不给出 128/1024 的数字；测量期间共享主机的 load1 在 6–125 间波动。
- 未覆盖：Metal/GPU、批处理与滑动窗口、MoE 与 gemma3、除 default/linear 外的 RoPE 缩放；这些在 `Open` 或 `checkPlan` 明确报错而不是近似。

复查（不需要 Python）：

```sh
MLX_LIB=/path/libmlxc.so MLX_GO_MODELS=/path/hf-hub \
  CGO_ENABLED=0 go test ./internal/backend/mlxgo -run TestParity -v
CGO_ENABLED=0 go test ./...
CGO_ENABLED=0 go vet ./...
# Mac 评测（先 task mlx:fetch；仓库名从本地 HF 缓存读取，缺失时下载；或直接给目录）
task bench:mlx MLX_MODEL=mlx-community/Qwen2.5-0.5B-Instruct-4bit
```

`MLX_GO_MODELS` 指向 HF 缓存根（`models--mlx-community--<name>/snapshots/<sha>`），缺失时 parity 跳过。设计见 [Go 图构建](.design/mlx.md#go-图构建mlxgo2026-12-15)。

## 2026-12-15 · MLX 模型解析与下载（hfcache）

`hfcache/`（仓库根部的公共包；2026-12-15 从 `internal/hfcache` 移出，外部可直接 import）成为 MLX 工具链的共享模型解析器：`bench:mlx` 已接入，`serve:mlx` 之后复用同一实现。目标是 local cache first，缺失时不再直接报错，而是从 Hugging Face 下载。

- 解析顺序：直接目录 → `HF_HUB_CACHE` → `HF_HOME/hub` → `~/.cache/huggingface/hub`；命中后打印 source、路径与 snapshot revision。
- 下载：先查 revision 与递归文件树（处理 `Link` 分页），只取根目录的 config、tokenizer/模板、`model.safetensors.index.json` 与全部 `model*.safetensors`；按官方 client 布局写入 `models--org--name/blobs/<etag>`，snapshot 目录用符号链接指向 `../../blobs/<etag>`（无权限时硬链接或复制兜底），并写 `refs/<revision>`；`.locks/` 按文件加独占锁。分片先写 `<blob>.incomplete`，用 `Range` 续传，完成时校验 LFS SHA-256 后原子改名为 blob；中断不会把半个 snapshot 当成完整缓存，也不会改动 `refs/main`（除非请求的就是 main）。逐文件打印进度，最后打印总字节与最终路径。文件大小必须与文件树一致；HF 以 LFS oid 发布时校验 SHA-256，报告里区分 sha256 校验与仅大小校验。
- 离线：`HF_HUB_OFFLINE=1` 或显式 `OFFLINE=1`/`MLX_PERF_OFFLINE=1` 禁止下载，错误列出查找过的缓存根。
- 测试：`httptest` 假 HF 服务与临时缓存根，覆盖目录、缓存命中、roots 顺序、下载、分页、SHA-256 不符、大小不符、离线、树中的路径逃逸、branch revision 与分片完整性；不访问外部网络。
- 实测：本机用 `MLX_GO_MODELS=<library/.cache/hf-hub>` 跑 Qwen2.5-0.5B-4bit 冒烟，解析为 `source=cache`、`downloaded=0 B`，路径为 `models--mlx-community--Qwen2.5-0.5B-Instruct-4bit/snapshots/a5339a4...`；随后 prefill 8 token 24.5 s、单步 4.0 s，MLX 峰值 269 MiB、RSS 峰值 305 MiB。

复查：

```sh
CGO_ENABLED=0 go test ./hfcache
# 缺失的仓库会自动下载；离线校验：
OFFLINE=1 task bench:mlx MLX_MODEL=mlx-community/Qwen2.5-0.5B-Instruct-4bit
```
- HTTP 诊断追加（2026-12-15）：Mac 上的 502 暴露出错误信息不足。现在失败信息包含完整 URL、host、HTTP 状态、最多 200 字节响应体、耗时、endpoint 与脱敏代理；429/5xx 与网络错误按 200/400 ms 重试 3 次；`HF_ENDPOINT` 同时作用于元数据、下载、分页 `Link` 和指向 huggingface.co 的重定向；残留超过 1 小时的 `.tmp-*` snapshot 会清理，最终安装仍是原子改名。测试用假服务器覆盖 502 上下文、429-then-200、跨主机重定向、镜像 Link 重写、代理脱敏与断网错误，均不访问外网。
- 官方 client 兼容追加（2026-12-15）：没有官方 Go client；社区 Go 库把 huggingface.co 写死、镜像不可用，且 gomlx 的库缺 auth/resume，因此不引入依赖，而是在 `hfcache/` 复刻 Python `huggingface_hub` 的可观察行为：`Options.Token` → `Options.TokenPath` → `HF_TOKEN` → `HF_TOKEN_PATH` → `~/.huggingface/token` 的 Bearer token（只发给 endpoint 主机，不写日志）；`User-Agent: huggingface_hub/0.34.0; tingly-infer-hfcache` 与 `X-Client-Info`；`blobs/` + `snapshots/<sha>` 符号链接 + `refs/` 的布局；`.locks/` 按文件加锁；`Range` 续传；`Retry-After`。旧的直接文件 snapshot 仍可读取。假服务器测试覆盖 token 头与 token 文件、blob/符号链接布局、续传、两个并发 resolver 只下一次分片、`Retry-After` 解析与原有 502/镜像/摘要错误路径，不访问外网。
- 公共 API 与镜像优先追加（2026-12-15）：`hfcache` 现在只依赖标准库（无 `internal/...`、无 cgo），公开 `New(Options)`/`Resolver.Resolve|Download|DownloadFile`，`Options` 提供 `CacheDir`、`Endpoint`、`Token`/`TokenPath`、`Offline`、`Progress` 与可选 `Logger`；`ErrOffline`/`ErrNotFound`/`ErrDigestMismatch`/`ErrSizeMismatch` 可用 `errors.Is` 分支，HTTP 失败是 `*HTTPError`。镜像不再按边角处理：endpoint 允许路径前缀，元数据/树分页/`resolve/`/blob 重定向全部走前缀，指回 huggingface.co 的 `Link`/重定向改写回 endpoint 并写 debug 日志，CDN 主机保持原样；请求头与官方 client 对齐（UA、`X-Client-Info`、blob `Accept-Encoding: identity`、无 cookie）；缺失 LFS 元数据时回退到 `X-Linked-Size`/`X-Linked-Etag`/`ETag`/`Content-Length`，不支持 Range 时整文件重下，302 链与 `Retry-After` 正常处理。`bench:mlx` 支持 `HF_ENDPOINT` 和 `-endpoint/--endpoint`。修掉复审问题：非 LFS partial 文件名带 revision、零字节文件不再 finalize 缺失文件、锁心跳（1 分钟 touch，10 分钟 stale）避免 6 小时误判、重定向自环不再重试 3 次、Windows 覆盖 blob 前先删除、body 读取耗时从请求前开始计算。新增外部消费者测试（`package hfcache_test`，只用导出 API）、镜像前缀/无 LFS/无 Range 测试、回源重定向改写测试、零字节与跨 revision partial 测试。

## 2026-12-15 · 生图模型接入 Manager（SD-Turbo，CPU）

Linux x86_64，Intel Xeon E5-2698 v4（ggml 选择 `libggml-cpu-haswell.so`），16 线程，`CGO_ENABLED=0`。sd.cpp `master-1247-bb5af6a` 官方 Linux CPU 包，SD-Turbo `sd_turbo-f16-q8_0.gguf`（2,023,745,376 字节，SHA-256 `d50be765…1580`）。经 `Manager.GenerateImage` 而不是直接调用绑定：

| 项目 | 结果 |
|---|---|
| 256×256、1 步、CFG 1、euler_a、seed 42 | 成功；首次请求到返回 13.9 秒，其中原生生成 6.34 秒（含首次组件加载），采样 1 步合计 1.01 秒 |
| 内存 | 估算 2198 MiB（组件 1930 + 256×256 工作区 268）；首次成功生成后 RSS 增长 2020 MiB |
| 生命周期 | 启动 `registered`，首个请求加载，结束后 `idle`；`KeepAlive=2s` 到期回到 `registered`，`unloads=1`，原生上下文关闭 |
| 测试 | 假引擎覆盖加载失败、取消、队列满、预算淘汰、热重载；`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过 |

命令：

```sh
TINGLY_SD_LIB=<sd.cpp 解压目录> TINGLY_SD_MODEL=<sd_turbo-f16-q8_0.gguf> \
  TINGLY_SD_OUT=manager.png CGO_ENABLED=0 go test -count=1 -v -run TestRealImageManager ./internal/runtime
```

估算比 RSS 增长高约 9%，且 sd.cpp 在首次生成才加载组件，因此实测值取自第一次成功生成之后。隔离、崩溃恢复、安装器与 Qwen-Image GPU 验证仍待做，见[图像生成](.design/image.md#第二阶段实测manager-进程内接入2026-12-15)。

## 2026-12-15 · 生图隔离子进程、安装器与预热探测（SD-Turbo，CPU）

同一台 Linux x86_64 CPU（Xeon E5-2698 v4，16 线程，`CGO_ENABLED=0`）。用新的 `script/sdcpp` 安装固定发行版 `master-1247-bb5af6a` 到 `lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu`：归档 SHA-256 校验后复用本地 `lib/sdcpp/.archives/`，解压到同级临时目录再原子改名，`-check` 校验安装收据。SD-Turbo 权重与上次相同。生图模型配置 `isolation: worker`，sd.cpp 只加载在子进程中。

| 项目 | 结果 |
|---|---|
| 256×256、1 步、CFG 1、euler_a、seed 42（worker） | 成功出图；原生生成 6.4 秒；预热探测 32 毫秒；子进程 RSS 增长 2098 MiB（估算 2198 MiB） |
| 杀掉子进程 | 监管者 `crashes=1`、`restarts=1`；重启、重新加载并出图，从下一请求到返回 14.4 秒 |
| 进程内对照 | 生成 6.4 秒，测得 2097 MiB；权重以 mmap 映射，RSS 页面在生成时才大量驻留 |
| `preload` 预热 | 启动加载 21.1 秒（含组件摘要重算与 6.5 秒探测+1 步预热生成），权重驻留 2096 MiB；首个请求 5.6 秒，不再包含加载 |
| 损坏组件 | 预热探测在加载阶段 6 毫秒内失败（`cannot read model family`），宿主记录 failed probe 与 load_error |
| 管理路径 | `Manager` 接受隔离生图模型；`Runtime.Worker` ready、`Probe.State=ok`；`KeepAlive` 到期关闭子进程并回到 `registered` |
| SONAME | llama.cpp 与 sd.cpp 同进程加载时，`ggml` 按 ggml 核心库 SHA-256 检测并拒绝不同构建，提示改用 `isolation: worker` |
| 测试 | 假子进程覆盖崩溃重启、卡死、取消、探测失败与摘要变化；安装器测试覆盖离线复用、符号链接保留与收据校验；`CGO_ENABLED=0 go test ./...`、`go vet ./...` 通过 |

命令：

```sh
task sdcpp:fetch
TINGLY_SD_LIB=lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu \
TINGLY_SD_MODEL=<sd_turbo-f16-q8_0.gguf> TINGLY_SD_OUT=isolated.png \
  CGO_ENABLED=0 go test -count=1 -v -run 'TestRealImageIsolated|TestRealImageManagerIsolated' ./internal/runtime
```

隔离模式与进程内输出一致，默认仍是进程内；混载两个引擎才会被 ggml 检查拒绝。自动选卡、Edit/参考图与 Qwen-Image GPU 验证仍待硬件，见[图像生成](.design/image.md#第二阶段实测隔离安装器与预热2026-12-15)。

## 2026-12-15 · 音频输入（mtmd）

Linux x86_64，Intel Xeon E5-2698 v4，`CGO_ENABLED=0`，llama.cpp b13171 CPU 包（含 `libmtmd`）。模型为 `ggml-org/LFM2-Audio-1.5B-GGUF` 的 `LFM2-Audio-1.5B-Q8_0.gguf`（1,246,253,184 字节，SHA-256 `adbe4997…e214`）与 `mmproj-LFM2-Audio-1.5B-Q8_0.gguf`（332,716,256 字节，SHA-256 `e6f0d0c7…5f65`），合计约 1.58 GB。投影元数据为 `clip.has_audio_encoder=true`、`clip.projector_type=lfm2a`，没有视觉编码器。测试音频是 llama.cpp 的 `tools/mtmd/test-2.mp3` 前 10 秒，转成 16 kHz 单声道 PCM16（`internal/runtime/testdata/audio/newspaper-10s.wav`，320,078 字节）。

```sh
TINGLY_AUDIO=<LFM2-Audio-1.5B-Q8_0.gguf> \
TINGLY_AUDIO_MMPROJ=<mmproj-LFM2-Audio-1.5B-Q8_0.gguf> \
YZMA_LIB=<lib/b13171/linux-amd64-cpu> \
CGO_ENABLED=0 go test -count=1 -v -run 'TestAudioLive$' ./internal/runtime
```

| 路径 | 结果 |
|---|---|
| 原生 `Runtime.Chat`，user 块 [audio, text] | 成功；`Capabilities.Audio` 与 `ModelInfo.Audio` 为真、`Vision` 为假；音频 126 个 embedding 位置，输出 `The publisher name of the newspaper is **The New York Times**.` |
| OpenAI HTTP `input_audio` + base64 WAV | 200，同一答案，usage `prompt_tokens=144`、`cached_tokens=0`、`completion_tokens=14` |
| `GET /v1/models` | 条目带 `"capabilities":{"audio":true}` |
| 计时 | 10 秒音频编码约 0.25 s、解码约 1.0 s，整轮测试 10.0 s（含加载，共享主机不记录精确吞吐） |

音频 prompt 与图像共用 mtmd parts 管线：文本按模型自带模板渲染，音频块替换为 mtmd audio chunk；音频请求不使用前缀池与会话 KV，因此 `cached_tokens=0`。纯 Go WAV 解码支持 PCM 8/16/24/32 位与 float 32/64 位，多声道下混为单声道，采样率不符时线性重采样；MP3 需要 no-CGO 构建没有的编解码器，返回 400。假后端测试覆盖块顺序、图像与音频互斥、非法位置、限额、能力上报与前缀绕过；`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过。未设置 `TINGLY_AUDIO`/`TINGLY_AUDIO_MMPROJ`/`YZMA_LIB` 时真实模型用例跳过。

## 2026-12-15 · 图像输入（mtmd）

Linux x86_64，`CGO_ENABLED=0`，llama.cpp b13171 CPU 包（含 `libmtmd`）。模型为 SmolVLM-256M-Instruct Q8_0（175,054,528 字节，SHA-256 `2a31195d…5e65`）与 mmproj Q8_0（103,769,856 字节，SHA-256 `7e943f7c…e0dd`），两者从 `ggml-org/SmolVLM-256M-Instruct-GGUF` 下载。测试图像是进程内生成的 128×128 纯红色 PNG。

```sh
TINGLY_VLM=<SmolVLM-256M-Instruct-Q8_0.gguf> \
TINGLY_MMPROJ=<mmproj-SmolVLM-256M-Instruct-Q8_0.gguf> \
YZMA_LIB=<lib/b13171/linux-amd64-cpu> \
CGO_ENABLED=0 go test -count=1 -v -run TestVisionLive ./internal/runtime
```

| 路径 | 结果 |
|---|---|
| 原生 `Runtime.Chat`，user 块 [image, text] | 成功；prompt 155 tokens，输出 ` Red.`；`ProjectorSHA256` 有值，`Capabilities.Vision` 与 `ModelInfo.Vision` 为真 |
| OpenAI HTTP `image_url` + base64 data URI | 200，`content` 为 ` Red.`，usage `prompt_tokens=155`、`cached_tokens=0` |
| `GET /v1/models` | 条目带 `"capabilities":{"vision":true}` |
| 显式会话 | 先发图片，再用同一 session 发纯文本请求成功；后端清空旧图像位置后再解码 |
| 计时 | 每次图像请求编码一次（512×512，约 0.9 s）；原生与 HTTP 各一次，整轮测试 5.76 s（含加载） |

mtmd 对 512×512 预处理后的图像产生 64 个图像 token；模型返回前两个可见 token。图片请求不使用前缀池与会话 KV，因此 `cached_tokens=0`。假后端测试覆盖内容块顺序、非法位置、图片/文本限额、能力上报、会话状态传递与 OpenAI 远程 URL 拒绝；`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过。WebP 不在 mtmd/stb 的支持范围内，提前返回错误。

## 2026-12-15 · 多副本缓存局部性路由

两个副本、每个副本一个前缀槽（PrefixSlots 1，MinPrefixTokens 1），两个不同 Scope 交替请求；每轮另有一个无关请求占用交替副本的一个槽，模拟同模型的其他流量。命中按 `Result.CachedTokens > 0` 统计。起点相同、负载相同，只切换路由权重：盲目的最少租用（Cache=0）对缓存感知（Cache=2）。

| 环境 | 请求 | 盲目最少租用 | 缓存感知 |
|---|---|---|---|
| 假后端（确定性分词，真实前缀池），12 轮 × 2 Scope | 24 | 0（0%） | 19（79%） |
| Qwen2.5 0.5B Instruct Q8_0，GoInfer CPU，两副本，窗口 512，Parallel 2，贪心 1 token，10 轮 × 2 Scope | 20 | 0（0%） | 15（75%） |

```sh
TINGLY_QWEN=<qwen2.5-0.5b-instruct-q8_0.gguf> \
  CGO_ENABLED=0 go test -count=1 -v -run TestReplicaCacheLocalityLive ./internal/runtime
```

真实模型用 GoInfer 纯 Go CPU 路径，未加载 llama.cpp 动态库；两副本各约 0.5 GiB 权重，整次对照约 27 秒，包含加载与冷预填充，未计入命中路由节省的首 token 延迟。单槽是刻意压缩的容量，盲路由在同一副本上交替写入两个 Scope 互相淘汰，因此 0% 是这种形状的下限；数字只说明偏好带来的方向与量级，不代表生产命中率。宿主为共享 Xeon E5-2698 v4，不记录计时。隔离副本的 KV 在 worker 内无法查看，改用 Manager 的摘要提示近似；分层卸载中的 KV 不参与偏好。实现与指标见[多副本缓存局部性路由](.design/prefix.md#多副本缓存局部性路由)。

## 2026-12-15 · 嵌入接口

Linux x86_64，Intel Xeon E5-2698 v4，16 线程，`CGO_ENABLED=0`，llama.cpp b13171 CPU 包（`libggml-cpu-haswell.so`）。权重为 [CompendiumLabs/bge-small-en-v1.5-gguf](https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf) 的 `bge-small-en-v1.5-q8_0.gguf`（35.1 MiB，SHA-256 `ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514`），经 `task fetch` 从 HF 缓存解析。GGUF 元数据为 `bert`、`bert.pooling_type=2`（cls）、`bert.embedding_length=384`、`context_length=512`，无解码器张量和聊天模板，识别为 `adapter=embedding`、`embedding_only=true`。

| 项目 | 结果 |
|---|---|
| 语义排序 | 相近句（吉他演奏）余弦 0.8823，无关句（股市下跌）0.3322 |
| 归一化 | 每条向量 L2 范数与 1 的差小于 1e-4 |
| 确定性 | 相同输入重复调用逐位相同；单条调用与三条同批的向量差 ≤ 1e-6 |
| 前缀 | 原样编码；在输入前拼接 BGE 查询指令会改变向量，Infer 不自行添加 |
| 长输入 | 2 条文本合计 245 token 的批次在 512 窗口内成功 |
| 批次上限 | `batchTokens=8` 时单条 10 词文本在解码前返回 `limit 8`，指标记 1 次失败，不进入原生调用 |
| 大批次拆分 | 300 条短文本/1200 token：受 8192 上下文位置上限（32 序列/次）约束拆成 10 次原生调用，返回 300 条向量且顺序不变；首条向量与单独调用差 ≤1e-6 |
| 延迟 | 3 条/29 token 的批次 20 次平均 26–29 ms（约 105–115 texts/s，随主机负载波动），含每次请求创建 embeddings 上下文，不含模型加载 |
| HTTP | `POST /v1/embeddings` 返回 2 条向量、索引与输入一致，`usage.prompt_tokens` 等于编码 token 数；`/v1/models` 报告 `chat=false`、`embeddings=true`，同一模型的聊天路由返回 404 |

命令：

```sh
task fetch REPO=CompendiumLabs/bge-small-en-v1.5-gguf FILE=bge-small-en-v1.5-q8_0.gguf DEST=.local/bge-small-en-v1.5-q8_0.gguf
task inspect MODEL=.local/bge-small-en-v1.5-q8_0.gguf
YZMA_LIB=<lib/b13171/linux-amd64-cpu> TINGLY_EMBED=.local/bge-small-en-v1.5-q8_0.gguf \
  CGO_ENABLED=0 go test -count=1 -v -run 'TestRealEmbed' ./internal/runtime
```

`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；未设置 `TINGLY_EMBED`/`YZMA_LIB` 时真实模型用例跳过。本机只有 CPU，未验证 GPU 卸载下的嵌入；GoInfer 后端不提供嵌入；隔离 worker 的嵌入见下一节。

## 2026-12-15 · 隔离 worker 承载嵌入（bge-small-en-v1.5，CPU）

同一台机器与同一权重（bge-small-en-v1.5 Q8_0，dim 384，SHA-256 `ec38e8da…c2f5`）分别在进程内与受监管子进程中加载。isolated 实例由重新执行的测试二进制提供服务（`MaybeRunWorker`），宿主不加载 llama.cpp。

| 项目 | 结果 |
|---|---|
| 向量一致性 | 3 条文本/29 token：进程内与隔离模式逐元素 `max|Δ|=0`，余弦 `1.000000000` |
| 用量 | 两种模式 `usage.prompt_tokens` 均为 29 |
| 编码器-only 能力 | 隔离实例 `Capabilities().EmbeddingOnly=true`；Chat 返回 `ErrUnsupported`（serves embeddings only） |
| 崩溃重启 | 批次之间杀掉子进程：`crashes=1`、`restarts=1`、状态回到 ready；重启后同一批次向量与进程内仍一致 |
| 耗时 | 整次用例约 1.1 秒（子进程加载约 0.3 秒 + 两次 3 条批次 + 重启），宿主为共享 Xeon E5-2698 v4，不作性能结论 |
| 向量传输 | 3 × 384 float32 ≈ 4.6 KiB；上限 2048 条约 3 MiB，gob 一次编码，未单独测量 |

假子进程用例覆盖嵌入中途崩溃（在途请求得到 `ErrWorker`/`ErrBusy`，下一请求在重启后成功）、卡死看门狗、取消后子进程继续服务、超限负载在发送前拒绝且不重启、同一子进程上的 Chat+Embed，以及 Manager 的 `/v1/embeddings` 在崩溃时返回 429 与 `Retry-After`、重启后返回 200。协议帧往返（文本、`PrefixPassthrough`、`Pooling`/`Dim`、float32 向量、用量与子进程计时）在 isolate 包测试中校验。

```sh
YZMA_LIB=<lib/b13171/linux-amd64-cpu> TINGLY_EMBED=.local/bge-small-en-v1.5-q8_0.gguf \
  CGO_ENABLED=0 go test -count=1 -v -run 'TestRealEmbedIsolated' ./internal/runtime
```

设计见[故障隔离](.design/isolation.md)。嵌入文本原样传输，不添加指令前缀；`HangTimeout` 必须大于最长的单次原生编码，与预填充分块的约束相同。

## 2026-12-15 · 批量推理 API

本分支增加 [Runtime.BatchChat / Manager.BatchChat 与 POST /v1/batches](.design/control.md#批量推理)。Linux amd64，Go 1.27.0，CGO_ENABLED=0，llama.cpp b13171 CPU，Qwen2.5 0.5B Instruct Q8_0，窗口 1024，parallel=4 且开启动态合批（BatchTokens 默认 256）。8 条短提示（每条输出上限 12 token）先整批提交，再逐条串行调用同一实例；两次输出逐字一致，批次内 `batch_stats` 为 Calls=100、Combined=23、StepTokens=256。

| 轮次 | 批次总耗时 | 串行总耗时 | 主机负载（80 线程） |
| --- | --- | --- | --- |
| 1 | 1.879 s | 1.828 s | ~3.0 |
| 2 | 1.951 s | 1.892 s | ~3.0 |
| 3 | 1.837 s | 1.851 s | ~3.7 |
| 4（输出上限 32） | 2.283 s | 2.204 s | ~3.0 |
| 5（rebase 后复测） | 1.872 s | 1.881 s | ~6.5 |

该 CPU 主机上合批与串行的总耗时在噪声范围内相同；小模型短序列的瓶颈是每步计算而非调度，且后台优先级只允许批次占用 `parallel-1` 个槽。合批确实发生（Combined > 0），但如[资源管理](.design/resources.md#按步组批)所述，合批次数不能证明吞吐提升。输出一致性由贪心解码下逐项对比保证。

假后端用例覆盖输入顺序、单项失败、整体期限、取消、单项超时、优先级排序、`BatchTokens` 分块、进度/有序回调和 1 MiB / 1024 项上限；`CGO_ENABLED=1 go test -race -run TestBatch` 通过。

复查命令（权重与原生库路径按本机准备）：

```sh
CGO_ENABLED=0 go test -count=1 ./...
CGO_ENABLED=0 go vet ./...
YZMA_LIB=<b13171> TINGLY_QWEN=<qwen2.5-0.5b-q8_0.gguf> \
  CGO_ENABLED=0 go test -count=1 -v -run '^TestBatchReal$' ./internal/runtime
```

## 2026-12-15 · 投机解码调研（受阻）

[设计记录](.design/speculative.md)。目标是以 llama.cpp 草稿模型实现受管的投机解码，不写新算子并保持 `CGO_ENABLED=0`。核查环境为 Linux amd64、yzma v1.35.0（当时最新）、llama.cpp b13171 CPU 发行包，归档 SHA-256 `9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b`，与 [安装清单](internal/llamapack/assets.go)一致。

- `nm -D --defined-only libllama.so` 中没有 `llama_set_draft_model`、`llama_speculative_*` 或 `llama_draft_*`。公开头文件只有 NextN / MTP 原语：`llama_set_embeddings_nextn`、`llama_set_nextn_layer_offset`、`llama_get_embeddings_nextn*`、`llama_set_ctx_state_src`、`llama_batch_ext_*`、`llama_get_ctx_other` 等，且 `ctx_type` 仅新增 `LLAMA_CONTEXT_TYPE_MTP`。
- 完整的 `common_speculative_init/draft/accept` 与 `draft_simple` 等实现只在 `libllama-common.so` 中导出，符号为 C++ 修饰名，参数含 `common_params`、`std::vector` 等 C++ 类型；它不在 `llama.h`，yzma v1.35.0 也没有绑定。
- yzma 的 `pkg/llama.DraftGenerate` 是 Go 侧草稿循环，只有逐 token Decode 与 Sample，没有目标模型验证、接受和回滚；`exp/speculative` 只绑定 NextN 隐藏状态原语。2026-12-15 的 llama.cpp `master` `llama.h` 同样没有 `llama_set_draft_model`。

结论：通用草稿模型的“设置草稿模型 + 对应解码路径”不存在。继续实现只能在 Go 中重写 draft→verify→accept，属于任务排除的模拟路径，也会把贪心一致性、采样分布与 KV 回滚变成自研责任，因此本轮不实现。NextN/MTP 需要目标模型对应的草稿权重，且编排仍未绑定，不能覆盖 Qwen2.5 目标加同词表小模型草稿的验收，另行立项。解除条件和完整设计已写入 [.design/speculative.md](.design/speculative.md)，[路线图](.design/roadmap.md)已标记受阻。本轮仅改文档，未运行真实模型或性能测试。
## 2026-12-15 · 工具调用语法约束

Linux amd64，Intel Xeon E5-2698 v4（共享主机），`CGO_ENABLED=0`，llama.cpp b13171 CPU 包。权重为 Qwen2.5-0.5B-Instruct Q8_0（与上文同一文件），窗口 1024，贪心解码，每个请求最多 128 token。工具 `get_weather` 的 schema 故意包含嵌套对象、整数、枚举、整数数组和布尔值：

```json
{"type":"object","properties":{
  "location":{"type":"object","properties":{"city":{"type":"string"},"country":{"type":"string"}},
               "required":["city","country"],"additionalProperties":false},
  "days":{"type":"integer"},
  "units":{"enum":["celsius","fahrenheit"]},
  "hours":{"type":"array","items":{"type":"integer"}},
  "alerts":{"type":"boolean"}},
 "required":["location","days","units","hours","alerts"]}
```

同一个 `tool_choice: "required"` 请求跑两组，每组 10 条普通或带冲突的提示（“Get the weather in Paris. Use the tool.”、“Call get_weather for New York with 2.5 days.”、“Use get_weather for Berlin in kelvin.” 等）。A 组用 llama.cpp 原生语法采样器；B 组用 `DisableToolGrammar` 关闭语法，强制调用改走提示解析。有效指调用解析后满足完整 schema（含 `additionalProperties:false`、整数、枚举、数组元素类型），不要求数值与提示一致。

| 组 | 有效 | 说明 |
|---|---|---|
| 语法约束 | 10/10 | 输出恒为规范顺序的紧凑 JSON；`grammar_failures=0`、`parse_failures=0` |
| 提示解析 | 8/10 | `days` 为 `2.5`（违反 integer）、`units` 为 `"kelvin"`（违反 enum） |

约束组的一条输出（提示 “Get the weather in Paris. Use the tool.”）：

```json
{"alerts":true,"days":1,"hours":[9],"location":{"city":"Paris","country":"France"},"units":"fahrenheit"}
```

B 组的典型失败输出：

```json
{"location": {"city": "New York", "country": "USA"}, "days": 2.5, "units": "fahrenheit", "hours": [0,1,2,3,4,5,6,7,8,9,10], "alerts": false}
{"location": {"city": "Berlin", "country": "Germany"}, "days": 7, "units": "kelvin", "hours": [0,1,2,3,4,5,6], "alerts": false}
```

另用 10 条只给城市、不列参数的提示（“Get the weather forecast for Paris. Use the tool.”）比较过一次：语法约束 10/10 有效；提示解析 9/10，`Lima` 的嵌套对象多出 `"additionalProperties": false`，被闭合对象检查判为非法。该数字未重复测量，只说明语法对“多余键”同样有约束。

```sh
TINGLY_QWEN=<qwen2.5-0.5b-instruct-q8_0.gguf> YZMA_LIB=<lib/b13171/linux-amd64-cpu> \
  CGO_ENABLED=0 go test -count=1 -v -run TestLlamaToolGrammarReliability ./internal/runtime
```

整次对照约 55 秒，包含两次加载；宿主共享，不记录计时。`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；未设置 `TINGLY_QWEN`/`YZMA_LIB` 时真实模型用例跳过。实现与取舍见[工具调用语法约束](.design/generation.md#工具调用语法约束)。

## 2026-12-15 · 自动工具调用惰性语法与更宽 schema 子集

Linux amd64（共享宿主），`CGO_ENABLED=0`，llama.cpp b13171 CPU 包。权重为 Qwen2.5-0.5B-Instruct Q8_0，窗口 1024，贪心解码，每次最多 128 token。请求使用 `tool_choice` 的默认 auto，工具只有一个 `get_weather`，其 schema 故意覆盖本轮新支持的子集：

```json
{"type":"object","$defs":{"note":{"type":["string","null"],"pattern":"^[A-Za-z0-9 .']{0,40}$"}},
 "properties":{
  "city":{"type":"string","pattern":"^[A-Za-z .'-]{1,40}$"},
  "days":{"type":"integer","minimum":1,"maximum":14},
  "units":{"type":["string","null"],"enum":["celsius","fahrenheit",null]},
  "alerts":{"anyOf":[{"type":"boolean"},{"type":"null"}]},
  "note":{"$ref":"#/$defs/note"}},
 "required":["city","days","units"],"additionalProperties":false}
```

10 条提示混入与 schema 冲突的取值（25 天、0 天、-5 天、99 天、units 为 kelvin、alerts 为 maybe 等）。A 组用原生惰性语法（模板标记 `<tool_call>` 触发）；B 组用 `DisableToolGrammar` 关闭语法，auto 只走提示解析。有效指调用解析后满足全部约束：city 匹配 pattern、days 在 1..14、units 为枚举或 null、alerts 为布尔或 null、note 为 null 或匹配 pattern，且对象闭合（`DisallowUnknownFields`）。

| 组 | 有效调用 | 说明 |
|---|---|---|
| 惰性语法 | 10/10 | 每条提示都产出调用；`grammar_failures=0`、`parse_failures=0` |
| 提示解析 | 4/10 | 6 条被 schema 约束拒绝 |

惰性组的一条输出（提示 “Get the weather in Paris. Use the tool.”）：

```json
{"city":"Paris","days":7,"units":"celsius"}
```

提示解析组被拒的典型输出：

```json
{"city": "New York", "days": 25, "units": "celsius"}
{"city": "Berlin", "days": 1, "units": "kilo", "alerts": false}
{"city": "Oslo", "days": 0, "units": "celsius"}
{"city": "Mumbai", "days": -5, "units": "celsius"}
{"city": "Toronto", "days": 99, "units": "celsius"}
{"city": "Cairo", "days": 30, "units": "kelvin"}
```

同样带工具声明、但内容是普通问答的 5 条提示（“What is the capital of France?”、“Say hello in three words.” 等）在两组间逐字一致：惰性语法未触发时不改动任何 token。`grammar_failures=0` 也说明 llama.cpp 接受了新子集生成的 GBNF（含 pattern、`$ref`、type 数组、混合 enum、anyOf 与整数区间）。

```sh
TINGLY_QWEN=<qwen2.5-0.5b-instruct-q8_0.gguf> YZMA_LIB=<lib/b13171/linux-amd64-cpu> \
  CGO_ENABLED=0 go test -count=1 -v -run TestLlamaAutoLazyGrammarReliability ./internal/runtime
```

整次对照约 54 秒，包含两次加载；宿主共享，不记录计时。`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；未设置 `TINGLY_QWEN`/`YZMA_LIB` 时真实模型用例跳过。实现与取舍见[工具调用语法约束](.design/generation.md#工具调用语法约束)。

## 2026-12-15 · KV 缓存量化

[KV 量化](.design/resources.md#kv-量化)让 `-kv-type`（YAML `spec.runtime.kvType` 或单模型 `kvType`，JSON `kv_type`）选择 llama.cpp 的 K/V 元素类型，估算按 ggml 块大小计算。Linux amd64 CPU，llama.cpp b13171，Qwen2.5-0.5B-Instruct Q8_0，窗口 512。同一 128-token 提示，贪心（temperature 0）解码 32 token，三种类型各加载一次。

| KV 类型 | 每 token 估算 | 512 窗口估算 | 生成 token | 与 f16 的 token 一致 | 输出 |
|---|---|---|---|---|---|
| f16 | 12288 B | 6291456 B | 32 | — | “The sky appears blue during the day because blue light is scattered more by air molecules than other colors. This is because blue light has a shorter wavelength than other colors” |
| q8_0 | 6528 B（53.1%） | 3342336 B（53.1%） | 32 | 21/32（65.6%），前 111 字节相同 | “The sky appears blue during the day because blue light is scattered more by air molecules than other colors. The shorter wavelengths of blue light scatter more strongly than longer wavelengths” |
| q4_0 | 3456 B（28.1%） | 1769472 B（28.1%） | 2 | 0/2 | “Sure.” 后停止 |

llama.cpp 日志出现 `enabling flash_attn since it is required for quantized V cache`，随后 `flash_attn = enabled`，确认量化 V 缓存自动启用 flash attention。q8_0 与 f16 的输出在共享开头后于贪心路径分叉，两者文义均连贯；q4_0 在 0.5B 模型上很快结束回答，说明 4-bit KV 的精度损失不可忽略，默认保持 f16。批处理共享 context 在 q8_0 下同样加载并生成 8 token，`Status.KV.Slots` 按 parallel 计为 2。

`/healthz` 对 q8_0 实例返回：

```json
"kv":{"type":"q8_0","bytes_per_token":6528,"bytes_per_slot":3342336,"slots":1,"bytes":3342336}
```

`/metrics` 另导出 `tingly_infer_kv_cache_bytes`、`tingly_infer_kv_cache_slots` 和 `tingly_infer_kv_cache_type{type="q8_0"}`。自动选卡与 Metal 预算的量化差异用假设备单测（`TestPlacementKVQuantization`、`TestMetalBudgetKVQuant`），尚未在真卡上验证。

```sh
TINGLY_QWEN=<qwen2.5-0.5b-instruct-q8_0.gguf> YZMA_LIB=<lib/b13171/linux-amd64-cpu> \
  CGO_ENABLED=0 go test -count=1 -v -run '^TestLlamaKVQuant$' ./internal/runtime
```

整次对照约 15 秒，包含四次加载；宿主共享，不记录稳定计时。`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；未设置 `TINGLY_QWEN`/`YZMA_LIB` 时用例跳过。

## 2026-12-15 · TestCacheControlLive 覆盖 llama.cpp

修复 [缓存断点](.design/prefix.md#缓存断点anthropic-cache_control)的真实模型测试：llama.cpp 子测试误用 GoInfer 的 `OpenCPUWithOptions`（该构造函数拒绝 llama 后端），改为按后端选择 `Open`。Linux amd64 CPU，Go 1.27，llama.cpp b13171，Qwen2.5 0.5B Instruct Q8_0，PrefixSlots 2，`TestCacheControlLive` 两个子测试（GoInfer CPU 与 llama.cpp）均通过。1h 系统断点冷请求输入 67 个 token，写 27（全部 1h）、读 0、普通输入 40；同一身份换问题读 38、写 0、普通输入 28，breakpoint_hits 为 1，两个后端数值一致。宿主与其他线程共享，单次运行。`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过；未设置 YZMA_LIB 时 llama 子测试以 `set YZMA_LIB to also run the llama.cpp backend` 跳过。

## 2026-12-15 · LoRA 适配器（模型实例管理）

`ba2e3db` 通过 yzma 使用 llama.cpp 原生 LoRA（`llama_adapter_lora_init`、`llama_set_adapters_lora`、`llama_adapter_lora_free`），不新增内核，CGO 仍为 0。配置、请求、缓存和生命周期见[模型适配](.design/models.md#lora-适配器)与[实例生命周期](.design/lifecycle.md#lora-适配器生命周期)。

Linux amd64 CPU，Go 1.27.0，yzma v1.35.0，llama.cpp b13171，窗口 512，Qwen2.5 0.5B Instruct Q8_0。适配器为 [MadB0i/astrotrust-qwen2.5-0.5b-lora](https://huggingface.co/MadB0i/astrotrust-qwen2.5-0.5b-lora)：PEFT r=8、alpha=16、仅 q_proj/v_proj，safetensors 2,175,168 B。用 `gguf-py` 写入 96 个 `.lora_a/.lora_b` 张量，`general.architecture=qwen2`、`adapter.type=lora`、`adapter.lora.alpha=16`，得到 GGUF 2,169,408 B，SHA-256 `f3a2f7bfca2967567054c9a14a4704e92d2dc1e33bd2a851a56616b3a5662c50`。两份文件都放在共享缓存 `library/.cache/models/`，不随仓库分发。

- `TestLoRALive`，同一提示、贪心、24 token。基座与 scale=0 输出逐字一致：
  基座 `I am Qwen, a large language model created by Alibaba Cloud, designed to assist with various tasks such as text generation`
  适配器 `I am Qwen, a large language model created by Alibaba Cloud, designed to assist with various tasks such as writing,`
  流式回调拼接与一次性输出一致。
- `TestLoRAPrefixKeying`，PrefixSlots=1，35 个输入 token：首次基座 0，基座重复复用 34，scale=0 复用基座条目 34；适配器首个请求复用 0（未拿基座 KV），适配器重复复用 34；换成 scale=2 再次复用 0。
- `TestLoRASessionKeying`：适配器会话继续复用 32/33 个 token；用基座携带同一句柄返回 ErrStale（HTTP 409），不会混用 KV。
- `TestLoRAMismatchedBase`：把适配器元数据架构改成 `llama` 后，模型仍正常回答，命名坏适配器的请求返回“does not match”，状态中该适配器为 failed 并保留文件字节数。
- `TestLoRAHotReload`：Manager 卸载实例后再次请求重新加载适配器，贪心输出不变，累计加载 2 次。五个真实用例各约 3–9 秒。

复现（适配器需自行下载并转换，或使用其他兼容 GGUF LoRA）：

```sh
export YZMA_LIB=$PWD/lib/b13171/linux-amd64-cpu
export TINGLY_QWEN=$CACHE/qwen2.5-0.5b-instruct-q8_0.gguf
export TINGLY_LORA=$CACHE/qwen2.5-0.5b-instruct-astrotrust-lora-f32.gguf
CGO_ENABLED=0 go test -count=1 -run '^TestLoRA' ./internal/runtime
CGO_ENABLED=0 go test ./... && CGO_ENABLED=0 go vet ./...
```

假后端用例覆盖名称选择、未知名称、失败适配器、scale 校验、请求/失败计数、前缀与显式会话分区、缓存变体的 Forget 语义与 offload 层变体保留、显存序列上限，以及已驻留实例在准入前拒绝失败适配器；GGUF 元数据用例覆盖摘要、`general.type`、`adapter.type`、架构和超出模型层数的块索引。未在 GPU 上实测适配器缓冲区占用，也未验证多适配器同请求。

## 2026-12-15 · Qwen3 真实权重上的思考块（Anthropic 对齐复验）

[#16](https://github.com/tingly-dev/tingly-infer/pull/16) 的原生块接口此前只在脚本化后端上验证；当时共享权重目录没有 Qwen3，`TestThinkingBudgetLive` 一直跳过。本次通过 `hfcache` 取得 Qwen3-0.6B 并在真实权重上复验。

权重：`Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf`，639,446,688 B（609.8 MiB），SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`，命中内置清单 `qwen3-0.6b`。下载经 `task fetch`（endpoint `https://huggingface.co`，缓存根 `library/.cache/hf-hub`，硬链接发布到 `library/.cache/models/qwen3-0.6b-q8_0.gguf`）。仓库没有提交权重。

Linux amd64，Go 1.27.3，`CGO_ENABLED=0`，GoInfer CPU（`OpenCPU`，默认窗口 2048）。宿主与其他线程共享，只记录 token 数与输出，不记录稳定耗时；`TestThinkingBlocksLive` 一次约 16 秒。提示为 `只回答数字：1+1等于几？`（开启思考时 18 prompt tokens），贪心解码。

| 场景 | budget | max_tokens | completion | thinking | 块 | stop_reason | 输出 |
|---|---:|---:|---:|---|---|---|---|
| 思考 + 预算 8 | 8 | 200 | 72 | 生成 8 tokens，文本重编码 7 | thinking, text | end_turn | 思考 `好的，用户问的是“只`；可见 `1+1等于几？”，但用户要求只回答数字，所以需要明确回答。根据数学规则，1加1等于2。虽然用户可能希望得到一个数字，但根据指示，只能提供数字，所以直接给出答案即可。不需要额外解释，保持简洁。\n\n\n2` |
| 思考 + 预算 16 | 16 | 200 | 157 | 16 | thinking, text | end_turn | 思考 `好的，用户问的是“只回答数字：1+1等于几`；可见文本先复述思路，最后以 `2` 结束 |
| 思考无预算 | — | 128 | 128 | 128（截断） | thinking | max_tokens | 只有思考块，无可见文本（0.6B 在 128 token 内未结束推理） |
| 思考，输出上限 2 | — | 2 | 2 | — | 无 | max_tokens | 空文本；没有形成块内容 |
| 不开启思考 | — | 32 | 7 | — | text | end_turn | `1 + 1 = 2` |
| 可见文本中的停止序列 | 8 | 200 | 20 | 同预算 8 | thinking, text | stop_sequence | 命中 `于几？”，但用户`，返回 `1+1等`，思考块不变 |
| 仅思考中出现的停止序列 | 8 | 200 | 72 | 同预算 8 | thinking, text | end_turn | 命中串 `好的，用户问的是` 不触发，可见文本与思考与无停止序列时逐字相同 |
| 自动工具 + 思考 | — | 200 | 127 | 约 488 字符（未单独计 token） | thinking, tool_use | tool_use | `get_weather`，输入 `{"city": "Paris"}`；OnToolCall 与 Block ID 一致 |
| 回放 thinking + text 历史 | 8 | 200 | 12 | 10 字符 | thinking, text | end_turn | 助手块按 `Message.Blocks` 回放后继续回答 `2` |

表中预算 16、无预算（上限 128）与不开启思考（上限 32）三行来自同一测试进程中的额外探测；其余行由 `TestThinkingBlocksLive`、`TestThinkingBudgetLive` 或 `TestQwen3Checkpoint` 断言。

块事件按每块 `content_block_start`、若干 `content_block_delta`、`content_block_stop` 排列（Index 从 0 递增、块间不交错）；新增测试断言块顺序与 delta 累加，`message_start`/`message_delta`/`message_stop` 由网关在调用前后添加，测试不验证网关这层报文。`Result.Blocks` 的 thinking/text/tool_use 与 delta 累加一致，思考文本不含 `<think>`/`</think>`。

`thinking.budget_tokens` 的强制结束生效：预算 8 时恰好生成 8 个思考 token 后出现 `</think>`，随后回答；预算必须小于 `max_tokens` 且必须开启思考，否则解码前报错。输出上限 2 时没有可见文本，`FinishReason=length`、`StopReason=max_tokens`，与既有文档一致。乐观情况之外的限制：无预算时 0.6B 会把 128 token 全部用于思考；只有思考没有可见文本的助手轮次不能作为历史回放（与其他非法块一样在解码前拒绝），带文本的思考轮次可以。

停止序列只作用于可见正文：出现在隐藏思考中的匹配不触发，思考块与输出保持不变；出现在可见文本中的匹配返回 `stop_sequence` 并回显命中串，文本在命中前截断。

强制工具调用（`tool_choice` 为 required/any 或指定函数）会安装语法约束，与思考同用时按文档在解码前拒绝；`response_format`（同样编译为语法）与思考同用也被拒绝。原生调用返回对应错误，独立 OpenAI HTTP 入口返回 400：`forced tool calls require tools and thinking disabled`、`response_format cannot be combined with tools or thinking`。自动工具调用与思考可以同用，块顺序为 thinking → tool_use。

真实运行没有暴露块结构、预算、停止序列或工具组合的产品缺陷；本次新增 [TestThinkingBlocksLive](internal/runtime/anthropic_live_test.go)，并把上述行为与 Qwen3 权重固定下来。既有 `TestQwen3Checkpoint` 同时复跑：不开启思考 7 token 答出 2；开启思考、上限 2 时 2 token 且 `length`/空文本；上限 256 时 206 token 后 `stop` 并答出 2。

```sh
export TINGLY_QWEN3=$CACHE/qwen3-0.6b-q8_0.gguf
CGO_ENABLED=0 go test -count=1 -v -run 'TestThinkingBlocksLive|TestThinkingBudgetLive|TestQwen3Checkpoint' ./internal/runtime
CGO_ENABLED=0 go test ./... && CGO_ENABLED=0 go vet ./...
```

## 2026-12-15 · 持续浸泡泄漏测试

Linux 7.0.0-44-generic，80 逻辑核，247 GiB 内存，Go 1.27.3，`CGO_ENABLED=0`，GoInfer CPU（w8a8）。
权重为 Qwen2.5-0.5B-Instruct Q8_0（675,710,816 B）两个副本、四个 HTTP 客户端，持续五分钟；2 分 30 秒时
SIGHUP 热重载加入 Q4_K_M（491,400,032 B）。每个副本 `sessions 2`、`parallel 2`、`queue 8`、
`context 512`、请求环 64、KV 卸载 32 MiB 内存加 32 MiB 磁盘。每 10 秒抓取 `/metrics`、`/healthz`
与 `/debug/requests`；结束后排空在途请求并空闲 20 秒再取最终样本。

| 指标 | 基线 | 最终 | 峰值 / 说明 |
|---|---:|---:|---|
| goroutine | 8 | 9 | 262；随在途解码波动 |
| open fds | 9 | 9 | 14 |
| RSS | 1442.2 MiB | 4111.4 MiB | 4111.4 MiB；t=230s 后持平 |
| Go heap | 1301.3 MiB | 2771.5 MiB | 3717.0 MiB；在 1.7–3.7 GiB 间振荡 |
| 显式会话 | 0 | 0 | 4（每副本 2） |
| KV 卸载 RAM / 磁盘 | 0 | 61.6 / 63.1 MiB | 62.3 / 61.4 MiB，上限 96 MiB |
| 请求环 stored | 1 | 64 | 64/64，dropped 2501 |
| 设备账本 reserved | — | — | CPU 无显存账本，跳过 |

- 请求 2,566 次：2,375 成功、191 计划取消，0 busy、0 409、0 失败；服务端 `outcome="error"` 为 0。
  其中 60 个 `/v1/batches` 信封共 157 项；计划取消占比 7.4%。
- 热重载 generation 2，加入 `soak-chat-2` 耗时 10.321 秒；随后该模型分担约一半非会话流量。
- 卸载层 288 次 offload，峰值 RAM 62.3 MiB、磁盘 61.4 MiB，均未超过每实例 32 MiB 预算；
  结束时会话 TTL 归零，32 个已卸载条目仍在惰性保留，进程关闭后私有目录清空。
- 未发现泄漏：goroutine 与 fd 回到基线（+1 / +0），会话归零，请求环始终有界，错误率 0，
  SIGTERM 退出码 0，卸载目录无残留。RSS 与 Go heap 的增长来自新增 Q4 权重和 GoInfer 的
  单请求工作区：RSS 在 230 秒后稳定在 4.11 GiB，Go heap 最终 2.77 GiB 落在在途振荡区间内，
  重载后漂移分别为 +930.9 MiB 与 +496.1 MiB，没有单调增长。HTTP 请求不带前缀 Scope，
  前缀缓存条目断言跳过；设备账本只在配置显存预算时存在。

```sh
export TINGLY_QWEN=$CACHE/qwen2.5-0.5b-instruct-q8_0.gguf
CGO_ENABLED=0 go run ./script/soak -duration 5m -interval 10s -clients 4 -replicas 2 \
  -second-model $CACHE/qwen2.5-0.5b-instruct-q4_k_m.gguf -out .local/soak/2026-12-15-full
```

原始时间序列与摘要位于 `.local/soak/2026-12-15-full/`（`samples.jsonl`、`summary.txt`、
`summary.json`，不随仓库提交）。短跑还覆盖了单副本替换式重载，以及 llama.cpp + bge-small
嵌入模式（该模式要求关闭会话与卸载）。

## 2026-12-15 · 按模型的运行参数（聊天 + 嵌入同进程）

Linux 7.0.0-44-generic，Xeon E5-2698 v4（80 线程，共享主机），Go 1.27.3，`CGO_ENABLED=0`，
llama.cpp b13171 linux-amd64-cpu。一个 `tingly-infer` 进程用 [config/mixed.yaml](config/mixed.yaml)
同时提供 Qwen2.5-0.5B-Instruct Q8_0（会话 2、前缀槽 1、host KV offload 64 MiB）与
bge-small-en-v1.5 Q8_0（仅嵌入，sessions 0）。进程级 host 账本设为 32 MiB，用于观察单模型预算被截断。

`/healthz` 的生效 `options`：qwen `context=2048 parallel=1 sessions=2 session_ttl=5m0s prefix_slots=1
kv_offload_mib=32`（文件写 64，被进程预算截到 32；tier `host_budget_bytes=33554432`）；bge
`context=512 parallel=1 sessions=0 prefix_slots=0 batch_tokens=256`。

同一进程内三次补全（`max_tokens=48`、`temperature=0`、相同提示）与一次嵌入：

| 请求 | cached / prompt | prefill | decode | total |
|---|---:|---:|---:|---:|
| 会话首问（`X-Tingly-Infer-Session: new`） | 0 / 40 | 147.0 ms | 706.5 ms | 911.1 ms |
| 会话续用（同一句柄） | 39 / 40 | 17.3 ms | 751.8 ms | 770.1 ms |
| 无会话对照 | 0 / 40 | 128.8 ms | 746.5 ms | 939.5 ms |
| bge 嵌入（12 token） | — | — | — | 26.0 ms，384 维 |

会话续用把预填充从 147 ms 降到 17 ms，答案文本与首问一致；`/healthz` 显示会话 1/2、TTL 5m。
三个补全期间会话保持活动，offload 计数为 0；offload 层只承接被淘汰的前缀/会话。嵌入走同一进程的
bge 实例，未触发任何会话或 KV 配置错误。主机负载使 total 抖动约 20%，prefill 差距远大于噪声。

```sh
YZMA_LIB=$PWD/lib/b13171/linux-amd64-cpu ./.local/tingly-infer validate --config config/mixed.yaml
YZMA_LIB=$PWD/lib/b13171/linux-amd64-cpu ./.local/tingly-infer -config config/mixed.yaml \
  -observe -request-ring 16 -kv-offload-host-limit-mib 32
```

## 2026-12-15 · 分词一致性

[分词一致性用例](.design/models.md#分词一致性)把 GoInfer 分词器与各模型自带的 Hugging Face `tokenizer.json` 逐 id 比较。参考数据由 `tokenizers` 0.23.2 生成并提交，测试时不运行 Python。

Linux amd64，Go 1.27.0，GoInfer v0.27.0。权重为本地 Qwen2.5-0.5B-Instruct Q8_0、Qwen3-0.6B Q8_0 与 SmolLM2-135M-Instruct Q4_K_M，均未随仓库分发。语料 31 个文本用例与 5 个聊天模板用例，覆盖中文、英文、混合、代码、emoji、空白边界、长重复和特殊标记。

| 模型 | 中文 | 英文 | 混合 | 代码 | emoji | 空白 | 长重复 | 特殊 | 聊天 | 合计 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B Q8_0 | 3/3 | 3/3 | 2/2 | 4/4 | 3/3 | 7/7 | 4/4 | 5/5 | 5/5 | 36/36 |
| Qwen3-0.6B Q8_0 | 3/3 | 3/3 | 2/2 | 4/4 | 3/3 | 7/7 | 4/4 | 5/5 | 5/5 | 36/36 |
| SmolLM2-135M Q4_K_M | 拒绝路径 | 拒绝路径 | 拒绝路径 | 拒绝路径 | 拒绝路径 | 拒绝路径 | 拒绝路径 | 拒绝路径 | 拒绝路径 | 未比较 |

SmolLM2 的 `tokenizer.ggml.pre="smollm"` 不在已知预分词器内，Go 路径声明 `PreTokenizerDecline` 并保持 `NativeTokenizer`/`LlamaOnly`，测试断言该 llama.cpp-only 路径而不是比较 id。llama3 没有本地权重，合成 GGUF 用例同样断言路由到 llama.cpp。Qwen3 关闭思考时，上游 `goinfer/chat` 会在 assistant 历史轮次加入空 `<think>` 骨架，与 HF 模板不同；参考文本的分词 id 仍一致，测试记录为已知模板差异。

真实比较约 5.6 s（含三份权重的完整摘要）。`CGO_ENABLED=0 go test ./...`、`CGO_ENABLED=0 go vet ./...` 通过；未设置权重环境变量时一致性用例跳过，合成路由用例始终运行。

## 2026-12-15 · Qwen3 多轮模板对齐

[模板渲染契约](.design/templates.md#qwen3-多轮历史与思考骨架)。Linux amd64 CPU，Go 1.27.0，Qwen3-0.6B Q8_0，分词一致性测试（`tokenizers` 0.23.2，语料 schema 1）。

关闭思考时，旧渲染在每个 assistant 历史消息前写入空 `<think>\n\n</think>\n\n`；Qwen3 的 HF 模板只在生成提示（以及末轮 assistant）写入。修复后多轮提示逐 id 一致。

| 用例 | 修复前 id 数 | 修复后 id 数 | 首个差异位置 | 差异 |
|---|---|---|---|---|
| `chat/multi-turn` | 52 | 48 | 20 | `Hi! How can I help?` 前多出 `[151667, 271, 151668, 271]` |
| `chat/multi-turn-history`（新增，两个 assistant 历史轮） | 72 | 64 | 20 | `Hi! How can I help?` 与 `Blue.` 前各多出 4 个 id |

两轮真实聊天：第一轮“请记住这个数字：42。只回复‘好的’。”得到“好的.”（prompt 25），第二轮带该历史问“我刚才让你记住的数字是多少？只回答数字。”得到“42”（prompt 49，复用 21 个 token）。复用恰好停在第一轮生成提示骨架的位置，旧 KV 没有被当作新前缀。关闭思考的检查点、思考块与 8 token 预算、工具调用与强制调用测试均通过；工具循环重放（空 content 的条件换行与 reasoning）由单元测试覆盖。`CGO_ENABLED=0 go test ./...` 与 `go vet ./...` 通过。

## 2026-12-16 · 上下文溢出策略

Linux 7.0.0-44-generic，共享 CPU 主机（4 核配额），Go 1.27，`CGO_ENABLED=0`，GoInfer v0.27.0。
权重为本地 Qwen2.5-0.5B-Instruct Q8_0，未随仓库分发。窗口设 512，输出上限 32，`temperature=0`。
三轮历史：一条约 780 token 的 system/旧用户内容、一条 assistant 确认、最后问「中国的首都是哪里？」。

| 策略 | 状态 | prompt_tokens | truncated_tokens | 回答 |
| --- | ---: | ---: | ---: | --- |
| error（默认） | 400 | — | — | 错误消息 `prompt is 780 tokens, context is 512 and max_tokens is 32 (300 over)` |
| truncate | 200 | 39 | 741 | `中国的首都是北京。`（5 token，finish_reason stop） |

`error` 的完整响应体：

```json
{"error":{"code":"context_length_exceeded","message":"context length exceeded: prompt is 780 tokens, context is 512 and max_tokens is 32 (300 over); reduce max_tokens or shorten the conversation","param":"messages","type":"invalid_request_error"},"request_id":"req-…"}
```

`truncate` 删除了最旧的一整轮（含工具以外的旧问答），保留最后一问；`usage.prompt_tokens` 只计实际发送的 39 token，
`usage.truncated_tokens=741`。同一提示在 error 下被拒、在 truncate 下得到正确回答，说明裁剪没有破坏当前轮。

```sh
TINGLY_QWEN=<qwen2.5-0.5b-instruct-q8_0.gguf> CGO_ENABLED=0 \
  go test ./internal/runtime -run TestContextOverflowLive -v -count=1
```

假后端用例覆盖两种策略、省略 max_tokens、整轮删除、工具调用与结果配对、系统提示多字节边界、
单条消息无法拆分，以及图像/音频永不裁剪。规则见[上下文溢出策略](.design/generation.md#上下文溢出策略)。

## 2026-12-16 · 工具调用重放的分词一致性

Linux 7.0.0-44-generic，共享 CPU 主机，Go 1.27，`CGO_ENABLED=0`，GoInfer v0.27.0，
参考由 `tokenizers` 0.23.2 + `jinja2` 3.1.6（Python 3.14.7）生成。权重为共享缓存中的
Qwen2.5-0.5B-Instruct Q8_0 与 Qwen3-0.6B Q8_0，未随仓库分发，测试时不需要 Python 和网络。

`script/tokenizer/regen_reference.py` 用各模型自身的 HF 模板渲染 5 个工具重放用例并提交参考：
assistant `tool_calls`（空 content 与非空 content）、单个与两个连续 tool 结果、`is_error` 结果，
以及 Qwen3 开启/关闭思考。工具用例的参考只保留系统轮之后的历史与生成提示，因为 Go 工具路径
的声明块（`FuncDefJSON`）JSON 键序与 Jinja `tojson` 不同；重放历史逐字节、逐 id 比较。

| 模型 | 结果 | 说明 |
| --- | --- | --- |
| Qwen2.5-0.5B-Instruct Q8_0 | 42/42 逐 id 一致 | 开启思考的用例断言适配器拒绝 |
| Qwen3-0.6B Q8_0 | 42/42 逐 id 一致 | 思考开/关各覆盖工具重放 |
| SmolLM2-135M-Instruct Q8_0 | llama.cpp 路径 | `smollm` 预分词被拒绝，断言文档化路由 |

修复的真实差异：GoInfer v0.27 的通用 ChatML 工具渲染在 assistant 空 content 时写成
`<|im_start|>assistant\n\n<tool_call>`，HF 模板与 llama.cpp 只写一个换行。修复前 Qwen2.5 的
`chat/tool-call`、`chat/tool-call-parallel`、`chat/tool-call-error` 在该位置是 **271**
（`\n\n`），修复后为 **198**（`\n`），整段逐 id 一致。修复位于
[Spec.RenderPrompt](internal/model/adapter.go) 的 `chatml` 分支，历史规则与 qwen3 关闭思考的
骨架逻辑不变。

```sh
TINGLY_QWEN=<qwen2.5-0.5b-instruct-q8_0.gguf> \
TINGLY_QWEN3=<qwen3-0.6b-q8_0.gguf> \
TINGLY_SMOL_Q8=<SmolLM2-135M-Instruct-Q8_0.gguf> \
  CGO_ENABLED=0 go test ./internal/model -run TestTokenizerConformance -v -count=1
```

规则见[工具调用重放的一致性验证](.design/templates.md#工具调用重放的一致性验证)。
## 2026-12-16 · 后端对拍基线

[后端对拍](.design/parity.md)为依赖转自持建立比较基线。Linux amd64 CPU，Go 1.27.0，yzma v1.35.0，llama.cpp b13171，窗口 2048。A、B 均为 yzma，所以这是 harness 的冒烟基线；未来的自持绑定替换 `engines.b` 后重跑同一矩阵。

```sh
export TINGLY_QWEN=.local/qwen.gguf TINGLY_QWEN3=.local/qwen3.gguf
export TINGLY_EMBED=.local/bge.gguf TINGLY_LORA=.local/lora.gguf
export TINGLY_VLM=.local/vlm/model.gguf TINGLY_MMPROJ=.local/vlm/mmproj.gguf
LIB=lib/b13171/linux-amd64-cpu task parity
```

| 用例 | 模型 | 类型 | 结果 |
| --- | --- | --- | --- |
| qwen25-logits | Qwen2.5-0.5B Q8_0 | completion | pass，首步 logits 逐位一致 |
| qwen25-chat | Qwen2.5-0.5B Q8_0 | chat | pass，文本与 token 数一致 |
| qwen25-tools | Qwen2.5-0.5B Q8_0 | chat | pass，工具语法路径一致 |
| qwen25-prefix | Qwen2.5-0.5B Q8_0 | prefix | pass，截断复用与全量预填逐位一致 |
| qwen25-offload | Qwen2.5-0.5B Q8_0 | offload | pass，恢复后的 logits 逐位一致（2026-12-16 增补用例） |
| qwen25-kv-q8 | Qwen2.5-0.5B Q8_0 | completion | pass，q8_0 KV 与另一实现一致 |
| qwen3-thinking-on | Qwen3-0.6B Q8_0 | chat | pass |
| qwen3-thinking-off | Qwen3-0.6B Q8_0 | chat | pass |
| bge-embed | bge-small-en-v1.5 Q8_0 | embed | pass，三组向量逐位一致 |
| smolvlm-vision | SmolVLM-256M-Instruct Q8_0 | media | pass，图像回答一致 |
| qwen25-lora | Qwen2.5-0.5B Q8_0 + LoRA | completion | pass，适配器效果成立，scale 0 与非适配输出一致 |
| lfm2-audio | LFM2-Audio | media | skip，本机未固定权重、投影器与 WAV 样本 |

结果：10 通过，0 失败，1 跳过，`task parity` 退出码 0。报告写入 `.local/parity-report.json`。2026-12-16 增补：矩阵加入 `qwen25-offload` 后以 `LIB=lib/b13171/linux-amd64-cpu task parity` 重跑同一 A/A 基线，新增用例 pass、`max_abs=0`，合计 11 通过、0 失败、1 跳过。

`internal/parity` 的假引擎测试确认 harness 不是恒真：故意偏移 logits、贪心 token、文本、向量或工具调用会失败并给出首个分歧；忽略适配器的实现会在 `adapter_effect` 阶段失败；缺失模型和环境变量会 skip。全量 `CGO_ENABLED=0 go test ./...` 和 `go vet ./...` 通过。本轮未验证 GPU、并发或吞吐。

## 2026-12-16 · 自持绑定对拍门禁（llamart）

[迁移门禁](.design/execution.md#迁移门禁2026-12-16)用同一份用例矩阵比较 yzma 与自持公共 `llama` 绑定。Linux amd64 CPU，Go 1.27.0，llama.cpp b13171，窗口 2048，Qwen2.5-0.5B Q8_0 与 Qwen3-0.6B Q8_0（共享缓存），`LIB=lib/b13171/linux-amd64-cpu`。

```sh
export TINGLY_QWEN=... TINGLY_QWEN3=...
export TINGLY_EMBED=... TINGLY_LORA=...
export TINGLY_VLM=... TINGLY_MMPROJ=...
LIB=lib/b13171/linux-amd64-cpu task parity
```

| 用例 | 结果 | 数值 |
| --- | --- | --- |
| qwen25-logits | pass | 首步 logits `max_abs=0`，cosine 1 |
| qwen25-chat | pass | 文本、token 数、停止原因一致 |
| qwen25-tools | pass | 工具调用与文本一致 |
| qwen25-prefix | pass | 全量预填与 KV 截断复用逐位一致，`max_abs=0` |
| qwen25-kv-q8 | pass | q8_0 KV 逐位一致，`max_abs=0` |
| qwen3-thinking-on / qwen3-thinking-off | pass | 文本与 token 数一致 |
| bge-embed | skip | 缺 `llama_get_embeddings_seq`、`llama_model_n_embd_out` |
| smolvlm-vision | skip | 缺 mtmd 符号与 `mtmd-helper.h` |
| qwen25-lora | skip | 缺 `llama_adapter_lora_init` 等适配器符号 |
| lfm2-audio | skip | 本机未固定权重、投影器与 WAV 样本 |

结果：7 通过，0 失败，4 跳过，退出码 0；报告写入 `.local/parity-llamart-report.json`。门禁清单把七个文本用例列入 `required`（skip 即失败），并把 logits/embedding 容差从基线的 `1e-2`/`1e-3` 收紧到 `1e-6`。为复现，绑定新增 `llama_vocab_is_eog`、`llama_sampler_init_grammar(_lazy_patterns)`、`llama_sampler_apply` 与 `llama_token_data(_array)`，并在 `ContextParams` 暴露 `TypeK`/`TypeV`/`OpOffload`。门禁同时修正了 yzma parity 适配器没有打开生产加载器 `NativeGrammar` 的盲点：修正后 `qwen25-tools` 先以 17 对 19 个 token 失败，绑定补齐 grammar 后才通过。`llama/parity_test.go` 逐 token 比较两实现的 EOG 分类，并用固定 grammar 逐位比较 masking 后的 logits；`TestParityYzma` 仍为 argmax 271、`max-logit-diff=0`。`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task build:matrix` 与 `task docs:check` 通过。

embedding、适配器和 mtmd 表面所需的符号记录在 `llama/surface.yaml` 的 `followups`，本轮不实现；`chat-template` 也只登记。未验证 GPU、并发或吞吐。

## 2026-12-16 · 自持绑定补齐 embedding、LoRA 与 mtmd

[迁移门禁](.design/execution.md#迁移门禁2026-12-16)的剩余表面在自持 `llama` 包中补齐。Linux amd64 CPU，Go 1.27.3，llama.cpp b13171，窗口按用例（文本 2048、bge 512、SmolVLM 2048），`LIB=lib/b13171/linux-amd64-cpu`。共享缓存权重：Qwen2.5-0.5B Q8_0、Qwen3-0.6B Q8_0、bge-small-en-v1.5 Q8_0、SmolVLM-256M-Instruct Q8_0 与其 mmproj、qwen2.5-0.5b astrotrust LoRA（r=8，alpha=16）。

```sh
export TINGLY_QWEN=... TINGLY_QWEN3=...
export TINGLY_EMBED=... TINGLY_LORA=...
export TINGLY_VLM=... TINGLY_MMPROJ=...
LIB=lib/b13171/linux-amd64-cpu task parity
```

| 用例 | 结果 | 数值 |
| --- | --- | --- |
| qwen25-logits / qwen25-prefix / qwen25-kv-q8 | pass | logits `max_abs=0`，cosine 1 |
| qwen25-chat / qwen25-tools / qwen3-thinking-on / qwen3-thinking-off | pass | 文本、token 数、停止原因一致 |
| bge-embed | pass | 三条文本的归一化向量 `max_abs=0`，cosine 1 |
| smolvlm-vision | pass | 图像分块与贪心回答一致 |
| qwen25-lora | pass | scale 1 生效，scale 0 与基座 `max_abs=0` |
| lfm2-audio | skip | 未设置 `TINGLY_AUDIO` |

结果：10 通过，0 失败，1 跳过，退出码 0；报告写入 `.local/parity-llamart-report.json`。门禁 `required` 扩到除音频外的十个用例。embedding 侧绑定 `llama_model_n_embd_out`、`llama_get_embeddings_seq`、`llama_get_embeddings`、`llama_encode` 并暴露 `PoolingType`；适配器侧绑定 `llama_adapter_lora_init/free`、`llama_set_adapters_lora` 与四个 metadata getter；mtmd 侧新增固定 `mtmd-helper.h`（SHA-256 `be9102…c3d10`），生成器按 `library: mtmd` 把 25 个 `mtmd_*` 符号绑定到同目录 `libmtmd`，公开 `MTMD`/`Projector`/`Bitmap`/`Chunks`。图像经 helper 解码，音频复用纯 Go WAV 解码后 `BitmapFromAudio`，与 yzma 路径相同。

`llama/surface_live_test.go` 另从公共 API 验证三块表面：`TestEmbeddingsSurface`（bge `llama_encode` 与池化向量）、`TestAdapterSurface`（metadata、scale 1 改变 logits、scale 0 与基座逐位一致）、`TestProjectorSurface`（SmolVLM 图像分块 eval 与 logits 宽度），缺环境变量时 skip。`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task build:matrix`、`task docs:check` 通过。未验证 GPU、并发或音频实机（LFM2-Audio 资产未固定）；`chat-template` 仍是唯一未绑定表面。

## 2026-12-16 · 目录模型并行摘要与解析

多模型目录的冷启动原先在 `scanModels` 中逐个解析 GGUF：每个文件串行地流式计算整文件 SHA-256。三个本地模型合计约 1.4 GiB，严格模式下仅解析就占 5.3 s 以上。本次把检查点与投影的解析放进有界池（最多 4 个 goroutine，另受 `GOMAXPROCS` 限制），结果仍按目录顺序校验，新实例仍串行加载；解析失败后停止派发新哈希，但回收在途任务，整次更新保持全有或全无。每个解析只持有一个 32 MiB 有界头部、1 MiB 读缓冲与分词器临时内存，峰值约 `workers × 33 MiB`，与文件大小无关。

测量环境：Xeon E5-2698 v4（80 线程，AVX2、无 SHA-NI），Go 1.27，`CGO_ENABLED=0`，模型文件已在 page cache 中，运行期间 load average 5.4–12.3（与其他线程共享主机，数字有波动）。目录内为 Qwen2.5-0.5B Q8_0（645 MiB）、Qwen3-0.6B Q8_0（610 MiB）与 SmolLM2-135M Q8_0（139 MiB），硬链接自共享缓存。

| 场景（3 个模型，仅解析与校验） | 改前（串行） | 改后（并行） | 倍数 |
| --- | --- | --- | --- |
| `-strict-digest`，逐字节摘要 | 5.29–6.88 s | 2.45–2.49 s | 2.1–2.8× |
| 摘要缓存命中（只读头部） | 0.44–0.47 s | 0.20–0.27 s | ~1.8–2.2× |

串行逐文件耗时：Qwen2.5 2.44 s、Qwen3 2.34 s、SmolLM2 0.57 s；并行时三个文件重叠，墙钟约等于最慢文件（2.5 s），单文件耗时因共享内存带宽升到约 2.55 s / 2.32 s / 0.57 s。摘要缓存命中时三个文件各自 0.17–0.20 s / 0.18–0.20 s / 0.09 s。可复现的基准同时加入 [directory_bench_test.go](internal/runtime/directory_bench_test.go)：

```sh
TINGLY_SCAN_DIR=/path/to/models CGO_ENABLED=0 go test ./internal/runtime \
    -run '^$' -bench BenchmarkDirectoryScan -benchtime 3x
```

同一目录、同一主机上，低负载（load average ≈ 5）时 `strict` 2.47 s/op、`cached` 0.28 s/op；负载升到 60 以上时同一基准为 3.70 s/op 与 0.71 s/op，说明共享主机的绝对值只能同机对比（加载已用空实现替换，只测解析与校验）。

端到端 `OpenDirectoryWithOptions` 用 Qwen2.5 与 Qwen3 两个模型、GoInfer 后端验证（SmolLM2 需要 llama 后端，未纳入本轮端到端）：严格模式 3.91–4.26 s，改前同目录为 5.72 s；摘要缓存命中时冷启动约 3.1–3.8 s，其中 GoInfer `native_load` 占 1.4–1.5 s/模型，加载噪声大于本轮扫描收益，因此不把该组作为主要对比。`model_scan` 记录可直接给出含加载的总耗时，例如 `models=2 workers=2 duration_ms=3912.872 ok=true`。

同时修正 pinned 扫描此前仍对投影使用摘要缓存的问题：`pinned` 现在与权重一样对投影逐字节重算，缓存命中测试覆盖两种模式。新增/调整的测试：[directory_test.go](internal/runtime/directory_test.go) 覆盖并发解析峰值、加载保持串行、首个失败按目录顺序返回、失败后回收在途 goroutine、投影错误优先、重复 ID 拒绝且不加载、重载失败保留旧快照、实例复用与 pinned 投影重算；[parallel_test.go](internal/parallel/parallel_test.go) 覆盖 `IndexedFailFast` 的首错顺序与停止派发。`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`CGO_ENABLED=1 go test -race ./internal/runtime ./internal/parallel` 通过。未验证 llama.cpp 后端的真实目录加载、GPU 与 macOS。

## 2026-12-16 · 发行包与容器

Linux amd64，Go 1.27.3，CGO_ENABLED=0。`task release VERSION=v0.0.0-test` 交叉构建四个平台，归档重新解压后摘要一致，宿主归档执行 `--version` 返回 `tingly-infer v0.0.0-test (commit bb021ab30d0b, built 2026-12-16T07:46:40Z)`：

| 归档 | 字节 | SHA-256 前缀 |
| --- | --- | --- |
| `tingly-infer_v0.0.0-test_linux_amd64.tar.gz` | 12,927,816 | `c66d8259afe1` |
| `tingly-infer_v0.0.0-test_linux_arm64.tar.gz` | 11,996,896 | `f0ab769babcd` |
| `tingly-infer_v0.0.0-test_darwin_arm64.tar.gz` | 12,354,668 | `f220a93b3b50` |
| `tingly-infer_v0.0.0-test_windows_amd64.zip` | 13,727,312 | `08812fa937b2` |

`install.sh` 用 `file://` 目录模拟 release：正常安装后二进制输出相同版本；篡改归档被摘要校验拒绝；伪造 `id -u=0` 时按默认策略拒绝；`VERSION=v1/2` 在下载前被拒绝；模拟 `Darwin/x86_64` 得到 `no release for darwin/amd64` 而不是 404。两次使用相同 `SOURCE_DATE_EPOCH` 的构建逐字节一致，`--version` 的构建时间随该值固定。

Docker 29.1.3（Linux amd64）构建 `tingly-infer:slim`（镜像内容 46.7 MB）与 `tingly-infer:cpu`（203 MB，含 22 MiB llama.cpp CPU 运行库和 138.1 MiB SmolLM2 135M Q8_0），镜像内 `--version` 输出 `v0.0.0-test`（commit bb021ab）。两者均以 uid 65532、`--read-only --tmpfs /tmp` 启动：

- `cpu`：`/readyz` 返回 `{"inflight":0,"ready":true,"status":"ready"}`，`/v1/chat/completions` 返回 `Hello!`（prompt 37 / completion 2 tokens），`HEALTHCHECK` 15 s 后为 `healthy`；设置 `TINGLY_INFER_API_KEY` 后未授权请求为 401，健康检查携带 bearer 仍为 `healthy`；
- `slim`：只读挂载外部权重与 `lib/b13171/linux-amd64-cpu`，`/readyz` 通过，聊天返回 `Hello! How can I help you today`（8 tokens），`HEALTHCHECK` 为 `healthy`；
- 无密钥绑定 `0.0.0.0` 时启动日志告警，并把对外地址记录为 `http://127.0.0.1:18191/v1` 而不是不可连接的 `0.0.0.0`。

本地构建 `slim`/`cpu` 各约 3 s / 16 s（模块与镜像层已缓存，首次构建另含 22 MiB + 138.1 MiB 下载；`slim` 目标不再构建资源阶段）。`CGO_ENABLED=0 go test ./...`、`go vet ./...`、`task docs:check`、`script/check/platforms.sh --no-test`（四个目标）通过。未验证：GitHub Actions 实际运行、GHCR 推送、arm64 镜像构建与真机启动、GPU 镜像（不在本次范围）。

## 2026-12-18 · 操作系统内存压力响应

Linux 7.0.0-44-generic x86_64，Go 1.27，CGO_ENABLED=0。新增 `internal/memory` 探针与状态机、`internal/runtime` 的 Manager 处置和 `/healthz`/`/metrics` 输出。默认阈值 `lowPercent=10`、`highPercent=20`、`criticalPercent=5`、`interval=5s`、`cooldown=30s`，可用 YAML `spec.runtime.memoryPressure` 或 `-memory-pressure*` 覆盖并验证合法性；`off` 关闭。

本机 `TestLinuxProbeRealHost` 真实读取输出（同机内存随宿主负载浮动）：

```text
host probe: available=180601253888 bytes total=265764175872 bytes (68.0%) psi=some avg10=0.00 full avg10=0.00 os_pressure=""
psi totals: some=915114394 full=876509241
```

`MemTotal` 为 259535328 kB（约 247.5 GiB），`MemAvailable` 约 172.2 GiB；PSI 文件存在并解析出 some/full 累计 stall 微秒数。假文件测试覆盖 `MemAvailable`、旧内核回退 `MemFree+Buffers+Cached+SReclaimable`、缺失/损坏/含 NaN 或 Inf 的 PSI 与异常 meminfo；`ParsePSI` 拒绝非有限和负值，Controller 与 `/healthz` 再清理非有限 PSI，避免 JSON 编码失败；`ParseVMStat` 覆盖 macOS 页计数和页大小解析。

策略与集成测试（`CGO_ENABLED=0 go test ./internal/memory ./internal/cache ./internal/runtime ./cmd/tingly-infer`）：`TestControllerHysteresisAndThrottle` 验证 normal→pressure→滞回带→normal→重入立即处置→critical 立即升级→冷却期满再处置→临界降回 pressure；`TestControllerPressureRepeatsAfterCooldown`、`TestControllerOSPressure`、`TestControllerCriticalDisabled`、`TestControllerDisabledAndErrors`、`TestControllerCriticalOscillationRespectsCooldown` 覆盖冷却、临界线震荡不回绕冷却、OS 压力等级、禁用与探针错误。`TestMemoryPressureUnloadsLRUIdleOnlyAndProtectsSticky` 在 9% 可用时按 `last_release` 卸载两个最旧空闲模型并停在目标 20% 之前，保留 sticky 与较新模型；`TestMemoryPressureProtectsStickyUntilCritical` 证明 pressure 跳过 persistent、critical 才卸载；`TestMemoryPressureNeverUnloadsServingModel` 证明带租用模型在 pressure/critical 下都不卸载；`TestMemoryPressureReleasesCachesAndOffloadedKV` 证明空闲前缀与 host offload 被清空（保留磁盘副本语义由 cache 的 `TestDropHostKeepsDiskAndDropsSessions` 覆盖）；`TestMemoryPressureTransitionsHealthAndMetrics` 验证同一时间线的 `/healthz.memory_pressure` 与 `tingly_infer_memory_pressure_*` 指标。`TestMemoryPressureConfig` 验证映射阈值、标量 `off`、命令行覆盖与非法值拒绝。未在 macOS/Windows 真机验证 sysctl/vm_stat/`GlobalMemoryStatusEx` 路径，仅交叉编译检查。

## 2026-12-25 · 公共资源脚手架 API（setup）与首次运行实测

新增公共包 [`setup`](setup/doc.go) 作为 `tingly-infer setup`、运行库脚本与嵌入式宿主的统一资源门面：`Plan`/`PlanFromCatalog`/`PlanRuntime` 生成模型文件、RAM 判定与按 `GOOS/GOARCH/Profile` 解析的原生运行库计划（llama.cpp b13368、whisper.cpp b5907、stable-diffusion.cpp master-1247-bb5af6a、MLX 0.32.5）；`Ensure`/`EnsureRuntime` 幂等下载/续传/校验并安装到 `<LibDir>/...` 版本化目录，返回 `Result.ModelConfig`；`Doctor`/`CheckRuntime`、`Remove` 提供离线状态与清理。安装器收敛为一份实现：`internal/installpack` 负责归档 Range 续传下载与暂存/修复轮转，whisper/sdcpp/mlx 的脚本安装逻辑下沉到 `internal/*pack`；`hfcache` 增加 `OnBytes` 字节进度，`modelfetch` 透传缓存目录、并发与字节进度；CLI `setup` 与 `script/{llama,whisper,sdcpp,mlx}` 改为调用同一实现。

验证（Linux amd64，Go 1.27.3，CGO_ENABLED=0）：

- `CGO_ENABLED=0 go run ./script/check all` 8/8 通过（fmt、generated、tidy、docs、vet、cross、test、eval 4/4）；`script/check build --targets linux/amd64,darwin/arm64,windows/amd64` 通过。
- 新增测试：`go test ./setup` 覆盖平台解析矩阵、假 Hub 的下载/字节进度/摘要不符/不覆盖/离线命中与缺失/取消后 Range 续传、假归档运行库安装/修复/`NoRepair`、`Doctor` present/missing/mismatch/invalid/outdated/unsupported、`Remove` 受管资源与路径逃逸、`ModelConfig` 文本/视觉/语音/图像分支与示例；`go test ./internal/installpack` 覆盖归档缓存、Range 续传、短响应、取消、离线、进度与暂存安装；`go test ./internal/{llamapack,whisperpack,sdcpppack,mlxpack}` 与 `go test ./hfcache ./internal/modelfetch ./cmd/tingly-infer` 通过。
- 真实冒烟：全新临时目录经 `setup.Plan("qwen2.5-0.5b", Host{})` → `setup.Ensure`：从 GitHub 下载并校验 llama.cpp `b13368` CPU 归档 `llama-b13368-bin-ubuntu-x64.tar.gz`（24,501,903 B）安装到 `<dir>/lib/b13368/linux-amd64-cpu`（事件 start→progress→downloaded→extract→installed）；模型 675,710,816 B 从本机 HF 缓存命中（`cache=true`，零字节下载）并经 SHA-256 校验发布到 `<dir>/models/qwen2.5-0.5b/model.gguf`；`Result.ModelConfig("local-chat")` → `infer.Open` → 一次 chat 输出 `"Paris"`（prompt 41 / completion 1 tokens，总耗时约 182 ms，TTFT 159 ms，测试墙钟约 8.7 s，含运行库下载与模型摘要校验）。

并发安装同一归档/同一运行库目标由 `internal/installpack` 的锁文件串行化（下载与暂存安装均在锁内，陈旧锁 10 分钟后回收），并发测试覆盖单次下载与单次暂存安装。未验证：macOS GPU/Metal、CUDA 与 Windows 真机运行；MLX 运行库在 macOS arm64 上的源码构建路径。TB 侧接入改动清单见[首次运行](.design/setup.md#tb-接入)。

## 2026-12-26 · 设备命名统一（破坏性改名）

公开 API、CLI、服务 YAML、状态 JSON 与文档统一使用“设备（device）”术语，完整对照表见[多设备 §3.10](.design/multi-gpu.md#310-命名约定)。未正式发布，直接改名，不保留别名：

- Go：`CPUOptions`/`Replica` 的 `GPULayers`/`GPUDevice`/`GPUSplit`/`GPUSplitMode` → `OffloadLayers`/`Devices`/`Split`/`SplitMode`；`SpeechModel.UseGPU` → `Offload`；删除 `infer.LlamaGPU`/`infer.LlamaGPUs`，改用 `infer.Device`/`infer.LlamaDevices`；`Runtime.GPUOffload()` → `Offload()`；`profile.Device/Devices` 接收 `[]infer.Device`。
- 包：`internal/device` 并入 `internal/backend/goinfer`，`internal/device/metal` → `internal/metal`。
- CLI：`-gpu-layers`/`-gpu-device`/`-gpu-split`/`-gpu-split-mode`/`-list-gpus` → `-offload-layers`/`-devices`/`-split`/`-split-mode`/`-list-devices`；`plan` 的 `-device`/`-gpus` → `-devices`/`-device-count`。对应环境变量改为 `TINGLY_INFER_OFFLOAD_LAYERS`、`TINGLY_INFER_DEVICES`、`TINGLY_INFER_SPLIT(_MODE)`、`TINGLY_TEST_DEVICES`。
- YAML：`spec.runtime.gpuLayers` → `offloadLayers`，语音 `useGpu` → `offload`。`-models` JSON：`gpu_device`/`gpu_split`/`gpu_split_mode`/`gpu_layers` → `devices`/`split`/`split_mode`/`offload_layers`。
- 状态 JSON：`gpu_device`/`gpu_layers_requested`/`gpu_split`/`gpu_split_mode` → `devices`/`offload_layers_requested`/`split`/`split_mode`；`placement.gpu_layers` 与 `plan -json` 的 `gpu_layers` → `offload_layers`；`doctor` 检查项 `gpu` → `devices`。

保留 GPU 的地方是确实特指 GPU 硬件的：设备类型 `gpu`/`igpu`、原生绑定字段、Metal 规划、MLX `"gpu"` 设备、CUDA/AMD 探测与 GoInfer 的 `cuda`/`metal` 构建标签。`vdevice` 作为设备提供者名保留。TB 固定在 v0.2.0，重新固定版本时需按上表调整。

## 2026-12-26 · llama.cpp 切分模式：row/tensor/auto

多卡实例的切分方式补齐到 b13368 的 `llama_split_mode`：`-split-mode`、`placement.splitMode`、`-models` 的 `split_mode` 与 `CPUOptions.SplitMode` 取 `layer`（默认）、`row`、`tensor` 或 `auto`，后端把 `tensor` 映射为 `SplitModeTensor`（绑定原本已有该字段与常量，无需重新生成）。规划器新增 `ChooseSplit`：row 只在 CUDA/SYCL 生效；tensor 受 b13368 架构拒绝名单与 Hadamard 折叠权重限制，显式设备时在加载前报错、自动选卡时回退 layer；auto 只在相同型号且每对卡都有 NVLink/XGMI/≥50 GB/s 链路时选 tensor。链路来自 vdevice 拓扑或 `nvidia-smi topo -m`。`placement.reason` 与 `tingly_infer_placement_info{level,split_mode}` 记录选择。sim 引擎把 row/tensor 建模为并行阶段加每层归约。

规则依据核对 b13368 源码（`src/llama.cpp`、`src/llama-model.cpp`、`src/llama-arch.cpp`），见[引擎能力](.research/multi-device-engines.md)。验证：`CGO_ENABLED=0 go test ./...`、`go vet ./...`，vdevice 上 `2x-rtx3090-nvlink` 选 tensor 且模拟解码快于 layer，`2x-rtx4090-pcie4` 与 `rtx3090-rtx4060-pcie` 保持 layer。本机无 GPU，实卡吞吐与显存分布未验证。

## 2026-12-26 · 设备账本按稳定 ID 计费（破坏性改名）

多设备 P1 的基础部分（[多设备 §3.8、§3.10、§6 缺口 6](.design/multi-gpu.md#6-已处理的缺口发现于-main-5f7c0db)）：

- 绑定新增 `ggml_backend_dev_get_props` 与 `ggml_backend_dev_props`/`_caps` 布局（56/6 字节，`llamagen -check` 与布局测试覆盖），`llama.Device.BusID` 为 PCI 总线号。本机 b13368 CPU 库（`lib/b13368/linux-amd64-cpu`）`TestDevicesSurface` 通过，CPU 设备总线号为空；CUDA/Vulkan 是否填写待用户多卡机器确认。
- 设备 ID 改为 `local/ggml/<总线号>`（无总线号时 `local/ggml/<小写设备名>`），安装前探测 `local/host/...`，vdevice `local/vdevice/...`；`infer.Device.PhysicalID` 为总线号。同一张卡的 CUDA0/Vulkan0 共用 ID，自动放置候选去重保留厂商后端，`-list-devices` 标注别名。
- `VRAMBudget` → `DeviceBudget`（`NewDeviceBudget`、`DeviceBudgetStatus`、`DeviceLedger`），`CPUOptions.VRAM` → `DeviceBudget`，`-vram-mib`/`-vram-context-mib` → `-device-mib`/`-device-context-mib`，YAML `resources.vramMiB`/`vramContextMiB` → `deviceMiB`/`deviceContextMiB`，状态 JSON `vram` → `device_budget`（逐卡 `devices[]`）。账本以稳定 ID 为键，新增逐卡上限 `-device-limits`/`resources.deviceLimits`/`SetDeviceLimit`，指标 `tingly_infer_device_budget_{limit,reserved,instance}_bytes`。
- 验证：`CGO_ENABLED=0 go run ./script/check all`，`internal/memory`、`internal/runtime`、`internal/backend/...` 的 race 测试；vdevice 两卡档案覆盖逐卡上限与 ID 键（`TestRoomsStableDeviceIDs`）。实卡命令见[多设备 §7](.design/multi-gpu.md#7-风险与验证)。TB 固定 v0.2.0，环境变量 `TINGLY_INFER_VRAM_MIB` 属于 TB，重新固定时随之改名。

## 2026-12-26 · MoE 专家下放（tensor_buft_overrides）

自持绑定接通 `tensor_buft_overrides`（新增 `ggml_backend_dev_buffer_type`、`llama_max_tensor_buft_overrides` 与覆盖结构体，llamagen 重新生成）。`-cpu-experts`/`placement.cpuExperts`（-1 全部、N 块）对应 llama.cpp `--cpu-moe`/`--n-cpu-moe`，`-override-tensor pattern=device`/`tensorOverrides` 对应 `-ot`。MoE 由 `expert_count` 识别，路由专家逐张量计量；规划器在部分卸载之前新增专家档：全部层上卡、最少的 N 个块（均匀分布）专家进主机。账本、`placement.host_mib`/`cpu_experts`、`tingly_infer_placement_host_bytes` 与 sim 引擎都按主机份额记账。

验证：`CGO_ENABLED=0 go test ./...`、`go vet ./...`；vdevice `rtx4060-8g-32g` 上约 10 GiB 的 MoE 经 Manager + sim 引擎走专家档并回答。真实 b13368 CPU 库（`go run ./script/llama linux-amd64-cpu`）加 Qwen2.5-0.5B Q8_0：`LLAMA_LIB=… TINGLY_QWEN=… go test ./llama -run TestTensorOverridesLive` 通过，日志出现 `tensor output.weight (137 MiB q8_0) buffer type overridden to CPU` 与 `tensor overrides to CPU are used with mmap enabled` 提示，畸形正则只让加载失败。本机无 GPU，实卡加载与吞吐未验证。

## 2026-12-26 · KV 放主机（offload_kqv）

`CPUOptions.KVPlacement`（`-kv-placement`、`placement.kv`、`-models` 的 `kv_placement`）取 `device` 或 `host`，`host` 对应 llama.cpp `-nkvo`：后端在有设备卸载时设 `offload_kqv=false`，`op_offload` 不变。规划器把 KV 从设备需求挪到主机份额，状态增加 `placement.kv_placement`/`kv_mib`，sim 引擎把 KV 读与注意力记为每步的 CPU 时间。主设备不另设选项（设备列表即主设备顺序），输出层随层切分落在最后一张卡，精确布局已计入。顺带修复：自动放置降到 CPU 时保留了设备预算，选项校验报 `device budget requires device offload`，模型加载失败（vdevice `2x-rtx4090-pcie4` 加 `-device-limits CUDA0=300,CUDA1=300` 复现，`TestPlaceCPUDropsDeviceBudget`）。

验证：`CGO_ENABLED=0 go test ./...`；`YZMA_LIB=… go test ./internal/backend/llamacpp -run TestOwnKVPlacementLive` 在真实 b13368 CPU 库的默认上下文参数上检查 `offload_kqv` 映射，通过。本机无 GPU，实卡显存节省与解码减速未测量。

## 2026-12-26 · 多卡验收命令与 plan 选项

`plan` 增加 `-split-mode`、`-cpu-experts`、`-kv-placement`；`-vdevice` 下 `auto` 读模拟拓扑的链路（此前读本机 `nvidia-smi`，NVLink 档案也被判为 layer）。Taskfile 新增 `multigpu:test`、`multigpu:plan`、`multigpu:serve`；多设备 §7 补充切分、专家与 KV 的实卡验收命令。

验证：`go run ./script/check all`；`task multigpu:plan PROFILE=2x-rtx3090-nvlink SPLIT_MODE=auto RESERVE_MIB=700` 输出 `tensor split 377,377 (auto: similar devices on a fast link)`；`task multigpu:serve PROFILE=2x-rtx4090-pcie4 KV=host` 的 `/healthz` 报告 `kv_placement: host`。

## 2026-12-27 · 自研 chat 层取代 goinfer/chat

`internal/chat` 移植并重构 `goinfer/chat` v0.27.0（MIT，署名见 THIRD_PARTY_NOTICES）。template、model、generation 改为引用它，生产依赖图中不再有 `goinfer/chat`。

- 等价性：上游 codec census 金样（`internal/chat/testdata/codec`）全部重放一致：62 个来源、185 个变体、1665 次文本渲染、1008 次回复拆分、1260 行工具调用解析。图像用例与 token id 不重放。
- 流式：`FuzzReplies` 300 s、6480 万次执行无失败；此前修正了 Harmony/Inkling 2 拆分器继承自上游的分块相关问题（块边界空白与半个字符、以 `<` 开头的散文、超长 Harmony 头）。Llama 3 解析在散文含 `{` 时也能读到调用。
- 评测（GoInfer CPU，`--compare --offline`）：smoke 4→4、json 11→11（硬检查 12/12）、tools 20→20（15/15）、thinking 20→20（Qwen3-0.6B，2/2）、text 19→19，五个套件输出变化均为 0。
- llama.cpp b13368 CPU 对照（工作流 A 合并后，同机同模型）：main 与本分支的五个套件 76 个用例结果逐项相同（smoke 4/4、json 11/12、tools 20/20、thinking 17/20、text 19/20，两侧失败用例一致，非本变更引入）。
- HF 分词参考（`TestTokenizerConformance`，含聊天与工具用例）：Qwen2.5-0.5B、Qwen3-0.6B、SmolLM2-135M 各 43/43。

## 2026-12-28 · 删除 GoInfer/aikit 依赖，降到 Go 1.26

[GoInfer 退役计划](.design/goinfer-retirement.md)的工作流 G。Linux amd64 CPU，Go 1.26.12（本机默认），CGO_ENABLED=0，llama.cpp b13368，Qwen2.5-0.5B-Instruct Q8_0。

- 依赖：go.mod/go.sum/go.work 删除 `github.com/townsendmerino/goinfer` v0.27.0 与 `github.com/townsendmerino/aikit/v2` v2.2.1，`go list -deps ./...` 中二者计数为 0；`go 1.26.0`，无 `toolchain` 行。
- 对拍转金样：删依赖前用上游录制，采样 2760 条流 53280 行逐位一致（[testdata](internal/sampling/testdata/README.md)），语法 141 个 schema（126 个两边可编译）与 200 条 json_object 游走 12047 步逐字节一致（[testdata](internal/grammar/testdata/README.md)）。
- `CGO_ENABLED=0 go run ./script/check all`：fmt、generated、tidy、docs、vet、cross、test、eval 8/8 通过；`script/check build` 与 windows/arm64 交叉构建通过；`script/check race` 与 generation/scheduler/sampling/grammar/chat/server/gguf/tokenizer 的 `-race` 通过。
- 真机冒烟（HTTP）：对话回答 "Paris."；SSE 流 12 个 data 帧；强制工具调用返回 `get_weather({"city":"Paris"})`，流式同样以 `tool_calls` 结束；json_schema 输出 `{"name":"Ann","age":30}`，json_object 输出 `{"ok":true}`。eval tools 20/20、json 11/12（`json-bool` 在 main 上同样失败）。
- `script/limit` 默认 6/6 PASS（mixed 447 请求 0 错误），`--vdevice 2x-rtx4090-pcie4` 10/10 PASS（含 4 个故障场景）。
- `GOTOOLCHAIN=go1.27.5 go build ./... && go vet ./...` 通过。

## 2027-01-02 · MLX 0.32.5 升级到 0.33.0

固定版本从 MLX 0.32.5 升到 0.33.0（2026-12-18 最新发行版）。mlx-c 仍固定提交 `3a68346`（上游尚未合并 0.33.0 支持），新增 `script/mlxrt/patches/mlx-c-0.33.0.patch`（mlx-c PR #150 的三处改动：`quantized_matmul` 的 `global_scale` 与 `gated_delta_update` 的 `state_at`/`intermediate_states` 传默认值、CMake 固定 `v0.33.0`），C API 不变。`script/mlxrt/build.sh` 在 checkout 后应用补丁；`internal/mlxpack` 清单改为 0.33.0 的 `macosx_15_0` 轮子（0.33.0 不再发布 macOS 14 轮子），`script/mlxexport/requirements*.in/lock` 同步。

Linux x86-64，glibc 2.43，Python 3.14.7，`mlx[cpu]==0.33.0` CPU 轮子，mlx-c `3a68346`+补丁构建的 `libmlxc.so`：

- `go test ./mlx`：46 个参考用例通过。0.33.0 修正 CPU float32 exp 等内核，重新生成的 `ops.json` 只有 5 个 float32 张量末位变化（最大 6e-8），f16/bf16 位模式不变；容差未放宽。
- Python oracle 参考用 MLX 0.33.0 重新采集（`script/mlxexport/refs`）：贪心与 argmax 与 0.32.5 完全一致；float16 logits 最大差 0.047、bf16 最大差 0.3125（4 ULP 内），top-64 边缘排序变化。
- `go test ./internal/backend/mlxgo -run TestParity`：三个模型对 0.33.0 参考 16/16 argmax、16/16 贪心一致，max|Δlogit| 全为 0；对照旧 0.32.5 参考也通过（最大差 0.046875 / 0.3125）。
- `go test ./internal/backend/mlxgo` 其余用例、`go test ./internal/runtime -run MLX`（含 SmolLM2 真实权重）、`go run ./script/mlx -verify-manifest`、`go test ./internal/mlxpack ./setup ./internal/bundle ./cmd/tingly-infer` 通过。
- `task mlx:fetch`/`mlx:check`/`task validate STEPS=mlx-check,mlx-test,eval-mlx` 的 macOS 真机验证待用户在 Mac 上回传（新补丁在 Apple clang 下的编译与 NS 15+ 轮子加载尚未在本机验证）。
