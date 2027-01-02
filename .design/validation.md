# 平台验证（`task validate`）

> 2026-12-28 决策。用户在 Mac 上验证 v0.3.0 时说："测试结果都不在文件里啊，不方便发送呢"，随后又要求"其他平台模式也可以加一组"。本文记录一条命令、多套平台预设、单一报告文件的设计。

## 问题

原来的验证清单有十几条命令，结果分散在终端里。用户只能自己复制粘贴，回传的内容不完整，也看不出机器信息、提交号和运行库版本。不同硬件（Metal、CUDA 多卡、Vulkan、Windows、纯模拟）的检查项也不一样，原来只有 Mac 有一份手写清单，多卡验证另有一份手工清单（multi-gpu-validation，未入库；多卡设计见 [multi-gpu.md](multi-gpu.md)）。

## 选择

`script/validate` 是一个 Go 程序（入口为 `task validate`，别名 `validate:mac`、`validate:linux`、`validate:windows`、`validate:vdevice`）：

- **只用 Go，不依赖 shell 逻辑**：macOS、Linux、Windows 都能跑。子命令只有 `go build`、`go test`、`go run ./script/...` 和刚构建的 `tingly-infer` 二进制。二进制的 `main.deviceProfile` 按预设注入，所以 `-lib auto` 会找到 metal、cuda 等对应的包。
- **预设**：按 GOOS 和 `setup.DetectHost` 探测到的 Profile 自动选择，也可以用 `--profile`/`PROFILE=` 指定。

  | 预设 | llama.cpp Profile | eval 引擎 | 额外内容 | vdevice 对照 |
  |---|---|---|---|---|
  | `mac-metal` | metal | metal | Metal 冒烟（`TestAutoMetalPrefix`）、MLX 拉取/`mlx:check`/MLX 测试/MLX 基准，serve `-offload-layers -2` | `mac-m2max-32g`，calibrate `-device MTL0` |
  | `linux-cpu` | cpu | llama | — | `cpu-laptop-16g` |
  | `linux-cuda` | cuda | llama（`--profile cuda`） | ≥2 卡：layer/tensor 切分与 row 请求回退 layer（row 仅 SYCL）、`plan -split-mode auto`；≥1 卡：KV 放主机内存、部分卸载（12 层） | `rtx4060-8g-32g`，calibrate `-device CUDA0` |
  | `linux-vulkan` | amd（Vulkan 构建） | llama（`--profile amd`） | 同 linux-cuda | 无对应内置 profile，predict/calibrate 记为 skip |
  | `windows-cpu` / `windows-cuda` | cpu / cuda | llama | windows-cuda 同 linux-cuda | 同 linux |
  | `vdevice` | —（`-lib none`） | — | 在 `2x-rtx4090-pcie4` 上跑 serve 和全部多卡切分，`eval-perf -vdevice`，对四个内置 profile 做 predict | `2x-rtx4090-pcie4` |

  MoE 专家放 CPU 这一项总是记为 skip：catalog 里没有 MoE 模型，需要按多卡验证文档 §5 用本地 GGUF 手工跑。
- **步骤固定、按序执行，失败后继续**：

  1. 构建；
  2. `check all`；
  3. `setup --dry-run --json` 自动探测，记录 Profile 和运行时；
  4. `llama:fetch`；
  5. `live:fetch`；
  6. `-check-lib`；
  7. `-list-devices`；
  8. Metal 冒烟；
  9. `live:test`；
  10. 单元测试；
  11. TB 路径冒烟（`TestTBPathSmokeLive`，在仓库内复现原来外部的 tb-path-smoke 程序）；
  12. 服务冒烟；
  13. 多卡项；
  14. 质量 eval（`smoke,tools,text,json,thinking --compare`）；
  15. 图像 eval；
  16. 性能 eval；
  17. `vdevice calibrate`；
  18. MLX 三项；
  19. `vdevice predict`。

  每一步都记录命令、状态（pass/fail/skip）、退出码、耗时、关键行，失败时另记最后 40 行。不适用的步骤记为 skip 并写明原因。`go test` 的用例如果全部被跳过（例如缺少资源），整步记为 skip，原因取第一条跳过信息。
- **服务冒烟**：在空闲端口启动服务子进程，等 `/healthz` 返回 200 后，先从 `/v1/models` 取模型 ID，再发 chat 和 `json_object` 两个请求（真实引擎必须返回合法 JSON；模拟引擎输出的是占位文本，不做校验），然后读 `/healthz` 里的 placement 并压缩成一行（如 `CUDA0 572 MiB + CUDA1 672 MiB, host 144 MiB, offload -1, split tensor`）。停止服务时，Unix 发 Interrupt，Windows 直接 Kill；30 秒内没退出就强杀，并把这一步记为失败。
- **只报告有问题的部分**（2026-12-28 第二轮。用户反馈："这个 test 的常规输出太多了，不合理啊，我们只要看有问题的就能反馈"）：
  - **终端**：
    - 每个步骤只打一行，包括状态符号（✓、✗、~ 表示已知问题、! 表示意外跳过）、名称、耗时和一个关键指标：eval 通过率、tok/s、placement、测试计数或 predict 结果。
    - 子进程输出不显示在终端，只写进日志。在终端上，正在运行的步骤显示一行 `… id`，完成后被结果行覆盖。
    - 不适用当前预设的步骤合并成一行"− N not applicable"。
    - 失败时只打印摘录（每个失败测试的 FAIL 行和断言行、报错行，不是整段尾部输出），以及完整日志的路径。
    - 结束时打印总体结论、计数、问题列表和报告路径。
    - `-v`/`VERBOSE=1` 会把子进程输出同时实时打到终端。
  - **`go test`**：改用 `-json`，不再加 `-v`。原始事件存在 `<step>.gotest.jsonl`，可读的输出写进 `<step>.log`。步骤据此统计通过、失败、跳过的测试数；失败时每个失败的测试各占一块摘录：`--- FAIL` 行加上它的断言行，超过 4 行时保留第一行和最后两行（`t.Fatal` 一般在最后），中间写明省略了几行；之后才是编译错误和包级错误，总计不超过 40 行，超出时写明还有几个失败的测试。这样一个日志很多的测试不会把另一个测试的失败原因挤掉（之前 15 行的总上限挤掉过 `TestRealImagePreloadWarmup` 的原因，只剩一行 `--- FAIL`）；如果用例全部被跳过，整步记为意外跳过，原因取第一条跳过信息。
  - **报告**：写到 `validate-out/validate-report.<host>.<preset>.<commit>.md` 和 `.json`。文件名带上预设，这样同一台机器跑多个预设时不会互相覆盖。Markdown 部分控制在几十行，可以直接粘贴，结构如下：
    1. 标题写明结论，下一行是计数、预设、提交号、系统和耗时；
    2. **Needs attention**：只列失败、意外跳过和去重后的警告，每项附摘录和日志路径；没有问题时写一句 "Nothing"；
    3. **Known issues**：已知问题，不算失败；
    4. **Results**：所有执行过的步骤放在一张紧凑表里，不适用的步骤合成一行；
    5. **Host**：三行机器信息。

    每一步的命令、关键行、尾部输出、跳过原因，以及完整指纹，都只放在 JSON 里。完整日志在 `validate-out/logs/<UTC 时间戳>/`。
  - **已知问题**：下面几类不算失败，步骤状态记为 `known`，不影响结论。
    - 文档里记录过的小模型质量问题（`KnownCaseMisses`），它们在已提交的基线里同样失败。列表目前为空：2026-12-29 起 eval 用例按“确定性用例”原则构造（[评测](eval.md)），原来的 `json-bool`、`en-qa-animal`、`on-budget-48-add-zh` 已改为回显用例；
    - 其他在基线里同样失败的用例；
    - 完全由上面这些用例引起的阈值突破；
    - 基线来自另一台主机或另一个设备 Profile 时，近乎平局、换数值就会翻转的用例（`KnownCrossHostMisses`）。列表目前为空，原来的 `off-add-zh` 已改为回显提示；新增条目前先用 `script/evalmargin` 量出差距并说明为什么无法改成确定性用例。同主机基线下回退仍算失败；
    - 只在录制主机上比较、在本机被跳过的检查（`host:` 钉住的图像像素哈希），列出数量和录制主机；
    - 基线来自另一台主机或另一个设备 Profile（只比较通过率），以及 Go 版本等指纹差异。这类说明按内容去重；各 eval 步骤的跨主机说明合并成一行 `cross-host baseline (A vs B; A vs C): output diffs expected, pass rate compared only`。

    只有基线里通过、这次却失败的用例（regressed），以及不能用已知问题解释的阈值突破，才算失败。
- **选项**：
  - `--quick`：跳过 `check all` 和所有 eval（质量、图像、性能、MLX 基准、calibrate）；
  - `--steps a,b`：只跑这些步骤，支持前缀匹配，例如 `multigpu`；`build` 总会执行，因为后面的步骤要用它构建出的二进制；
  - `--run 正则`/`RUN='TestA|TestB'`：live-test 步骤只跑匹配的测试，用于单独复验报告里失败的几个测试，例如 `task validate STEPS=live-test RUN='TestActivations|TestLlamaAutoLazyGrammarReliability|TestRealImagePreloadWarmup'`。用单引号是为了 zsh 不把 `|` 当管道。主进程用 `-run 正则 -skip TestRealImage`；再用 `go test -list 正则 ./internal/runtime` 找出匹配的 `TestRealImage*`，放进单独的进程跑。一个测试都没匹配到时，整步记为意外跳过；
  - `--fetch=false`：不下载；
  - `--list`：只打印预设和计划；
  - `--out DIR`：指定报告目录；
  - `-v`/`VERBOSE=1`：把子进程输出实时打到终端。
- **环境变量**：资源都经 `internal/testassets` 从默认 HF 缓存和 `~/.tingly-infer` 解析（见[真实模型测试](setup.md#真实模型测试live-tests)）。子进程环境会清掉 `GOOS`、`GOARCH` 和 `TINGLY_TEST_ASSETS`，并设置 `CGO_ENABLED=0`。
- 原来检查服务配置的 `task validate CONFIG=...` 改名为 `task validate:config`。项目还在发布前阶段，允许破坏性改名。

## 备选方案

- **Shell 脚本或 Taskfile 串联**：Windows 上不可用，解析输出也脆弱，所以没有采用。
- **每个平台各写一份清单**：信息仍然分散，回传也不统一，所以没有采用。
- **在进程内调用 eval、setup 等 Go API**：可以少起子进程，但单步崩溃会拖垮整份报告，也和用户手工执行的命令不一致。最终选择子进程，并用同一份日志记录。

## 代价

- 在这台 Linux CPU 主机（80 线程，共享负载）上完整运行一次约 17 分钟，其中 live 测试 8m40s、图像 eval 5m31s（首次安装 sd.cpp 运行库）、质量 eval 1m11s、性能 eval 50s；`--quick` 省掉 eval 和 `check all`，约 10 分钟。
- 多卡项用的是 qwen2.5-0.5b 这样的小模型：能验证切分路径、placement 和请求能跑通，但测不出大模型的显存压力。大模型和 MoE 仍按多卡验证文档手工跑。
- `linux-vulkan` 没有对应的 vdevice 内置 profile，所以 predict 和 calibrate 记为 skip。

## 验证

- `go test ./script/validate`：用假的主机、命令执行和服务跑 darwin/arm64 的完整流程，断言 mac-metal 的步骤、metal eval、MLX 拉取、calibrate 的 `-device MTL0`、serve 的 `-offload-layers -2`、通过率和 tok/s 汇总以及 Markdown 内容；另外覆盖：某步失败后继续执行并记录尾部输出、`--quick`/`--fetch=false`、CUDA 双卡的切分参数、单卡跳过切分、预设探测表、用例全部跳过时整步记为 skip、placement 压缩、子进程环境清理。
- `--run` 与逐测试摘录：`TestLiveTestRun` 断言调用参数、图像测试的单独进程和无匹配时的意外跳过；`TestFailExcerptPerTest` 断言一个刷出 31 行日志的失败测试之后，另一个进程里失败测试的断言行仍在摘录里。实机（2026-12-29，这台 Linux）：`task validate STEPS=live-test RUN='TestActivations|TestLlamaAutoLazyGrammarReliability|TestRealImagePreloadWarmup'` 结果 PASS，2 pass、1 skip（这台机器没有 MLX 库，所以 `TestActivations` 跳过），用时 1m52s。
- live 测试分两个进程跑：主进程加 `-skip TestRealImage`，然后单独跑 `-run TestRealImage ./internal/runtime`。原因是，#228 之后本机装有 sd.cpp 运行库和 sd-turbo 时，进程内的图像测试会在已经加载了 llama.cpp ggml 的同一个测试进程里再加载 sd.cpp 的 ggml，被 ggml 冲突保护拒绝；这几个测试单独运行时都能通过（约 155 秒）。`task live:test` 也按同样方式拆分。
- 实机（2026-12-28，这台 Linux）：不设环境变量运行 `task validate`，自动选择 linux-cpu，结果 PASS，16 pass、11 skip（多卡项和 MLX 在这个预设下不适用）。eval 通过率：smoke 4/4、tools 20/20、text 19/20、json 11/12、thinking 19/20、image 8/8；解码 54.5 tok/s；calibrate 与 predict 都通过。`task validate PROFILE=vdevice` 结果 PASS，13 pass、14 skip：serve 和六项多卡切分都在 `2x-rtx4090-pcie4` 上通过（row 项在 CUDA 上应能正常加载，报告的 placement 文本显示 split layer），predict 四个 profile 分别为 1022.8、278.9、410.1、51.3 tok/s。
