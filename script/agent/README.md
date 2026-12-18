# 本地智能体演示（agent:qwen）

在仓库根目录执行。示例用 [script/agent](main.go) 在进程内加载 Qwen2.5-0.5B-Instruct Q8_0（默认 `.local/qwen.gguf`），
声明四个本地工具，走运行时已有的工具调用路径完成“算数 → 查时间 → 总结”的循环。不启动服务、不访问网络，
工具结果全是纯文本，模型执行在 GoInfer CPU 上（`CGO_ENABLED=0`）。

```sh
task example:qwen:fetch          # 首次准备权重，约 645 MiB
task agent:qwen                  # 默认提示要求至少两次工具调用
task agent:qwen -- -quiet        # 纯文本记录，适合粘贴或比对
task agent:qwen MAX_STEPS=3 SEED=42
task agent:qwen DRY_RUN=1        # 只打印模型、后端、提示和工具，不加载权重
task agent:qwen -- -list-tools   # 打印工具名、说明和 JSON Schema
# 没有 Task 时
go run ./script/agent -model .local/qwen.gguf
```

默认提示是「先算 23\*17，再查一下现在北京几点，最后用一句话总结。」。期望输出：

```
user> 先算 23*17，再查一下现在北京几点，最后用一句话总结。
── step 1/5 ──
→ calculator {"expression":"23*17"}
← 391
→ clock {"timezone":"Asia/Shanghai"}
← 2026-12-16 15:15:20 +0800 CST (Asia/Shanghai)
   step 1: 2.6s · 581 prompt → 50 completion tok
── step 2/5 ──
先算 23*17，再查一下现在北京几点，最后用一句话总结。结果是 2026-12-16 15:15:20 +0800 CST (Asia/Shanghai)。
   step 2: 3.836s · 683 prompt → 86 completion tok
──────────────────────────────────────────────
summary: 2 steps · 2 tool calls (2 executed, 0 duplicate, 0 nudge) · 1264 prompt + 136 completion tok · 6.523s
```

GoInfer 的 auto 模式不做语法约束，0.5B 可能把 schema 里的 `required` 一起写进参数。运行时会在非严格调用返回前，
按声明 schema 的 `additionalProperties:false` 递归删除未声明字段，因此这里看到的参数字节是干净的（缺少 required
字段或类型错误不会被补造，仍由工具报错）；给出 `LIB` 走 llama.cpp 时，auto 在写出调用标记后由惰性 GBNF 约束参数。
重复调用由本脚本检测：相同名称与参数第二次出现时注入一条提醒，仍重复则停止并说明原因。

## 工具

| 名称 | 参数 | 返回 |
|---|---|---|
| `calculator` | `expression` | 安全算术求值，仅支持数字、`+ - * / % ^`、括号和空白；除零、溢出和非数字输入返回错误 |
| `clock` | `timezone` | 指定 IANA 时区的当前时间，例如 `Asia/Shanghai`、`Europe/London`、`UTC` |
| `weather` | `city` | **模拟数据**：按城市和 UTC 日期稳定生成的示例天气，结果以 `[mock]` 开头并注明不是真实预报 |
| `note` | `action`（`write`/`read`）、`name`、`text` | 在 `.local/agent-notes` 写读短笔记，名称限定 `^[a-z0-9_-]{1,32}$`，防止路径穿越 |

`weather` 永远不联网，也不假装是真实天气；不要把它当成预报使用。`calculator` 不使用 shell 或 `eval`，
解析器只接受上面列出的字符。工具名和 schema 都落在 [GBNF 子集](../../internal/gbnf/gbnf.go)内，
因此 `tool_choice` 为 required 时 llama.cpp 后端可以用原生语法约束调用（GoInfer CPU 使用自己的 masker）。

## 循环与体感

- 每轮把完整历史（system、user、assistant 调用、tool 结果）交给 `Runtime.Chat`，`tool_choice` 默认 `auto`；
  也接受 `-tool-choice required`，每一步都强制调用一个已声明的工具（仅适合观察语法约束）。
- 模型返回调用后逐个执行，把纯文本结果作为 `tool` 消息回传；没有调用时即为最终回答。
- 最多 `-max-steps` 轮（默认 5）。同一工具和同一参数的调用被再次生成时，注入一条
  “duplicate call ignored” 结果作为提醒；仍然重复则在下一个重复处停止并说明原因。
- 终端输出包含每步标题、流式正文、紧凑的调用与结果、每步耗时和 token 数，结尾汇总总时间、步数、
  调用数和 token。`-quiet` 去掉标题、颜色和排版，只保留带前缀的纯文本记录。
- `-seed` 传给 `ChatOptions.Seed`（默认 0）；默认贪心解码，因此同一权重上重复运行结果稳定。
- `-lib`（Taskfile 的 `LIB`，默认取 `YZMA_LIB`，否则 `auto`）为空、`auto` 或 `none` 时使用 GoInfer CPU；
  给出 llama.cpp 目录则改用 `Backend="llama"`。
- 默认把运行时的逐请求 info 日志降到 warn，保持记录干净；`-- -verbose` 恢复输出（stderr）。

## 测试

```sh
CGO_ENABLED=0 go test ./script/agent              # 假模型脚本：正常、坏 JSON、重复调用、步数上限
TINGLY_QWEN=$PWD/.local/qwen.gguf \
  CGO_ENABLED=0 go test ./script/agent -run TestAgentLive -v   # 真实权重，未设置时跳过
```

假模型测试不加载权重，覆盖工具参数错误回传、重复调用提醒后恢复、提醒后仍重复的停止路径和
`-quiet` 记录格式。真实模型测试要求答案前至少两次工具调用，并检查计算结果是 391。
