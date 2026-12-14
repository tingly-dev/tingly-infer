# 模型评测套件与版本回归

```text
可信 JSON 清单 → 逐个打开模型 → 逐用例预热 → 冷热配对采样 → 原始 JSONL
                                                               ↓
基准 JSONL ───────────────────────────────→ 数据校验 → 分组、分位数、回归报告
```

[评测模块](../internal/bench/suite.go)复用[原生采样器](../internal/bench/run.go)和[计时边界](observability.md)。一次运行只加载一份权重并串行生成，完成该模型的全部用例后释放。测量范围不包括 TB、HTTP、并发吞吐和网络。

## 从样本建立基准

从仓库根目录运行。默认[清单](../benchmark/smoke.json)使用 .local/qwen.gguf，包含单轮和多轮英文用例。首次使用可运行 task example:qwen:fetch 和 task llama:fetch。BENCH_HOST 由操作者填写，用于区分机器、芯片和动态库版本。

```sh
mkdir -p .local/bench
task bench:suite ROUNDS=20 BENCH_HOST=mac-m4-b13171 > .local/bench/base.jsonl
task bench:report INPUT=.local/bench/base.jsonl > .local/bench/base.json

# 切换到候选版本，在同一设备上重复
task bench:suite ROUNDS=20 BENCH_HOST=mac-m4-b13171 > .local/bench/new.jsonl
task bench:report INPUT=.local/bench/new.jsonl BASELINE=.local/bench/base.jsonl TOLERANCE=10 > .local/bench/comparison.json
```

只将采样成功且通过单独报告校验的原始 JSONL 作为基准。保留基准文件，后续运行使用新路径。报告命令离线运行，无需模型、动态库或 GPU。传入的 BASELINE 是原始数据文件，报告 JSON 只用于阅读和后续处理。新版单模型 `task bench` 也支持报告。M15 旧记录缺少轮数和用例摘要，需要重新采样。

## 清单契约

复制示例并指定 `SUITE=/path/to/suite.json`。相对权重路径按清单所在目录解析。models 与 cases 分别要求名字唯一，使用字母、数字、点、下划线和连字符。

```json
{
  "models": [
    {"name":"qwen-q8","path":"qwen.gguf"},
    {"name":"other","path":"other.gguf","uncached":true}
  ],
  "cases": [
    {
      "name":"geography",
      "messages":[{"role":"user","content":"Name the capital of France. Answer in English with only the city name."}],
      "max_tokens":12,
      "contains":"Paris"
    }
  ]
}
```

- 模型和清单均需可信。可选 sha256 为 64 位小写十六进制，加载后、生成前比对，防止跑错模型。需要解析前的内置摘要限制时追加 `-- -pinned-only`。
- 每个模型运行所有用例。前缀缓存默认一个槽，无法回退的模型应设置 uncached。每个用例先预热一轮并丢弃。冷请求清空该基准 Scope，热请求复用相同输入。默认 3 个记录轮次，可用 ROUNDS 指定。所有模型共用设备、库和窗口等启动参数。
- contains 可选，按区分大小写的子串检查可见文本。未通过即停止，丢弃不完整输出。输出 JSONL 记录权重和用例摘要、可见文本摘要及计时，不写提示和正文。此检查只覆盖明确的行为断言。
- 模型名、用例名和 BENCH_HOST 会进入报告，避免填写敏感信息。用例摘要覆盖名称、消息、输出上限和断言。

## 比较语义

[报告实现](../internal/bench/report.go)按模型标签、用例、冷或热或无缓存分组。校验声明的工作负载数、轮次唯一性、配对、缓存记账、输出一致性。不同硬件标签、系统架构、Go 版本、GOMAXPROCS、模型摘要、模板摘要、渲染器、用例摘要、轮数、设备、卸载层数、后端、量化或窗口等配置拒绝直接比较。代码提交允许不同。机器型号和动态库构建不会自动识别，请为每套环境设置稳定且唯一的 BENCH_HOST。

分位数使用最近秩法，取排序后第 ceil(p × N) 个值。报告列出 TTFT 和总耗时 P50/P95、可用时的 llama.cpp 预填充 P50 和解码速率 P50。open_ms 在每组中重复展示一次加载的耗时，不参与回归判定。change_percent 为相对基准的原始变化百分比，吞吐量增长是改善。

默认容差 10%，可设置 TOLERANCE 为 0 至 100。任一延迟增幅或吞吐降幅超过容差、输出摘要或停止原因变化、输入输出 token 数变化、实际命中数变化均导致非零退出。兼容但存在回归时仍输出报告，failures 指出具体指标。缺失或不可比的数据直接报错。该默认值是演示配置。少量样本的 P95 很容易受系统负载干扰，正式阈值应在固定设备和功耗条件下多次测量后确定。

## 基准比较

保留原始样本并按可比配置评测。

**背景**　延迟和吞吐会随硬件、提示、模板以及缓存状态变化。把它们合成一个平均值很难定位回归。

**决策**　通过原生调用逐用例采集冷、热配对 JSONL，报告按配置分组。比较时检查模板摘要、渲染器等条件，结合输出和命中量解释耗时变化。

**影响**　可用同一组样本复算报告。结果只描述原生串行路径，网关、网络与并发负载需单独测量。

**验证**　按[评测步骤](#从样本建立基准)对同一文件执行零容差比较，再改变一组耗时确认告警范围。
