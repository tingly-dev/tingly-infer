# M15 · 推理观测与基线采样

[观测模块](../internal/observe/trace.go)在请求进入 endpoint 后开始计时。原生 Chat、会话、目录和独立 worker 共用入口。不改变 OpenAI 或 Anthropic 协议。请求路由、鉴权、HTTP 解析及调用前已关闭的 Runtime 不计入。

```text
进入 → 准入排队 → 准备输入 → 初始化或回退 KV → 首次 logits → 首 token → 后续 token → 归还缓存
├────────────────────────── ttft_ms ──────────────────────────┤
                                                            ├─ decode_ms ─┤
├──────────────────────────────── total_ms ───────────────────────────────────────┤
```

| 字段 | 边界 |
|---|---|
| queue_ms | 等待准入的墙钟时间，包括被拒绝的等待 |
| prepare_ms | 进入到调用解码器，扣除排队，包含校验、模板、编码、工具约束和前缀查找 |
| backend_setup_ms | llama.cpp 从进入解码器至开始预填充，包含上下文分配或回退 |
| prefill_ms | llama.cpp 从开始处理未复用输入到首批可用 logits，含分块、合批等待和取回 logits |
| prefill_tokens_per_second | 实际新处理的输入 token 数除以 prefill 秒数 |
| backend_to_first_ms | 解码器调用至首个生成 token，包含上述阶段和首次采样 |
| ttft_ms / first_text_ms | 从入口分别计到首生成 token、首段可见文本。思考和工具调用会使这两个时间不同 |
| decode_ms / decode_tokens_per_second | 首至末生成 token，速率分子为输出数减一。流式回调阻塞会增加耗时 |
| total_ms | 入口到完成缓存记账及释放准入槽，包括末尾解析，排除观测回调 |
| prompt_tokens / cached_tokens / cache_write_tokens / output_tokens | 完整输入、实际命中、新保留输入、生成 token。无缓存时写入为零 |

各项存在包含关系，不能直接求和。GoInfer 的上游生成接口未暴露 logits 边界，因此省略 llama.cpp 专有阶段。没有首 token、可见文本或有效速率时对应可选字段省略。失败时可保留部分生成计数，缓存统计以成功返回的结果为准。

## 原生与 worker

```go
ctx = infer.WithObserver(ctx, func(s infer.Sample) {
    log.Printf("model=%s outcome=%s ttft_ms=%.2f cached=%d", s.Model, s.Outcome, s.TTFT, s.Cached)
})
result, err := r.Chat(ctx, messages, options, nil)
totals := r.Metrics()
```

回调在调用线程同步执行，需快速返回，避免在回调内关闭实例。计数器按实例累积，包含成功、失败、繁忙和取消。Busy 和 Canceled 是 Failed 的子集。成功请求贡献 token、首 token 时间和解码区间，所有请求贡献排队及总耗时。汇总解码速率为 1000 × DecodeTokens / Decode，分母为零时不报告。

`task start MODEL=... -- -observe` 将单请求 JSON 附在 stderr 日志中。观测数据不包含提示、输出正文、密钥、Scope 或会话句柄。现有 TB 可通过 Go 方法读取，尚未接入 TB 的监控面板。

## 评测入口

多模型清单与 JSONL 报告见[评测套件](benchmarks.md)。

```sh
task bench MODEL=/path/to/chat.gguf ROUNDS=10 -- -context 512 -bench-tokens 32 > samples.jsonl
task bench MODEL=/path/to/chat.gguf ROUNDS=10 -- -bench-cache=false > uncached.jsonl
```

[采样器](../internal/bench/run.go)直接调用本地 Runtime，不启用监听。固定 capitals-v1 文本、贪心采样和单请求串行流程。默认预热一对并丢弃，随后每轮清除专用 Scope、冷跑、热跑。要求冷请求零命中、热请求正命中及文本相同。任一失败即返回非零状态，丢弃该次不完整文件。无序列回退的模型传 -bench-cache=false，每轮仅产生一条 uncached 记录。

冷指 KV 为空，模型与动态库保持加载。open_ms 是该进程一次 Open 的耗时，包含摘要计算，重复写在各行中。记录包含模型 SHA、系统架构、Go 版本、可用时的提交与修改标志、GOMAXPROCS、设备、窗口、量化、缓存状态、可选 Metal 计划和输出文本摘要。保留原始 JSONL，按同一硬件、库版本、模型、窗口、输出长度和阶段分组计算分位数。硬件型号及动态库构建信息需单独记录。样本用于建立性能基线，不评判回答质量。
