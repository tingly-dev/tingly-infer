# Qwen2.5 本地示例

在 Infer 仓库根目录执行，需要 Go 1.27 和 Task v3。首次运行可下载官方 Qwen2.5-0.5B-Instruct Q8_0，约 645 MiB。已有文件可跳过下载。

```sh
task example:qwen:fetch
task example:qwen -- -prompt "中国的首都是哪里？"
```

模型默认在 .local/qwen.gguf。可通过 MODEL 覆盖，也可设置 TINGLY_QWEN。下载先写入同目录临时文件，核对 [catalog.go](../../internal/model/catalog.go) 中的 SHA-256 后以硬链接发布，不覆盖已有文件。文件系统需支持硬链接。

```sh
task example:qwen MODEL=/path/to/qwen.gguf
# 无 Task 时直接运行
go run ./script/example/qwen -model /path/to/qwen.gguf -prompt "介绍一下北京。"
```

[示例程序](qwen/main.go) 用 GoInfer CPU 打开权重，在临时回环端口挂载 Runtime.Handler，调用 OpenAI Chat 接口，打印回答后关闭。无需预先启动服务或安装 llama.cpp。需要常驻服务时用 [task start](../../README.md#task-构建与启动)。

## 腾讯混元 HY-MT1.5 1.8B

从 Infer 仓库根目录执行。下载[官方 Q4_K_M](https://huggingface.co/tencent/HY-MT1.5-1.8B-GGUF) 约 1.06 GiB，发布到 .local/hy-mt.gguf。已有对应权重时跳过下载。可通过 HY_MODEL 覆盖两个示例任务的文件路径。

```sh
task llama:fetch
task example:hy:fetch
task inspect MODEL=.local/hy-mt.gguf
task example:hy
task example:hy -- -target 英文 -text "巴黎是法国的首都。"
task bench:suite SUITE=benchmark/translation.json ROUNDS=3 > .local/hy.jsonl
task bench:report INPUT=.local/hy.jsonl
```

预期来源 gguf，渲染器 jinja，适配器 generic。示例在请求中给出翻译方向，服务端沿用普通文本聊天语义，不自动改写用户消息。macOS 默认 Metal，显式使用 CPU 时为 llama:fetch 和 example:hy 同时指定 TARGET=mac:cpu。

独立 worker 使用 `task start MODEL=.local/hy-mt.gguf`。在另一个终端运行以下示例，模型 ID 对应上述官方文件。

```sh
curl -N http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gguf-hy-mt-1-8b-1222-4383ac0c3c8e476de98ff979","messages":[{"role":"user","content":"将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nThe weather is nice today."}],"max_tokens":64,"stream":true}'
```

[TB 原生双协议](../../NATIVE.md#一键启动)使用 `task tb:start MODEL=.local/hy-mt.gguf TB_CONFIG=.local/tb-hy`，对外模型名默认 local-chat。无需同时启动 worker。模型文件与内置固定摘要清单独立，使用普通 Open，示例下载和评测清单分别校验 SHA-256。
