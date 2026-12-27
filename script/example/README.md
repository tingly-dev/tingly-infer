# Qwen2.5 本地示例

在 Infer 仓库根目录执行，需要 Go 1.27 和 Task v3。首次运行可下载官方 Qwen2.5-0.5B-Instruct Q8_0，约 645 MiB。已有文件可跳过下载。

```sh
task llama:fetch
task example:qwen:fetch
task example:qwen -- -prompt "中国的首都是哪里？"
```

模型默认在 .local/qwen.gguf。可通过 MODEL 覆盖，也可设置 TINGLY_QWEN。下载经公共包 [hfcache](../../hfcache/doc.go)：先查本机 hub 缓存（HF_HUB_CACHE、HF_HOME/hub、~/.cache/huggingface/hub，与 huggingface-cli 共用），未命中时从 `HF_ENDPOINT` 指定的网站或镜像下载，然后用 [catalog.go](../../internal/model/catalog.go) 中的 SHA-256 校验并以硬链接发布，不覆盖已有文件。跨文件系统时复制。硬链接与缓存 blob 共享 inode，就地编辑 .local 下的文件会同时改坏缓存，需要修改时先复制。`HF_HUB_OFFLINE=1` 只读缓存。任务会打印实际使用的 endpoint、缓存根和命中/下载。完整说明见[模型下载](../../GUIDE.md#模型下载hfcache)。HY 示例同样适用。

```sh
task example:qwen MODEL=/path/to/qwen.gguf
# 无 Task 时直接运行
go run ./script/example/qwen -model /path/to/qwen.gguf -prompt "介绍一下北京。"
```

[示例程序](qwen/main.go) 经 llama.cpp 打开权重（`-lib`/`LIB` 默认 auto，使用 `task llama:fetch` 安装的托管包），在临时回环端口挂载 Runtime.Handler，调用 OpenAI Chat 接口，打印回答后关闭。无需预先启动服务。需要常驻服务时用 [task start](../../README.zh-CN.md#快速开始)。

## GLM-OCR

在仓库根目录执行。首次运行先准备带 `libmtmd` 的 llama.cpp 和固定的 GLM-OCR 权重与投影（约 1.3 GiB，经 `hfcache` 校验摘要；已有缓存时跳过）：

```sh
task llama:fetch
task ocr:fetch
task ocr IMAGE=eval/fixtures/ocr-invoice-en.png
task ocr IMAGE=eval/fixtures/ocr-receipt-zh.png PROMPT="请识别图片中的所有文字。"
```

`task ocr` 用 `CPUOptions.MMProj` 打开 [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) 的 Q8_0 权重与 Q8_0 投影，把图片和提示词作为一条 user 消息发送并打印识别文本。`MODEL=`/`MMPROJ=` 可指向其它副本，`LIB=`/`PROFILE=` 选择 llama.cpp 目录与设备。通用视觉备选 Qwen3-VL-2B 用 `task ocr:fetch CATALOG=qwen3-vl-2b` 下载到 `.local/qwen3-vl-2b/`，再以 `task ocr MODEL=.local/qwen3-vl-2b/model.gguf MMPROJ=.local/qwen3-vl-2b/mmproj.gguf` 运行；3B 备选同理（`CATALOG=qwen2.5-vl-3b`）。CPU 可用；批量或低延迟场景使用 CUDA/Metal/Vulkan。评测入口是 `task eval SUITE=ocr`，详见 [GUIDE](../../GUIDE.md#ocrglm-ocr) 与[套件说明](../../eval/suites/README.md)。

## 腾讯混元 HY-MT1.5 1.8B

从 Infer 仓库根目录执行。下载[官方 Q4_K_M](https://huggingface.co/tencent/HY-MT1.5-1.8B-GGUF) 约 1.06 GiB，发布到 .local/hy-mt.gguf。下载走 hfcache 并固定在提交 `265b2e6`，缓存命中时不联网。已有对应权重时跳过下载。可通过 HY_MODEL 覆盖两个示例任务的文件路径。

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

## 一键试用

分两步，各开一个终端。逻辑在 [script/try/try.sh](../try/try.sh)，需要 Bash、curl 和 jq。

- `task serve:qwen` / `task serve:hy`：先检查端口未被占用，权重缺失时调用上述 fetch 任务（经 hfcache 解析与下载，固定 SHA-256 校验，打印 endpoint 与缓存根），并执行 `llama:fetch` 和 `llama:check`（Qwen 与 HY 都需要 llama.cpp），构建后在前台启动独立 worker，Ctrl-C 停止。
- `task curl:qwen` / `task curl:hy`：等待 `/healthz`（worker 仍在构建或加载时会等），从 `/v1/models` 读取模型 ID（多模型时优先名称含 qwen 或 hy 的），用 curl 发送普通和流式（`-N`，要求 `[DONE]`）请求并打印回答。Qwen 测中文问答，HY 按上面的提示词格式测英译中和中译英。任一检查失败时退出码非零。

```sh
task serve:qwen                        # 终端一
task curl:qwen                         # 终端二
task serve:hy PORT=18200               # 换端口，两边一致
task curl:hy PORT=18200
task curl:hy -- -dry-run               # 或 DRY_RUN=1，只打印步骤与可复制的 curl 命令
task serve:qwen MODEL=/path/to/qwen.gguf LIB=/path/to/llama/lib
task serve:hy HY_MODEL=/path/to/hy.gguf TARGET=linux:cuda
task serve:qwen -- -parallel 2         # serve 中 -dry-run 以外的参数传给 worker
```

| 变量 | 默认 | 说明 |
|---|---|---|
| MODEL / HY_MODEL | .local/qwen.gguf / .local/hy-mt.gguf | serve 的权重路径，缺失时下载 |
| PORT | 18191 | 回环端口，serve 与 curl 需一致；serve 发现端口已被占用时立即失败并提示 |
| TARGET | 本机默认（macOS 为 mac） | 构建和 llama.cpp 的目标 |
| LIB | auto | llama.cpp 库目录；auto 使用托管包，不支持 none |
| DRY_RUN | 空 | 设为 1 只打印不执行 |

环境变量 TRY_TOKENS（默认 128）和 TRY_WAIT（curl 等待就绪秒数，默认 120）可直接设置。设置了 TINGLY_INFER_API_KEY 时请求带 Bearer 令牌，dry-run 打印时以变量名代替。检查使用 temperature 0，并要求回答包含关键字（北京、公园、Paris）。所有 curl 带 `--noproxy '*'`：设置了 http_proxy/all_proxy 而未设 no_proxy 时，回环请求会被送到代理，代理的应答会被误判为端口占用或被测服务。
