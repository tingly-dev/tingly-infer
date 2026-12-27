# 输入解析模糊测试

Infer 的解析器会读到来自外部的数据：下载的 GGUF、其中嵌入的 Jinja 模板、HTTP 请求体与身份头、模型自己生成的文本、运维写的 YAML，以及磁盘上可能被改动的 KV 文件。这些路径都用 Go 原生模糊测试（`func FuzzXxx`）覆盖。

不变量：

- 不 panic、不挂起，错误以 `error` 返回。
- 内存和时间有上限，缺少上限的地方补上。
- 篡改过的输入一律失败，并回退到安全路径（拒绝请求、冷启动预填充）。

## 覆盖范围

| 目标 | 位置 | 输入与检查 |
|---|---|---|
| `FuzzParse` | [gguf](../gguf/fuzz_test.go) | 任意字节经 `gguf.Parse`：只能返回结果或 `ErrFormat`/`ErrHeaderTooLarge`；接受的头重新编码后必须解析出相同的键、值与张量表，`Keep` 跳过值不改变是否接受 |
| `FuzzParseHeader` | [internal/model](../internal/model/fuzz_test.go) | 任意 GGUF 头字节（≤32 MiB）经 `parse` 识别，即 Resolve/Inspect 的同一路径。接受时必须有架构、上下文长度和分词器 |
| `FuzzSegments` | [internal/template](../internal/template/fuzz_test.go) | 固定模板加恶意消息内容。用户文本不能变成控制段，各段拼接后与真实渲染一致 |
| `FuzzCompile` | 同上 | 模板源码本身视为半可信输入（GGUF 元数据、覆盖文件），编译和渲染只能返回错误 |
| `FuzzToolOutput` | [internal/generation](../internal/generation/fuzz_test.go) | 任意模型输出按任意切分经 ReplySplitter 和工具解析增量处理。工具包裹不得泄露到可见文本，只发布已声明、参数为 JSON 对象的调用 |
| `FuzzConversation`、`FuzzPlanTools` | 同上 | 历史消息顺序与工具调用校验、tools 与 tool_choice 声明 |
| `FuzzChatCompletions` | [internal/server](../internal/server/fuzz_test.go) | `/v1/chat/completions` 的请求体与三个身份头，分别在有、无 TrustIdentity 时测试。不得出现 5xx。被拒绝的请求不能到达运行时。未受信时身份头必须被拒。`priority` 等未知字段被拒 |
| `FuzzReadConfig` | [cmd/tingly-infer](../cmd/tingly-infer/fuzz_test.go) | InferenceService YAML 走启动和热重载共用的 `readConfig`、`resolveModels` |
| `FuzzManifest` | [mlx/graph](../mlx/graph/fuzz_test.go) | MLX 图清单 `manifest.json` 的任意字节经 `Load`：格式版本、空图、图/层/参数/文件/匹配条目数；接受时必须落在上限内 |
| `FuzzOffloadFile` | [internal/cache](../internal/cache/fuzz_test.go) | 落盘 KV 文件被整体替换、原地改写、截断、插入或追加后恢复。只有原样文件才能恢复，其余都失败并计入 `restore_failures`，请求冷启动 |

种子语料一部分在测试代码里通过 `f.Add` 添加，另一部分（含发现缺陷时的最小化输入）放在各包的 `testdata/fuzz/FuzzXxx/`。`go test ./...` 只把这些种子当作普通用例运行，耗时不到一秒。

## 发现并修复的问题

1. **恶意模板耗尽内存**：`{%set A=messages[0].content*24444440000%}` 让 gonja 在输出限额生效之前执行 `strings.Repeat`，进程直接 OOM 退出，`recover` 接不住。同类放大手段还有 `center`、`indent`、`wordwrap`、`format`、`batch`/`slice` 的填充参数，`ljust`/`rjust`/`zfill`/`expandtabs` 等字符串方法，`lipsum(n)`，`tojson(indent=n)`，以及不设上限的 `range`（还会泄漏 goroutine）。修复方式是给模板一个私有沙箱，见 [sandbox.go](../internal/template/sandbox.go)：
   - 词法检查拒绝 `*` 和 `**`，并限制一个模板最多出现 256 个 `~`/`+`。
   - 过滤器和字符串方法改为白名单。会放大值的内置函数仍可使用，但参数有上限：
     - `center`/`ljust`/`rjust`/`zfill` 的宽度不超过 `MaxBytes`。
     - `indent` 的宽度不超过 16，并预先估算结果大小。
     - `batch`/`slice` 的数量不超过 1024。
     - `format` 不接受四位以上的宽度，也不接受 `*` 或嵌套宽度。
     - `replace` 按出现次数和 `count` 预先估算结果大小。
     - `tojson` 的缩进最多 8。
   - `wordwrap`、`expandtabs`、`format_map`、`lipsum` 等不再提供。
   - 每个 `set` 执行后检查目标变量（含 namespace、列表和字典里的字符串）的总大小，超过 `MaxBytes` 就终止渲染。这样 `{% set ns.s = ns.s ~ ns.s %}` 这类在循环中倍增的写法最多只会多走一步。普通变量在 for 循环内赋值只在本次迭代有效，不会累积。
   - `range` 换成按次渲染计数的有界实现，每次渲染最多 16384 项，并返回切片（实测 gonja 每轮迭代约分配 1.8 KiB，262144 项可达数百 MiB）。
   - 只保留 `cycler`、`dict`、`joiner`、`namespace` 四个全局函数。
   - `macro` 可用（GLM-OCR 等模板用它渲染消息内容），但所有宏调用共享 64 层深度预算；递归宏产生渲染错误而不是栈溢出。计数器若被同名 `set`/宏参数/宏名覆盖为非计数器，渲染直接报错而不是新建计数器。模板开头的字面量哨兵（如 `[gMASK]<sop>`）原样保留。
   - 词法层拒绝块形式 `{% set x %}…{% endset %}` 与 `{% filter %}`：gonja 先把 body 收进无界缓冲，节点预算和输出上限都来不及生效。

   回归种子：`internal/template/testdata/fuzz/FuzzCompile/2f480fd373a96e9d`。单元测试 `TestSandboxBoundsAmplifiers` 覆盖上述各种放大写法，`TestSentinelPrefixAndMacro` 与 `TestMacroRecursionBounded` 覆盖带哨兵前缀的宏与递归上限。
2. **gonja 词法器死循环**：标签里出现非法 UTF-8（最小化输入 `{%\xdb1.`）时，词法器永远不返回。`compile` 现在先拒绝非 UTF-8 模板。回归种子：`FuzzCompile/af4bc99e56301b72`。
3. **落盘 KV 读取没有上限**：恢复时 `os.ReadFile` 会读入整个文件，被替换成大文件后能一次占用任意内存。现在只读期望长度加 1 字节，长度不符直接判为校验失败。
4. **服务配置没有大小上限**：`readConfig` 现在最多读 1 MiB。
5. **模型元数据读取没有上限**：`mlx/graph` 的 `manifest.json` 与 `config.json`、safetensors 头、`mlx/plan` 的 config 与 tokenizer 文件、模型目录清单、bench 套件和 llama.cpp 库收据都改走共享的 `limitread`。同时给图、层、参数、文件、匹配、张量、词表条目数设上限，并修复清单里 `"graphs":{"g":null}` 会让 `Load` 解引用空指针的问题。回归种子：`FuzzManifest/a63f4ec1b7be21d0`。
6. **分词器资产放大**：added-token trie 每字节一个 Go map（1.4 MiB JSON 约 232 MiB live）；`markAdded` 按 id 精确扩容 O(N²)；`match` 对长 token O(N·L)；嵌套 normalizer/pre-tokenizer 节点每层重新反序列化剩余子树；GGUF 声明数组长度先分配；sibling 配置整文件读取；tiktoken 整文件 `Split`。现为紧凑有序切片 trie（token ≤256 字节、节点 ≤2^21）、几何扩容、有界匹配、JSON 深度 64、按剩余字节校验数组、`limitread`、逐行扫描，并新增 `tokenizer.FuzzLoadBytes`。回归测试在 `tokenizer/bounds_test.go`、`tokenizer/tokenizer_test.go`、`tokenizer/model_file_test.go`。
7. **评测 YAML 别名与 JSON 提取**：重复别名把 64 KiB 标量展开成数百 MB/GB JSON（现限转换输出 4 MiB）；畸形重复开括号让提取 O(n²) 重扫剩余后缀（现限制总扫描量并把畸形字段前瞻限 1 KiB）。测试在 `internal/eval/schema_yaml_test.go` 与 `internal/eval/check_test.go`。

## 取舍与剩余风险

- 用 `*` 做字符串重复或数值乘法的模板会被拒绝。常见聊天模板不用乘法，已知格式在编译 Jinja 之前就由 GoInfer 检测接管。确实需要乘法的模型可以改用 llama.cpp 内置模板（`-llama-template`）或 raw 模式。
- gonja 的求值器无法挂钩，因此单个表达式仍能拼出最多 257 份不超过 `MaxBytes` 的值，`list.append` 和对很多条消息的嵌套循环也只受渲染输出和 range 预算间接约束。这种病态模板仍可能占用较多内存或 CPU，但已不能从几个字节放大到耗尽内存。模板来自运维选择的文件，严格模式（`-pinned-only`）只接受内置摘要。彻底解决需要给求值器加步数和大小预算，这超出本次范围。
- GGUF 头由自持 [gguf](../gguf/doc.go) 包解析（取代 aikit `gguf`，2026-12-27）；`FuzzParse` 首次运行 45 秒约 1080 万次执行无失败。分词器的 GGUF 加载也经 `gguf.Read`，仓库内只剩这一个 GGUF 解析器。

## 运行方法

Go 一次只能对一个包里的一个目标做模糊测试：

```sh
go test ./gguf -run '^$' -fuzz '^FuzzParse$' -fuzztime 3m
go test ./internal/model -run '^$' -fuzz '^FuzzParseHeader$' -fuzztime 3m
go test ./internal/template -run '^$' -fuzz '^FuzzCompile$' -fuzztime 3m
go test ./internal/generation -run '^$' -fuzz '^FuzzToolOutput$' -fuzztime 3m
go test ./internal/server -run '^$' -fuzz '^FuzzChatCompletions$' -fuzztime 3m
go test ./cmd/tingly-infer -run '^$' -fuzz '^FuzzReadConfig$' -fuzztime 3m
go test ./mlx/graph -run '^$' -fuzz '^FuzzManifest$' -fuzztime 3m
go test ./internal/cache -run '^$' -fuzz '^FuzzOffloadFile$' -fuzztime 3m
```

发现失败时，Go 会把输入写入该包的 `testdata/fuzz/FuzzXxx/`。修复后把这个文件一并提交，作为回归种子。生成的语料缓存保存在 `GOCACHE/fuzz`，不提交。
