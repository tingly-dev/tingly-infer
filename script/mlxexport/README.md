# mlxexport：轻量导出 MLX 计算图（转换期工具，不随 Infer 发布）

把 mlx-lm 的前向一步导出成不含权重的 `.mlxfn`，供 Infer 运行时经 mlx-c（purego，无 CGO、无 Python）调用。权重直接用 mlx-community 仓库的 safetensors。设计与实测见 [.design/mlx.md 的“导出流水线”](../../.design/mlx.md#导出流水线2026-12-15)。

| 文件 | 作用 |
|---|---|
| `requirements.in` / `requirements.lock` | 固定版本与哈希：mlx 0.33.0、mlx-cpu（Linux）或 mlx-metal（macOS）、mlx-lm 0.32.2、numpy、tqdm。`--no-deps` 安装，不装 torch、transformers、huggingface_hub |
| `requirements-oracle.in` / `.lock` | oracle 环境：基础锁加上 tokenizers，同样按哈希锁定。只在生成参考文件时需要。锁是 universal 的：macOS 26/27 上 `uv pip install` 会选 `macosx_26_0`/`27_0` 轮子，而 `mlx:fetch` 固定的运行时是 `macosx_15_0`；参考文件仍以 CPU（`--device cpu`）采集，避免与运行时构建不一致 |
| `setup.sh` | 用 uv 按锁文件建环境；`--oracle` 选 oracle 锁 |
| `mlxexport.py` | 导出器：解析模型、算键、跳过已有、按容量分桶导出、写清单。支持批量（`--list`）、`--dry-run`、tqdm 进度 |
| `reference.py` | 测试用：mlx-lm 原生前向（真实权重、原生 KVCache）生成参考 logits |
| `oracle.py` | 测试用：按固定提示跑 mlx-lm 若干解码步，写紧凑的对齐参考文件（每模型一个 JSON，几十 KB）。HF 缓存优先，只下载小模型权重；支持批量、`--dry-run`、tqdm |
| `oracle-models.txt` | 默认的微型模型列表：llama / qwen2 / qwen3 各一个，均在 1 GB 以下 |
| `oracle.sh` | 串起 oracle：导出图 → 生成参考 → `go test -tags mlxspike`（先要求逐位一致，再用扰动过的位置偏移证明能报错） |
| `bench_buckets.py` | 测试用：逐分桶测导出耗时、文件大小，可选测解码一步耗时 |
| `runner/`（`-tags mlxspike`） | Go 端验证：经 [`mlx/graph`](../../mlx/graph) 匹配清单、校验摘要，直接加载模型自己的 safetensors，分块预填充加贪心解码，与参考逐位比对；`-oracle` 模式跑对齐检查，`-perturb` 故意引入错误 |
| `refs/` | 已提交的 oracle 参考文件（每个模型几十 KB），供 `go test -tags mlxspike` 直接使用 |
| `parity.sh` | 串起以上步骤，支持 `--dry-run` |

```sh
script/mlxexport/setup.sh $S/venv --oracle            # 约 3–15 s，基础锁 + tokenizers
$S/venv/bin/python -I script/mlxexport/mlxexport.py --out $STORE \
  --cap 4096 --cap 32768 --chunk 128 \
  mlx-community/Qwen2.5-0.5B-Instruct-4bit mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit
# 批量：--list repos.txt（每行一个，# 注释）；先看计划：--dry-run
```

**对齐 oracle**　参考文件由 mlx-lm 原生前向生成（真实权重），Go 端的图与它逐步比较。先看计划，再一条命令跑完默认的三个家族：

```sh
script/mlxexport/oracle.sh $S/venv libmlxc.so $S/oracle --dry-run
script/mlxexport/oracle.sh $S/venv libmlxc.so $S/oracle   # llama / qwen2 / qwen3
# 指定模型：... $S/oracle mlx-community/SmolLM2-135M-Instruct-8bit
# 单跑 Go 端（例如调试某个模型）：
$S/oracle/runner -lib libmlxc.so -store $S/oracle/store -model <模型目录> \
  -oracle $S/oracle/refs/<模型>.json [-perturb]
```

`oracle.py` 需要 `tokenizers` 才能把提示文本切成 id；最小 venv 里没有时，用 `--ids 1,2,3`（或先加装 `tokenizers`）。参考文件默认提交在 `refs/`，Go 测试在 `MLX_LIB`、模型权重和图存储存在时运行，否则跳过。参考与图必须在同一设备上跑：`oracle.py` 与 `oracle.sh` 的 `--device` 默认 `cpu`（Mac 上单独运行 `oracle.py` 时默认 GPU，除非指定 `--device cpu`）。

**模型来源**　参数可以是本地目录或 HF 仓库名。仓库名先查本地 HF 缓存（`HF_HUB_CACHE`、`HF_HOME/hub`、`~/.cache/huggingface/hub`）；缓存里没有时，只下载 `config.json`、分片索引和每个分片开头的 safetensors 头（HTTP Range，约 0.1 MB），**不下载权重**。`--source config` 只用 `config.json`，此时浮点 dtype 须用 `--dtype` 指定（mlx-community 的旧转换按 float16 保存，与 `torch_dtype` 不一致）。

**产物**　`$STORE/manifest.json` 与 `$STORE/graphs/<key>-cap<CAP>-c<L>.mlxfn`。每个文件含解码（L=1）和一个预填充块长两次追踪，输入为 `tokens[1,L]`、`offset[]`、`last[1]`、每层 K、V 缓冲区 `[1,H,CAP,D]`，权重作为关键字参数；输出为 logits `[1,V]` 和新的 K、V。

**Parity**（Linux CPU 需要按 [script/mlxfn](../mlxfn/README.md) 构建 libmlxc）：

```sh
script/mlxexport/parity.sh $S/venv libmlxc.so $S/parity <模型目录>... [--dry-run]
```

不用 loguru：工具链刻意只含 5 个包，错误经 tqdm 输出并以非零退出码报告。

限制：只支持标准 `KVCache` 的架构（滑动窗口、SSM 等缓存种类需要各自的外观），batch 固定为 1；`.mlxfn` 跨 MLX 版本不兼容，清单记录版本，Go 端不一致时拒绝。
