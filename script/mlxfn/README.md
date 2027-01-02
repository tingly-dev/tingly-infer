# mlxfn：路径 A 验证（不随 Infer 发布）

验证“离线用 Python 导出 MLX 计算图，运行时由 Go 经 mlx-c 调用、不需要 Python”是否可行。结论与数据见 [.design/mlx.md 的“不依赖 Python 复用 MLX 模型图”](../../.design/mlx.md#不依赖-python-复用-mlx-模型图2026-12-15-验证)。

| 文件 | 作用 | 何时运行 |
|---|---|---|
| `export_step.py` | 用 mlx-lm 原样加载模型，生成 Python 参考 logits；导出 shapeless 版（预期失败）和按长度逐个 trace、KV 拼接增长的 `step_multi.mlxfn`（权重内嵌） | 离线转换 |
| `export_fixed.py` | 导出固定形状版 `step_fixed.mlxfn`：KV 为预分配缓冲区（`slice_update` 按数组 offset 写入并掩码），权重作为关键字输入、图文件不含权重 | 离线转换 |
| `probe_shapeless.py` | 逐个算子探测 shapeless 导出的限制 | 离线 |
| `main.go`（`-tags mlxspike`） | `CGO_ENABLED=0` 下用 purego 加载 libmlxc，导入 `.mlxfn` 与 safetensors 权重，Go 里做贪心采样，并与 Python 参考逐位比对；可选用 goinfer 分词器核对 token | 运行时 |
| `run.sh` | 串起以上步骤，支持 `--dry-run` | — |

```sh
# 一次性的 scratch 环境（不要装到系统里）
python3 -m venv $S/venv && $S/venv/bin/pip install "mlx[cpu]" mlx-lm   # macOS 用 mlx
# libmlxc：mlx-c 主干 3a68346 加 patches/mlx-c-0.33.0.patch 固定 MLX v0.33.0，须与 venv 中的 mlx 版本一致
cmake -S mlx-c -B build -DBUILD_SHARED_LIBS=ON -DMLX_C_BUILD_EXAMPLES=OFF \
  -DMLX_C_USE_SYSTEM_MLX=ON -DMLX_DIR=$SITE/mlx/share/cmake/MLX && cmake --build build
script/mlxfn/run.sh $S/venv <mlx 模型目录> $S/out build/libmlxc.so
```

限制：只覆盖使用标准 KV 缓存的架构（`ArrayKVCache`/`BufferKVCache` 外观实现了 mlx-lm 的缓存协议），batch 固定为 1，KV dtype 在 Go 侧写死为 float16，追踪长度与容量写死（`-chunk 64 -cap 256`）。这是验证代码，不是后端。
