# mlxrt：mlx-c 算子绑定（不随 Infer 发布）

`internal/backend/mlxrt` 是 MLX C API 的 purego 绑定，供 Go 侧从 `config.json` 与权重构建模型图。设计与算子取舍见 [.design/mlx.md 的“mlx-c 算子绑定”](../../.design/mlx.md#mlx-c-算子绑定mlxrt2026-12-15)。运行时不需要 Python；Python 只在这里生成测试参考值。

| 文件 | 作用 |
|---|---|
| `build.sh` | 按固定提交构建 `libmlxc`，链接 venv 里 MLX 0.32.5 的预编译库 |
| `gen_testdata.py` | 用 Python MLX 0.32.5 生成 `internal/backend/mlxrt/testdata/ops.json`（转换期/CI） |

```sh
# 一次性 scratch 环境
uv venv $S/venv
uv pip install -p "$S/venv/bin/python" "mlx[cpu]==0.32.5"   # macOS: "mlx==0.32.5"

script/mlxrt/build.sh $S/venv $S/mlxrt
$S/venv/bin/python -I script/mlxrt/gen_testdata.py \
  --out internal/backend/mlxrt/testdata/ops.json

MLX_LIB=$S/mlxrt/libmlxc.so CGO_ENABLED=0 go test ./internal/backend/mlxrt
CGO_ENABLED=0 go test ./...        # 没有 MLX_LIB 时算子测试跳过
```

`ops.json` 记录生成它的 MLX 版本（`"mlx": "0.32.5"`），测试会核对运行时 `mlx_version` 前缀一致。升级 MLX 时要同时改 `MLXVersion`、`MlxCCommit`、重新构建并重新生成参考值；`.mlxfn` 与算子融合行为都可能随版本变化。
