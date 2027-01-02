# mlxrt：mlx-c 绑定的构建与测试参考值

`mlx`（公共包，位于仓库根部的 `mlx/`）是 MLX C API 的 purego 绑定，供 Go 侧从 `config.json` 与权重构建模型图。设计与算子取舍见 [.design/mlx.md 的“mlx-c 算子绑定”](../../.design/mlx.md#mlx-c-算子绑定mlxrt2026-12-15)。运行时不需要 Python；Python 只在这里生成测试参考值。

macOS arm64 的运行时库由 `task mlx:fetch` 安装到 `lib/mlx/0.33.0/darwin-arm64/`（`libmlx.dylib` 来自固定的 `mlx-metal` wheel，`libmlxc.dylib` 从固定 mlx-c 提交加 `patches/mlx-c-0.33.0.patch` 构建），细节见 [.design/mlx.md 的“运行时库供给”](../../.design/mlx.md#运行时库供给mlxfetch2026-12-15)。下面的手工流程仍用于其他平台与非 macOS 的测试环境。

| 文件 | 作用 |
|---|---|
| `build.sh` | 按固定提交加 `patches/mlx-c-0.33.0.patch` 构建 `libmlxc`，链接 venv 里 MLX 0.33.0 的预编译库 |
| `patches/` | mlx-c 上游尚未合并的 MLX 0.33.0 适配补丁（来自 mlx-c PR #150）；上游合并后删除 |
| `package.sh` | 在 Apple Silicon Mac 上构建并打包可发布的 `libmlxc` 归档（`script/mlx -package`） |
| `gen_testdata.py` | 用 Python MLX 0.33.0 生成 `mlx/testdata/ops.json`（转换期/CI） |

```sh
# macOS 推荐路径
task mlx:fetch
task mlx:check

# 手工 scratch 环境（Linux 或调试用）
uv venv $S/venv
uv pip install -p "$S/venv/bin/python" "mlx[cpu]==0.33.0"   # macOS: "mlx==0.33.0"
script/mlxrt/build.sh $S/venv $S/mlxrt

# 发布用：构建 libmlxc 归档并打印 SHA-256（macOS arm64）
script/mlxrt/package.sh dist
$S/venv/bin/python -I script/mlxrt/gen_testdata.py \
  --out mlx/testdata/ops.json

MLX_LIB=$S/mlxrt/libmlxc.so CGO_ENABLED=0 go test ./mlx
CGO_ENABLED=0 go test ./...        # 没有 MLX_LIB 时算子测试跳过
```

`ops.json` 记录生成它的 MLX 版本（`"mlx": "0.33.0"`），测试会核对运行时 `mlx_version` 前缀一致。升级 MLX 时要同时改 `MLXVersion`、`MlxCCommit`、`internal/mlxpack` 清单、`requirements*.in/lock` 与 `script/mlxexport/refs`，重新构建并重新生成参考值；`.mlxfn` 与算子融合行为都可能随版本变化。
