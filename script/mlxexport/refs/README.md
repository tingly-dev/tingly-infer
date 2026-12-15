# oracle refs

One JSON reference per model, captured from Python mlx-lm with real weights
and a fixed prompt (`script/mlxexport/oracle.py`). The Go oracle test loads
these and checks an exported MLX graph against them:

```sh
script/mlxexport/oracle.sh <venv> <libmlxc> <work>   # regenerate refs + graphs, then test
CGO_ENABLED=0 go test -tags mlxspike ./script/mlxexport/runner -run TestOracle -v
```

Layout (format 1): prompt token ids, 16 positions (prefill plus 15 decode
steps), and per position either the full logits (vocab <= 1024) or the top-64
values and indices, base64 little-endian float32/uint32, plus the argmax and
greedy token. Each file is ~12 KB. Versions and the HF revision are recorded.

Regenerate after changing the prompt, step count, reduction, MLX, or mlx-lm:

```sh
$VENV/bin/python -I script/mlxexport/oracle.py --out script/mlxexport/refs \
  --steps 15 mlx-community/SmolLM2-135M-Instruct-8bit ...
```

The test skips when `MLX_LIB`, a graph store (`MLX_ORACLE_STORE`) or the model
weights are missing; references alone are not enough to run a graph.
