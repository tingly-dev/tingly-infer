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
greedy token. Each file is ~12 KB. Versions, the HF revision, the device the
reference was captured on and the logit tolerance are recorded. Capture the
reference on the same device the graphs are exported for (`--device cpu|gpu`).

Regenerate after changing the prompt, step count, reduction, device, MLX, or
mlx-lm:

```sh
$VENV/bin/python -I script/mlxexport/oracle.py --out script/mlxexport/refs \
  --steps 15 --device cpu mlx-community/SmolLM2-135M-Instruct-8bit ...
```

The test skips when `MLX_LIB`, a graph store (`MLX_ORACLE_STORE`) or the model
weights are missing; references alone are not enough to run a graph.

The same references drive the Go-built graph in `internal/backend/mlxgo`
(no exported graph and no Python at test time). Point `MLX_GO_MODELS` at the
HF cache root and run:

```sh
MLX_LIB=/path/libmlxc.so MLX_GO_MODELS=/path/hf-hub \
  CGO_ENABLED=0 go test ./internal/backend/mlxgo -run TestParity -v
```
