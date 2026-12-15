# mlxplan fixtures

Each family has a real `config.json` and a compact safetensors header index.

| family | source repository | revision |
|---|---|---|
| qwen2 | mlx-community/Qwen2.5-0.5B-Instruct-4bit | `e3c0e76e4e54c951f36d49e3042347b58382136e` |
| qwen3 | mlx-community/Qwen3-0.6B-4bit | `6c974b02334f2f5f68de4cb2796ee4fe80bfc712` |
| qwen3_moe | mlx-community/Qwen3-30B-A3B-4bit | `1f0afe76d38b4bc9ddb6949a0a5b88b26a2677e1` |
| llama | mlx-community/Llama-3.2-1B-Instruct-4bit | `25e549e5bb9b201031726870cec84fd9bef3d707` |
| mistral | mlx-community/Mistral-7B-Instruct-v0.3-4bit | `68b84bf6877ff51d722ec9f076527ab29243d567` |
| gemma3 | mlx-community/gemma-3-270m-it-4bit | `f98b97e19299de697028e00e1685e86c7a470c34` |

`configs/<family>.json` is the repository's `config.json` verbatim.
`headers/<family>.json` is `{"source": "<repo>@<revision>", "tensors":
{"<name>": {"dtype": "<mlx spelling>", "shape": [...]}}}`. It was built by
reading the 8-byte little-endian length and JSON header at the start of each
`model*.safetensors` shard (HTTP Range), without downloading tensor data, and
merging the shards. The dtypes are normalized to the MLX spelling used by
`internal/backend/mlxgraph` (`U32` to `uint32`, and so on).

`golden/<family>.json` is the stable plan dump. Regenerate it after an
intentional plan change with:

```sh
CGO_ENABLED=0 go test ./internal/backend/mlxplan -run TestRealConfigs -update
```
