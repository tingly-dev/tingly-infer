# End-to-end smoke matrix

One cheap run across the features that otherwise only have per-feature tests:
chat (streaming and not), constrained tool calls, thinking budgets, two
replicas with prefix-cache routing, batch, LoRA, KV q8_0, embeddings, vision,
audio, image generation, img2img, `/metrics`, `/debug/requests`, the CLI
serve/drain lifecycle and `validate`/`pull --dry-run`.

```sh
task e2e                      # all steps
task e2e -- --list            # names, groups and descriptions
task e2e -- --only chat,vision
```

Every step is self-contained and individually selectable. A step whose
weights, projector or native library is missing is skipped with the missing
path in its reason, so the matrix also runs on a host without llama.cpp or
sd.cpp.

## Model roles

`e2e.yaml` names each role, the environment variable that overrides it, and a
default path relative to the repository root (usually `.local/`). Typical
overrides:

```sh
export TINGLY_QWEN=/models/qwen2.5-0.5b-instruct-q8_0.gguf
export TINGLY_QWEN3=/models/qwen3-0.6b-q8_0.gguf
export TINGLY_SMOLLM=/models/SmolLM2-135M-Instruct-Q8_0.gguf
export TINGLY_LORA=/models/qwen2.5-0.5b-lora.gguf
export TINGLY_EMBED=/models/bge-small-en-v1.5-q8_0.gguf
export TINGLY_VLM=/models/SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_MMPROJ=/models/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_AUDIO=/models/LFM2-Audio-1.5B-Q8_0.gguf
export TINGLY_AUDIO_MMPROJ=/models/mmproj-LFM2-Audio-1.5B-Q8_0.gguf
export TINGLY_SD_MODEL=/models/sd_turbo-f16-q8_0.gguf
export YZMA_LIB=$PWD/lib/b13865/linux-amd64-cpu        # task llama:fetch
export TINGLY_SD_LIB=$PWD/lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu
```

`--root DIR` resolves relative defaults against another checkout, and
`--config FILE` selects a different matrix file. `--out DIR` keeps the two
generated PNGs; otherwise they land in a temporary directory that the run
removes.

There is no pure-Go engine: every text step (chat, streaming, tools, thinking,
replicas, batch, `/metrics`, `/debug/requests`, serve, drain) needs
`YZMA_LIB` and is skipped without it; validate and pull need no library. LoRA,
KV q8_0, embeddings, vision and audio need it as well; the image steps need `TINGLY_SD_LIB` and `TINGLY_SD_MODEL`.
