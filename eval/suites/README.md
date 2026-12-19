# Eval suites: multimodal and feature coverage

This directory holds the declarative eval suites. Each YAML file follows the
`tingly-infer/eval-baseline-v1` suite format (schema version `1`) and every
case is deterministic: text, thinking, LoRA, vision and audio cases run
greedily with `temperature: 0` and `seed: 42`; image cases pass an explicit
`seed`; embedding cases are deterministic. Committed reference results live in
[`eval/baselines`](../baselines) with versioned names
`<suite>.<model>.<engine>-<version>.json` so different engine builds coexist.

| Suite | Model (catalog) | Env overrides | Extra assets | Cases | CPU runtime (approx) |
| --- | --- | --- | --- | ---: | --- |
| [thinking.yaml](thinking.yaml) | `qwen3-0.6b` Q8_0 | `TINGLY_QWEN3` | none | 20 | ~20 s |
| [embed.yaml](embed.yaml) | `bge-small` Q8_0 | `TINGLY_EMBED` | none | 9 | ~1 s |
| [lora.yaml](lora.yaml) | `qwen2.5-0.5b` Q8_0 + `astro` LoRA | `TINGLY_QWEN`, `TINGLY_LORA` | pinned LoRA GGUF | 18 | ~20 s |
| [vision.yaml](vision.yaml) | `smolvlm-256m` Q8_0 | `TINGLY_VLM`, `TINGLY_MMPROJ` | 4 PNGs in `eval/fixtures/` | 16 | ~35 s |
| [audio.yaml](audio.yaml) | `lfm2-audio` Q8_0 | `TINGLY_AUDIO`, `TINGLY_AUDIO_MMPROJ` | committed WAV in `benchmark/media/` | 13 | ~30 s |
| [image.yaml](image.yaml) | `sd-turbo` Q8_0 | `TINGLY_SD_MODEL` | none (hashes only, no stored PNGs) | 8 | ~90 s |

The timings above were measured on the host configuration recorded below
(16 threads are used by the runtime, load time excluded from per-request
estimates but included in the totals). The full set takes roughly three
minutes on CPU.

## Assets and environment

Model names resolve through [`catalog/models.yaml`](../../catalog/models.yaml)
in this order: the suite's `env` override when set, an installed copy under
`${TINGLY_INFER_DIR:-~/.tingly-infer}/models/<name>/`, then the offline local
Hugging Face cache. `tingly-infer setup --model <name> --dir <dir>` installs a
catalog entry; alternatively export the `env` variables to local files.

```sh
export TINGLY_QWEN3=/models/Qwen3-0.6B-Q8_0.gguf
export TINGLY_EMBED=/models/bge-small-en-v1.5-q8_0.gguf
export TINGLY_QWEN=/models/qwen2.5-0.5b-instruct-q8_0.gguf
export TINGLY_LORA=/models/qwen2.5-0.5b-instruct-astrotrust-lora-f32.gguf
export TINGLY_VLM=/models/SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_MMPROJ=/models/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_AUDIO=/models/LFM2-Audio-1.5B-Q8_0.gguf
export TINGLY_AUDIO_MMPROJ=/models/mmproj-LFM2-Audio-1.5B-Q8_0.gguf
export TINGLY_SD_MODEL=/models/sd_turbo-f16-q8_0.gguf

export LLAMA_LIB=$PWD/lib/b13368/linux-amd64-cpu
export SDCPP_LIB=$PWD/lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu
```

Pinned files and digests:

- `qwen3-0.6b`: `Qwen3-0.6B-Q8_0.gguf`, SHA-256 `9465e63a…bb031` (GoInfer CPU,
  no native library required).
- `bge-small`: `bge-small-en-v1.5-q8_0.gguf`, SHA-256 `ec38e8da…f514`.
- `lora`: base `qwen2.5-0.5b-instruct-q8_0.gguf` (`ca59ca7f…844e`) with
  AstroTrust LoRA GGUF `f3a2f7bf…2c50` (r=8, alpha=16).
- `smolvlm-256m`: weights `2a31195d…5e65` + projector `7e943f7c…e0dd`.
- `lfm2-audio`: weights `adbe4997…e214` + projector `e6f0d0c7…af65f`.
- `sd-turbo`: `sd_turbo-f16-q8_0.gguf`, SHA-256 `d50be765…1580`.

The runtime libraries are installed by `go run ./script/llama linux-amd64-cpu`
(llama.cpp `b13368`) and `go run ./script/sdcpp linux-amd64-cpu` (sd.cpp
`master-1247-bb5af6a`). Embedding, LoRA, vision and audio need the llama.cpp
library (`--backend llama --library "$LLAMA_LIB"`); image generation needs the
sd.cpp directory as `--library "$SDCPP_LIB"`. Thinking runs on the GoInfer CPU
backend with no library.

## Running and comparing

Build the CLI, then run a suite by name and compare with its committed
baseline in [`eval/baselines`](../baselines):

```sh
go build -o .local/tingly-infer ./cmd/tingly-infer

# thinking (GoInfer CPU)
.local/tingly-infer eval --suite thinking --model qwen3-0.6b --compare

# embedding
.local/tingly-infer eval --suite embed --model bge-small \
  --backend llama --library "$LLAMA_LIB" --compare

# LoRA (needs the llama backend)
.local/tingly-infer eval --suite lora --model qwen2.5-0.5b \
  --backend llama --library "$LLAMA_LIB" --compare

# vision / audio (projector models switch to the llama backend)
.local/tingly-infer eval --suite vision --model smolvlm-256m \
  --backend llama --library "$LLAMA_LIB" --compare
.local/tingly-infer eval --suite audio --model lfm2-audio \
  --backend llama --library "$LLAMA_LIB" --compare

# image generation
.local/tingly-infer eval --suite image --model sd-turbo \
  --library "$SDCPP_LIB" --timeout 2m --compare
```

Add `--verbose` to print every case and check, `--json report.json` to keep a
machine-readable report, or `--record-baseline <dir>` to record the versioned
baseline `<suite>.<model>.<engine>-<version>.json` (an explicit `.json` path
writes that exact file). A single suite name reads
`eval/suites/<name>.yaml`; `--suite all` loads every YAML in the directory.
When a model, projector or adapter is missing the CLI exits with status 3
(model unavailable) instead of failing checks; a missing native library
directory or file is also reported with status 3.

## Recorded configuration and baselines

The baselines in [`eval/baselines`](../baselines) use versioned filenames
(`<suite>.<model>.<engine>-<version>.json`) so an engine upgrade keeps the old
result. They were recorded on 2026-12-17 and 2026-12-18 on Linux x86_64, Intel
Xeon E5-2698 v4, 80 logical cores, no GPU, with:

- in-process mode, context 2048, default temperature 0,
  default seed 42, default max_tokens 64, count 1;
- `qwen2.5-0.5b` (text/json/tools/smoke) and `qwen3-0.6b` (thinking) on the
  GoInfer CPU engine (`goinfer-cpu-v0.27.0`, `backend: cpu`,
  `compute_quant: auto`);
- llama.cpp for embedding, LoRA, vision and audio: the original baselines use
  `b13171` (files named `llama-b13171`, recorded with the matching older
  binding and `lib/b13171/linux-amd64-cpu`; the current binding rejects that
  library version); embedding was also recorded with `b13368`
  (`lib/b13368/linux-amd64-cpu`, `embed.bge-small.llama-b13368.json`, 0 output
  changes) so both versions are retained side by side;
- stable-diffusion.cpp `master-1247-bb5af6a`
  (`lib/sdcpp/master-1247-bb5af6a/linux-amd64-cpu`, files named
  `sdcpp-master-1247-bb5af6a`) for image; the image fingerprint records the
  engine and weights SHA-256 and only image-relevant config fields (`mode`,
  `engine`, `count`, `default_seed`), while the sd.cpp library path/version is
  passed via `--library`.

Each baseline JSON embeds the suite summary, per-case outputs/checks, and a
fingerprint (model, projector and adapter SHA-256, quantization, runtime
version, engine, `engine_version`, config, hardware, OS, date).

When an engine version changes, record the new baseline into the directory; the
versioned filename creates a new file instead of overwriting the old one:

```sh
# keep embed.bge-small.llama-b13171.json and add llama-b13368 next to it
.local/tingly-infer eval --suite embed --model bge-small \
  --backend llama --library lib/b13368/linux-amd64-cpu \
  --record-baseline eval/baselines
```

Default `--compare` resolves the exact `<engine>-<version>` baseline first;
when that is missing it uses the most recently recorded versioned baseline for
the same suite and model (preferring the same engine) and prints a `note:`
line with both versions, with fingerprint warnings for the mismatch. Compare
old and new engine versions directly with `eval-report` (the quality table has
an engine version column):

```sh
.local/tingly-infer eval-report \
  --files 'eval/baselines/embed.bge-small.*.json' \
  --label before=eval/baselines/embed.bge-small.llama-b13171.json \
  --label after=eval/baselines/embed.bge-small.llama-b13368.json
```

`--compare` reports fingerprint warnings and treats pass-count or hard-check
regressions as failures. Output changes are listed for review. Re-recording a
baseline is expected when the model, suite or hardware configuration changes,
or when recording a new engine version; do not overwrite another engine
version's file.

## Fixture format

Media cases use an ordered content-block list in a `user` message:

```yaml
messages:
  - role: user
    content:
      - type: image          # or: audio
        path: eval/fixtures/red-128.png   # repo-root-relative, must stay inside the repo
      - type: text
        text: "What color is this square? Answer with one word."
```

`path` is resolved relative to the repository root at run time (not to the
suite file), must not start with `/`, and must not contain `.` or `..`
segments. Images are base64-encoded with `image/png` (or `image/jpeg`,
`image/gif`) and audio must be `.wav` (`audio/wav`) or `.mp3` (`audio/mpeg`);
the runtime 8 MiB media limit applies. The framework reads the file on each run, so fixtures stay
small in git.

Fixtures in `eval/fixtures/` are 128x128 8-bit RGB solid-colour PNGs:
`red-128.png` (220,30,30), `blue-128.png` (30,60,220), `green-128.png`
(30,180,50), `yellow-128.png` (240,220,30). The committed
`benchmark/media/parity.png` is only 32x32 and SmolVLM mislabels it as blue;
the 128x128 versions match the size the vision live test uses and classify
correctly. The audio suite reuses
[`benchmark/media/audio-quick-brown-fox.wav`](../../benchmark/media/audio-quick-brown-fox.wav)
(94,958 bytes, 16 kHz mono PCM16, the sentence "the quick brown fox jumps
over the lazy dog") by path rather than copying it. The total fixture payload
under `eval/fixtures/` is under 1.5 KiB.

## Known limits and missing check types

- **Embedding similarity/ranking:** suite version 1 exposes raw embedding
  vectors as an observation JSON (`count`, `dimension`, `vectors`) and has no
  cosine/ranking check type. `embed.yaml` therefore pins vector coordinates
  with `numeric` checks, checks shape with `json_schema`/`numeric`, and
  records the semantic text pairs in the baseline; a future `similarity` (or
  `ranking`) check over query/document indices would assert the ordering
  directly.
- **Thinking structure:** the runner's chat result exposes the visible answer
  text, finish reason and token counts, not the hidden thinking block. This
  suite asserts thinking on/off and budget effects through exact visible
  answers plus completion-token bounds (`min_tokens`/`max_tokens`); a
  block-structure check would let suites assert reasoning content directly.
  `thinking_budget` is supported on the in-process engine only; the HTTP
  engine rejects it because the OpenAI-compatible route has no budget field.
- **Image prompt metadata:** the image observation is
  `{count, width, height, png_sha256}`; there is no prompt or negative-prompt
  field to match with `contains`. Prompt behaviour is therefore pinned through
  the recorded `png_sha256` values (and `seed_hash` on two cases). Image cases
  expose only `seed` plus `prompt`, `negative_prompt`, `width`, `height`,
  `steps` and `count`; runtime image defaults (CFG 7, default sampler, 512x512,
  20 steps) apply to omitted fields, and the suite sets 256x256 and 1 step
  explicitly. Measurements were taken on CPU; GPU backends may produce
  different pixel bytes.
- **Vision language:** SmolVLM-256M is reliable on English prompts; a Chinese
  colour prompt was inconsistent (yellow returned `安全。`), so the vision
  suite stays English. The audio model is also English-first, with one Chinese
  transcription prompt included as a language probe.
