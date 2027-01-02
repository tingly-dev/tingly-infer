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
| [ocr.yaml](ocr.yaml) | `glm-ocr` Q8_0 + Q8_0 projector | `TINGLY_VL`, `TINGLY_VL_MMPROJ` | 3 PNGs in `eval/fixtures/` | 8 | ~1 min (CPU); Qwen3-VL-2B / Qwen2.5-VL-3B alternatives |
| [audio.yaml](audio.yaml) | `lfm2-audio` Q8_0 | `TINGLY_AUDIO`, `TINGLY_AUDIO_MMPROJ` | committed WAV in `benchmark/media/` | 13 | ~30 s |
| [image.yaml](image.yaml) | `sd-turbo` Q8_0 | `TINGLY_SD_MODEL` | none (hashes only, no stored PNGs) | 8 | ~90 s |

The timings above were measured on the host configuration recorded below
(16 threads are used by the runtime, load time excluded from per-request
estimates but included in the totals). The full set takes roughly six minutes
on CPU; the OCR suite alone is about one minute on GLM-OCR, one minute on
Qwen3-VL-2B and two and a half minutes on the Qwen2.5-VL-3B alternative.

## Assets and environment

Model names resolve through [`catalog/models.yaml`](../../catalog/models.yaml)
and the suite hints (`models.catalog` / `models.env`):

1. the suite's `env` override when set to an existing file;
2. an installed copy under `${TINGLY_INFER_DIR:-~/.tingly-infer}/models/<name>/`;
3. the local Hugging Face cache (offline);
4. when pulling is enabled (the default for `task eval`), the pinned catalog
   entries (both weights and projector) are fetched into the install root
   through `hfcache`/`modelfetch`, honoring `HF_ENDPOINT` and `HF_HUB_CACHE`.

`OFFLINE=1`, `HF_HUB_OFFLINE=1` or `PULL=0` disables all downloads. Runtime
libraries are auto-detected in `lib/` (llama.cpp `lib/<tag>/<goos>-<goarch>-
<profile>`, sd.cpp `lib/sdcpp/<version>/<target>`) and auto-installed from the
pinned archives when missing, unless offline or pulling is disabled. Explicit
environment overrides still work for custom locations:

```sh
export TINGLY_QWEN3=/models/Qwen3-0.6B-Q8_0.gguf
export TINGLY_EMBED=/models/bge-small-en-v1.5-q8_0.gguf
export TINGLY_QWEN=/models/qwen2.5-0.5b-instruct-q8_0.gguf
export TINGLY_LORA=/models/qwen2.5-0.5b-instruct-astrotrust-lora-f32.gguf
export TINGLY_VLM=/models/SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_MMPROJ=/models/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf
export TINGLY_VL=/models/GLM-OCR-Q8_0.gguf
export TINGLY_VL_MMPROJ=/models/mmproj-GLM-OCR-Q8_0.gguf
export TINGLY_AUDIO=/models/LFM2-Audio-1.5B-Q8_0.gguf
export TINGLY_AUDIO_MMPROJ=/models/mmproj-LFM2-Audio-1.5B-Q8_0.gguf
export TINGLY_SD_MODEL=/models/sd_turbo-f16-q8_0.gguf
```

The runtime libraries are installed automatically by `task eval` (pinned
llama.cpp `b13865` via `llama:fetch`, sd.cpp `master-1247-bb5af6a` via
`sdcpp:fetch`). Manual overrides: `LIB=<dir>` or `LLAMA_LIB` / `SDCPP_LIB`.
Embedding, LoRA, vision and audio use the llama.cpp library (`llama`
engine); image generation uses the sd.cpp library (`sdcpp` engine). Text,
JSON, tools, smoke and thinking suites also use llama.cpp; there is no
pure-Go engine.

Pinned files and digests:

- `qwen3-0.6b`: `Qwen3-0.6B-Q8_0.gguf`, SHA-256 `9465e63a…bb031` (llama.cpp).
- `bge-small`: `bge-small-en-v1.5-q8_0.gguf`, SHA-256 `ec38e8da…f514`.
- `lora`: base `qwen2.5-0.5b-instruct-q8_0.gguf` (`ca59ca7f…844e`) with
  AstroTrust LoRA GGUF `f3a2f7bf…2c50` (r=8, alpha=16).
- `smolvlm-256m`: weights `2a31195d…5e65` + projector `7e943f7c…e0dd`.
- `glm-ocr`: weights `45bc244a…50b1` + projector `9c4b58e3…141f`.
- `qwen3-vl-2b`: weights `b7802e29…3c39` + projector `69066c8f…9e7b`.
- `qwen2.5-vl-3b`: weights `d02fe9b6…6c12` + projector `980c9b2f…b904`.
- `lfm2-audio`: weights `adbe4997…e214` + projector `e6f0d0c7…af65f`.
- `sd-turbo`: `sd_turbo-f16-q8_0.gguf`, SHA-256 `d50be765…1580`.

The runtime libraries can also be prepared explicitly with `task llama:fetch
TARGET=linux:cpu` (llama.cpp `b13865`) and `task sdcpp:fetch
TARGET=linux:cpu` (sd.cpp `master-1247-bb5af6a`); `task eval` finds them in
`lib/` automatically. On raw invocations, `--library`/`LIB` selects an
explicit llama.cpp directory or sd.cpp directory/file. Embedding, LoRA,
vision and audio use the llama engine; image generation uses the sdcpp
engine; the text, JSON, tools, smoke and thinking suites use llama.cpp too.

## Running and comparing

`task eval` is the single entry point: with no arguments it runs all suites
applicable on this host using each suite's catalog model and engine, prepares
missing pinned assets when allowed, and skips unavailable suites with reasons.
Use `ENGINE=`, `SUITE=`, `MODEL=`, `OFFLINE=1`, `PULL=0` or `DRY_RUN=1` to
narrow or inspect the plan:

```sh
# Everything applicable on this host (auto engine/model/library), one command
task eval

# Focused variants
task eval SUITE=smoke
task eval SUITE=thinking
task eval SUITE=embed
task eval SUITE=vision,audio
task eval SUITE=ocr
task eval SUITE=image
task eval ENGINE=llama          # llama.cpp for non-image suites of this host
task eval ENGINE=llama PROFILE=cpu  # llama.cpp CPU build
task eval ENGINE=sdcpp          # stable-diffusion.cpp image suite
task eval DRY_RUN=1             # show the resolved model/engine/library plan
```

Compare with the committed baselines by adding `COMPARE=1` (and `MODEL=` if
you want a specific catalog model), or call the raw CLI for flags:

```sh
task eval SUITE=thinking COMPARE=1
task eval -- --suite vision --model smolvlm-256m --compare
.local/tingly-infer eval --suite image --model sd-turbo --compare --timeout 2m
```

Add `--verbose` (or `task eval -- --verbose`) to print every case and check,
`--json report.json` to keep a machine-readable report, or `--record-baseline
<dir>` to record the versioned baseline
`<suite>.<model>.<engine>-<version>.json` (an explicit `.json` path writes
that exact file). A single suite name reads `eval/suites/<name>.yaml`;
`--suite all` loads every YAML in the directory. When a model, projector or
adapter is missing the CLI exits with status 3 (model unavailable) instead of
failing checks; a missing native library directory or file is reported with
status 3, and auto-resolved suites that cannot run are skipped with reasons.

## Recorded configuration and baselines

The baselines in [`eval/baselines`](../baselines) use versioned filenames
(`<suite>.<model>.<engine>-<version>.json`) so an engine upgrade keeps the old
result. They were recorded on 2026-12-17, 2026-12-18, 2026-12-21, 2026-12-28 and 2027-01-02 on Linux
x86_64, Intel Xeon E5-2698 v4, 80 logical cores, no GPU, with:

- in-process mode, context 2048, default temperature 0,
  default seed 42, default max_tokens 64, count 1;
- text/json/tools/smoke (`qwen2.5-0.5b`) and thinking (`qwen3-0.6b`) were
  originally recorded on the removed GoInfer CPU engine and were re-recorded on
  llama.cpp `b13368` (`lib/b13368/linux-amd64-cpu`, files named
  `llama-b13368`) on 2026-12-28. Compared with the GoInfer results, the prompt
  token counts are identical and pass counts match except for three thinking
  cases that pinned GoInfer's greedy phrasing (`off-add-zh`,
  `off-stop-sequence`, `on-budget-48-add-zh`). Those were retuned to check
  behaviour, with the reasons in `thinking.yaml`. On 2026-12-29 text, json
  and thinking were re-recorded on the same host after near-tie cases were
  rewritten as echo-style cases with tolerant checks (`../README.md`,
  "Deterministic cases"): text 20/20, json 12/12, thinking 20/20. The GoInfer baselines
  (`*.goinfer-cpu-v0.27.0.json`) remain in git history at the parent of
  commit `072833c` (#211) for that comparison;
- llama.cpp for embedding, LoRA, vision, OCR and audio: the original baselines use
  `b13171` (files named `llama-b13171`, recorded with the matching older
  binding and `lib/b13171/linux-amd64-cpu`; the current binding rejects that
  library version); embedding and OCR were also recorded with `b13368`
  (`lib/b13368/linux-amd64-cpu`, `embed.bge-small.llama-b13368.json` with 0
  output changes, plus `ocr.glm-ocr.llama-b13368.json`,
  `ocr.qwen3-vl-2b.llama-b13368.json` and the retained
  `ocr.qwen2.5-vl-3b.llama-b13368.json`) so both versions are retained side by
  side;
- llama.cpp `b13865` (`lib/b13865/linux-amd64-cpu`, files named `llama-b13865`)
  on 2027-01-02: all llama suites were re-recorded (`smoke`, `text`, `json`,
  `tools`, `thinking`, `embed`, `lora`, `vision`, `audio`, `ocr` GLM-OCR and
  `ocr` Qwen3-VL-2B) with 0 case-output changes; Qwen2.5-VL-3B was not in the
  local cache and keeps `llama-b13368`;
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
# keep embed.bge-small.llama-b13171.json and add the current llama version next to it
task eval:record -- --suite embed --model bge-small
# raw CLI equivalent with an explicit engine/library
tingly-infer eval --suite embed --model bge-small \
  --engine llama --library lib/b13865/linux-amd64-cpu \
  --record-baseline eval/baselines
```

Default `--compare` resolves the exact `<engine>-<version>` baseline first;
when that is missing it uses the most recently recorded versioned baseline for
the same suite and model (preferring the same engine) and prints a `note:`
line with both versions, with fingerprint warnings for the mismatch. Compare
old and new engine versions directly with `eval-report` (the quality table has
an engine version column):

```sh
task eval:report -- \
  --files 'eval/baselines/embed.bge-small.*.json' \
  --label before=eval/baselines/embed.bge-small.llama-b13171.json \
  --label after=eval/baselines/embed.bge-small.llama-b13865.json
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

Fixtures in `eval/fixtures/` include four 128x128 8-bit RGB solid-colour PNGs
for the vision suite: `red-128.png` (220,30,30), `blue-128.png` (30,60,220),
`green-128.png` (30,180,50), `yellow-128.png` (240,220,30). The committed
`benchmark/media/parity.png` is only 32x32 and SmolVLM mislabels it as blue;
the 128x128 versions match the size the vision live test uses and classify
correctly. The OCR suite adds three 640x360 black-on-white text images
(`ocr-invoice-en.png`, `ocr-receipt-zh.png`, `ocr-table.png`) generated by
[`script/ocr/gen-fixtures.py`](../../script/ocr/gen-fixtures.py), which records
the fonts and Pillow version used; the ground truth is the text drawn into
each file. The audio suite reuses
[`benchmark/media/audio-quick-brown-fox.wav`](../../benchmark/media/audio-quick-brown-fox.wav)
(94,958 bytes, 16 kHz mono PCM16, the sentence "the quick brown fox jumps
over the lazy dog") by path rather than copying it. The total fixture payload
under `eval/fixtures/` is about 54 KiB.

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
  `{count, width, height, pixel_sha256, pixel_stddev}`; there is no prompt or negative-prompt
  field to match with `contains`. Prompt behaviour is therefore pinned through
  the recorded `pixel_sha256` values (and `seed_hash` on two cases). The hash
  covers the decoded 8-bit NRGBA pixels and the size, not the PNG bytes: Go's
  PNG encoder output differs between Go releases (1.26 and 1.27 compress the
  same SD-Turbo images differently), and byte hashes broke the suite on the
  Go 1.26 downgrade. The pixels themselves differ across hosts (darwin/arm64
  and linux/amd64 sd.cpp CPU builds round differently), so the hash checks
  carry `host: linux-amd64-cpu`: elsewhere they are skipped (`seed_hash` still
  requires two runs to agree) and the size, count and non-blank checks
  (`pixel_stddev` between 30 and 120) gate each case. Image cases
  expose only `seed` plus `prompt`, `negative_prompt`, `width`, `height`,
  `steps` and `count`; runtime image defaults (CFG 7, default sampler, 512x512,
  20 steps) apply to omitted fields, and the suite sets 256x256 and 1 step
  explicitly. Measurements were taken on CPU; GPU backends may produce
  different pixel bytes.
- **Vision language:** SmolVLM-256M is reliable on English prompts; a Chinese
  colour prompt was inconsistent (yellow returned `安全。`), so the vision
  suite stays English. The audio model is also English-first, with one Chinese
  transcription prompt included as a language probe.
- **OCR quality:** GLM-OCR, Qwen3-VL-2B and Qwen2.5-VL-3B read clean,
  high-contrast text and simple tables well, and handle Chinese, but can
  reorder cells, normalize punctuation or hallucinate a plausible field on a
  blurry scan. The OCR suite therefore asserts identifiers and numbers
  (`contains`/`regex`) rather than byte-exact layout, and small 640x360
  fixtures bound CPU time. For production invoice or form extraction, compare
  against a dedicated OCR
  engine and proof-read low-confidence fields.
