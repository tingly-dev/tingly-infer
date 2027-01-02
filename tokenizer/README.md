# Tokenizer package and benchmark

The public root package [`tokenizer/`](doc.go) is the self-owned, pure-Go
tokenizer implementation (no CGO, no `internal/...` imports, standard library
plus `golang.org/x/text/unicode/norm`). It loads a vocabulary from a GGUF
checkpoint's embedded metadata, a Hugging Face `tokenizer.json`, or a
`tokenizer.model` (SentencePiece ModelProto or a GLM-4 tiktoken rank file),
supports byte-level BPE, SentencePiece byte-fallback BPE and greedy
user-defined-piece encoding, and exposes `Encode`,
`EncodeSegments`, `Decode`, `DecodePiece`, `TokenText`, `NewStream` and the
pre-tokenizer registry. The correctness design, reference corpus and
conformance results live in [`.design/models.md`](../.design/models.md#分词一致性)
and [`script/tokenizer/README.md`](../script/tokenizer/README.md).

## Family coverage and support matrix

`ours` is this package (`tokenizer.Version = "v1"`). The correctness design,
reference corpus and conformance results live in
[`.design/models.md`](../.design/models.md#分词一致性) and
[`script/tokenizer/README.md`](../script/tokenizer/README.md).

“Committed reference” means token ids and Hugging Face decoded text are pinned
in `internal/model/testdata/tokenizer`; “benchmark” means ids/text digests are
checked on `benchmark/tokenizer/corpus.json` and recorded in the committed
`eval/perf/*-tokenizer-v1-1t.json` baselines; “registry/parse only” means the
pipeline can be loaded or classified but has no committed correctness reference
yet. Large-model references are tokenizer-only: they are generated from pinned
Hugging Face `tokenizer.json`/`tokenizer.model` + `tokenizer_config.json` (no
GGUF, no weights) and checked by `TestTokenizerJSONConformance` straight from
those files. Every
reference checks both encode ids and our `Decode` of the reference ids.
`n/43` means all 32 text cases plus `n` rendered chat cases (the remaining chat
cases are recorded under `chat_declined` with the template's reason); `n/32`
means text cases only.

| Family / pipeline | GGUF `tokenizer.ggml.pre` | Committed reference(s) | Status |
|---|---|---|---|
| Qwen2 / Qwen2.5 / Qwen3 (cl100k, 1-digit cap, NFC) | `qwen2`, `qwen2.5`, `qwen`, `deepseek-r1-qwen` | Qwen2.5-0.5B 43/43 (GGUF), Qwen2.5-7B 43/43 (tokenizer-only; covers 14B/32B/72B and Qwen2.5-Coder-7B/32B `tokenizer.json`), Qwen3-0.6B 43/43 (GGUF), Qwen3-8B 43/43 (covers 4B/14B/32B/30B-A3B/235B-A22B) | encode + decode; benchmark 23/23 |
| Qwen3.5 (mark-aware cl100k `[\p{L}\p{M}]+`, 1-digit cap, NFC) | `qwen35`, `qwen4` | Qwen3.5-27B 43/43 (covers 9B/35B-A3B; 0.8B/2B/4B/122B-A10B share the `tokenizer.json` blob) | encode + decode including combining marks |
| Llama-3 / Llama-3.2 (cl100k, 3-digit cap, `ignore_merges`) | `llama-bpe`, `llama3`, `llama-v3`, `falcon3` | Llama-3.1-8B-Instruct 42/42 + 1 chat decline (covers Llama-3.3-70B; Llama-3.2-1B/3B `tokenizer.json` byte-identical); synthetic Llama-3 fixture 15/15 (JSON + GGUF) | encode + decode |
| SmolLM3 (llama-bpe shape, ByteLevel) | — | SmolLM3-3B 32/32 + 11 chat declines | encode + decode |
| Phi-4 (cl100k Split spelled `Removed` + `invert`) | — | Phi-4 38/38 (5 chat declines) | encode + decode; inverted-Removed Split accepted only because the alternation covers the whole string |
| SmolLM2 (GPT-2 original alternation, individual digits) | `smollm` | SmolLM2-135M 43/43 (GGUF); benchmark 23/23 | encode + decode |
| StarCoder2 (`Digits{individual_digits}` + GPT-2 ByteLevel) | `starcoder` | StarCoder2-3B 32/32 + 11 chat declines | encode + decode |
| Mellum2 (`Digits{individual_digits}` + GPT-2 ByteLevel) | `mellum2` | Mellum2.1-12B-Instruct 32/32 + 11 chat declines; real Q8_0 GGUF header validated | encode + decode; the registry was corrected from cl100k to the StarCoder group |
| OLMo (ByteLevel; tokenizer.json has NFC, mixed normalized added tokens) | `olmo` | OLMo-7B 32/32 + 11 chat declines | encode + decode; `normalized:true` long-space added tokens; the GGUF `olmo` preset follows llama.cpp and does not normalize |
| GPT-2 original / MPT / Phi-2 | `gpt-2`, `gpt2`, `default`, `mpt`, `phi-2` | none committed | registry/parse only |
| GPT-4o / o200k | `gpt-4o`, `inkling2` | none committed | registry/parse only |
| Tekken / Ozaki (o200k without attached contractions, one digit) | `tekken` | Mistral-Nemo-Instruct-2407 38/38 (5 chat declines) | encode + decode |
| Mistral-Small Tekken vocabulary with llama-bpe Split | — | Mistral-Small-3.1-24B 32/32 + 11 chat declines | encode + decode |
| DeepSeek-V2 (five Split stages + individual digits) | `deepseek-coder`, `deepseek-llm` (GGUF presets, both individual digits as of b13865) | DeepSeek-V2-Lite 38/38 (5 chat declines) | encode + decode |
| DeepSeek-V3 / R1 (digits, CJK, staged alternation with `(?!\S)`) | `deepseek-v3` | DeepSeek-V3 38/38, DeepSeek-R1 38/38 (5 chat declines each) | encode + decode; dedicated walker because Go `regexp` has no lookahead |
| Falcon (Punctuation, GPT-2, digit runs, 3-digit groups) | `falcon` | Falcon-7B 32/32 + 11 chat declines | encode + decode |
| SPM byte-fallback + Prepend ▁ (Llama-2, Phi-3) | SPM (`tokenizer.ggml.model=llama`) | Llama-2-7B 32/32 + 11 chat declines; Phi-3-mini-4k 43/43 | encode + decode; Llama-2's added tokens are `normalized:true` and matched in normalized text |
| ChatGLM3 (`tokenizer.model` SentencePiece BPE, dummy prefix) | — | ChatGLM3-6B 38/38 (5 chat declines) | `LoadSentencePiece`; identity normalizer, added tokens from the config |
| InternLM2.5 (`tokenizer.model` SentencePiece BPE) | — | InternLM2.5-7B-Chat 43/43 | `LoadSentencePiece`; no dummy prefix, no extra-whitespace removal |
| InternLM3 (`tokenizer.model`, all pieces USER_DEFINED) | — | InternLM3-8B-Instruct 43/43 | greedy longest match, matching SentencePiece's user-defined symbol behavior |
| GLM-4 (`tokenizer.model` tiktoken rank file) | — | GLM-4-9B-Chat 38/38 (5 chat declines) | `LoadTiktoken`; cl100k Split + byte-level BPE by rank, added specials from the config |
| SPM Metaspace (`replace ▁`, `prepend first`) | SPM | Mistral-7B-Instruct-v0.2 32/32 + 11 chat declines; Mixtral-8x7B covered (byte-identical files) | encode + decode |
| SPM Replace space→▁ without Prepend, decoder Strip | SPM | Yi-1.5-6B-Chat 43/43 | encode + decode; strip count read from the decoder, not Metaspace |
| Gemma 2 / Gemma 3 (SPM `Split{" "}` `MergedWithPrevious`, byte fallback) | SPM | Gemma-3-27B 38/38 + 5 chat declines; Gemma-2-9B 32/32 + 11 chat declines (covers 2B/27B `tokenizer.json`) | encode + decode |
| Unknown pre-tokenizer or unrecognized `Split`/stage shape | — | — | parse/decode only; `PreTokenizerDecline` gives the reason and `Encode`/`EncodeSegments` return `ErrUnsupportedPreTokenizer` |

Implementation notes that the new families exercise:

- **Two-stage added tokens.** `tokenizer.json` added tokens with
  `normalized:true` are matched in the normalizer's output, exactly as Hugging
  Face does: non-normalized tokens split the raw text first, each chunk is
  normalized, then normalized tokens are matched before the pre-tokenizer runs.
  Their surfaces are normalized independently (so a SentencePiece `Prepend ▁`
  normalizer turns `<s>` into `▁<s>`, while a Metaspace model matches `<s>`
  before its space -> ▁ transform). Llama-2, DeepSeek and OLMo rely on this;
  `normalized` combined with `lstrip`/`rstrip` still declines.
- **Byte fallback is per byte actually needed.** Gemma 2 sets
  `byte_fallback:true` but omits `<0x09>` because the raw ASCII tab is a direct
  vocab piece; the loader accepts exactly that case (a missing ASCII byte with
  a direct piece) and still rejects other missing byte pieces.
- **Decoder `Strip` without Metaspace.** Yi has no Metaspace pre-tokenizer but
  its decoder strips up to one leading space; the count is read from the
  decoder sequence (`start:1`), bounded and applied identically by `Decode` and
  `NewStream`.
- **Multi-stage pre-tokenizers are recognised by stage shape**, not by model
  name. DeepSeek-V2, DeepSeek-V3/R1 and Falcon have dedicated walkers selected
  by their exact stage list; a changed stage declines instead of falling back
  to a lookalike. Hugging Face regex `\s`/`\S` is Unicode White_Space, so it is
  translated outside character classes before compiling with Go's ASCII-only
  `\s`; a class-contained `\s` declines.
- **`tokenizer.model` loaders.** `Load` falls back to `LoadModel` when a
  directory has no `tokenizer.json`. A SentencePiece ModelProto (first byte
  `0x0A`) is parsed for pieces/scores/types and the trainer/normalizer specs;
  only BPE with the identity normalizer, escaped whitespace and no
  extra-whitespace removal is accepted. Pieces that are all USER_DEFINED
  (InternLM3) are encoded with a greedy longest match, as SentencePiece does;
  a mixed vocabulary keeps the BPE path. GLM-4's `tokenizer.model` is instead a
  tiktoken `<base64 token> <rank>` file, loaded as cl100k + byte-level BPE with
  rank order.
- **Version stays `v1`.** Every previously supported family keeps identical
  ids and decoded text (the conformance run above re-checks them); the new
  families previously declined to encode. The committed tokenizer-v1
  benchmarks therefore still describe the same behavior.
- **GGUF presets.** `starcoder`, `olmo`, `falcon`, `deepseek-coder`,
  `deepseek-llm` and `deepseek-v3` compile the stage patterns from llama.cpp
  b13865's `llama-vocab.cpp` (`deepseek-llm` splits digits individually from
  b13865; b13368 grouped them); `deepseek-r1-qwen`, `qwen4`, `falcon3`, `mpt` and
  `phi-2` are aliases for pipelines already in the registry.

### Large-model tokenizer references (weight-free)

Large checkpoints are not needed to check the tokenizer: the pinned files in
[`internal/model/testdata/tokenizer/assets.json`](../internal/model/testdata/tokenizer/assets.json)
are only `tokenizer.json` / `tokenizer_config.json` (plus `chat_template.jinja`
when the config has no template). Each reference JSON records the repo
revision, file SHA-256 digests, corpus hash, generator versions, ids and
Hugging Face decoded text; `assets.json` pins the same digests and lists
variants verified to ship identical tokenizer files. Only compact reference
JSONs (~15–23 KiB each) are committed; the multi-MB `tokenizer.json` files stay
in the HF cache.

| Reference | Pinned HF repo @ revision | Result (`tokenizers` 0.23.2) |
|---|---|---|
| `qwen2.5-7b-instruct` | `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` | 43/43 ids + decode; covers Qwen2.5-14B/32B/72B and Qwen2.5-Coder-7B/32B |
| `qwen3-8b` | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` | 43/43 ids + decode; covers Qwen3-4B/14B/32B/30B-A3B/235B-A22B |
| `qwen3.5-27b` | `Qwen/Qwen3.5-27B@81a287ca484a5e71148f5beb7f367bb5286d70f9` | 43/43 ids + decode; covers 9B/35B-A3B |
| `llama-3.1-8b-instruct` | `unsloth/Llama-3.1-8B-Instruct@4699cc75b550f9c6f3173fb80f4703b62d946aa5` | 42/42 + 1 chat decline; covers Llama-3.3-70B and Llama-3.2-1B/3B |
| `gemma-3-27b-it` | `unsloth/gemma-3-27b-it@7a5a3053dbd5d1d58e48159e87b9df2fc545a49a` | 38/38 + 5 chat declines |
| `mistral-small-3.1-24b-instruct-2503` | `mistralai/Mistral-Small-3.1-24B-Instruct-2503@6422280d08bb8453a133c022ef110d6fdef41559` | 32/32 text + 11 chat declines |
| `llama-2-7b-hf` | `NousResearch/Llama-2-7b-hf@8efe6c9b93655b934e27bd9981e3ec13e55aee9d` | 32/32 text + 11 chat declines (no template) |
| `mistral-7b-instruct-v0.2` | `mistralai/Mistral-7B-Instruct-v0.2@f34bdf28eac2f42ef39caa783a0790ca99ba9bc8` | 32/32 text + 11 chat declines; covers Mixtral-8x7B-Instruct-v0.1 |
| `mistral-nemo-instruct-2407` | `mistralai/Mistral-Nemo-Instruct-2407@04d8a90549d23fc6bd7f642064003592df51e9b3` | 38/38 (5 chat declines) |
| `phi-3-mini-4k-instruct` | `microsoft/Phi-3-mini-4k-instruct@f39ac1d28e925b323eae81227eaba4464caced4e` | 43/43 |
| `phi-4` | `microsoft/phi-4@2db69c1c3e91a05d2c64a3185acfbaf36f744e25` | 38/38 (5 chat declines) |
| `deepseek-v2-lite` | `deepseek-ai/DeepSeek-V2-Lite@604d5664dddd88a0433dbae533b7fe9472482de0` | 38/38 (5 chat declines) |
| `deepseek-v3` | `deepseek-ai/DeepSeek-V3@e815299b0bcbac849fa540c768ef21845365c9eb` | 38/38 (5 chat declines) |
| `deepseek-r1` | `deepseek-ai/DeepSeek-R1@56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad` | 38/38 (5 chat declines) |
| `falcon-7b` | `tiiuae/falcon-7b@ec89142b67d748a1865ea4451372db8313ada0d8` | 32/32 text + 11 chat declines |
| `starcoder2-3b` | `bigcode/starcoder2-3b@733247c55e3f73af49ce8e9c7949bf14af205928` | 32/32 text + 11 chat declines |
| `olmo-7b` | `allenai/OLMo-7B@0f605aa2bf7f9585bcedfa9b419326f15b453ddd` | 32/32 text + 11 chat declines |
| `smollm3-3b` | `HuggingFaceTB/SmolLM3-3B@fcdab600285a1a9288ed2b08a38e2499bb9cca79` | 32/32 text + 11 chat declines |
| `yi-1.5-6b-chat` | `01-ai/Yi-1.5-6B-Chat@771924d1c83d67527d665913415d7086f11ea9c0` | 43/43 |
| `gemma-2-9b-it` | `unsloth/gemma-2-9b-it@fc7d4737cda11c3a19af2b722319e846670b4d89` | 32/32 text + 11 chat declines; covers 2B/27B |
| `mellum2.1-12b-instruct` | `JetBrains/Mellum2.1-12B-A2.5B-Instruct@f9626ec67e04619c0a7af7db7ee6c4aa576440a2` | 32/32 text + 11 chat declines; covers the Thinking variant; real Q8_0 GGUF header checked |
| `chatglm3-6b` | `zai-org/chatglm3-6b@e9e0406d062cdb887444fe5bd546833920abd4ac` | 38/38 (5 chat declines); `tokenizer.model` SentencePiece |
| `internlm2.5-7b-chat` | `internlm/internlm2_5-7b-chat@eb72b541689b0432dade0435feb339b89fdd39ff` | 43/43; `tokenizer.model` SentencePiece |
| `internlm3-8b-instruct` | `internlm/internlm3-8b-instruct@28c99415adaf61767bd1c619f4f99f308fdfd223` | 43/43; all pieces USER_DEFINED (greedy match) |
| `glm-4-9b-chat` | `zai-org/glm-4-9b-chat@bd8234fe5e0c09c48637a92abb0c797cb5fa0e73` | 38/38 (5 chat declines); `tokenizer.model` tiktoken rank file |

The three GGUF references (Qwen2.5-0.5B, Qwen3-0.6B, SmolLM2-135M) also carry
decoded text and contain 43/43 cases (32 text + 11 chat). Mellum2's GGUF
mapping can be checked without weights by downloading only the checkpoint's
metadata (the file prefix containing the KV block) and running
`TestTokenizerGGUFReference`:

```sh
curl -sSL -r 0-67108863 -o /path/mellum2-head.gguf \
  https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF/resolve/a7b59537ac5f9405d641b1dbef6ba3a6ba8c0ab1/Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf
TINGLY_MELLUM2=/path/mellum2-head.gguf \
  CGO_ENABLED=0 go test -count=1 -run TestTokenizerGGUFReference -v ./internal/model
``` Fetch the
tokenizer-only files from the pinned revisions into the shared HF cache (cache
hits need no network; only the listed small files are requested, never
weights):

```sh
task tokenizer:fetch                    # all targets
task tokenizer:fetch MODEL=qwen3-8b     # one target
task tokenizer:fetch LIST=1             # print targets/revisions/covers
HF_ENDPOINT=https://hf-mirror.com task tokenizer:fetch
HF_HUB_OFFLINE=1 task tokenizer:fetch   # cache hit or clear offline error
task tokenizer:conformance              # weight-free ids + decode test
```

`task tokenizer:conformance` runs
`CGO_ENABLED=0 go test -count=1 -run TestTokenizerJSONConformance -v ./internal/model`:
each model subtest resolves its snapshot offline from `HF_HUB_CACHE` /
`HF_HOME/hub` / `XDG_CACHE_HOME` / `~/.cache/huggingface/hub`, verifies the
pinned SHA-256, loads `tokenizer.Load(snapshot_dir)`, and compares encoded ids
and decoded text against the committed reference; absent targets skip with the
exact fetch command. Regeneration commands and `chat_declined`/`decoded`
schema details are in [`script/tokenizer/README.md`](../script/tokenizer/README.md).

One recorded benchmark difference: the corpus case `emoji/combining` contains
decomposed combining marks. The self-owned tokenizer and HF `tokenizers` apply
the model's NFC normalizer (20 ids); llama.cpp b13368 tokenizes the decomposed
text without that normalization (33 ids). The benchmark reports this as a
recorded parity mismatch rather than a failure; every other Qwen2.5 case and all
SmolLM2 cases match.

## Benchmark harness

The fixed corpus is [`benchmark/tokenizer/corpus.json`](../benchmark/tokenizer/corpus.json)
(23 cases, 7 buckets, SHA-256 recorded in every report):

| Bucket | Cases | What it covers | Qwen2.5 tokens | SmolLM2 tokens |
|---|---|---|---|---|
| `cjk` | 5 | Chinese prose/punctuation/rare, mixed zh-en, Japanese and Korean | 147 | 303 |
| `english` | 3 | prose, contractions, CamelCase/snake_case/numbers | 136 | 141 |
| `code` | 4 | Go, Python, JSON, shell/diff | 388 | 460 |
| `emoji` | 3 | ZWJ/flags/skin tones, symbols/math, NFC-decomposed combining marks | 99 | 168 |
| `whitespace` | 3 | tabs/CRLF, leading/trailing spaces, zero-width/NBSP/ideographic space | 42 | 49 |
| `chat` | 2 | rendered ChatML-style prompts as trusted/content segments | 217 | 268 |
| `long` | 3 | repeated mixed technical passage, ~1k / ~4k / ~8k tokens | 1194 / 3582 / 7164 | 1271 / 3815 / 7631 |

The Go implementation is under [`internal/tokenizerbench`](../internal/tokenizerbench)
(corpus handling, measurement loop, report model and tests) and
[`script/tokenizer/bench`](../script/tokenizer/bench/main.go) (CLI and child
process orchestration). The Python HF reference script is
[`script/tokenizer/bench_hf.py`](../script/tokenizer/bench_hf.py); it is only
run at measurement time and never imported by the runtime or Go tests.

### Method

- Each backend runs in its own child process; peak RSS is that child's
  `VmHWM` (Linux) / `getrusage` (macOS). llama.cpp loads the model with
  `vocab_only=true` so weights are not mapped.
- Every case/operation gets `warmups` (default 2) discarded passes, then a
  calibration call chooses an operations-per-repetition count that lasts about
  `-target-ms` (default 20 ms, capped at `-max-ops` 4096), followed by `-reps`
  (default 7) timed repetitions. Reports keep median/min/max/n per metric and
  the calibrated loop count; raw repetition rows are stripped from the
  committed file to keep baselines compact.
- Reported metrics per case: encode/decode `ns_per_op`, `ns_per_token`,
  `tokens_per_second` (each a median with min/max/n), and for Go backends
  `allocs_per_op` / `alloc_bytes_per_op` from `runtime.MemStats`. Backend and
  bucket summaries aggregate one corpus pass as
  `sum(median ns_per_op) / sum(tokens)` and also record per-token allocation
  totals. `hf-tokenizers` omits allocation counts (Python/Rust); llama.cpp
  allocation counts cover only Go-side buffers (the native `llama_tokenize`
  allocation is outside Go MemStats).
- llama.cpp decode concatenates `TokenToPiece(id, true)` per id (the public
  binding surface). Segment cases use `EncodeSegments` for `tokenizer`;
  `llama` and `hf-tokenizers` encode the flattened text with
  special-token parsing enabled, matching the segment ids for the corpus.
- The self-owned tokenizer's ids and decoded text are the corpus reference.
  The benchmark fails if the self-owned tokenizer or the HF reference
  mismatches in either encoded ids or decoded text; comparison backends record
  per-case parity and mismatch notes without failing (see the Qwen2.5 NFC
  difference above). If the self-owned tokenizer declines or cannot
  load the model, other backends still run and parity is recorded as
  `unverified` (`skipped` in the summary) instead of aborting the run.
- Shared host: loadavg is sampled before and after; the committed baselines
  were recorded on a shared Linux host, so compare medians and check the
  fingerprint's `loadavg_start`/`loadavg_end` before claiming a small change.

### Running, recording and comparing

```sh
# Record or re-record the Qwen2.5 baseline (writes the versioned eval/perf path)
task tokenizer:bench \
  MODEL=/path/qwen2.5-0.5b-instruct-q8_0.gguf \
  HF_MODEL=/path/to/qwen/tokenizer.json

# Same on SmolLM2; HF_MODEL comes from the model's HF snapshot (tokenizers 0.23.2)
task tokenizer:bench \
  MODEL=/path/SmolLM2-135M-Instruct-Q8_0.gguf \
  HF_MODEL=/path/to/smollm2/tokenizer.json

# Backends and settings are flags; -out overrides the default
# eval/perf/<model>.<hardware>-tokenizer-v1-<threads>t.json path
CGO_ENABLED=0 go run ./script/tokenizer/bench \
  -model /path/model.gguf -hf-model /path/tokenizer.json \
  -backends tokenizer,llama,hf-tokenizers \
  -warmups 2 -reps 7 -target-ms 20 -threads 1 -out -

# Compare committed or ad-hoc baselines (eval-report recognizes tokenizer-bench-v1)
task eval:report -- --format md --files 'eval/perf/*tokenizer-v1-*.json'
task eval:report -- --format md \
  --label baseline=eval/perf/qwen2.5-0.5b.xeon-e5-2698-v4-tokenizer-v1-1t.json \
  --label candidate=.local/qwen-tokenizer-new.json
```

Without a local llama.cpp library the `llama` backend is recorded as
`unavailable` with a reason; without `-hf-model` the `hf-tokenizers` backend is
recorded as `unavailable`; a missing Python interpreter or `tokenizers`
package likewise yields an `unavailable` HF row (a script crash is `failed`).
The remaining backends still run. Install the managed llama.cpp library (currently
b13865) with `task llama:fetch`.

To run the HF script standalone:

```sh
python3 script/tokenizer/bench_hf.py \
  --tokenizer /path/tokenizer.json \
  --corpus benchmark/tokenizer/corpus.json \
  --warmups 2 --reps 7 --target-ns 20000000 --max-ops 4096 \
  --out .local/hf-result.json
```

### Committed baselines (this host)

Recorded 2026-12-20 on `Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz`, 80 cores,
247.5 GiB, Linux/amd64, Go 1.27.3, shared host with loadavg about 6.0–6.5;
`tokenizer=v1`, `goinfer=v0.27.0`, `llama.cpp=b13368`, `hf-tokenizers=0.23.2`,
reps=7, warmups=2, threads=1. These baselines predate the removal of the
GoInfer dependency (2026-12-27): they still carry a historical `goinfer` row
for the legacy `goinfer/tokenizer` package, which the harness no longer
measures (`-backends` accepts `tokenizer`, `llama` and `hf-tokenizers`).
Files:

- `eval/perf/qwen2.5-0.5b.xeon-e5-2698-v4-tokenizer-v1-1t.json` (model SHA-256
  `ca59ca7f…844e`, corpus SHA-256 `6127d134…9dff`, 12,969 corpus tokens)
- `eval/perf/smollm2-135m.xeon-e5-2698-v4-tokenizer-v1-1t.json` (model SHA-256
  `5a139571…ba83`, same corpus, 14,106 corpus tokens)

Corpus-wide summary (one pass over all 23 cases; throughput = tokens / summed
median per-case op time):

| Model | Backend | Parity (match/mismatch/declined) | Encode tok/s | Encode ns/tok | Decode tok/s | Decode ns/tok | Encode allocs/tok | Encode B/tok | Peak RSS MiB |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | `tokenizer` v1 | 23/0/0 | 596,452 | 1676.6 | 9,676,904 | 103.3 | 0.87 | 135.0 | 55.8 |
| Qwen2.5-0.5B | `goinfer` v0.27.0 | 23/0/0 | 586,647 | 1704.6 | 9,093,949 | 110.0 | 0.87 | 128.6 | 53.4 |
| Qwen2.5-0.5B | `llama` b13368 | 22/1/0 | 256,874 | 3893.0 | 814,757 | 1227.4 | 0.03 | 24.0 | 80.4 |
| Qwen2.5-0.5B | `hf-tokenizers` 0.23.2 | 23/0/0 | 416,926 | 2398.5 | 4,295,718 | 232.8 | - | - | 91.7 |
| SmolLM2-135M | `tokenizer` v1 | 23/0/0 | 626,571 | 1596.0 | 9,515,002 | 105.1 | 0.94 | 136.2 | 33.3 |
| SmolLM2-135M | `goinfer` v0.27.0 | declined (0/0/23) | - | - | - | - | - | - | - |
| SmolLM2-135M | `llama` b13368 | 23/0/0 | 255,956 | 3906.9 | 839,146 | 1191.7 | 0.03 | 23.9 | 46.8 |
| SmolLM2-135M | `hf-tokenizers` 0.23.2 | 23/0/0 | 426,064 | 2347.1 | 4,508,991 | 221.8 | - | - | 68.6 |

Reading the numbers on this shared CPU host: the self-owned and legacy goinfer
Go tokenizers are roughly at parity (same pipeline lineage) and about 1.4–1.5×
faster than HF `tokenizers` and about 2.4× faster than llama.cpp's native path
for encode on these 23 cases. Decode is dominated by API shape: the Go `Decode`
paths return a whole string in ~0.1 µs/token, while llama.cpp's
`TokenToPiece` per-token call plus concatenation costs ~1.2 µs/token and the
Python wrapper around Rust `tokenizers` decode costs ~0.22–0.23 µs/token. The
llama.cpp allocation columns count only the small Go-side buffers around the
native call (12–23 allocs per encode, depending on token count; native
allocations are not tracked); HF's allocation columns are intentionally absent.
Treat these as a documented host snapshot, not a hardware-independent ranking;
re-record and compare with `eval-report`.
