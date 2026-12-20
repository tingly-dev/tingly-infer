# Tokenizer package and benchmark

The public root package [`tokenizer/`](doc.go) is the self-owned, pure-Go
tokenizer implementation (no CGO, no `internal/...` imports, standard library
plus `golang.org/x/text/unicode/norm`). It loads a vocabulary from a GGUF
checkpoint's embedded metadata or a Hugging Face `tokenizer.json`, supports
byte-level BPE and SentencePiece byte-fallback BPE, and exposes `Encode`,
`EncodeSegments`, `Decode`, `DecodePiece`, `TokenText`, `NewStream` and the
pre-tokenizer registry. The correctness design, reference corpus and
conformance results live in [`.design/models.md`](../.design/models.md#分词一致性)
and [`script/tokenizer/README.md`](../script/tokenizer/README.md).

## Family coverage and support matrix

`ours` is this package (`tokenizer.Version = "v1"`). `goinfer` is the legacy
`github.com/townsendmerino/goinfer/tokenizer` package pinned at v0.27.0.
`llama.cpp` is measured through the public [`llama`](../llama/doc.go) binding
against b13368. `HF reference` is Hugging Face `tokenizers` 0.23.2.

“Committed reference” means token ids and Hugging Face decoded text are pinned
in `internal/model/testdata/tokenizer`; “benchmark” means ids/text digests are
checked on `benchmark/tokenizer/corpus.json` and recorded in the committed
`eval/perf/*-tokenizer-v1-1t.json` baselines; “registry/parse only” means the
pipeline can be loaded or classified but has no committed correctness reference
yet. References for large models are tokenizer-only: they are generated from
pinned Hugging Face `tokenizer.json` + `tokenizer_config.json` (no GGUF, no
weights) and checked by `TestTokenizerJSONConformance` straight from those
files.

| Family / pipeline (GGUF `tokenizer.ggml.pre`) | Committed reference | `tokenizer` (ours) | `goinfer` v0.27.0 | `llama.cpp` b13368 | HF `tokenizers` |
|---|---|---|---|---|---|
| Qwen2 / Qwen2.5 / Qwen3 (cl100k, 1-digit cap, NFC; `qwen2`, `qwen2.5`, `qwen`) | Qwen2.5-0.5B 43/43 (GGUF), Qwen2.5-7B 43/43 (tokenizer-only; same files as 14B/32B/72B), Qwen3-0.6B 43/43 (GGUF), Qwen3-8B 43/43 (tokenizer-only; same files as 4B/14B/32B/30B-A3B/235B-A22B) | encode + decode, ids and decoded text; benchmark 23/23 | encode + decode (same knobs); Qwen2.5 benchmark 23/23 | encode + decode; Qwen2.5 benchmark 22/23 (NFC-decomposed combining marks differ) | reference 43/43 + benchmark 23/23 |
| Qwen3.5 (mark-aware cl100k `[\p{L}\p{M}]+`, 1-digit cap, NFC; `qwen35`) | Qwen3.5-27B 43/43 (tokenizer-only; same files as 9B/35B-A3B; 0.8B/2B/4B/122B-A10B share the `tokenizer.json` blob) | encode + decode, ids and decoded text including combining marks | not separately referenced | upstream support; not benchmarked | reference 43/43 |
| SmolLM2 (GPT-2 original alternation, individual digits, no normalizer; `smollm`) | SmolLM2-135M 43/43 (GGUF) | encode + decode; benchmark 23/23 | **declined**: `PreTokenizerDecline` reports unknown pre `smollm`; its `Encode` would fall back to cl100k (wrong ids), so no timings are recorded | encode + decode; benchmark 23/23 | reference 43/43 + benchmark 23/23 |
| Llama-3 (cl100k, 3-digit cap, `ignore_merges`, no normalizer; `llama-bpe`, `llama3`, `llama-v3`) | Llama-3.1-8B-Instruct 42/42 + 1 chat-template decline (tokenizer-only; same `tokenizer.json`+template as Llama-3.3-70B-Instruct); synthetic Llama-3 fixture 15/15 (`tokenizer.json` and GGUF paths) | encode + decode, ids and decoded text | encode + decode by knobs; no committed reference | upstream support; not benchmarked (no local weights) | real reference 42/42 + synthetic fixture 15/15 |
| Mistral Tekken vocabulary with llama-bpe Split (`llama-bpe` shape) | Mistral-Small-3.1-24B-Instruct-2503: 32/32 text cases ids+decode, 11 chat-template declines (tokenizer-only) | encode + decode, ids and decoded text | encode + decode by knobs; no committed reference | upstream support; not benchmarked | real text reference 32/32 |
| GPT-2 (`gpt-2`, `gpt2`, `default`, empty) | none committed | encode + decode (registry) | encode + decode by knobs | upstream support; not benchmarked | not referenced |
| GPT-4o / o200k (`gpt-4o`, `inkling2`) | none committed | encode + decode (registry) | encode + decode by knobs | upstream support; not benchmarked | not referenced |
| SentencePiece byte-fallback (`tokenizer.ggml.model=llama`; Gemma, Mistral, Llama-2) | Gemma-3-27B-it 38/38 exact + 5 chat-template declines (tokenizer-only; tool-role turns unsupported by template); unit tests for Metaspace and Gemma Split pre-tokenizers | encode + decode (scores/merges, `<0xNN>` fallback; accepts Gemma `Split{" "}` MergedWithPrevious and declines unknown SPM pre-tokenizers) | encode + decode | upstream support; not benchmarked | reference 38/38 |
| Tekken / Ozaki (`tekken`) and other registered shapes (`flint`, `mellum2`, `dbrx`) | none committed | registry/shape classification; Tekken via `tokenizer.json`/GGUF metadata | Tekken loader and knobs present; no cross-harness reference | upstream support; not benchmarked | not referenced |
| Unknown pre-tokenizer or unrecognized `Split` shape | — | parse/decode only; `PreTokenizerDecline` gives the reason and `Encode`/`EncodeSegments` return `ErrUnsupportedPreTokenizer` | parse/decode; `PreTokenizerDecline` is set but `Encode` falls back to cl100k | encodes with its own vocabulary implementation | reference implementation |

Notes on the Qwen2.5 NFC difference: the corpus case `emoji/combining` contains
decomposed combining marks. The self-owned tokenizer and HF `tokenizers` apply
the model's NFC normalizer (20 ids); llama.cpp b13368 tokenizes the decomposed
text without that normalization (33 ids). The benchmark reports this as a
recorded parity mismatch rather than a failure; every other Qwen2.5 case and all
SmolLM2 cases match.

### Large-model tokenizer references (weight-free)

Large checkpoints are not needed to check the tokenizer: the pinned files in
[`internal/model/testdata/tokenizer/assets.json`](../internal/model/testdata/tokenizer/assets.json)
are only `tokenizer.json` / `tokenizer_config.json` (plus Mistral's
`chat_template.jinja`, because its config carries no template). Each reference
JSON records the repo revision, file SHA-256 digests, corpus hash, generator
versions, ids and Hugging Face decoded text; `assets.json` pins the same digests
and lists variants verified to ship identical tokenizer files. Only compact
reference JSONs (~15–23 KiB each) are committed; the large `tokenizer.json`
files stay in the HF cache.

| Reference | Pinned HF repo @ revision | Covered variants | Result (`tokenizers` 0.23.2) |
|---|---|---|---|
| `qwen2.5-7b-instruct` | `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` | Qwen2.5-14B/32B/72B-Instruct (byte-identical `tokenizer.json` + `tokenizer_config.json`) | 43/43 ids + decode |
| `qwen3-8b` | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` | Qwen3-4B/14B/32B/30B-A3B/235B-A22B (byte-identical files) | 43/43 ids + decode |
| `qwen3.5-27b` | `Qwen/Qwen3.5-27B@81a287ca484a5e71148f5beb7f367bb5286d70f9` | Qwen3.5-9B/35B-A3B (byte-identical files); 0.8B/2B/4B/122B-A10B share the `tokenizer.json` blob | 43/43 ids + decode |
| `llama-3.1-8b-instruct` | `unsloth/Llama-3.1-8B-Instruct@4699cc75b550f9c6f3173fb80f4703b62d946aa5` (meta-llama gated mirror) | Llama-3.3-70B-Instruct (`tokenizer.json` + chat template identical) | 42/42 ids + decode, 1 chat-template decline (`chat/tool-call-parallel`: template accepts only single tool calls) |
| `gemma-3-27b-it` | `unsloth/gemma-3-27b-it@7a5a3053dbd5d1d58e48159e87b9df2fc545a49a` (google gated mirror) | — | 38/38 ids + decode, 5 chat-template declines (template rejects `tool` role turns) |
| `mistral-small-3.1-24b-instruct-2503` | `mistralai/Mistral-Small-3.1-24B-Instruct-2503@6422280d08bb8453a133c022ef110d6fdef41559` | — | 32/32 text ids + decode, 11 chat-template declines (`chat_template.jinja` uses Mistral v13 `generation` blocks unsupported by plain Jinja2) |

The three existing GGUF references (Qwen2.5-0.5B, Qwen3-0.6B, SmolLM2-135M)
also carry decoded text and contain 43/43 cases (32 text + 11 chat). Fetch the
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
  binding surface). Segment cases use `EncodeSegments` for `tokenizer` and
  `goinfer`; `llama` and `hf-tokenizers` encode the flattened text with
  special-token parsing enabled, matching the segment ids for the corpus.
- The self-owned tokenizer's ids and decoded text are the corpus reference.
  The benchmark fails if the self-owned tokenizer or the HF reference
  mismatches in either encoded ids or decoded text; comparison backends record
  per-case parity and mismatch notes without failing (see the Qwen2.5 NFC
  difference above). `goinfer` on SmolLM2 is recorded as declined with its
  `PreTokenizerDecline` reason. If the self-owned tokenizer declines or cannot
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
  -backends tokenizer,goinfer,llama,hf-tokenizers \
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
The remaining backends still run. Install the managed b13368 library with
`task llama:fetch`.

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
reps=7, warmups=2, threads=1. Files:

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
