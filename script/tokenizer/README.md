# Tokenizer conformance references

The self-owned pure-Go tokenizer lives in the public root package
[`tokenizer/`](../../tokenizer/doc.go). Its Hugging Face references are
committed so the Go tests need no Python and no network:

- `internal/model/testdata/tokenizer` — shared corpus `corpus.json`, one
  `<model>.json` reference per model/family, and `assets.json`, the pinned
  manifest of tokenizer-only HF assets. `internal/model/conformance_test.go`
  checks the GGUF-loaded tokenizer against the references for the small models
  with local weights, and checks `tokenizer.Load` directly from cached
  tokenizer-only `tokenizer.json` + `tokenizer_config.json` for the large
  models (no GGUF, no weights).
- `tokenizer/testdata/llama3-bpe` — a small synthetic Llama-3-style BPE
  tokenizer and its Hugging Face `tokenizers` reference, used by
  `go test ./tokenizer` as a compact pipeline/GGUF fixture (the real
  Llama-3.1-8B-Instruct reference is now committed too, see below).

Run the weight-backed conformance check (the checkpoints are not in the repo):

```sh
TINGLY_QWEN=/path/qwen2.5-0.5b-instruct-q8_0.gguf \
TINGLY_QWEN3=/path/qwen3-0.6b-q8_0.gguf \
TINGLY_SMOL_Q8=/path/SmolLM2-135M-Instruct-Q8_0.gguf \
  CGO_ENABLED=0 go test -count=1 -run 'TestTokenizerConformance' -v ./internal/model
```

`TINGLY_SMOL_Q4` and `TINGLY_SMOL` are accepted aliases for the SmolLM2 path.
Without those variables the case skips. `TestLlamaCPPEncodingFamilies`
always runs and pins llama3/smollm adapter routing (`NativeTokenizer` /
`LlamaOnly`) to llama.cpp with a synthetic GGUF; the tokenizer package itself
supports both `llama-bpe` and `smollm`.

Every reference stores both `ids` and `decoded` (HF `tokenizer.decode(ids,
skip_special_tokens=False)`); both paths compare encode ids and our `Decode` of
the reference ids. The corpus has 43 cases (32 text + 11 chat, including
`unicode/combining` for non-composing combining marks that survive NFC).

## Large-model tokenizer-only conformance

Large models do not need their weights to test tokenization. `assets.json`
pins, for each representative model, the Hugging Face repo, exact 40-hex commit
revision, the small tokenizer files (only `tokenizer.json` +
`tokenizer_config.json`, plus `chat_template.jinja` when the config has no
template) and their SHA-256 digests, plus `covers` entries naming variants that
ship identical tokenizer files. Committed references stay compact (~15–23 KiB);
the multi-MB `tokenizer.json` files are never committed.

```sh
# Fetch only the pinned tokenizer files into the shared HF cache
CGO_ENABLED=0 go run ./script/tokenizer/fetch            # or: task tokenizer:fetch
CGO_ENABLED=0 go run ./script/tokenizer/fetch -model qwen3-8b
CGO_ENABLED=0 go run ./script/tokenizer/fetch -list
HF_ENDPOINT=https://hf-mirror.com task tokenizer:fetch    # mirror
HF_HUB_OFFLINE=1 task tokenizer:fetch                     # cached only
HF_HUB_OFFLINE=1 CGO_ENABLED=0 go run ./script/tokenizer/fetch -offline

# Weight-free conformance: resolves cached snapshots offline, verifies pinned
# sha256, compares ids and decoded text; uncached targets skip cleanly
CGO_ENABLED=0 go test -count=1 -run TestTokenizerJSONConformance -v ./internal/model
# or: task tokenizer:conformance
```

The fetch script uses `hfcache` (`HF_HUB_CACHE`, `HF_HOME/hub`,
`XDG_CACHE_HOME/huggingface/hub`, `~/.cache/huggingface/hub`, `HF_ENDPOINT`,
`HF_HUB_OFFLINE`, `HF_TOKEN`), only allows tokenizer-side file names in the
manifest (never weight files) and caps each file at 64 MiB.
`TestTokenizerJSONConformance` always resolves offline and fails if a cached
file no longer matches its pinned digest.

Covered targets at `tokenizers` 0.23.2 (results are ids + decoded text; the
pinned `assets.json` carries the full repo/revision/SHA-256 table and the
`covers` variants):

| Reference | Result |
|---|---|
| `qwen2.5-7b-instruct` | 43/43; covers Qwen2.5-14B/32B/72B and Qwen2.5-Coder-7B/32B |
| `qwen3-8b` | 43/43; covers Qwen3-4B/14B/32B/30B-A3B/235B-A22B |
| `qwen3.5-27b` | 43/43; covers 9B/35B-A3B; mark-aware `\p{L}\p{M}` Split |
| `llama-3.1-8b-instruct` | 42/42 + 1 chat decline; covers Llama-3.3-70B and Llama-3.2-1B/3B |
| `gemma-3-27b-it` | 38/38 + 5 chat declines (tool-role turns) |
| `mistral-small-3.1-24b-instruct-2503` | 32/32 text + 11 chat declines (v13 `generation` blocks) |
| `llama-2-7b-hf` | 32/32 text + 11 chat declines (no template); normalized added tokens, Prepend ▁ |
| `mistral-7b-instruct-v0.2` | 32/32 text + 11 chat declines; covers Mixtral-8x7B (identical files) |
| `mistral-nemo-instruct-2407` | 38/38 (5 chat declines); Tekken |
| `phi-3-mini-4k-instruct` | 43/43; SPM Prepend ▁ with rstrip added tokens |
| `phi-4` | 38/38 (5 chat declines); cl100k Split spelled Removed + invert |
| `deepseek-v2-lite` | 38/38 (5 chat declines); five-stage Split + individual digits |
| `deepseek-v3` | 38/38 (5 chat declines); staged alternation with `(?!\S)` |
| `deepseek-r1` | 38/38 (5 chat declines); distinct tokenizer.json |
| `falcon-7b` | 32/32 text + 11 chat declines; Punctuation + GPT-2 + 3-digit groups |
| `starcoder2-3b` | 32/32 text + 11 chat declines; Digits(individual) + GPT-2 ByteLevel |
| `olmo-7b` | 32/32 text + 11 chat declines; ByteLevel + NFC, mixed normalized added tokens |
| `smollm3-3b` | 32/32 text + 11 chat declines; llama-bpe shape |
| `yi-1.5-6b-chat` | 43/43; SPM Replace without Prepend, decoder Strip |
| `gemma-2-9b-it` | 32/32 text + 11 chat declines; covers 2B/27B |
| `mellum2.1-12b-instruct` | 32/32 text + 11 chat declines; covers the Thinking variant; real Q8_0 GGUF header checked |
| `chatglm3-6b` | 38/38 (5 chat declines); `tokenizer.model` SentencePiece |
| `internlm2.5-7b-chat` | 43/43; `tokenizer.model` SentencePiece |
| `internlm3-8b-instruct` | 43/43; all pieces USER_DEFINED (greedy match) |
| `glm-4-9b-chat` | 38/38 (5 chat declines); `tokenizer.model` tiktoken rank file |

New families have explicit unit tests in `tokenizer/`: the Llama-2-style
two-stage added-token matching (with `normalized:true`), the Gemma 2 missing
byte piece, the Yi decoder `Strip`, the phi-4 inverted-Removed Split, the
DeepSeek-V2 / DeepSeek-V3 / Falcon stage walkers, the SentencePiece ModelProto
loader (BPE, identity normalizer, USER_DEFINED greedy matching and decline
cases) and the tiktoken rank-file loader. Unknown pre-tokenizer nodes
and unrecognised stage shapes decline instead of being ignored.

### Real GGUF metadata check (Mellum2)

The tokens-only manifest cannot carry a GGUF (it is a weight file), so the
Mellum2 mapping is checked by an opt-in test against a real checkpoint's
metadata. Only the file prefix with the KV block is needed:

```sh
curl -sSL -r 0-67108863 -o /path/mellum2-head.gguf \
  https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF/resolve/a7b59537ac5f9405d641b1dbef6ba3a6ba8c0ab1/Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf
TINGLY_MELLUM2=/path/mellum2-head.gguf \
  CGO_ENABLED=0 go test -count=1 -run TestTokenizerGGUFReference -v ./internal/model
```

`TestTokenizerGGUFReference` loads the GGUF tokenizer metadata directly and
compares it with the committed `mellum2.1-12b-instruct` reference; it skips
without `TINGLY_MELLUM2`. It exists because the checkpoint's embedded chat
template uses Jinja features the Go renderer does not compile, so `Resolve`
cannot be used for this check.

## Regenerating a model reference

Re-run when the corpus, a model's tokenizer files, or the reference library
version changes. Review the diff before committing; an unexpected id change is the
signal the harness exists to catch.

```sh
# tokenizer.json (Hugging Face tokenizers)
python3 script/tokenizer/regen_reference.py \
  --model qwen2.5-0.5b-instruct \
  --source mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --model-dir /path/to/hf/snapshot \
  --out internal/model/testdata/tokenizer/qwen2.5-0.5b-instruct.json

python3 script/tokenizer/regen_reference.py \
  --model smollm2-135m-instruct \
  --source mlx-community/SmolLM2-135M-Instruct-8bit \
  --model-dir /path/to/mlx-smollm2-snapshot \
  --out internal/model/testdata/tokenizer/smollm2-135m-instruct.json
```

`--model-dir` must contain `tokenizer.json`, or a `tokenizer.model`
(SentencePiece ModelProto or a GLM-4 tiktoken rank file), plus
`tokenizer_config.json` and, when the config has no `chat_template`, a
`chat_template.jinja` (the runtime's fallback; for example
Mistral-Small-3.1-24B). The format is detected from the files; override it with
`--format json|spm|tiktoken`. SentencePiece references need the `sentencepiece`
Python package and tiktoken references need `tiktoken`; both are only needed
when regenerating. `--source` is a provenance label only; absolute paths are
not recorded. Pass `--repo` and `--revision` to record the exact HF repository
and pinned commit SHA in `source.repo` / `source.revision`, matching
`assets.json`. The output records each case's `ids` and `decoded` text, the
corpus hash, tokenizer file/config/chat-template SHA-256 digests, and the
generator versions (`format` plus the oracle library version); a corpus edit
without regeneration fails `TestTokenizerReferencesComplete`.

Templates that call `strftime_now` require `--date-string YYYY-MM-DD`; the
generator refuses otherwise so a regenerated reference stays deterministic.
With `--allow-chat-decline`, a checkpoint that ships no template at all
(Llama-2, Falcon, OLMo, StarCoder2) is also accepted: all chat cases are
recorded under `chat_declined` while text ids and decode are still checked.
`bos_token`/`eos_token` values spelled as `{"content": ...}` AddedToken objects
are unwrapped before rendering, and `TypeError` from a template is treated like
any other unrenderable case when declines are allowed.
A chat template that cannot render a corpus case (strict alternating roles,
single-tool-only templates, or non-Jinja `{% generation %}` blocks) fails the
generator unless `--allow-chat-decline` is passed; with that flag the case is
recorded under `chat_declined` with its reason and the harness reports it as a
decline rather than a mismatch. Use it only for documented template
limitations, not to hide tokenizer failures.

Add `--dry-run` to print the reference instead of overwriting the committed
file, then diff it before writing.

Token-only command for the large-model reference:

```sh
python3 script/tokenizer/regen_reference.py \
  --model qwen3.5-27b \
  --model-dir <snapshot with tokenizer.json + tokenizer_config.json> \
  --source Qwen/Qwen3.5-27B \
  --repo Qwen/Qwen3.5-27B \
  --revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 \
  --out internal/model/testdata/tokenizer/qwen3.5-27b.json
```

`--require-llama-encoding` marks a family that *the adapter* deliberately
declines and routes to llama.cpp's native encoding; the GGUF conformance test
then asserts `PreTokenizerDecline()` and the llama.cpp-only adapter flags
instead of comparing ids. SmolLM2 no longer needs it (its reference compares
ids 43/43).

## Synthetic Llama-3 fixture

The Llama-3 pipeline in `tokenizer` is byte-level BPE with the cl100k Split
regex capped at three digits, no normalizer, and `ignore_merges: true`. The
committed fixture in `tokenizer/testdata/llama3-bpe` pins those settings (plus
added special tokens) with a 270-token synthetic vocabulary and 15 reference
cases generated by Hugging Face `tokenizers`:

```sh
python3 script/tokenizer/llama3_fixture.py \
  --out-dir tokenizer/testdata/llama3-bpe
```

`go test ./tokenizer` loads that `tokenizer.json` and also builds an equivalent
GGUF (`tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=llama-bpe`) from the same
vocabulary/merges, so both loading paths are checked against the reference. The
full Llama-3.1-8B-Instruct tokenizer files are now covered by the
tokenizer-only reference `llama-3.1-8b-instruct.json` above; keep the synthetic
fixture as the compact self-contained GGUF/JSON pipeline test.

## Tool replay cases

A chat case may carry an OpenAI-shaped `tools` list, assistant `tool_calls`,
`tool` result messages with `tool_call_id`/`name`, `is_error`, and a
`thinking` flag. These exercise the tool-replay history path that earlier
cases never reached.

- The reference for a tool case is the history after the system turn, and the
  output's `replay` field lists those cases. The system-turn closer is detected
  generically (`<|im_end|>\n`, `<|eot_id|>`, `<end_of_turn>\n`, `</s>`); a tool
  case whose chat template declines is listed in `chat_declined` instead and is
  not in `replay`. The Go tool path renders the tool
  declaration block itself (`chatcore.FuncDefJSON`), whose JSON key order and
  separators differ from Jinja's `tojson`; that block is checked structurally
  upstream, while the replayed history and generation prompt are compared byte
  for byte and id for id.
- `is_error` has no chat-template field, so the adapter carries it in the
  content (`Error: ...`, or `Error` when empty) via
  `contracts.ToolResultContent`; the generator applies the same rule.
- Write tool-call `arguments` with Python's `json` spacing (`, ` and `: `).
  The generator parses them to objects before rendering so the template's
  `tojson` produces the same text the adapter replays. The adapter itself
  replays a client's argument text verbatim (reformatting would break KV reuse
  across the tool loop), so a compact client string differs from the reference
  only in JSON spacing; the references pin the canonical form.
- `thinking` selects the template's thinking mode; a model without thinking
  support is asserted to reject the case (`Spec.Prompt`), not compared.
- A text-only adapter (SmolLM2) skips the Go rendering comparison for tool
  cases, but the tokenizer ids of the reference-rendered prompt are still
  compared.

Requires Python 3 with `tokenizers` and `jinja2` (test data only; the runtime
stays pure Go and CGO-free). The generated files record the versions used.

## Performance benchmark harness

[`bench_hf.py`](bench_hf.py) measures Hugging Face `tokenizers` on the fixed
benchmark corpus ([`benchmark/tokenizer/corpus.json`](../../benchmark/tokenizer/corpus.json))
as a measurement-time reference; the Go harness invokes it when
`task tokenizer:bench MODEL=... HF_MODEL=...` is given a `tokenizer.json`.
The Go side lives in [`script/tokenizer/bench`](bench/main.go) and
[`internal/tokenizerbench`](../../internal/tokenizerbench); it compares the
self-owned `tokenizer` package, legacy `goinfer/tokenizer`, llama.cpp via the
public `llama` binding, and optionally HF `tokenizers`, runs each backend in a
child process, and writes a self-describing report
(`tingly-infer/tokenizer-bench-v1`) to
`eval/perf/<model>.<hardware>-tokenizer-v1-<threads>t.json`.

See [`tokenizer/README.md`](../../tokenizer/README.md#benchmark-harness) for
the corpus, methodology, coverage table, baseline comparison and exact
re-record/compare commands.
