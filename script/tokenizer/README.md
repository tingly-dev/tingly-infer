# Tokenizer conformance references

`internal/model/testdata/tokenizer` holds the reference token ids the Go
tokenizer is checked against. `corpus.json` is the shared corpus;
`<model>.json` files are generated from each model's own Hugging Face
`tokenizer.json` and chat template and are committed so the Go test needs no
Python and no network.

Run the check with a local GGUF (the checkpoints are not in the repo):

```sh
TINGLY_QWEN=/path/qwen2.5-0.5b-instruct-q8_0.gguf \
TINGLY_QWEN3=/path/qwen3-0.6b-q8_0.gguf \
TINGLY_SMOL_Q4=/path/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  CGO_ENABLED=0 go test -count=1 -run 'TestTokenizerConformance' -v ./internal/model
```

Without those variables the case skips. `TestLlamaCPPEncodingFamilies` always
runs and pins the llama3/smollm routes to llama.cpp with a synthetic GGUF.

## Regenerating a reference

Re-run when the corpus, a model's tokenizer files, or the `tokenizers` version
changes. Review the diff before committing; an unexpected id change is the
signal the harness exists to catch.

```sh
python3 script/tokenizer/regen_reference.py \
  --model qwen2.5-0.5b-instruct \
  --source mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --model-dir /path/to/hf/snapshot \
  --out internal/model/testdata/tokenizer/qwen2.5-0.5b-instruct.json
```

`--model-dir` must contain `tokenizer.json` and `tokenizer_config.json`.
`--source` is a provenance label only; absolute paths are not recorded. If
`tokenizer_config.json` holds a named list of templates, the `default` entry is
used (as the runtime does). Templates that call `strftime_now` require
`--date-string YYYY-MM-DD`; the generator refuses otherwise so a regenerated
reference stays deterministic. The output records the corpus hash, so a corpus
edit without regeneration fails `TestTokenizerReferencesComplete`.

Add `--dry-run` to print the reference instead of overwriting the committed
file, then diff it before writing.

Families the Go path deliberately declines (SmolLM2's `smollm` pre-tokenizer,
llama3) pass `--require-llama-encoding`; the Go test then asserts the documented
llama.cpp-only rejection instead of comparing ids:

```sh
python3 script/tokenizer/regen_reference.py \
  --model smollm2-135m-instruct \
  --source mlx-community/SmolLM2-135M-Instruct-8bit \
  --model-dir /path/to/mlx-smollm2-snapshot \
  --require-llama-encoding \
  --out internal/model/testdata/tokenizer/smollm2-135m-instruct.json
```

Requires Python 3 with `tokenizers` and `jinja2` (test data only; the runtime
stays pure Go and CGO-free). The generated file records the versions used.
