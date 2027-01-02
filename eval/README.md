# Evaluation suites

`tingly-infer eval` runs declarative YAML suites against a local model and
scores them with deterministic checks. Suites and recorded baselines live here:

```text
eval/
  suites/<name>.yaml           # test cases and checks (committed)
  baselines/<suite>.<model>.<engine>-<version>.json  # recorded scores, per-case results and fingerprint
  perf/<model>.<hardware>-<engine>-<version>-<threads>t.json  # eval-perf, bench-mlx and ASR (whisper) reports
  fixtures/                    # small media fixtures for vision/audio suites
```

The design and threshold rules are in [`.design/eval.md`](../.design/eval.md).

## Quick start

`task eval` is the unified entry point: it detects the host platform, picks
each suite's engine and model, and auto-prepares missing pinned runtime
libraries and models when safe (pinned catalog entries only; no unpinned
downloads). `eval:record`, `eval:report` and `check:eval` remain the focused
baseline and CI commands.

```sh
# Run every quality suite applicable on this host (llama.cpp and
# stable-diffusion.cpp are selected per suite; missing pinned assets are
# prepared automatically into lib/, ~/.tingly-infer/models or the HF cache)
task eval

# Focused suites, quick smoke, explicit model, or a single engine variant
task eval SUITE=smoke
task eval SUITE=text,json,tools PROFILE=cpu   # llama.cpp CPU build
task eval MODEL=qwen2.5-0.5b
task eval ENGINE=llama            # llama.cpp: Metal on macOS arm64, CPU elsewhere
task eval ENGINE=metal            # explicit llama.cpp Metal profile (macOS arm64)
task eval ENGINE=sdcpp            # stable-diffusion.cpp image suites
task eval ENGINE=mlx              # MLX Go-graph benchmark (macOS arm64)
task eval ENGINE=mlx MLX_DEVICE=cpu

# Compare, record, performance, reports, dry-run and offline
task eval COMPARE=1 SUITE=text,json,tools MODEL=qwen2.5-0.5b
task eval PERF=1                  # quality suites + local performance track
task eval SUITE=perf              # performance track only
task eval REPORT=md               # also render the baseline comparison report
task eval OUT=.local/new.json PERF_COMPARE=eval/perf/qwen2.5-0.5b.apple-m2-max-llama-b13368-8t.json SUITE=perf
task eval DRY_RUN=1               # print the resolved plan; download/run nothing
task eval OFFLINE=1 PULL=0        # never download models or libraries
task eval -- --suite smoke --model qwen2.5-0.5b --json .local/eval-smoke.json

# Re-record baselines for this machine (review the JSON diff like a test change)
task eval:record -- --suite text,json,tools --model qwen2.5-0.5b

# Tiny smoke subset used by script/check
task check:eval

# Compare all committed quality and performance baselines (terminal table on a TTY)
task eval:report

# Force a format: aligned terminal table, Markdown, CSV or JSON
task eval:report -- --format table
task eval:report -- --format md --out report.md
```

### Unified entry and auto-configuration

`task eval` is a thin wrapper over `tingly-infer eval` (same flags after `--`).
Task variables map to flags; all are optional:

| Variable | Default | Meaning |
|---|---|---|
| `SUITE` | `all` | Quality suites to run (`all`, comma-separated names, `perf` for the performance track only, or `none`) |
| `ENGINE` | `auto` | `auto`, `llama`, `metal` (llama.cpp Metal), `sdcpp` (image) or `mlx` (MLX Go-graph benchmark). There is no pure-Go engine: run llama.cpp on CPU with `PROFILE=cpu` |
| `MODEL` | per-suite catalog | Catalog name, GGUF path, `env:VAR` or env var name; without it each suite uses its `models.catalog` hint and performance uses the catalog default (`qwen2.5-0.5b`) |
| `PERF` | `0` | `1` adds the local performance track after the quality suites |
| `REPORT` | unset | `auto`, `table`, `md`, `csv` or `json`: after the run render the read-only baseline comparison report (same data as `eval:report`; `REPORT_OUT`, `REPORT_FILES` select a file and inputs) |
| `PULL` | `1` | `0` disables auto-preparation/auto-fetch (equivalent to read-only resolution) |
| `OFFLINE` | `0` | `1` forbids all downloads (models and runtime libraries); honors `HF_HUB_OFFLINE` too |
| `OUT` | engine default | Performance or MLX report output path |
| `PERF_COMPARE` | unset | Baseline performance report JSON to compare against |
| `PROFILE` | host default | llama.cpp build profile override (`cpu`, `metal`, `cuda`, `amd`) |
| `LIB` | `auto` | Explicit llama.cpp / stable-diffusion.cpp / MLX library path, `auto`, or `none` |
| `MLX_MODEL`, `MLX_DEVICE`, `REVISION`, `ENDPOINT` | — | MLX benchmark repo/dir, device (`gpu`/`cpu`), pinned repo revision and HF mirror |
| `DRY_RUN` | `0` | `1` prints the resolved suite/model/engine/library plan and exits without downloading or running |

What the Go orchestrator resolves automatically:

1. **Platform and runtime libraries.** It reads the host `GOOS/GOARCH` and
   derives targets such as `linux-amd64-cpu` or `darwin-arm64-metal`.
   Managed installs are looked up in `lib/<llama tag>/<target>`,
   `lib/sdcpp/<version>/<target>` and `lib/mlx/<version>/darwin-arm64`;
   explicit `LIB` / `LLAMA_LIB` / `YZMA_LIB` / `INFER_LIB`, `SDCPP_LIB` and
   `MLX_LIB` override discovery. llama.cpp prefers Metal on macOS arm64 and
   CPU elsewhere; `PROFILE=cpu` selects llama.cpp CPU on a Mac.
2. **Engines per suite (auto).** Suites with `kind: image` or an image catalog
   model use `sdcpp`; suites with an embedding/vision/audio catalog model,
   `kind: embed`, a projector/adapter hint or media blocks use `llama`; the
   rest also use `llama`. An explicit `ENGINE` applies only to
   compatible suites; incompatible suites are skipped with a clear reason
   (for example `suite needs the sdcpp engine (image case); requested ENGINE=llama`).
3. **Models.** Catalog names resolve in this order: the suite's `models.env`
   hint when set to an existing file; `<TINGLY_INFER_DIR|~/.tingly-infer>/models/
   <name>/<dest>`; the local Hugging Face hub cache (offline); and, when
   `PULL=1` and not offline, the pinned catalog entry (exact commit, file
   path, size and SHA-256) fetched through `hfcache`/`modelfetch` into the
   install root. `HF_ENDPOINT` and hub cache settings apply to the fetch.
4. **Runtime libraries and assets.** Missing pinned llama.cpp,
   stable-diffusion.cpp and MLX runtimes are installed when `PULL=1` and not
   offline (llama.cpp via the managed installer, sd.cpp/MLX via their pinned
   scripts); `OFFLINE=1` or `PULL=0` never downloads and reports the missing
   path plus the exact task (`llama:fetch`, `sdcpp:fetch`, `mlx:fetch`) or
   `--library`/`LIB` override. There is no unpinned download: an MLX HF repo
   is downloaded only for an exact revision (from the committed reference in
   `script/mlxexport/refs` or `REVISION=<commit>`); an unpinned repo with
   pulling enabled is refused with a hint.
5. **MLX benchmark.** `ENGINE=mlx` skips quality suites with a reason and runs
   the existing `internal/backend/mlxgo` `TestPerformance` benchmark, writing
   the shared versioned path `eval/perf/<model>.<hardware>-mlx-<version>-<threads>t.json`
   (`OUT`/`MLX_OUT` override) and using the pinned runtime/model resolution above. `MLX_DEVICE=cpu` runs the MLX CPU reference build.

`task eval` with `--suite all` skips a suite when its model, library or chosen
engine is unavailable on this host and reports the reason in the table/JSON;
it exits 3 when nothing could run. A deliberately skipped suite (for example
`adapter_env` unset) still exits 0. Explicit `ENGINE`/`MODEL` mismatches are
reported the same way. The deprecated `task eval:perf` and `task bench:mlx`
tasks remain as one-line aliases that forward to `task eval`.

`--model` accepts a catalog model name from `catalog/models.yaml` (for example
`qwen2.5-0.5b`), a path to a GGUF file, `env:VAR`, or the bare name of an
environment variable that holds a path. When omitted, each quality suite uses
its `models.catalog` hint and the performance track uses the catalog default.
Catalog names resolve in this order:

1. the suite's `models.env` hint variable, when set to an existing file;
2. `<TINGLY_INFER_DIR|~/.tingly-infer>/models/<name>/<primary dest>`;
3. the local Hugging Face hub cache (offline; same cache as `setup`/`hfcache`);
4. with pulling enabled (`task eval`, the default), the pinned catalog file is
   fetched into the install root (exact repo commit, path, size and SHA-256)
   and logged; `OFFLINE=1`, `HF_HUB_OFFLINE=1` or `PULL=0` disables this.

A model that cannot be resolved exits with status 3 and names the missing file
or variable; a direct `ResolveModel` call never downloads unless `Pull` is
requested.

Flags:

| Flag | Meaning |
|---|---|
| `--suite <names\|all\|perf\|none>` | Comma-separated suite names (or `.yaml` paths), `all` for every `*.yaml` in `--suite-dir`, `perf` for the performance track only (equivalent to `--perf` alone), or `none` |
| `--model <name\|path>` | Catalog model name, GGUF path, `env:VAR` or an env var name; omitted means each suite's `models.catalog` (performance: catalog default `qwen2.5-0.5b`) |
| `--engine auto\|llama\|metal\|sdcpp\|mlx` | Engine selection; `auto` picks per suite/engine defaults (default). `llama`/`metal` = llama.cpp (use `--profile cpu` for the CPU build), `sdcpp` = image, `mlx` = MLX Go-graph performance benchmark |
| `--profile cpu\|metal\|cuda\|amd` | llama.cpp build profile override (`metal` and `llama` auto-prefer Metal on macOS arm64) |
| `--library <path>` | Explicit llama.cpp directory, stable-diffusion.cpp directory/file or MLX library path; `auto` detects/prepares, `none` disables |
| `--pull[=false]` | Auto-prepare missing pinned models and runtime libraries (default true); `--pull=false` is read-only resolution |
| `--offline` | Never download models or runtime libraries (also honors `HF_HUB_OFFLINE=1`) |
| `--dry-run` | Print the resolved suite/model/engine/library plan and exit without downloading or running |
| `--perf` | Also run the local performance evaluation (`evalperf`); with `--suite perf` it is the only track |
| `--out <file>` | Performance or MLX report path |
| `--perf-compare <file>` | Baseline performance report JSON to compare against |
| `--report auto\|table\|md\|csv\|json` | After the run, render the read-only baseline comparison report (same as `eval-report`) |
| `--report-files <path\|glob>` | Inputs for `--report` (repeatable; defaults to committed baselines and perf reports) |
| `--report-out <file>` | Write the `--report` output to this file |
| `--endpoint <url>` | Hugging Face mirror override for auto-fetch (default `HF_ENDPOINT`) |
| `--revision <commit>` | MLX HF repo revision; required to download an unpinned repo |
| `--mlx-device gpu\|cpu`, `--prompts`, `--steps` | MLX benchmark device and workload overrides (`MLX_DEVICE`, `MLX_PROMPTS`, `MLX_STEPS` also apply) |
| `--json <file>` | Write the JSON report envelope (`-` writes JSON to stdout; table and all diagnostic lines go to stderr) |
| `--baseline <file>` | Compare against this baseline file (implies `--compare`; single runnable suite only, skipped suites do not count) |
| `--compare` | Compare with the baseline resolved under `--baseline-dir` (same engine/version and host first, then the newest same-model baseline) and apply thresholds |
| `--record-baseline <path>` | Write baselines for the run: a `.json` file when only one suite is runnable (skipped suites do not count), or a directory writing `<suite>.<model>.<engine>-<version>.json` per suite |
| `--http <url>` | Run against a worker's OpenAI-compatible routes instead of in-process |
| `--verbose` | Print every case and its checks, and every comparison delta |
| `-count N` | Repeat every case N times; a case passes only if every repetition passes (default 1) |
| `--context N` | Context window; 0 keeps the runtime default (2048) |
| `--suite-dir <dir>` | Suite directory (default `eval/suites`) |
| `--baseline-dir <dir>` | Baseline directory (default `eval/baselines`) |
| `--timeout <dur>` | Per-request timeout (default 5m) |

Performance-track flags (`--threads`, `--reps`, `--long-reps`,
`--decode-tokens`, `--ttft-tokens`, `--concurrency`, `--concurrency-rounds`,
`--stability`, `--switch-cold-reps`, `--cold-start-reps`, `--parallel`,
`--cache-parallel`, `--prefix-slots`, `--shared-host`, `--scope`,
`--hardware`, `--perf-name`, `--perf-timeout`, `--measurement-timeout`) are
forwarded to `evalperf` only when explicitly set. Legacy `task eval:perf`
and `task bench:mlx` remain thin aliases (`eval:perf` maps `COMPARE` to
`--perf-compare` and `OUT` to `--out`).

Exit codes: `0` success (including recorded baselines and deliberately skipped
suites), `1` a plain run had failing cases, a comparison breached a threshold,
or the run failed; `2` usage error; `3` the model (or interpreter) could not
be resolved, a required llama.cpp / stable-diffusion.cpp / MLX runtime is
missing, or nothing was runnable on this host (`no suite could run: ...`).

When `--suite all` runs against `--model X`, suites whose `models.catalog`
names a different catalog model are **skipped** with a reason instead of being
run against X. A path or env model is identified as a catalog model when its
size and SHA-256 match the catalog pin; unknown files match no catalog and are
not skipped by this rule. An explicitly named suite always runs, even when
`--model` belongs to another catalog model, unless the requested engine or a
required runtime library is unavailable (then it is skipped with the reason).
When `--suite all` has no `--model`, each suite resolves its own catalog model
and engine, so one command can run text, embedding, multimodal and image
suites together.

Plain runs exit non-zero when any case fails. `--record-baseline` exits 0 even
when some cases fail because baselines record the truth of that configuration.
`--compare` exits non-zero only on a threshold breach (see below), so a
baseline that already contains a model failure does not fail every later run.

## Suite format

```yaml
suite: text            # must match [a-zA-Z0-9][a-zA-Z0-9._-]*
version: 1             # only version 1 is accepted
description: optional
models:                # hint; `model_hint` is accepted as an alias
  catalog: qwen2.5-0.5b
  env: TINGLY_QWEN
cases:
  - id: en-capital
    tags: [text, en, qa]
    messages:
      - role: user
        content: "What is the capital of France? Answer with only the city name."
    options:
      max_tokens: 8
    checks:
      - type: contains
        name: mentions Paris
        value: Paris
        case_sensitive: false
```

Loading is strict: unknown fields in the suite, case, options, tools, blocks
or checks, and unknown check types fail with the file, case id, check name and
offending field named in the error. Unknown *model hint* keys are accepted so
multimodal hints can add optional keys; the hint fields the runner understands
are:

| Hint field | Meaning |
|---|---|
| `catalog` | Model name from `catalog/models.yaml` |
| `env` | Environment variable holding a local GGUF path; overrides catalog resolution |
| `projector_env` | Environment variable holding the mmproj GGUF. Applies to catalog, path and `env:VAR` models; when unset, a direct-path/env model that matches the hinted `catalog` model (pinned size + SHA-256) falls back to the installed/cached catalog projector. Other models use only the explicit `projector_env` |
| `audio_env` | Environment variable holding a repo-relative audio fixture path that overrides every `{type: audio}` block path in the suite (for example a local recording); unset uses the block paths |
| `adapter_env` | Environment variable holding a LoRA adapter GGUF path; applies to catalog, path and `env:VAR` models |
| `adapter` | Registered adapter name (required with `adapter_env`); case `options.adapter` refers to it |

Any other scalar hint keys are accepted and ignored (kept for documentation).

### Media blocks

A message `content` is either a string or a list of blocks:

```yaml
messages:
  - role: user
    content:
      - {type: text, text: "Describe the image."}
      - {type: image, path: eval/fixtures/x.png}
      - {type: audio, path: benchmark/media/audio-quick-brown-fox.wav}
```

- `type` is `text`, `image` or `audio`; text blocks use `text`, media blocks
  use `path` (field names are stable).
- Paths resolve relative to the repository root and must stay inside it: no
  absolute paths, no `..` segments, no drive prefixes. Files are read at run
  time, not at suite load.
- Each image or audio block is capped at **8 MiB**, matching
  `media.DefaultMaxImageBytes` / `DefaultMaxAudioBytes`. Image paths must end
  in `.png`, `.jpg`, `.jpeg` or `.gif`; audio paths must end in `.wav` (MP3: `.mp3`).
- Media blocks are allowed in `user` messages only (the runtime rule); block
  lists are allowed only in `user` or `assistant` messages.
- In-process, blocks map to `infer.Message.Blocks` (base64 Anthropic-style
  sources). Over `--http`, they map to OpenAI content parts: `text`,
  `image_url` data URI and `input_audio` (`format: wav` for `audio/wav`, `mp3` for `audio/mpeg`).

### Model kinds and adapter skip behaviour

- `kind: chat` (default) uses `messages` and `options`.
- `kind: embed` uses `texts: [...]`. The observation is JSON
  `{"count": N, "dimension": D, "vectors": [[...]]}` so `json_schema`,
  `numeric` (with `field`) and `seed_hash` checks apply.
- `kind: image` uses `prompt`, optional `negative_prompt`, `width`, `height`,
  `steps`, `count` and `options.seed`. The observation is JSON
  `{"count": N, "width": W, "height": H, "pixel_sha256": ["..."], "pixel_stddev": [...]}`,
  where each hash covers the decoded pixels (8-bit NRGBA plus size), so it does
  not depend on the Go release's PNG encoder, and `pixel_stddev` is the
  standard deviation of each image's luma (0–255, one decimal): a `numeric`
  check on it tells a real picture from a blank one on any host. An image
  model passed as a direct path or `env:VAR` is detected from its header
  (a GGUF with no `general.architecture` or an `sd*`/`stable-diffusion*`/
  diffusion-family architecture, or a safetensors file), so it opens the image
  runtime and requires `--library <stable-diffusion.cpp dir or library file>`.

LoRA suites declare `adapter_env` and `adapter` in the hint. Point it at the
adapter GGUF with an environment variable, for example:

```sh
# task eval auto-resolves the catalog model and prepares/uses llama.cpp
export TINGLY_LORA=/path/to/adapter.gguf
task eval SUITE=lora MODEL=qwen2.5-0.5b
# raw CLI with explicit overrides still works
export TINGLY_QWEN=/path/to/qwen2.5-0.5b-instruct-q8_0.gguf
tingly-infer eval --suite lora --model qwen2.5-0.5b \
  --engine llama --library /path/to/llama.cpp/lib
```

The adapter file's SHA-256 is computed at resolution time and pinned in the
load descriptor (the same pattern as the LoRA live test). When `adapter_env`
is unset or empty the suite is **skipped** with a clear reason (exit 0,
`"skipped": true` and `skip_reason` in the JSON); it is not a load error. A
set variable pointing at a missing file is an explicit error. Adapters require
the llama engine; `ENGINE=auto` selects `llama` for suites with an adapter or
projector hint and prepares/uses the managed library. The raw CLI accepts
`--engine llama --library <dir>` (or `--library <dir>` with automatic
selection).

### Case options

Unset options take deterministic defaults: `temperature: 0`, `seed: 42`,
`max_tokens: 64`.

| Option | Type | Meaning |
|---|---|---|
| `max_tokens` | int ≥ 1 | Output budget |
| `temperature` | number 0..2 | Sampling temperature; keep 0 for greedy |
| `seed` | int | Sampler seed; sent on every request (also over HTTP) |
| `stop` | string or list of 1..4 non-empty strings | Stop sequences; passed to `ChatOptions.Stop` and the HTTP `stop` field |
| `tools` | list of OpenAI tool definitions | `type`, `function.name`, `function.description`, `function.parameters`, `function.strict`; parameters stay raw YAML so malformed schemas can be tested |
| `tool_choice` | string or function object | `auto`, `none`, `required`, or `{type: function, function: {name: ...}}` |
| `thinking_budget` | int ≥ 0 | **0 disables thinking; a positive value enables thinking with that token budget.** Mapped to `EnableThinking = budget > 0` and `ThinkingBudget = budget`. Over `--http` a positive budget is refused (the worker route has no budget field). |
| `response_format` | object | `{type: json_object}` or `{type: json_schema, schema: {...}}`. JSON Schema uses the framework subset below; `response_format` schemas are also compiled by the backend's strict grammar, so keep them to keywords it enforces (type, properties, required, additionalProperties, enum, items) |
| `adapter` | string | Configured LoRA adapter name; empty runs the base model |
| `adapter_scale` | number 0..16 | Multiplier for the adapter delta: `0` equals the base model, `1` is full strength. Default is `1` when `adapter` is set. Sent as `ChatOptions.AdapterScale` |

### Expecting errors

`expect_error: "<substring>"` on a case turns it into a rejection test: the
request must fail with an error whose message contains the substring
(case-insensitive). Matching passes the case (with a synthetic `expect_error`
check); success or a different error fails it. `checks` are not evaluated on
rejection cases.

## Checks

Every check has a human-readable `name` (unique within a case) and a `type`.
Fields not used by a type are rejected at load time.

| Type | Fields | Passes when |
|---|---|---|
| `exact` | `value`, optional `case_sensitive` (default true), optional `field` | Trimmed answer equals trimmed `value` (outer whitespace ignored) |
| `contains` | `value` (must be non-empty), optional `case_sensitive` | Answer contains `value` |
| `regex` | `pattern` (or `value` as pattern), optional `field` | Go RE2 matches the answer |
| `echo` | `value` and/or `values` (accepted variants), optional `whole`, optional `field` | The answer echoes one accepted value after tolerant normalisation (see [Deterministic cases](#deterministic-cases)): case, whitespace, punctuation (ASCII and CJK), Markdown emphasis and full-width forms are ignored, and the value must appear as a whole word (`2` matches "The answer is **2**.", "答案是２" and the result in "1+1=2", not "12", "2.5" or an operand as in "2+1"; next to CJK text no word boundary is needed). With `whole: true` the normalised answer must equal a value, so a restatement fails. List spelling variants (`北京`, `Beijing`) in `values` |
| `json_schema` | `schema` (inline JSON Schema) | A complete JSON value matching the schema's expected top-level shape in the answer validates against `schema` for object schemas (an array before a valid object is skipped; nested values inside a wrong-shape container are not used; a wrong-shape or rejected fenced value does not stop scanning later prose/fences, and malformed/truncated fence contents are scanned separately from text after the closing fence); scalar/non-object schemas require the whole trimmed answer to parse as one JSON value, including untyped keyword-only root schemas (e.g. `{minLength: 5}`, `{items: ...}`) and `not`-only root schemas |
| `tool_call` | `tool`, optional `args`, optional `validate_schema`, optional `strict_args` | At least one returned call has that name and arguments containing every expected key (nested objects match as subsets, arrays and scalars are equal, numbers compare numerically); with `validate_schema: true`, every returned call with that name must have a JSON-object arguments value validating against the named tool's declared `options.tools[].function.parameters` schema (see below), and `strict_args` applies to every such call too |
| `numeric` | `target`, `tolerance` (≥ 0), optional `field` | Extracted finite number is within `± tolerance` (inclusive). Without `field`, explicit answer cues (`answer`/`答案`, including underscore labels like `final_answer`) win, using the first standalone token after the last such cue in the same sentence; otherwise the last secondary word cue (`result`/`results`/`total`/`结果`, excluding identifiers like `subtotal`) or equation cue (`equals`/`=`/`等于`, excluding comparisons like `>=`) selects its first standalone token in the same sentence / lone-result side; else the first standalone token. Standalone means not preceded by an ASCII letter, digit or underscore (except a leading-dot decimal like `.5`), not a hyphenated-name suffix like `GPT-4`, and not part of a dotted version like `1.2.3`; trailing unit letters like `42ms`/`3.5s` are allowed, while radix prefixes, incomplete exponents and ordinals are not. With `field`, a JSON path. `NaN`/`Inf` strings (with `field`) and overflowing literals are rejected; a selected literal or field value outside float64 range fails with a range error (`out of range`) |
| `max_tokens` | `finish_reason` (`stop`/`length`/`tool_calls`), `min_tokens`, `max_tokens` | All set conditions hold on `finish_reason` and completion tokens |
| `seed_hash` | optional `count` (2..10, default 2), optional `value` (64-hex sha256) | Every repetition produced the same canonical output hash; if `value` is set, the hash equals it |

Any check may set `host: <os>-<arch>-<profile>` (for example
`linux-amd64-cpu`, the host key described under baselines) to pin it to the
host its value was recorded on. Image pixel hashes need this: sd.cpp's CPU
kernels produce different pixels on darwin/arm64 than on linux/amd64. On
another host the check is reported as skipped (`"skipped": true`, counted as
passed), except that `seed_hash` still requires every run to agree; on the
recorded host, or when the run's host is unknown, it is compared as usual.

`field` is a dot-separated JSON path into the answer's JSON value (for
example `answer`, `order.items.0`). For object schemas the JSON value is
extracted from the whole answer, a fenced code block, or the first complete
JSON value in prose whose top-level shape is accepted by the root schema (a
numeric first path segment may be an array index or an object key (for example
`0.value`), so both roots are accepted, and extraction continues to a later
container when the first one lacks the field; non-numeric paths stop at the
first matching container); a wrong-shape container appearing before a valid
one is skipped as a whole (including a fenced wrong-shape or rejected value,
which does not stop scanning later prose or fences), and values nested inside
malformed or truncated containers are not used: prose `{`/`[` that do not
begin JSON are skipped, malformed object keys with digits, dots, spaces,
quoted segments, unbalanced quotes, full-width colons or another opener still
count as container attempts when followed by a JSON-looking value (a number
must be a complete JSON number, not a prose word after a digit) so nested
values are not extracted from them, and a container opener swallowed inside a malformed
candidate's string state resumes there, so quoted stray braces before a later
complete value are found while malformed or truncated JSON containers are not
entered.
Scalar and other non-object schemas
(`integer`, `string`, `array`, scalar `enum`/`oneOf`/`anyOf`, untyped
keyword-only schemas such as `{minLength: 5}` or `{items: ...}`, and
`not`-only schemas) require the whole trimmed answer to be one JSON value, so
`42 because ...`, a prose/fenced array for `{minLength: 5}`, or a fenced
scalar does not pass. In an explicit union that accepts both containers and
scalars, fenced and prose extraction applies only to object/array candidates;
scalar candidates still require the whole trimmed answer so a fenced scalar
fails consistently.
Without `field`, `numeric` selects among standalone numeric
tokens: a literal not preceded by an ASCII letter, digit or underscore (so
`Qwen2.5` and `GPT-4` do not contribute `2.5` or `-4`) and not part of a dotted
version like `1.2.3`; leading-dot decimals (`.5`) and trailing unit letters
(`42ms`, `3.5s`) are allowed, while sentence punctuation or ellipses before a
number (`Result.42`, `...42`) still yield the digits after the dot; radix
prefixes (`0x2A`, `-0b101`, `0o17`), incomplete exponents (`1e`) and ordinals
(`2nd`) are not standalone numbers. Explicit `answer`/`答案` cues
(including underscore labels like `final_answer` and `answer_value`) take
precedence over secondary `result`/`results`/`total`/`结果` cues (including
`total_count` but not identifiers like `subtotal`), so a trailing `Total time:
3` does not replace `The answer is 42`. Cue lookup is bounded to the cue's own
sentence, so a later sentence's numbers do not satisfy an earlier cue (for
example `Result is unknown. 10 - 8 = 2` falls through to the equation and
selects 2); label separators such as `Answer:\n42` or `Answer:\nThe value is
42`, abbreviation dots such as `approx. 42`, and leading-dot decimals such as
`.5` stay in the cue's sentence. For secondary word cues and equation cues, considered from right
to left: a word cue uses the first standalone token after it in the same
sentence; otherwise an equation cue (`equals`, `=`, `等于`; comparisons such
as `>=`, `!=` and `==` are excluded) picks the lone-result side: the side
with fewer standalone tokens, ties preferring the right side, with sentence
punctuation bounding both sides and trailing comma/colon bounding only the
right side, so both `17 + 25 = 42` and `42 = 6 * 7` select 42. An equation in a
trailing explanatory clause after comma/colon or an opening parenthesis with
prose words (`42 (check: 10 - 8 = 2)`, `42, and note 1 + 1 = 2`, or CJK prose
such as `总计 42（检查：10 - 8 = 2）`) yields the last standalone token before
that clause (or falls back to normal side selection when no number precedes
the clause, as in `（检查 10 - 8 = 2）`), and an equation only supersedes an
earlier secondary word cue in the same sentence. If no cue applies, the first
standalone token is used. This keeps simple answers such as `42` and
`The answer is 42.`, lets a final answer after reasoning win, and ignores
numbers in trailing parentheticals or unit conversions. A selected overflowing
literal fails with a range error mentioning the literal instead of a misleading
"no number found". `numeric` targets/tolerances and extracted values must be
finite; `NaN`/`Inf` strings and overflowed numbers fail the check. JSON Schema
`type: integer`, numeric bounds (`minimum`, `maximum`, `exclusiveMinimum`,
`exclusiveMaximum`), `enum`/`const` and `uniqueItems` compare JSON numbers as
exact arbitrary-precision decimals using sign, significant digits and decimal
exponent, so boundaries beyond float64 precision (such as `0.1` or
`9007199254740993`) are exact and enormous exponents such as `1e999999999` are
compared without materialising powers of ten. Schema YAML numbers are preserved
as literal JSON numbers rather than decoded through float64 for `json_schema`
checks, `options.response_format.schema` and
`options.tools[].function.parameters`, so exact-decimal bounds and huge
exponents such as `1e400` reach the validator and runtime unchanged (quoted
scalars stay strings). Schema integer keywords (`minItems`, `maxItems`,
`minLength`, `maxLength`, `minProperties`, `maxProperties`) also parse exact
decimals: exact integers such as `1e2` are accepted, while fractional,
negative or out-of-range values are rejected with an explicit `out of range`
diagnostic rather than a generic integer error. YAML anchors/aliases and merge
keys (`<<`) are expanded with YAML override precedence, duplicate mapping keys
are rejected, and alias expansion is bounded to prevent bombs.

The JSON Schema validator supports the deterministic subset: `type` (string or
array), `properties`, `required`, `additionalProperties` (boolean or schema),
`items`, `minItems`, `maxItems`, `uniqueItems`, `minProperties`, `maxProperties`,
`minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `exclusiveMinimum`,
`exclusiveMaximum`, `enum`, `const`, `anyOf`, `oneOf`, `allOf`, `not`, boolean
schemas, and the annotations `$schema`, `$id`, `title`, `description`,
`default`, `examples`, `$comment`. Any other keyword (for example `format` or
`$ref`) is rejected at load time with the path and keyword.

`seed_hash` hashes the visible answer followed by each tool call's name and
canonical (key-sorted, whitespace-free) argument JSON; tool call IDs are
excluded. The same hash is stored as `output_sha256` in reports and baselines.

### Schema-validated tool arguments

By default a `tool_call` check only checks the tool name and the subset in
`args`, so extra or echoed keys pass. Two optional booleans make the check
stricter without changing existing checks:

- `validate_schema: true` resolves `tool` in the case's `options.tools` and
  validates the matched call's argument object against that function's
  `parameters` JSON Schema with the same deterministic subset validator as
  `json_schema`. Wrong types, missing `required` fields, `enum`/bounds
  violations and undeclared keys are rejected; a schema echo such as
  `{"city":"Paris","type":"object","required":["city"],...}` fails under a
  closed schema. Extra keys are rejected only when the schema says
  `additionalProperties: false` (or another explicit `additionalProperties`
  constraint); an open schema still allows extra keys, per JSON Schema
  semantics. Missing tool declarations, a missing `parameters` schema and
  unsupported schema keywords are suite load errors.
- `strict_args: true` additionally opts into a closed-world check: every object
  key at every level (including nested objects and array items) must be named
  in the schema's `properties`, even when the schema leaves
  `additionalProperties` open (or sets it to `true`/a schema). Properties
  declared by applicable `allOf` children and validating `anyOf`/`oneOf`
  branches count, and nested checks follow the same combinators. Unconstrained
  subtrees are not closed-world checked: an array without an `items` schema,
  an `items` or property schema that is boolean `true` or empty `{}` (including
  empty `properties: {}` or no-op `minItems: 0`/`minProperties: 0`/
  `minLength: 0`), and combinators with an unconstrained allOf/anyOf/oneOf
  branch accept arbitrary nested keys just as `validate_schema` does. It
  requires `validate_schema: true`.

The `args` subset check, when present, still runs after schema validation.
Hard-check gating treats `tool_call` the same whether or not these fields are
set.

## Baselines and fingerprints

Baselines are committed at
`eval/baselines/<suite>.<model>.<engine>-<version>.json`, for example
`text.qwen2.5-0.5b.llama-b13865.json` or
`embed.bge-small.llama-b13865.json`. Each file contains the score summary
(passed/failed, per-tag counts, hard-check counts), per-case results with every
check outcome and the output preview/hash, and a `fingerprint`:

```json
"fingerprint": {
  "model_name": "qwen2.5-0.5b",
  "model_family": "qwen2",
  "model_sha256": "ca59ca7f...",
  "quant": "Q8_0",
  "engine": "llama",
  "engine_version": "b13865",
  "go_version": "go1.26.12",
  "runtime_version": "tingly-infer dev (commit unknown, built unknown)",
  "config": {
    "mode": "in-process", "backend": "llama", "compute_quant": "gguf",
    "context": 2048, "count": 1, "default_temperature": 0,
    "default_seed": 42, "default_max_tokens": 64
  },
  "hardware": {
    "cpu_model": "Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz",
    "cores": 80, "ram_bytes": 265764175872, "gpu": "none"
  },
  "os": "linux/amd64",
  "os_version": "Ubuntu 24.04.1 LTS (Linux 6.8.0)",
  "arch": "amd64",
  "date": "2026-12-17T12:19:00Z"
}
```

### Self-describing artifacts

All evaluation and benchmark artifacts share the same metadata model from
[`internal/artifact`](../internal/artifact/artifact.go): the top-level
`"schema"` names the artifact kind and version (`tingly-infer/eval-baseline-v1`,
`tingly-infer/eval-perf-v1`, `tingly-infer/eval-report-v1`,
`tingly-infer/eval-comparison-v1`, `tingly-infer/bench-mlx-v1`,
`tingly-infer/backends-v1`, and the bench JSONL kinds `suite-v1`/`capitals-v1`),
and every artifact carries the shared `fingerprint` object. The optional
fields above (`model_name`, `model_revision`, `model_family`, `model_file`,
`go_version`, `module_version`, `os_version`, `arch`) were added to the original
eval fingerprint; older committed files that omit them remain readable,
comparable and displayable, and optional fields are only compared when both
sides recorded them. The shared host probes also fill macOS CPU model, total
memory, OS version/build, load average and process RSS/peak RSS without cgo.
Detailed model metadata uses the same `artifact.Model` block as eval-perf and
bench-mlx. The shared format is documented in
[`.design/benchmarks.md`](../.design/benchmarks.md#自描述产物统一元数据).

### Versioned filenames and retention

The filename carries the engine and its version so an engine upgrade never
overwrites the previous result:

| Engine | `engine_version` | Example filename |
|---|---|---|
| `llama` | llama.cpp release/build tag from the managed path `lib/<tag>/<target>`, else the binding pin | `embed.bge-small.llama-b13171.json`, `embed.bge-small.llama-b13368.json`, `embed.bge-small.llama-b13865.json` |
| `sdcpp` | stable-diffusion.cpp version/commit (or pinned release tag) | `image.sd-turbo.sdcpp-master-1247-bb5af6a.json` |
| `http` | `unknown` (the worker API does not expose its engine version) | `cli_suite.served.http-unknown.json` |

Hardware, OS, quantization and run config stay in the fingerprint instead of
the filename: they differ across machines and are warnings, while the engine
version is the upgrade axis whose history must be retained. The key is
sanitized to `[A-Za-z0-9._-]`; an unknown version becomes `unknown`.

Recording into a directory writes the versioned filename for each suite, so
recording with llama.cpp `b13865` after `b13368` adds a new file next to the
old one. Passing an explicit `.json` path (or an existing regular file) writes
that exact path. Re-recording the same engine version updates that version's
file; old results remain in their existing versioned files. Recording an older
engine version again needs a binary whose binding accepts that engine build
(the current llama.cpp binding rejects mismatched library versions).

Default `--compare` resolves the baseline without `--baseline` by ranking the
versioned baselines for the same suite and model (newest `date` first within a
rank):

1. same engine, `engine_version` and host;
2. same engine and host, another version;
3. same engine and version on another host;
4. same engine, any version or host;
5. another engine;

then the legacy unversioned `<suite>.<model>.json`, when present.

The *host* is `<os>-<arch>-<profile>` (for example `linux-amd64-cpu` or
`darwin-arm64-metal`). The profile is the llama.cpp runtime's device profile:
a managed `lib/<version>/<target>` runtime for Metal, CUDA or Vulkan offloads
layers the same way `serve` does (Metal plans unified memory itself, CUDA and
Vulkan offload every layer) and records `config.profile`; CPU runs record no
profile and count as `cpu`. Different hardware legitimately changes greedy
outputs, so recording into a directory whose canonical file was recorded on
another host writes a host-qualified file instead of overwriting it:
`<suite>.<model>.<engine>-<version>.<host>.json`, for example
`thinking.qwen3-0.6b.llama-b13368.darwin-arm64-metal.json`.

When the selected baseline comes from another host, the per-field machine
warnings (OS, arch, Go version, hardware, library, profile) collapse into one
line, `baseline from a different host/engine (linux/amd64 cpu vs darwin/arm64
metal); output diffs expected, pass rate compared only`, output changes are
not counted, and the comparison gates only on pass count and hard checks.

When the version differs, the run prints a `note:` line naming the missing
current key and the selected file/version, and fingerprint warnings report the
`engine_version` mismatch. Comparisons always apply thresholds to the selected
file; they never rewrite it. If no baseline matches, the run fails and names
the exact path it looked for.

The committed baselines were migrated on 2026-12-18 to versioned filenames:
the earlier llama.cpp
baselines record `b13171` (kept alongside the new `b13368` embed baseline), and
the image baseline records stable-diffusion.cpp `master-1247-bb5af6a`. On
2027-01-02 the llama.cpp `b13865` baselines were recorded for every llama suite
(`smoke`, `text`, `json`, `tools`, `thinking`, `embed`, `lora`, `vision`,
`audio`, `ocr` GLM-OCR and `ocr` Qwen3-VL-2B; Qwen2.5-VL-3B was not cached on
the recording host and keeps its `b13368` baseline) with identical case outputs;
older `b13171`/`b13368` files remain for comparison.

A LoRA baseline also records `adapter_sha256`; projector models record
`projector_sha256`. Fingerprint mismatches and missing fields (including a
baseline without a fingerprint) print `warning:` lines in the table and appear
as `fingerprint_warnings` in the JSON; they **never** block a comparison or
change the exit code. The `date` is ignored when comparing.

Missing-field warnings only apply to fields meaningful for the run kind:
`quant` is required for GGUF text engines (`llama`) but empty
`quant` is valid for image (`sdcpp`) and HTTP worker baselines, and for HTTP
runs `model_sha256`/`quant` are optional local enrichment (compared only when
both sides recorded a value). Image baselines therefore do not warn about an
empty `quant`, and their `config` records only image-relevant fields (`mode`,
`engine`, `count`, `default_seed`) rather than text backend, quantization,
context or chat defaults.

### Comparison thresholds

`--compare` prints per-case deltas (`same`, `improved`, `regressed`, `new`,
`missing`, output changed, check transitions) and fails (exit 1) when:

1. **Hard checks** — `json_schema` and `tool_call` — regress: any hard check
   that passed in the baseline must still pass (removing/changing its type also
   breaches), the hard-check pass count may not drop, and if the baseline hard
   checks were 100% the current run must stay 100%. A baseline with zero hard
   checks cannot bypass the gate: if the current run has any hard check and one
   fails, the comparison breaches (`baseline has no hard checks; current hard
   checks must be 100%`).
2. **Pass count drops** for the suite: non-hard checks only gate through the
   number of passing cases.
3. Output changes are reported (`output changes N`, per-case flag) but are not
   a breach; the same is true for fingerprint warnings.

## Comparing baselines

`tingly-infer eval-report` (`task eval:report`) is a read-only reporting
command that compares any number of committed or ad-hoc baselines and prints a
table. It never rewrites the inputs.

```sh
# Default: every eval/baselines/*.json and eval/perf/*.json.
# auto prints the aligned table on an interactive terminal and Markdown when
# piped, redirected or writing with --out.
task eval:report

# Compare two engine versions of the same suite and model
task eval:report -- \
  --files 'eval/baselines/embed.bge-small.*.json' \
  --label before=eval/baselines/embed.bge-small.llama-b13171.json \
  --label after=eval/baselines/embed.bge-small.llama-b13368.json

# Two chosen quality baselines with clear labels
task eval:report -- \
  --files eval/baselines/embed.bge-small.llama-b13368.json,new/embed.json \
  --label before=eval/baselines/embed.bge-small.llama-b13368.json \
  --label after=new/text.json

# Per-case pass/fail matrix (union of case ids, "-" when a baseline lacks a case)
task eval:report -- --files 'eval/baselines/text.qwen2.5-0.5b.*.json' --cases

# Performance baselines as CSV written to a file
task eval:report -- --files 'eval/perf/*.json' --format csv --out .local/perf.csv

# Glob + positional labels, JSON for scripting
task eval:report -- --files 'eval/baselines/*.json' --files 'eval/perf/*.json' --format json
```

Flags:

| Flag | Meaning |
|---|---|
| `--files <path\|glob>` | Baseline files or globs; repeatable or comma-separated (a value is tried as one path/glob first, so filenames containing commas work; otherwise commas separate patterns). Defaults to `eval/baselines/*.json` and `eval/perf/*.json` |
| `--label <spec>` | Column/row label: `NAME=PATH\|GLOB` maps an explicit label to selected files, or plain `NAME` values apply positionally in `--files` order. Unlabelled files use their filename stem. Repeatable (comma-separated plain names allowed) |
| `--format auto\|table\|md\|csv\|json` | Output format. `auto` (default) prints an aligned terminal table when stdout is an interactive terminal and Markdown when piped, redirected, or using `--out`; `table` forces the aligned terminal layout; `md`, `csv`, `json` force that format |
| `--out <file>` | Write to a file instead of stdout (`-` writes stdout) |
| `--cases` | Quality baselines: print per-case pass/fail matrices (one table per suite) instead of the summary table |

Baseline kind is auto-detected from the top-level `schema`
(`tingly-infer/eval-baseline-v1` for quality baselines,
`tingly-infer/eval-perf-v1` for performance reports,
`tingly-infer/bench-mlx-v1` for MLX graph benchmarks,
`tingly-infer/tokenizer-bench-v1` for tokenizer benchmarks and
`tingly-infer/asr-bench-v1` for Whisper transcription benchmarks; schema-less
legacy bench-mlx JSON files are also accepted and marked `legacy`). Malformed
files and unknown schemas are rejected with the file path in the error. When
one invocation mixes kinds, the terminal table and Markdown split into a
quality section, a performance section and benchmark sections, and JSON carries
them under `quality`, `perf`, `bench`, `tokenizer` and `asr`. CSV holds exactly
one table, so mixing kinds with `--format csv` is rejected with a clear error:
select one kind with `--files` (for example `--files 'eval/perf/*.json'`) or use
`--format md`/`json`.

MLX benchmark reports (written by `task bench:mlx` to
`eval/perf/<model>.<hardware>-mlx-<version>-<threads>t.json` unless `MLX_OUT` is
set) show the model/repo/revision/family/quantization, engine version, OS
version, hardware and service config header lines, plus per-prompt `ttft_ms`,
`prefill_tokens_per_second`, `decode_tokens_per_second`, `mlx_peak_mib` and
`rss_peak_mib` metrics (single sample each).

Whisper transcription reports (written by `task whisper:bench` to
`eval/perf/<model>.<hardware>-whisper-<release>-<threads>t.json`) show the
whisper.cpp release and library load time, model/quant/runtime, hardware,
load average and config, plus per-fixture `load_ms`, `transcribe_ms`,
`real_time_factor`, `total_real_time_factor`, `words_per_second` and the
process `peak_rss_mib`. See [`script/asrbench/README.md`](../script/asrbench/README.md).

Quality tables have one row per baseline file with its label (duplicate labels
get `#2` suffixes in Markdown/terminal/CSV too), filename, suite,
model, OS, hardware summary, engine, engine version, quant, backend, context,
`passed/total`, pass percentage, hard-check `passed/total`, and per-tag counts
sorted by tag (`tag=passed/total`). The engine version column (JSON
`engine_version`) makes old and new baselines of the same suite and model easy
to compare side by side. `--cases` groups cases by suite and unions case ids across
the suite's baselines, using `-` where a baseline has no result for a case.

Performance tables list every metric as a row (cold start, 16/128/1024 TTFT,
decode tok/s, RSS, model switch, concurrency degradation, cache benefit, disk
and stability) and one column per performance baseline. Each cell shows the
median with the observed min-max spread; millisecond rows whose median reaches
1 s are shown in seconds (`s`) with the unit column making the choice explicit.
Hardware, engine, engine version, load average and config header lines appear
above the Markdown table, and the raw fingerprint/model/config remain available
in JSON. Performance report filenames also include the engine version
(`eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json`), so a new
engine build is recorded alongside the old report.

The `table` format is the compact terminal view: quality rows show label,
suite, model, pass counts, hard checks, engine, engine version, quant, backend and context in
aligned columns with the file, OS, hardware and tags indented below each row;
`--cases` prints aligned per-suite case matrices; performance rows use aligned
columns with the baseline header lines above them. `--format md` remains the
portable Markdown form to paste into issues or commit as a report.

Output is deterministic: baselines are sorted by label, then suite, then model,
and duplicate labels get `#2`, `#3` suffixes in every table and CSV (JSON keeps
the original `label` and the unique `column`). No timestamps are added beyond
those recorded by the baseline files. CSV uses standard quoting/escaping and a
stable header row; JSON uses the `tingly-infer/eval-comparison-v1` schema.

## Performance and MLX benchmarks

The local performance track and the MLX Go-graph benchmark share the same
unified entry and resolution:

```sh
# Performance only on llama.cpp (auto needs an installed library; there is no pure-Go engine)
task eval SUITE=perf
# Run llama.cpp performance and compare with a committed report
task eval SUITE=perf ENGINE=llama PERF_COMPARE=eval/perf/qwen2.5-0.5b.apple-m2-max-llama-b13368-8t.json
# Quality suites plus performance in one command
task eval PERF=1
# MLX benchmark on macOS arm64 (GPU default, CPU reference optional)
task eval ENGINE=mlx
task eval ENGINE=mlx MLX_DEVICE=cpu OUT=.local/bench-mlx-cpu.json
```

Performance reports keep their versioned paths under `eval/perf/`; MLX
reports share the versioned `eval/perf/` path and `tingly-infer/bench-mlx-v1`
metadata format (`OUT`/`MLX_OUT` override). The legacy `task eval:perf` and
`task bench:mlx` names forward to `task eval` with the same options.

## Deterministic cases

Greedy decoding is deterministic on one host, but tiny models (Qwen2.5-0.5B,
Qwen3-0.6B) often choose between two tokens that are a fraction of a nat
apart. Another CPU, Metal, CUDA or a llama.cpp upgrade changes the logits by a
few ULPs and flips those choices. A case whose verdict hinges on such a
near-tie fails on one host and passes on another, which tells nothing about
the runtime. Cases are therefore deterministic by construction:

1. **Verify structure first.** Prefer checks the runtime guarantees:
   `json_schema`, `tool_call` with `validate_schema`, `max_tokens` and
   `finish_reason`, stop-sequence truncation, no leaked `<think>` tags.
2. **Ask for an echo when content matters.** If the check needs the model's
   text, make the prompt state the answer and ask the model to repeat it
   ("只回复数字 2，不要输出其他内容。", "A cow says moo. What sound does a cow
   make?", "10 is greater than 3, so the answer is true."). The case still
   tests the behaviour it is named after (thinking toggles, budgets, stop
   sequences, boolean schema output) without testing a 0.5B model's
   arithmetic or trivia.
3. **Match tolerantly.** Use `echo` (or a regex with optional spacing) instead
   of `exact`: case, whitespace, punctuation, Markdown, full-width forms,
   optional restatement and CJK/ASCII variants (`values: [中国, 中华人民共和国,
   China]`) do not change the verdict. Keep `exact` for values a grammar or
   schema fixes (`const`, enums) and for case-sensitive instructions
   (uppercase HELLO uses a regex).
4. **Leave exact text to same-host baselines.** The committed baseline stores
   each case's output and its hash; `--compare` on the recording host reports
   every output change (`output changes N`), so byte-level drift is still
   visible without making a suite check depend on it.

Measure a case before relying on it: `go run ./script/evalmargin -model
<gguf> -lib <llama.cpp dir> eval/suites/<suite>.yaml` reruns every text-only
chat case with logprobs and prints the smallest gap between the chosen token
and the runner-up. A gap under ~2 nat is a near-tie; it is harmless when both
tokens pass the check (`"Paris"` vs `" Paris"`, `" colours"` vs `" colors"`)
and must be designed out when the runner-up would fail it. Thinking-on and
tool cases are not measured (the runtime withholds logprobs for reasoning and
tool syntax), and the stop decision after the last visible token is not
covered, so keep those cases structural.

On 2026-12-29 this rule replaced the known misses `text/en-qa-animal`
("Baa!": "aa" led "rr" by 0.17 nat), `json/json-bool` (`false` led `true` by
0.32 nat), `thinking/on-budget-48-add-zh` and the cross-host miss
`thinking/off-add-zh` (both "1": EOS after the first "1" trails "+" by ~0.4 nat
on CPU, Metal picks EOS). Measured on linux-amd64 CPU, the rewritten text,
json and thinking-off prompts have no gap under 1.7 nat whose runner-up would
fail the check ("只回复数字 2" leads by 16 nat); thinking-on cases cannot be
measured and rely on the same echo prompt. `script/validate` no longer lists
any of them as known issues.

## Hold-out rule

Committed suites are visible regression suites: fix bugs and prompts openly and
re-record baselines explicitly. Do not tune prompts or checks against a
*baseline* so that a failing model regresses silently; a baseline records the
truth of its configuration, failures included. When evaluating a model or
configuration that was not seen while authoring the suites, run the suites
as-is and report the result; keep any private hold-out prompts out of this
repository until release, and add a new fresh suite (with new ids) instead of
editing old cases to move the score.

## Current suites

| Suite | Cases | Models (baselines) | What it covers |
|---|---|---|---|
| `text` | 20 | `qwen2.5-0.5b` | zh/en QA, arithmetic, rewriting, instruction following |
| `json` | 12 | `qwen2.5-0.5b` | schema-valid JSON with field value checks; `response_format` |
| `tools` | 20 | `qwen2.5-0.5b` | single/multi tool calls, required/forced/auto modes, schema-validated arguments, malformed-schema rejection |
| `smoke` | 4 | `qwen2.5-0.5b` | fast cross-suite subset used by `script/check eval` |
| `thinking` | 20 | `qwen3-0.6b` | thinking on/off, reasoning budget enforcement, stop sequences |
| `embed` | 9 | `bge-small` | embedding shape, determinism and pinned coordinates |
| `lora` | 18 | `qwen2.5-0.5b` | LoRA adapter effect and scale-zero equivalence to the base model |
| `vision` | 16 | `smolvlm-256m` | SmolVLM colour, shape and yes/no questions over tiny PNG fixtures |
| `audio` | 13 | `lfm2-audio` | LFM2-Audio transcription and comprehension over the committed WAV |
| `image` | 8 | `sd-turbo` | SD-Turbo fixed-seed PNG hashes and output shape |
| `ocr` | 8 | `glm-ocr`, `qwen3-vl-2b`, `qwen2.5-vl-3b` | GLM-OCR text, field and table extraction over committed PNG fixtures (general-vision and 3B alternatives retained) |

There is no pure-Go engine: every suite needs the llama.cpp or
stable-diffusion.cpp library (CI and tests without native libraries use the
vdevice simulator, which is a prediction and never produces quality
baselines). Committed baselines currently cover llama.cpp for `bge-small`
(`llama-b13171` and `llama-b13368`), `qwen2.5-0.5b` (LoRA on `llama-b13171`;
text, json, tools and smoke on `llama-b13368`), `qwen3-0.6b` (thinking,
`llama-b13368`), `smolvlm-256m`,
`lfm2-audio` and `glm-ocr` / `qwen3-vl-2b` / `qwen2.5-vl-3b` (`llama-b13171` or
`llama-b13368`), and stable-diffusion.cpp (`sdcpp-master-1247-bb5af6a`) for
`sd-turbo`. The `text`, `json`, `tools`, `smoke` and `thinking` baselines were
first recorded on the removed GoInfer engine and re-recorded on llama.cpp
`b13368` CPU on 2026-12-28. Text, json and thinking were re-recorded on
2026-12-29 after the cases were made deterministic (see
[Deterministic cases](#deterministic-cases)): smoke 4/4, text 20/20, json
12/12, tools 20/20, thinking 20/20. The reasons for each rewritten case are in
comments in the suite files. See
[`eval/suites/README.md`](suites/README.md) for per-suite env variables and
assets.

This table is checked against `eval/suites/*.yaml` and `eval/baselines/*.json`
by `TestReadmeCurrentSuitesTableMatchesFiles`; update it when adding or
changing suites or committing baselines.
