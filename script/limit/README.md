# Limit stress suite

`script/limit` pushes a real `tingly-infer` worker to its configured limits and
reports where it breaks or degrades. It builds the worker, launches one worker
per scenario with a generated `InferenceService` YAML, drives real HTTP
requests against it, samples `/metrics`, `/healthz` and `/debug/requests`, and
writes a pass/fail table plus `report.json` under `.local/limit/<timestamp>/`.

It runs the worker on llama.cpp (`-lib auto`: YZMA_LIB or the managed `lib/` pack, so `task llama:fetch` first) or on the vdevice simulator (`--vdevice`, no native library), and uses only the standard library (plus the
repository's `internal/observe` parser), so it builds with `CGO_ENABLED=0`.

```sh
task limit                                     # all six scenarios (~2.5 min on CPU)
task limit -- --list                           # scenarios, knobs and defaults
task limit -- --only context,long              # pick scenarios
task limit -- --only concurrency --concurrency-clients 16
task limit -- --only mixed --duration 30s
task limit -- --only context --context-prompt 7900
task limit -- --dry-run                        # print worker YAML and commands only
task limit -- --vdevice 2x-rtx4090-pcie4         # simulated GPUs (experimental vdevice), no llama.cpp needed
```

The default model is `$TINGLY_QWEN`, then `.local/qwen.gguf`. Prepare it with
`task example:qwen:fetch` or set `TINGLY_QWEN`. Results go to
`.local/limit/<timestamp>/report.json` and `summary.txt`; pass `--out DIR` to
choose a directory.

## Scenarios

| Scenario | Worker config | What it drives and checks | Relevant knobs |
|---|---|---|---|
| `context` | context 8192, parallel 1 | Calibrates a ~7900-token prompt with the real tokenizer, sends it with `max_tokens` omitted so the full remaining window is the output budget, requires a clean stop/`length` finish, measures prefill time and peak RSS, and probes an over-window request for `400 context_length_exceeded`. | `context`, `defaultMaxTokens`, `contextOverflow`, `--context-prompt` |
| `concurrency` | context 2048, parallel 4, queue 8, queueTimeout 30s | 16 simultaneous streaming clients (parallel + queue + 4): expects 12 admitted and 4 `429` with `Retry-After`, verifies the server's `admission_rejected` counter matches, peak active/queued stay within bounds, queue waits and tail TTFT are recorded, and goroutines/fds return to baseline. | `parallel`, `queue`, `queueTimeout`, `--concurrency-clients` |
| `long` | context 2048, parallel 1, queue 1 | Streams a 512-token generation to `finish_reason=length`, then starts a second stream and cancels it as soon as the first content delta arrives. Verifies the abort, slot release, `canceled` outcome counter and a healthy follow-up request. | `max_tokens`, `context`, `timeout`, `--long-tokens` |
| `batch` | context 2048, parallel 4, queue 8 | Sends a 32-item `POST /v1/batches` request and checks order, per-item usage and finish reasons; then verifies 1025 items are rejected (400, max 1024) and a body over 1 MiB is rejected (400, max 1 MiB). | `maxBatchItems`, `maxBatchBytes`, `parallel`, `queue`, `--batch-items` |
| `memory` | context 256, parallel 2, queue 2, sessions 2, KV offload 3 MiB host (2 MiB under `--vdevice`) / 16 MiB disk, shared host ledger 16 MiB | Churns explicit sessions to force eviction into the offload tier, a spill to disk and restore on reuse; checks offload/restore and, when a disk tier is configured, at least one disk-spill witness counter move (fails with a clear reason when no spill occurred; a host-only config with no disk tier does not require a spill), host/disk offload stay within budget, no OOM, and the private offload directory is empty after exit. | `sessions`, `kvOffloadMiB`, `kvOffloadDiskMiB`, `kvOffloadHostLimitMiB` |
| `mixed` | context 1024, parallel 4, queue 8, sessions 2, KV offload 16/32 MiB, 12 clients + bursts + batches | All of the above simultaneously for `--duration` (default 60s): near-context requests, short/long streams, mid-stream cancellations, explicit session churn, a 16-client burst, and batches. Checks zero unexpected errors, every workload class ran, offload moved, admission bounds held, and the worker drained and exited cleanly. `context 1024` is used because `(parallel 4 + sessions 2) * 1024 = 6144 <= 8192` positions. | `context`, `parallel`, `queue`, `sessions`, budgets, `--duration` |

Each scenario launches its own worker and runs with `-lib auto`
by default (the managed llama.cpp pack, failing clearly when it is missing).
Pass `--lib PATH` for a specific llama.cpp runtime; the worker uses it with the
profile baked into the binary. `--vdevice` runs the worker with `-lib none`
against the simulator.

### GPU example

The script builds the worker with `--profile cpu|cuda|metal|amd` (which sets
the binary's device profile). With a GPU build and the matching llama.cpp
runtime, the same scenarios run on the accelerator:

```sh
# Linux NVIDIA CUDA (after task llama:fetch TARGET=linux:cuda)
task limit -- --profile cuda --lib lib/b13865/linux-amd64-cuda \
  --only context,concurrency,long,batch,memory

# Apple Silicon Metal (after task llama:fetch or an installed pack)
task limit -- --profile metal --lib lib/b13865/darwin-arm64-metal
```

Pass the matching `--lib` for a GPU: the llama backend supports parallel slots,
sessions and KV offload for the concurrency and memory scenarios. On a
CPU-only host the report says `gpu: none detected` and every budget is sized
from host RAM.

## Report and failures

`summary.txt` and stdout contain the scenario table, the machine/load
fingerprint and every check; `report.json` uses schema
`tingly-infer/limit-v1` with:

```json
{
  "schema": "tingly-infer/limit-v1",
  "model": "/path/model.gguf",
  "host": {"os": "linux", "arch": "amd64", "cpus": 80, "cpu_model": "...",
           "ram_total_bytes": 0, "ram_available_bytes": 0,
           "loadavg_start": [0, 0, 0], "loadavg_end": [0, 0, 0], "gpu": "none detected"},
  "options": {"engine": "llama", "profile": "cpu", "scenarios": "..."},
  "scenarios": [{
    "name": "concurrency",
    "status": "PASS",
    "config": {"context": 2048, "parallel": 4, "queue": 8, "queue_timeout_ms": 30000, "token_positions": 8192},
    "metrics": {"requests": 16, "ok": 12, "busy_429": 4, "ttft_ms_p50": 0, "ttft_ms_p95": 0,
                "queue_wait_ms_p95": 0, "peak_rss_mib": 0, "admission_rejected": 4, "...": "..."},
    "checks": [{"name": "overflow_429", "status": "pass", "detail": "..."}],
    "failures": []
  }],
  "failures": [],
  "passed": true
}
```

A failed check names the limit that was hit and the knob to change, both in
the JSON `failures[]` entry (`scenario`, `check`, `detail`, `knob`, `hint`)
and in the table:

```text
- memory/offload_counters: offloads=0 restores=0 ... [knob: sessions, kvOffloadMiB, kvOffloadDiskMiB]
  hint: eviction/reclaim did not move the offload counters; lower sessions or the offload budgets to force eviction
```

The command exits non-zero when any scenario fails.

## Hard caps and sizing

Before launching anything the suite applies the same limits as the runtime
(`internal/runtime/capacity.go`, `internal/server/http.go`):

- `context` 128..8192, `parallel` 1..4, `sessions` 0..8 and
  `(parallel + sessions) * context <= 8192` token positions.
- `queue` 0..128, `queueTimeout` up to 1 minute; the mixed duration is bounded
  and the batch probes use the 1024-item and 1 MiB limits.
- A pre-flight host-memory guard estimates weights + KV (32 KiB/token upper
  bound) + 256 MiB workspace per context and refuses a scenario when the
  estimate exceeds 75% of `MemAvailable` or leaves less than 512 MiB of
  headroom. It reads `/proc/meminfo`; where host memory is unknown the guard is
  skipped and the report marks `options.memory_guard_skipped`.
- Each worker is stopped with SIGTERM and checked for exit code 0, empty
  offload directory, idle admission (0 active / 0 queued) and goroutine/fd
  return to baseline (after closing the driver's idle HTTP connections). On
  platforms without a portable graceful stop (for example Windows, where the
  worker is killed) the clean-exit check is reported as skipped with the reason
  instead of failing the scenario.
- Every `/healthz`, `/metrics` and `/debug/requests` request has a per-request
  timeout derived from the enclosing run deadline (waitReady, drain, sampler),
  so a hung worker cannot block the driver. A stream that hits its context
  deadline during a scenario is counted as an error, not a client cancel.

## Tests and live gate

```sh
CGO_ENABLED=0 go test ./script/limit
TINGLY_QWEN=.local/qwen.gguf TINGLY_LIMIT_LIVE=1 CGO_ENABLED=0 go test -run TestLiveLimit -v ./script/limit
```

Unit tests cover scenario parsing, capacity and footprint sizing, the host
budget refusal, tokenizer prompt fitting, worker YAML/args, metrics parsing
and deltas, percentile/trace statistics, and the report JSON/table shape and
failure fields. `TestLiveLimit` is gated behind `TINGLY_LIMIT_LIVE=1` and runs
the real `memory` scenario against a local GGUF.

## Measured result (CPU reference)

2026-12-17, Qwen2.5-0.5B-Instruct Q8_0, GoInfer CPU (the backend since removed; kept as the historical reference), 80 logical cores
(shared Xeon E5-2698 v4 host, load average 16.7 -> 53.3 during the run),
default set via `task limit`, 155.2 s wall time, all 6 scenarios PASS:

| Scenario | Result | Measured |
|---|---|---|
| `context` | PASS | prompt 7900 tokens / 23047 bytes, prefill 25.1 s (315 tok/s), 6 completion tokens, `finish_reason=stop`, overflow probe 400 `context_length_exceeded`, peak RSS 1079 MiB |
| `concurrency` | PASS | 16 clients -> 12 ok, 4 x 429 with `Retry-After`, server `rejected=4`, queue wait p95 3.27 s, TTFT p50/p95 1.91/3.50 s, peak active/queued 4/8, peak RSS 1057 MiB, goroutines +0, fds +0 |
| `long` | PASS | 512/512 tokens streamed (`length`), TTFT 202 ms, decode 36.6 tok/s, mid-stream cancel after 215 ms, server `canceled=1`, follow-up request ok, peak RSS 969 MiB |
| `batch` | PASS | 32/32 items in order in 2.77 s (1430 prompt + 82 completion tokens), 1025 items -> 400, 1 MiB+ body -> 400, peak RSS 946 MiB |
| `memory` | PASS | offloads 8, restores 4, disk spills 4, peak offload RAM 5.53/8 MiB and disk 5.53/16 MiB, offload dir clean, peak RSS 992 MiB |
| `mixed` (60 s) | PASS | 444 requests: 263 ok, 137 x 429, 32 canceled, 12 stale 409, 0 errors; near-context 12 (calibrated 870 tokens), sessions 20, batch items 3, offloads 16/restores 1; queue wait p95 3.55 s, TTFT p95 4.18 s, peak RSS 1565 MiB, goroutines/fds +0 |

The host is shared, so timings drift by 10% or more between runs; the report
records `loadavg_start`/`loadavg_end` and CPU/RAM/GPU fingerprint so runs stay
comparable.

## Simulated hardware (`--vdevice`)

`--vdevice <profile|scenario.yaml>` runs every worker with `-lib none -vdevice …`:
the experimental vdevice engine stands in for llama.cpp on simulated devices
(see `.design/vdevice.md`). The real GGUF header supplies the tokenizer,
template and geometry; weights are not loaded. Scenarios with parallel > 1
get `batch: true`, as llama.cpp on a GPU requires, and the simulated engine
merges concurrent steps (one weight read per step). The report's engine reads
`sim:<profile>`. `--vdevice` excludes `--lib` and a non-cpu `--profile`.
Timings follow the profile's modelled hardware, not this host. The memory
scenario uses a 2 MiB host offload budget under `--vdevice`: the simulated KV
payload is sized like llama.cpp's (tokens in use x KV bytes per token) but
smaller; 2 MiB holds about one session so evictions spill to disk. On
llama.cpp the default is 3 MiB: the former 8 MiB, tuned for GoInfer
snapshots, never spilled to disk on Qwen2.5 0.5B.

With `--vdevice` the default run adds four fault scenarios (they refuse to
run without it). Each writes `<scenario>/vdevice.yaml`, the chosen scenario
plus its faults, and sends 8 sequential requests so the step-count trigger
fires at a known point (warmup 2 steps, then `max_tokens + 1` per request):

| Scenario | Fault | Passes when |
|---|---|---|
| `oom-recovery` | decode-phase `oom` on every device of the first node, armed in request 3 | exactly one request fails (500), later ones succeed |
| `worker-crash` | `worker-crash` with `isolation: worker`, armed in request 3 | the worker process exits (status 3), the supervisor restarts it once, at most two requests fail, the last succeeds |
| `slow-device` | `throttle` to 25% after request 4 | no errors, median request at least 2.5x slower |
| `device-lost` | `device-lost` of every accelerator of the first node, in request 3 (skipped on CPU-only scenarios) | exactly one request fails, the Manager unloads the stale placement (`stale_unloads` in `/healthz`) and the last request succeeds on the CPU |

