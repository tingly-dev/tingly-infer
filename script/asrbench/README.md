# asrbench: Whisper transcription benchmark

`script/asrbench` measures Whisper automatic speech recognition end to end on
the committed WAV fixtures and writes one self-describing artifact under
`eval/perf/`. It is pure Go (`CGO_ENABLED=0`) and opens the pinned whisper.cpp
runtime through the [`whisper`](../../whisper) binding.

The same numbers come out as a terminal table and as JSON. `tingly-infer
eval-report` reads the committed artifact and renders it under
`## ASR benchmarks` next to the other benchmark sections. The design notes and
the shared self-describing metadata are described in
[`.design/benchmarks.md`](../../.design/benchmarks.md#语音转文字基准whisper).

## Prerequisites

Two pinned assets:

- the whisper.cpp runtime (`b5907`, reports `1.9.6`):
  `task whisper:fetch` (or `WHISPER_LIB` / `-lib` for an existing install);
- the `whisper-small` weights (`ggml-small.bin`, F16):
  `tingly-infer setup --model whisper-small --yes`, or any local copy pointed
  at by `-model` / `$WHISPER_MODEL`. A cached copy in the Hugging Face hub is
  found offline without re-downloading.

The model resolver reuses the shared eval resolution order (explicit path /
env, install root, offline HF cache) and does not download unless `-pull` is
passed. The weights SHA-256 is checked against the catalog pin before the run.

## Commands

```sh
# The short path: 8 threads, one warmup, three recorded repetitions.
task whisper:bench

# Explicit knobs (all optional).
task whisper:bench THREADS=4 REPEAT=5 WARMUPS=2
task whisper:bench MODEL=whisper-small FIXTURES=pangram OUT=.local/whisper.json
task whisper:bench PULL=1                 # allow a pinned catalog download

# Raw command, same flags.
go run ./script/asrbench -model whisper-small -threads 8 -reps 3 -warmups 1

# Print the artifact to stdout instead of writing eval/perf.
go run ./script/asrbench -out -

# Record performance even when the quality check fails (still recorded).
go run ./script/asrbench -check=false
```

Flags: `-model`, `-lib`, `-threads` (1..256), `-reps`, `-warmups`,
`-fixtures` (comma-separated names or `all`), `-out` (`-` prints JSON),
`-name` (override the model name in the path and report), `-check` (default
true), `-pull`, `-shared-host` (default true). `$WHISPER_MODEL`,
`$WHISPER_LIB`, `$TINGLY_INFER_DIR` and the Hugging Face cache settings apply.

## What is measured

Each recorded repetition opens a fresh whisper.cpp context, so the report
separates model-context load from transcription:

| Field | Meaning |
| --- | --- |
| `load_ms` | `whisper.NewContext` for the ggml model |
| `transcribe_ms` | `whisper_full` wall time |
| `real_time_factor` | `transcribe_seconds / audio_seconds` (lower is faster) |
| `total_real_time_factor` | `(load_seconds + transcribe_seconds) / audio_seconds` |
| `words_per_second` | transcript words / transcription second |
| `native.*_ms` | whisper.cpp sample/encode/decode/batch/prompt counters |
| `process.peak_rss_mib` | process high-water RSS (`VmHWM` / `getrusage`) |

Whisper.cpp pads every pass to a 30-second window, so a 3-second clip pays a
fixed encode cost and its real-time factor can exceed 1; compare throughput on
the 10-second clip or longer audio. The binding does not expose generated-token
counts, so the report records words/s rather than tokens/s.

Fixture bytes are pinned in [`internal/asrbench`](../../internal/asrbench):
`benchmark/media/audio-quick-brown-fox.wav` (2.965 s, English pangram) and
`internal/runtime/testdata/audio/newspaper-10s.wav` (10 s, English news). A
changed fixture digest is an error, not a silent baseline shift.

Quality is checked at the same time: the pangram's normalized words must appear
in order and the detected language must be `en` (the 10-second clip checks only
the language because its truncated ending drifts across model versions).
Mismatches make the command exit non-zero unless `-check=false`. The opt-in
live test skips cleanly when the model or runtime is absent:

```sh
TINGLY_ASR_LIVE=1 go test -count=1 -run TestLiveASRBench -v ./internal/asrbench
```

## Artifact

Schema `tingly-infer/asr-bench-v1`, written to
`eval/perf/<model>.<hardware>-whisper-<release>-<threads>t.json`. It embeds the
shared `artifact.Fingerprint` (model SHA/quant/revision, `engine=whisper`,
`engine_version=b5907`, `runtime_version=whisper.cpp 1.9.6 (b5907)`, config,
hardware, start/end load average, `shared_host`, date), the `artifact.Model`
block, the loaded library identity, per-fixture repetitions and medians, the
quality block and the process peak RSS.

## Recorded baseline

`eval/perf/whisper-small.xeon-e5-2698-v4-whisper-b5907-8t.json` was recorded on
2026-12-21 on a shared Linux x86_64 host: Intel Xeon E5-2698 v4, 80 logical
cores, no GPU, loadavg about 10–15 during the run, 8 threads, one warmup and
three recorded repetitions.

| Fixture | Audio | Load | Transcribe | RTF | Total RTF | words/s | Language | Quality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| pangram | 2.965 s | 441.5 ms | 6644 ms | 2.241 | 2.396 | 1.355 | en | pass |
| newspaper-10s | 10.000 s | 462.2 ms | 7362 ms | 0.736 | 0.781 | 4.890 | en | pass |

Process peak RSS: 909.9 MiB. Library load: 14.8 ms. The transcript of the short
clip is exactly *"The quick brown fox jumps over the lazy dog."*

These are CPU numbers on a shared host; read `fingerprint.hardware.loadavg_start`
/ `loadavg_end` and the min–max range before comparing runs. GPU is untested on
this machine. Re-record with `task whisper:bench` and compare with:

```sh
task eval:report -- --files 'eval/perf/*-whisper-*.json'
tingly-infer eval-report --format md --files 'eval/perf/*-whisper-*.json'
```
