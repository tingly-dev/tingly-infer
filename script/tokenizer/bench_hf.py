#!/usr/bin/env python3
"""Measure Hugging Face `tokenizers` on the tokenizer benchmark corpus.

This is a measurement-time reference only: the Go tokenizer benchmark invokes
it as a child process when `-hf-model <tokenizer.json>` is supplied, reads the
JSON result it writes, and merges it into the committed report. The runtime
and Go tests never import Python or the `tokenizers` package.

The script mirrors the Go measurement loop in internal/tokenizerbench: two
warmup passes (configurable), one calibration call per operation to choose
enough operations per repetition to last about `--target-ns`, then `--reps`
timed repetitions. It records encode/decode ns per op, ns per token, tokens/s,
id digest, decoded-text digest and peak RSS. Go MemStats allocations have no
equivalent here, so allocs/bytes fields are omitted.

Usage:
    python3 script/tokenizer/bench_hf.py \
        --tokenizer /path/to/tokenizer.json \
        --corpus benchmark/tokenizer/corpus.json \
        --out .local/hf-result.json
"""
import argparse
import hashlib
import json
import platform
import resource
import statistics
import struct
import sys
import time

try:
    import tokenizers
except ImportError as exc:  # pragma: no cover - operator setup error
    # Exit 3 so the Go harness records the HF backend as unavailable (optional
    # dependency missing) rather than failed.
    print(f"missing dependency: {exc}; install tokenizers", file=sys.stderr)
    sys.exit(3)


def hash_ids(ids):
    packed = struct.pack(f"<{len(ids)}I", *[int(i) & 0xFFFFFFFF for i in ids])
    return hashlib.sha256(packed).hexdigest()


def hash_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stat(values):
    if not values:
        return {"median": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    return {
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "n": len(values),
    }


def calibrate_ops(ns_per_op, target_ns, max_ops):
    if ns_per_op < 1:
        ns_per_op = 1
    n = int(target_ns // ns_per_op)
    if n < 1:
        return 1
    if n > max_ops:
        return max_ops
    return n


def measure_op(reps, ops_per_rep, tokens_per_op, fn):
    ns_per_op = []
    ns_per_token = []
    tokens_per_second = []
    rep_rows = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        for _ in range(ops_per_rep):
            fn()
        elapsed = time.perf_counter_ns() - start
        ns_op = elapsed / ops_per_rep
        ns_tok = ns_op / tokens_per_op
        tps = tokens_per_op / (ns_op / 1e9)
        ns_per_op.append(ns_op)
        ns_per_token.append(ns_tok)
        tokens_per_second.append(tps)
        rep_rows.append(
            {
                "ops": ops_per_rep,
                "ns_per_op": ns_op,
                "ns_per_token": ns_tok,
                "tokens_per_second": tps,
            }
        )
    return {
        "ops_per_rep": ops_per_rep,
        "tokens_per_op": tokens_per_op,
        "ns_per_op": stat(ns_per_op),
        "ns_per_token": stat(ns_per_token),
        "tokens_per_second": stat(tokens_per_second),
        "reps": rep_rows,
    }


def flatten(case):
    if case.get("segments"):
        return "".join(seg["text"] for seg in case["segments"])
    return case["text"]


def measure_case(tokenizer, case, warmups, reps, target_ns, max_ops):
    text = flatten(case)
    input_bytes = len(text.encode("utf-8"))

    def encode():
        return tokenizer.encode(text, add_special_tokens=False).ids

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)

    ids = encode()
    if not ids:
        raise SystemExit(f"{case['id']}: encode returned no tokens")
    tokens = len(ids)
    decoded = decode(ids)

    for _ in range(warmups):
        encode()
        decode(ids)

    start = time.perf_counter_ns()
    encode()
    enc_ops = calibrate_ops(time.perf_counter_ns() - start, target_ns, max_ops)
    start = time.perf_counter_ns()
    decode(ids)
    dec_ops = calibrate_ops(time.perf_counter_ns() - start, target_ns, max_ops)

    enc_metrics = measure_op(reps, enc_ops, tokens, encode)
    dec_metrics = measure_op(reps, dec_ops, tokens, lambda: decode(ids))
    return {
        "id": case["id"],
        "bucket": case["bucket"],
        "kind": "segments" if case.get("segments") else "text",
        "input_bytes": input_bytes,
        "decoded_bytes": len(decoded.encode("utf-8")),
        "tokens": tokens,
        "encode_ids_sha256": hash_ids(ids),
        "decode_text_sha256": hash_text(decoded),
        "encode": enc_metrics,
        "decode": dec_metrics,
    }


def peak_rss_bytes():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(raw)
    return int(raw) * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, help="path to tokenizer.json")
    parser.add_argument("--corpus", default="benchmark/tokenizer/corpus.json")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--target-ns", type=int, default=20_000_000)
    parser.add_argument("--max-ops", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.reps < 1 or args.warmups < 0 or args.target_ns < 1 or args.max_ops < 1:
        raise SystemExit("invalid measurement settings")

    with open(args.corpus, encoding="utf-8") as f:
        corpus = json.load(f)
    if corpus.get("schema") != 1:
        raise SystemExit(f"unsupported corpus schema {corpus.get('schema')}")

    tokenizer = tokenizers.Tokenizer.from_file(args.tokenizer)
    cases = []
    for case in corpus["cases"]:
        cases.append(
            measure_case(
                tokenizer,
                case,
                args.warmups,
                args.reps,
                args.target_ns,
                args.max_ops,
            )
        )

    result = {
        "name": "hf-tokenizers",
        "kind": "python",
        "version": tokenizers.__version__,
        "status": "ok",
        "peak_rss_bytes": peak_rss_bytes(),
        "cases": cases,
        "python": platform.python_version(),
        "threads": args.threads,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
