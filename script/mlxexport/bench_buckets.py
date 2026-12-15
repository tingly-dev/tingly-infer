"""Measure export time and graph size per shape bucket (conversion time only).

Traces each (KV capacity, chunk lengths) bucket separately from the
safetensors headers (no weights) and deletes the file after measuring.

    python -I bench_buckets.py --out <json> MODEL... [--cap 512 --cap 4096] [--chunk 1 --chunk 128]
"""
import argparse
import json
import os
import resource
import sys
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops it

import mlxexport as X  # noqa: E402


def time_graph(path, src, utils, plan, cap, chunks, reps=3):
    """Median seconds of one decode step with the real weights, KV buffer half
    full (attention always spans the whole buffer). Prefill chunks are not
    timed: the Linux CPU wheel's reference BLAS makes them take minutes."""
    import statistics
    from pathlib import Path

    import mlx.core as mx
    from mlx.utils import tree_flatten

    model, _ = utils.load_model(Path(src.path))
    params = dict(tree_flatten(model.parameters()))
    fn = mx.import_function(path)
    dt = getattr(mx, plan.kv_dtype)
    kv = []
    for layer in plan.layers:
        kv += [mx.zeros((1, layer["kv_heads"], cap, layer["k_dim"]), dtype=dt),
               mx.zeros((1, layer["kv_heads"], cap, layer["v_dim"]), dtype=dt)]
    mx.eval(kv, params)
    out = {}
    for L in chunks[:1]:
        times = []
        for _ in range(reps):
            t = time.time()
            o = fn(mx.zeros((1, L), dtype=mx.int32), mx.array(cap // 2, dtype=mx.int32),
                   mx.array([L - 1], dtype=mx.int32), *kv, **params)
            mx.eval(o)
            times.append(time.time() - t)
        out[f"run_L{L}_seconds"] = round(statistics.median(times), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", required=True, help="results JSON")
    ap.add_argument("--cap", type=int, action="append")
    ap.add_argument("--chunk", type=int, action="append")
    ap.add_argument("--runtime", action="store_true",
                    help="also time a decode step per capacity with the real weights (local models)")
    ap.add_argument("--combined", type=int, default=128,
                    help="also trace one file with decode + this chunk (what mlxexport writes)")
    args = ap.parse_args()
    caps = args.cap or [512, 4096, 32768]
    chunks = args.chunk or [1, 32, 128, 512]
    utils, ver = X.import_mlx_lm()
    opts = SimpleNamespace(device="cpu", mlx_lm_version=ver)
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        for spec in args.models:
            t = time.time()
            src = X.resolve(spec, "main", True)
            model, config = X.build_from_headers(utils, src)
            plan = X.Plan(src, model, config, utils, opts)
            resolve_s = time.time() - t
            grid = [(c, (L,)) for c in caps for L in chunks]
            grid += [(c, (1, args.combined)) for c in caps]
            rows = []
            for cap, ls in grid:
                p = os.path.join(tmp, "g.mlxfn")
                secs = X.export_bucket(plan, cap, ls, p, "cpu")
                row = {"cap": cap, "chunks": list(ls), "seconds": round(secs, 2),
                       "bytes": os.path.getsize(p)}
                if args.runtime and len(ls) == 2:
                    row.update(time_graph(p, src, utils, plan, cap, ls))
                rows.append(row)
                os.remove(p)
                print(spec, rows[-1], flush=True)
            res[spec] = {"key": plan.key, "arch": plan.arch, "layers": len(plan.layers),
                         "params": len(plan.params), "origin": src.origin,
                         "fetched_bytes": src.fetched_bytes, "resolve_seconds": round(resolve_s, 2),
                         "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                         "rows": rows}
            print(json.dumps({k: v for k, v in res[spec].items() if k != "rows"}), flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
