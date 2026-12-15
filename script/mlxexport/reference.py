"""Python mlx-lm reference for the Go parity test (conversion/CI only).

Loads the model with its real weights through mlx-lm's own load_model, runs
the stock forward pass with mlx-lm's KVCache (whole prompt at once, then
greedy decode) and saves the logits of every position.

    python -I reference.py <model dir> --ids 1,2,3 --steps 15 --out <dir>

Writes <dir>/ref.json (prompt ids, greedy tokens) and <dir>/ref_logits.npy
(float32, [steps + 1, vocab]).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops it

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from mlxexport import import_mlx_lm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ids", required=True, help="comma-separated prompt token ids")
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    utils, _ = import_mlx_lm()
    from mlx_lm.models.cache import make_prompt_cache

    model, _ = utils.load_model(Path(args.model))
    prompt = mx.array([[int(t) for t in args.ids.split(",")]], dtype=mx.int32)
    cache = make_prompt_cache(model)
    logits = [model(prompt, cache=cache)[:, -1, :]]
    toks = [int(mx.argmax(logits[-1], axis=-1).item())]
    for _ in range(args.steps):
        logits.append(model(mx.array([[toks[-1]]], dtype=mx.int32), cache=cache)[:, -1, :])
        toks.append(int(mx.argmax(logits[-1], axis=-1).item()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "ref_logits.npy", np.stack([np.array(l[0].astype(mx.float32)) for l in logits]))
    (out / "ref.json").write_text(json.dumps({"model": args.model, "prompt": np.array(prompt)[0].tolist(),
                                              "ref_tokens": toks}))
    print("reference greedy tokens:", toks)


if __name__ == "__main__":
    main()
