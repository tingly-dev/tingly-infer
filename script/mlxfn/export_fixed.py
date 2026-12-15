"""Path A spike, variant 2 (conversion time only): fixed-shape traces with a
preallocated KV buffer, so no shapeless export is needed.

- KV per layer is a fixed [1, H, CAP, D] buffer; the step writes the new
  keys at `offset` with slice_update (offset is an array input) and masks
  positions >= offset + L.
- Token chunks are padded to a bucket length; `last` (array input) picks the
  logits row.  One trace per (L bucket, CAP bucket) in one .mlxfn.
- Weights are keyword inputs, so the graph file holds no weights; they are
  loaded separately from the model's own safetensors.

Usage: python -I export_fixed.py <model_dir> <out_dir>
"""
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load


def kv_dtype(model):
    """Activation dtype: quantization scales if quantized, else the weights."""
    emb = model.model.embed_tokens
    return getattr(emb, "scales", emb.weight).dtype


model_dir, out = sys.argv[1], sys.argv[2]
model, tok = load(model_dir)
mx.eval(model.parameters())
n = len(model.layers)
ref = json.load(open(f"{out}/ref.json"))
P, H, D = ref["P"], ref["H"], ref["D"]
L_BUCKETS, CAP = (1, 64), 256


class BufferKVCache:
    """Cache facade over mlx-lm's cache protocol (offset, update_and_fetch,
    make_mask). Not per architecture: per cache *kind* (here full attention)."""

    def __init__(self, k, v, offset):
        self.k, self.v, self.offset = k, v, offset

    def update_and_fetch(self, k, v):
        self.k = mx.slice_update(self.k, k, self.offset.reshape(1), axes=(2,))
        self.v = mx.slice_update(self.v, v, self.offset.reshape(1), axes=(2,))
        return self.k, self.v

    def make_mask(self, n_q, return_array=False, window_size=None):
        q = self.offset + mx.arange(n_q)[:, None]
        kpos = mx.arange(self.k.shape[2])[None]
        return kpos <= q  # causal and hides unwritten slots


def step(tokens, offset, last, *kv, **params):
    model.update(tree_unflatten(list(params.items())))
    cs = [BufferKVCache(kv[2 * i], kv[2 * i + 1], offset) for i in range(n)]
    h = model(tokens, cache=cs)  # [1, L, V]
    logits = mx.take(h[0], last, axis=0)  # array index, no Slice primitive
    o = [logits]
    for c in cs:
        o += [c.k, c.v]
    return tuple(o)


params = dict(tree_flatten(model.parameters()))
mx.save_safetensors(f"{out}/weights_fixed.safetensors", params)


def kv0():
    return [mx.zeros((1, H, CAP, D), dtype=kv_dtype(model)) for _ in range(2 * n)]


path = f"{out}/step_fixed.mlxfn"
meta = {"inputs": ["tokens[1,L]", "offset[]", "last[1]", "kv*2n[1,H,CAP,D]"],
        "L_buckets": L_BUCKETS, "cap": CAP, "n_layers": n, "kv_heads": H, "head_dim": D,
        "mlx": mx.__version__}
t = time.time()
with mx.exporter(path, step, metadata=json.dumps(meta)) as ex:
    for L in L_BUCKETS:
        ex(mx.zeros((1, L), dtype=mx.int32), mx.array(0), mx.array([0]), *kv0(), **params)
print(f"export {time.time()-t:.1f}s")
model.update(tree_unflatten(list(params.items())))

# replay in Python: prefill chunk padded to 64, then 15 decode steps
fn = mx.import_function(path)
reflog = np.load(f"{out}/ref_logits.npy")
toks = np.zeros((1, 64), dtype=np.int32)
toks[0, :P] = ref["prompt"]
o = fn(mx.array(toks), mx.array(0), mx.array([P - 1]), *kv0(), **params)
logits, kv = o[0], list(o[1:])
diffs, got = [], []
for i in range(16):
    diffs.append(float(np.abs(np.array(logits[0].astype(mx.float32)) - reflog[i]).max()))
    got.append(int(mx.argmax(logits[0]).item()))
    if i == 15:
        break
    o = fn(mx.array([[got[-1]]], dtype=mx.int32), mx.array(P + i), mx.array([0]), *kv, **params)
    logits, kv = o[0], list(o[1:])
print("max diff", max(diffs), "tokens equal", got == ref["ref_tokens"], got)
print("graph file bytes", os.path.getsize(path), "weights bytes", os.path.getsize(f"{out}/weights_fixed.safetensors"))
print("param keys", len(params))
