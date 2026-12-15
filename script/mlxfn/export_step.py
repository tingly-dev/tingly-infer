"""Path A spike (conversion time only): export an mlx-lm model's forward step
with explicit KV-cache arrays as inputs/outputs, then check the exported
function against the reference mlx-lm forward pass.

Usage: python -I export_step.py <model_dir> <out_dir>
"""
import json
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

from mlx_lm.models.cache import make_prompt_cache

model_dir, out_dir = sys.argv[1], sys.argv[2]
model, tok = load(model_dir)
mx.eval(model.parameters())
n_layers = len(model.layers)


class ArrayKVCache:
    """Architecture-agnostic cache facade: history comes in as arrays, the
    position offset is an mx.array (so it is a graph input, not a constant)."""

    def __init__(self, k, v, offset):
        self.keys, self.values, self.offset = k, v, offset

    def update_and_fetch(self, k, v):
        self.keys = mx.concatenate([self.keys, k], axis=-2)
        self.values = mx.concatenate([self.values, v], axis=-2)
        return self.keys, self.values

    def make_mask(self, n, return_array=False, window_size=None):
        # "causal" lets SDPA align the mask bottom-right (q shorter than k);
        # it carries no baked sizes.
        return None if n == 1 else "causal"


def step(tokens, offset, *kv):
    caches = [ArrayKVCache(kv[2 * i], kv[2 * i + 1], offset) for i in range(n_layers)]
    logits = model(tokens, cache=caches)
    out = [logits[:, -1, :]]
    for c in caches:
        out += [c.keys, c.values]
    return tuple(out)


def step_params(tokens, offset, *kv, **params):
    """Same step, but weights are inputs (graph file holds no weights)."""
    model.update(tree_unflatten(list(params.items())))
    return step(tokens, offset, *kv)


attn = model.layers[0].self_attn
H = attn.n_kv_heads
# k_proj's output rows are n_kv_heads * head_dim (also for a QuantizedLinear,
# whose packing is along the input axis).
D = attn.k_proj.weight.shape[0] // H
# KV dtype follows the activations: the quantization scales' dtype.
dtype = kv_dtype(model)


def empty_kv(T):
    return [mx.zeros((1, H, T, D), dtype=dtype) for _ in range(2 * n_layers)]


prompt = tok.apply_chat_template(
    [{"role": "user", "content": "What is the capital of France?"}],
    add_generation_prompt=True,
)
prompt = mx.array(prompt)[None]
P = prompt.shape[1]
print(f"layers={n_layers} kv_heads={H} head_dim={D} dtype={dtype} prompt_len={P}")

# ---- reference: stock mlx-lm forward with its own KVCache, greedy ----
ref_cache = make_prompt_cache(model)
ref_logits = [model(prompt, cache=ref_cache)[:, -1, :]]
nxt = mx.argmax(ref_logits[-1], axis=-1)[:, None]
ref_tokens = [nxt.item()]
for _ in range(15):
    ref_logits.append(model(nxt, cache=ref_cache)[:, -1, :])
    nxt = mx.argmax(ref_logits[-1], axis=-1)[:, None]
    ref_tokens.append(nxt.item())
mx.eval(ref_logits)
print("reference greedy:", repr(tok.decode(ref_tokens)))

results = {"model_dir": model_dir, "mlx": mx.__version__, "prompt_len": P}

# ---- export 1: shapeless, weights embedded, one trace (prefill shape) ----
for name, shapeless in [("step_shapeless", True)]:
    path = f"{out_dir}/{name}.mlxfn"
    t = time.time()
    try:
        # trace at a shape different from the ones we will call with
        mx.export_function(path, step, mx.array([[1, 2, 3]]), mx.array(5), *empty_kv(5),
                           shapeless=shapeless)
        results[name + "_export"] = f"ok {time.time()-t:.1f}s"
    except Exception as e:  # noqa: BLE001
        results[name + "_export"] = f"FAIL {type(e).__name__}: {e}"
print(results)

# ---- export 2: fixed shapes via exporter, several traces in one file ----
path_multi = f"{out_dir}/step_multi.mlxfn"
with mx.exporter(path_multi, step, metadata=json.dumps({"n_layers": n_layers})) as ex:
    ex(prompt, mx.array(0), *empty_kv(0))
    for T in range(P, P + 16):
        ex(mx.array([[1]]), mx.array(T), *empty_kv(T))
results["multi_export"] = "ok"

# ---- export 3: weights as kwargs inputs (graph-only file) ----
params = dict(tree_flatten(model.parameters()))
path_nw = f"{out_dir}/step_noweights.mlxfn"
try:
    mx.export_function(path_nw, step_params, (mx.array([[1, 2, 3]]), mx.array(5), *empty_kv(5)),
                       params, shapeless=True)
    results["noweights_export"] = "ok"
except Exception as e:  # noqa: BLE001
    results["noweights_export"] = f"FAIL {type(e).__name__}: {e}"
mx.save_safetensors(f"{out_dir}/params.safetensors", params)
# reload stock weights (step_params mutated the model during tracing)
model.update(tree_unflatten(list(params.items())))


def run_imported(fn, kwargs=None):
    kv = empty_kv(0)
    logits = []
    out = fn(prompt, mx.array(0), *kv, **(kwargs or {}))
    logits.append(out[0])
    kv = list(out[1:])
    toks = []
    for i in range(15):
        nxt = mx.argmax(logits[-1], axis=-1)[:, None].astype(mx.int32)
        toks.append(nxt.item())
        out = fn(nxt, mx.array(P + i), *kv, **(kwargs or {}))
        logits.append(out[0])
        kv = list(out[1:])
    toks.append(mx.argmax(logits[-1], axis=-1).item())
    mx.eval(logits)
    return logits, toks


def compare(tag, fn, kwargs=None):
    try:
        t = time.time()
        logits, toks = run_imported(fn, kwargs)
        dt = time.time() - t
        diff = max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max().item()
                   for a, b in zip(logits, ref_logits))
        results[tag] = {"max_abs_logit_diff": diff, "same_tokens": toks == ref_tokens,
                        "seconds": round(dt, 2)}
    except Exception as e:  # noqa: BLE001
        results[tag] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
    print(tag, results[tag])


if results["step_shapeless_export"].startswith("ok"):
    compare("import_shapeless", mx.import_function(f"{out_dir}/step_shapeless.mlxfn"))
compare("import_multi", mx.import_function(path_multi))
if results["noweights_export"] == "ok":
    compare("import_noweights", mx.import_function(path_nw), params)

# fixed-shape file called with an untraced shape must fail loudly
try:
    mx.import_function(path_multi)(mx.array([[1]]), mx.array(999), *empty_kv(999))
    results["multi_untraced_shape"] = "accepted (unexpected)"
except Exception as e:  # noqa: BLE001
    results["multi_untraced_shape"] = f"rejected: {str(e)[:160]}"

# reference artifacts for the C/Go side
np.save(f"{out_dir}/prompt.npy", np.array(prompt))
np.save(f"{out_dir}/ref_logits.npy", np.stack([np.array(l.astype(mx.float32))[0] for l in ref_logits]))
prompt_text = tok.apply_chat_template(
    [{"role": "user", "content": "What is the capital of France?"}],
    add_generation_prompt=True, tokenize=False,
)
json.dump({"ref_tokens": ref_tokens, "prompt": np.array(prompt)[0].tolist(), "P": P,
           "prompt_text": prompt_text, "n_layers": n_layers, "H": H, "D": D, "dtype": str(dtype)},
          open(f"{out_dir}/ref.json", "w"))
json.dump(results, open(f"{out_dir}/results.json", "w"), indent=1, default=str)
print(json.dumps(results, indent=1, default=str))
