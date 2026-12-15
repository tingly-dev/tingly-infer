"""Probe shapeless export limits and imported-call overhead.
Usage: python -I probe_shapeless.py <out_dir>"""
import sys, time
import mlx.core as mx

out = sys.argv[1]
res = {}

def tryit(tag, f, trace, call):
    p = f"{out}/probe_{tag}.mlxfn"
    try:
        mx.export_function(p, f, *trace, shapeless=True)
        g = mx.import_function(p)
        y = g(*call)[0]
        ref = f(*call)
        ok = y.shape == ref.shape and mx.allclose(y, ref).item()
        res[tag] = f"out={y.shape} ref={ref.shape} equal={ok}"
    except Exception as e:  # noqa: BLE001
        res[tag] = f"FAIL {str(e)[:150]}"

x3, x37 = mx.ones((1, 3, 576)), mx.ones((1, 37, 576))
tryit("reshape_baked", lambda x: x.reshape(1, x.shape[1], 9, 64), [x3], [x37])
tryit("reshape_minus1", lambda x: x.reshape(1, -1, 9, 64), [x3], [x37])
tryit("transpose", lambda x: x.transpose(0, 2, 1) * 2, [x3], [x37])
tryit("concat_axis", lambda a, b: mx.concatenate([a, b], axis=1), [x3, x3], [x37, x3])
tryit("matmul", lambda a: a @ mx.ones((576, 8)), [x3], [x37])
w = mx.random.normal((64, 576))
qw, s, b = mx.quantize(w, group_size=64, bits=4); mx.eval(qw, s, b)
tryit("quantized_matmul", lambda a: mx.quantized_matmul(a, qw, s, b, transpose=True, group_size=64, bits=4), [x3], [x37])
q = mx.ones((1, 9, 3, 64)); k = mx.ones((1, 3, 5, 64))
q2 = mx.ones((1, 9, 1, 64)); k2 = mx.ones((1, 3, 40, 64))
tryit("sdpa_causal", lambda q, k: mx.fast.scaled_dot_product_attention(q, k, k, scale=0.1, mask="causal"), [q, k], [mx.ones((1, 9, 37, 64)), mx.ones((1, 3, 40, 64))])
tryit("sdpa_nomask", lambda q, k: mx.fast.scaled_dot_product_attention(q, k, k, scale=0.1), [q2, k], [q2, k2])
tryit("rope_array_offset", lambda a, o: mx.fast.rope(a, 64, traditional=False, base=1e4, scale=1.0, offset=o), [q, mx.array(3)], [mx.ones((1, 9, 37, 64)), mx.array(11)])
tryit("slice_last", lambda a: a[:, -1, :], [x3], [x37])
for k, v in res.items():
    print(f"{k:20s} {v}")

# per-call overhead: tiny fn imported vs direct
p = f"{out}/probe_tiny.mlxfn"
mx.export_function(p, lambda a: a + 1, mx.ones((4,)))
g = mx.import_function(p)
a = mx.ones((4,))
t = time.perf_counter()
for _ in range(200):
    mx.eval(g(a)[0])
print(f"imported tiny call: {(time.perf_counter()-t)/200*1e3:.3f} ms/call")
