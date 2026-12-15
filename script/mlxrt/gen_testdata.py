#!/usr/bin/env python3
"""Generate reference values for internal/backend/mlxrt tests.

This is CI/conversion-time only: the Go tests read the committed JSON and
never run Python. It pins the same MLX release as the binding (0.32.5); the
values are only meaningful for that version, because op fusion and
accumulation order can change between releases.

    python -I script/mlxrt/gen_testdata.py --out internal/backend/mlxrt/testdata/ops.json

Every case names its input tensors and expected output tensor. Floating
outputs are stored as float32; float16 and bfloat16 tensors are stored as raw
uint16 bit patterns so the Go side can exercise array creation from those
dtypes without a float16 type in Go.
"""

import argparse
import json
import math
import os

import mlx.core as mx


def tensor(a):
    """Serialize an MLX array; f16/bf16 as raw uint16 bits."""
    if a.dtype in (mx.float16, mx.bfloat16):
        dtype = "float16" if a.dtype == mx.float16 else "bfloat16"
        return {"dtype": dtype, "shape": list(a.shape), "data": a.view(mx.uint16).reshape(-1).tolist()}
    if a.dtype == mx.bool_:
        return {"dtype": "bool", "shape": list(a.shape), "data": a.reshape(-1).tolist()}
    if a.dtype in (mx.int32, mx.uint32):
        name = "uint32" if a.dtype == mx.uint32 else "int32"
        return {"dtype": name, "shape": list(a.shape), "data": a.reshape(-1).tolist()}
    return {"dtype": "float32", "shape": list(a.shape), "data": a.astype(mx.float32).reshape(-1).tolist()}


def f32(name, data, shape=None):
    a = mx.array(data, dtype=mx.float32)
    if shape is not None:
        a = a.reshape(shape)
    return name, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tensors = {}
    cases = {}

    def add(name, a):
        tensors[name] = tensor(a)

    def case(name, **kw):
        cases[name] = kw

    # --- base tensors -----------------------------------------------------
    add(*f32("x", [(i - 5) / 7 for i in range(24)], (2, 3, 4)))
    add(*f32("y", [math.sin(i / 3) * 2 + i / 11 + 0.3 for i in range(24)], (2, 3, 4)))
    add(*f32("x2", [0.25 + i / 10 for i in range(12)], (2, 3, 2)))
    add(*f32("a2", [i / 3 - 1 for i in range(6)], (2, 3)))
    add(*f32("b2", [i / 5 + 0.1 for i in range(12)], (3, 4)))
    add(*f32("w4", [0.5, -1.0, 2.0, 0.25]))
    add(*f32("bias4", [0.1, -0.2, 0.3, -0.4]))
    add(*f32("act_x", [-3.0, -1.5, -0.25, 0.0, 0.25, 1.5, 3.0, 7.0]))

    x = mx.array(tensors["x"]["data"], dtype=mx.float32).reshape(2, 3, 4)
    y = mx.array(tensors["y"]["data"], dtype=mx.float32).reshape(2, 3, 4)
    x2 = mx.array(tensors["x2"]["data"], dtype=mx.float32).reshape(2, 3, 2)
    a2 = mx.array(tensors["a2"]["data"], dtype=mx.float32).reshape(2, 3)
    b2 = mx.array(tensors["b2"]["data"], dtype=mx.float32).reshape(3, 4)
    w4 = mx.array(tensors["w4"]["data"], dtype=mx.float32)
    bias4 = mx.array(tensors["bias4"]["data"], dtype=mx.float32)
    act = mx.array(tensors["act_x"]["data"], dtype=mx.float32)

    # --- shape and dtype ops ---------------------------------------------
    add("reshape_out", x.reshape(4, 6))
    case("reshape", in_="x", shape=[4, 6], out="reshape_out")

    add("transpose_out", x.transpose(2, 0, 1))
    case("transpose", in_="x", axes=[2, 0, 1], out="transpose_out")

    add("slice_out", x[0:2, 0:3, 1:4:2])
    case("slice", in_="x", start=[0, 0, 1], stop=[2, 3, 4], strides=[1, 1, 2], out="slice_out")

    add("concat_out", mx.concatenate([x, x2], axis=2))
    case("concat", ins=["x", "x2"], axis=2, out="concat_out")

    add("broadcast_out", mx.broadcast_to(w4.reshape(1, 1, 4), (2, 3, 4)))
    case("broadcast", in_="w4", shape=[2, 3, 4], out="broadcast_out")

    # f16 and bf16 are exactly representable in the source values.
    fx = mx.array([[0.5, -1.25], [3.0, 0.125]], dtype=mx.float32)
    add("fmt", fx)
    add("f16", fx.astype(mx.float16))
    add("f16_out", fx.astype(mx.float16).astype(mx.float32))
    add("f16_via_f32", fx.astype(mx.float16).astype(mx.float32))
    case("astype_f16", in_="fmt", dtype="float16", out="f16_out")
    case("create_f16", in_="f16", out="f16_via_f32")
    add("bf16", fx.astype(mx.bfloat16))
    add("bf16_out", fx.astype(mx.bfloat16).astype(mx.float32))
    case("astype_bf16", in_="fmt", dtype="bfloat16", out="bf16_out")
    case("create_bf16", in_="bf16", out="bf16_out")

    # --- elementwise and matmul ------------------------------------------
    for op, fn in [
        ("add", lambda: x + y),
        ("sub", lambda: x - y),
        ("mul", lambda: x * y),
        ("div", lambda: x / y),
        ("maximum", lambda: mx.maximum(x, y)),
    ]:
        add(op + "_out", fn())
        case(op, a="x", b="y", out=op + "_out")

    add("matmul_out", a2 @ b2)
    case("matmul", a="a2", b="b2", out="matmul_out")

    add("where_out", mx.where(x > y, x, y * 0.5))
    add("cond", (x > y).astype(mx.bool_))
    add("where_y", y * 0.5)
    case("where", cond="cond", x="x", y="where_y", out="where_out")

    # --- activations ------------------------------------------------------
    add("silu_out", act * mx.sigmoid(act))
    case("silu", in_="act_x", out="silu_out")
    add("gelu_out", act * (1 + mx.erf(act / math.sqrt(2))) / 2)
    case("gelu", in_="act_x", out="gelu_out")
    t = mx.clip(act, -10, 10)
    u = 1 + mx.tanh(math.sqrt(2 / math.pi) * (t + 0.044715 * t**3))
    add("gelu_approx_out", 0.5 * act * u)
    case("gelu_approx", in_="act_x", out="gelu_approx_out")
    add("gelu_fast_out", act * mx.sigmoid(1.702 * act))
    case("gelu_fast", in_="act_x", out="gelu_fast_out")
    act16 = act.astype(mx.float16)
    add("act_x16", act16)
    add("silu16_out", (act16 * mx.sigmoid(act16)).astype(mx.float32))
    add("gelu16_out", (act16 * (1 + mx.erf(act16 / math.sqrt(2))) / 2).astype(mx.float32))
    t16 = mx.clip(act16, -10, 10)
    u16 = 1 + mx.tanh(math.sqrt(2 / math.pi) * (t16 + 0.044715 * t16**3))
    add("gelu_approx16_out", (0.5 * act16 * u16).astype(mx.float32))
    case("silu_f16", in_="act_x16", out="silu16_out")
    case("gelu_f16", in_="act_x16", out="gelu16_out")
    case("gelu_approx_f16", in_="act_x16", out="gelu_approx16_out")
    add("sin_out", mx.sin(act))
    add("cos_out", mx.cos(act))
    case("sin", in_="act_x", out="sin_out")
    case("cos", in_="act_x", out="cos_out")

    # --- norms and softmax ------------------------------------------------
    add("softmax_out", mx.softmax(x, axis=-1))
    case("softmax", in_="x", axis=-1, precise=False, out="softmax_out")
    add("rms_out", mx.fast.rms_norm(x, w4, 1e-5))
    case("rms_norm", in_="x", weight="w4", eps=1e-5, out="rms_out")
    add("layer_out", mx.fast.layer_norm(x, w4, bias4, 1e-5))
    case("layer_norm", in_="x", weight="w4", bias="bias4", eps=1e-5, out="layer_out")

    # --- sampling ---------------------------------------------------------
    add("argmax_out", mx.argmax(x, axis=-1))
    case("argmax", in_="x", axis=-1, keepdims=False, out="argmax_out")
    add("topk_out", mx.topk(x, 2, axis=-1))
    case("topk", in_="x", top_k=2, axis=-1, out="topk_out")
    add("argpart_out", mx.argpartition(x, 2, axis=-1))
    case("argpartition", in_="x", kth=2, axis=-1, out="argpart_out")
    add("take_idx", mx.array([[0, 2], [1, 0]], dtype=mx.int32))
    add("take_out", mx.take(x, mx.array([[0, 2], [1, 0]], dtype=mx.int32), axis=1))
    case("take", in_="x", indices="take_idx", axis=1, out="take_out")
    add("sum_out", mx.sum(x, axis=1))
    case("sum", in_="x", axis=1, keepdims=False, out="sum_out")

    # --- attention --------------------------------------------------------
    q = mx.array([[[[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6]]], [[[0.2, 0.1], [0.0, -0.3], [0.7, 0.2]]]], dtype=mx.float32)
    k = mx.array([[[[0.1, 0.2], [-0.3, 0.4], [0.5, -0.6], [0.7, 0.8]]], [[[0.1, 0.2], [-0.3, 0.4], [0.5, -0.6], [0.7, 0.8]]]], dtype=mx.float32)
    v = mx.array([[[[0.2, -0.1], [0.3, 0.5], [-0.4, 0.6], [0.7, -0.8]]], [[[0.2, -0.1], [0.3, 0.5], [-0.4, 0.6], [0.7, -0.8]]]], dtype=mx.float32)
    add("q", q)
    add("k", k)
    add("v", v)
    scale = 1 / math.sqrt(2)

    bm = [[[[True, True, False, False], [True, True, True, False], [True, True, True, True]]]]
    mask_bool = mx.array(bm, dtype=mx.bool_)
    add("mask_bool", mask_bool)
    add("mask_add", mx.where(mask_bool, mx.array(0.0, mx.float32), mx.array(-1e9, mx.float32)))
    add("sdpa_bool_out", mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask_bool))
    case("sdpa_bool", q="q", k="k", v="v", scale=scale, mask_mode="array", mask="mask_bool", out="sdpa_bool_out")
    add("sdpa_add_out", mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask=mx.where(mask_bool, mx.array(0.0, mx.float32), mx.array(-1e9, mx.float32))))
    case("sdpa_add", q="q", k="k", v="v", scale=scale, mask_mode="array", mask="mask_add", out="sdpa_add_out")

    qc = mx.array([[[[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6]]]], dtype=mx.float32)
    kc = mx.array([[[[0.1, 0.2], [-0.3, 0.4], [0.5, -0.6]]]], dtype=mx.float32)
    vc = mx.array([[[[0.2, -0.1], [0.3, 0.5], [-0.4, 0.6]]]], dtype=mx.float32)
    add("qc", qc)
    add("kc", kc)
    add("vc", vc)
    add("sdpa_causal_out", mx.fast.scaled_dot_product_attention(qc, kc, vc, scale=scale, mask="causal"))
    case("sdpa_causal", q="qc", k="kc", v="vc", scale=scale, mask_mode="causal", out="sdpa_causal_out")

    scores = (q @ k.transpose(0, 1, 3, 2)) * scale
    add("scores", scores)
    addmask = mx.array(tensors["mask_add"]["data"], dtype=mx.float32).reshape(1, 1, 3, 4)
    add("msm_out", mx.softmax(scores + addmask, axis=-1) @ v)
    case("masked_softmax_matmul", scores="scores", mask="mask_add", values="v", out="msm_out")

    # --- rope -------------------------------------------------------------
    rx = mx.array([[[[0.1, 0.2, 0.3, 0.4], [-0.1, 0.5, -0.2, 0.3]],
                    [[0.6, -0.3, 0.2, 0.1], [0.4, 0.2, -0.5, 0.7]],
                    [[-0.2, 0.8, 0.1, -0.4], [0.3, -0.6, 0.2, 0.5]],
                    [[0.9, 0.1, -0.3, 0.2], [-0.7, 0.4, 0.6, -0.1]]]], dtype=mx.float32)
    add("rope_x", rx)
    add("rope_out", mx.fast.rope(rx, 4, traditional=False, base=10000.0, scale=1.0, offset=2))
    case("rope", in_="rope_x", dims=4, traditional=False, base=10000.0, scale=1.0, offset=2, out="rope_out")
    off = mx.array([2], dtype=mx.int32)
    add("rope_off", off)
    add("rope_dyn_out", mx.fast.rope(rx, 4, traditional=False, base=10000.0, scale=1.0, offset=off))
    case("rope_dynamic", in_="rope_x", dims=4, traditional=False, base=10000.0, scale=1.0,
         offset_rows="rope_off", out="rope_dyn_out")

    # --- quantization -----------------------------------------------------
    wq_in = mx.array([((i * 37 + 11) % 101 - 50) / 50 for i in range(32 * 64)], dtype=mx.float32).reshape(32, 64)
    qx = mx.array([((i * 13 + 7) % 23 - 11) / 11 for i in range(2 * 64)], dtype=mx.float32).reshape(2, 64)
    add("quant_w", wq_in)
    add("quant_x", qx)
    for bits in (4, 8):
        wq, scales, biases = mx.quantize(wq_in, group_size=32, bits=bits)
        suffix = f"q{bits}"
        add(suffix + "_wq", wq)
        add(suffix + "_scales", scales)
        add(suffix + "_biases", biases)
        add(suffix + "_out", mx.quantized_matmul(qx, wq, scales, biases, transpose=True, group_size=32, bits=bits))
        case("quantize" + suffix, in_="quant_w", group_size=32, bits=bits, mode="affine",
             weights=suffix + "_wq", scales=suffix + "_scales", biases=suffix + "_biases")
        case("quantized_matmul" + suffix, in_="quant_x", weights=suffix + "_wq",
             scales=suffix + "_scales", biases=suffix + "_biases", transpose=True,
             group_size=32, bits=bits, mode="affine", out=suffix + "_out")

    # --- KV buffer updates and scatter ------------------------------------
    base = mx.array([i % 7 for i in range(1 * 4 * 2)], dtype=mx.float32).reshape(1, 4, 2)
    upd = mx.array([10, 11, 12, 13], dtype=mx.float32).reshape(1, 2, 2)
    add("kv_base", base)
    add("kv_upd", upd)
    add("slice_update_out", mx.slice_update(base, upd, mx.array([0, 1, 0]), axes=(0, 1, 2)))
    case("slice_update", in_="kv_base", update="kv_upd", start=[0, 1, 0], stop=[1, 3, 2],
         strides=[1, 1, 1], out="slice_update_out")

    kvd = mx.array([i % 5 for i in range(1 * 2 * 6 * 2)], dtype=mx.float32).reshape(1, 2, 6, 2)
    kvu = mx.array([i / 2 - 1 for i in range(1 * 2 * 2 * 2)], dtype=mx.float32).reshape(1, 2, 2, 2)
    add("kvd_base", kvd)
    add("kvd_upd", kvu)
    add("kvd_start", mx.array([2], dtype=mx.int32))
    add("slice_dyn_out", mx.slice_update(kvd, kvu, mx.array([2]), axes=(2,)))
    case("slice_update_dynamic", in_="kvd_base", update="kvd_upd", start_tensor="kvd_start",
         axes=[2], out="slice_dyn_out")

    put_base = mx.array([i / 3 for i in range(6)], dtype=mx.float32).reshape(2, 3)
    put_idx = mx.array([[0, 2], [1, 0]], dtype=mx.int32)
    put_vals = mx.array([[9, 8], [7, 6]], dtype=mx.float32)
    add("put_base", put_base)
    add("put_idx", put_idx)
    add("put_vals", put_vals)
    add("put_out", mx.put_along_axis(put_base, put_idx, put_vals, axis=1))
    case("put_along_axis", in_="put_base", indices="put_idx", values="put_vals", axis=1, out="put_out")

    data = {"mlx": mx.__version__, "tensors": tensors, "cases": cases}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"wrote {args.out}: {len(tensors)} tensors, {len(cases)} cases, mlx {mx.__version__}")


if __name__ == "__main__":
    main()
