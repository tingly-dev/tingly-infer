package mlxrt

import "fmt"

// SDPAOptions configures ScaledDotProductAttention.
type SDPAOptions struct {
	// Scale multiplies Q @ K^T; usually 1/sqrt(head_dim).
	Scale float32
	// WindowSize is the sliding-window size; zero means no window (-1).
	WindowSize int
	// Mask selects the mask mode: "" (none, or "array" when Mask is set),
	// "causal", or "array". MLX's fused kernels accept boolean masks (true =
	// keep) and additive masks (0 = keep, -inf = mask).
	MaskMode string
	// Mask is the boolean or additive mask for MaskMode "array". It is nil
	// for causal mode.
	Mask *Array
	// Sinks is the optional attention-sink array.
	Sinks *Array
	// ForceFused rejects instead of falling back to the decomposed path when
	// the backend cannot fuse this configuration.
	ForceFused bool
}

// ScaledDotProductAttention computes O = softmax(Q @ K^T * scale + mask) @ V
// through mlx_fast_scaled_dot_product_attention, whose inputs are rank-4
// [B, H, L, D] (or [B, H, L, S] for K/V during prefill). MLX decides whether
// the fused kernel applies; on the CPU reference build it decomposes, which
// is the same math.
func (l *Library) ScaledDotProductAttention(s *Stream, q, k, v *Array, o SDPAOptions) (*Array, error) {
	qh, err := q.handle()
	if err != nil {
		return nil, err
	}
	kh, err := k.handle()
	if err != nil {
		return nil, err
	}
	vh, err := v.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	mode := o.MaskMode
	if mode == "" && o.Mask != nil {
		mode = "array"
	}
	switch mode {
	case "", "causal", "array":
	default:
		return nil, fmt.Errorf("mlxrt: sdpa: invalid mask mode %q", mode)
	}
	if mode == "causal" && o.Mask != nil {
		return nil, fmt.Errorf("mlxrt: sdpa: causal mode takes no mask array")
	}
	if mode == "array" && o.Mask == nil {
		return nil, fmt.Errorf("mlxrt: sdpa: array mode needs a mask")
	}
	var mh, sinkh handle
	if o.Mask != nil {
		if mh, err = o.Mask.handle(); err != nil {
			return nil, err
		}
	}
	if o.Sinks != nil {
		if sinkh, err = o.Sinks.handle(); err != nil {
			return nil, err
		}
	}
	window := o.WindowSize
	if window == 0 {
		window = -1
	}
	var out handle
	err = l.call("mlx_fast_scaled_dot_product_attention", func() int32 {
		return l.m.fastSDPA(&out, qh, kh, vh, o.Scale, int32(window), mode, mh, sinkh, o.ForceFused, sh)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(out), nil
}

// MaskedSoftmaxMatmul is the explicit attention path:
// softmax(scores + mask, last axis) @ values. mask may be nil. scores is
// typically Q @ K^T * scale with shape [B, H, L, S]; the mask broadcasts over
// heads.
func (l *Library) MaskedSoftmaxMatmul(s *Stream, scores, mask, values *Array) (*Array, error) {
	x := scores
	var held *Array
	if mask != nil {
		var err error
		if x, err = scores.Add(s, mask); err != nil {
			return nil, err
		}
		held = x
		defer held.Release()
	}
	p, err := x.Softmax(s, -1, false)
	if err != nil {
		return nil, err
	}
	defer p.Release()
	return p.Matmul(s, values)
}
