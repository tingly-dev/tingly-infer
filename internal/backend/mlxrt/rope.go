package mlxrt

import "fmt"

// RopeOptions configures FastRope. The fused op applies rotation to the last
// `Dims` elements of the last axis of x, whose layout is [B, L, H, D].
type RopeOptions struct {
	// Dims is the rotary dimension; it must be even.
	Dims int
	// Traditional selects rotate-half (true) or interleaved pairs (false).
	Traditional bool
	// Base is the RoPE theta. Zero leaves it unset, so MLX's default (10000)
	// applies.
	Base float32
	// Scale is the position scale. Zero means 1.
	Scale float32
	// Offset is the scalar position offset. It is ignored when OffsetRows is
	// set.
	Offset int
	// OffsetRows supplies one offset per batch row (an int array). When set,
	// the dynamic fast-rope primitive is used instead of the scalar one.
	OffsetRows *Array
	// Freqs optionally supplies precomputed frequencies.
	Freqs *Array
}

// FastRope applies rotary position embeddings (mlx_fast_rope, or
// mlx_fast_rope_dynamic when OffsetRows is set). The manual primitives are
// Cos, Sin, Mul, Concatenate, Slice and Negative.
func (l *Library) FastRope(s *Stream, x *Array, o RopeOptions) (*Array, error) {
	xh, err := x.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	if o.Dims <= 0 {
		return nil, fmt.Errorf("mlxrt: rope: invalid dims %d", o.Dims)
	}
	scale := o.Scale
	if scale == 0 {
		scale = 1
	}
	base := optionalFloat{Value: o.Base, HasValue: o.Base != 0}
	var freqs handle
	if o.Freqs != nil {
		if freqs, err = o.Freqs.handle(); err != nil {
			return nil, err
		}
	}
	var out handle
	if o.OffsetRows != nil {
		oh, err := o.OffsetRows.handle()
		if err != nil {
			return nil, err
		}
		err = l.call("mlx_fast_rope_dynamic", func() int32 {
			return l.m.fastRopeDyn(&out, xh, int32(o.Dims), o.Traditional, base, scale, oh, freqs, sh)
		})
		if err != nil {
			return nil, err
		}
		return l.wrap(out), nil
	}
	err = l.call("mlx_fast_rope", func() int32 {
		return l.m.fastRope(&out, xh, int32(o.Dims), o.Traditional, base, scale, int32(o.Offset), freqs, sh)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(out), nil
}
