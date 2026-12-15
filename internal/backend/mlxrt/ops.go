package mlxrt

func (a *Array) binary(s *Stream, op string, b *Array, fn func(*handle, handle, handle, handle) int32) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	bh, err := b.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call(op, func() int32 {
		return fn(&out, h, bh, sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

func (a *Array) unary(s *Stream, op string, fn func(*handle, handle, handle) int32) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call(op, func() int32 {
		return fn(&out, h, sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Add returns a + b (broadcasting).
func (a *Array) Add(s *Stream, b *Array) (*Array, error) {
	return a.binary(s, "mlx_add", b, a.s.l.m.add)
}

// Sub returns a - b.
func (a *Array) Sub(s *Stream, b *Array) (*Array, error) {
	return a.binary(s, "mlx_subtract", b, a.s.l.m.sub)
}

// Mul returns a * b.
func (a *Array) Mul(s *Stream, b *Array) (*Array, error) {
	return a.binary(s, "mlx_multiply", b, a.s.l.m.mul)
}

// Div returns a / b.
func (a *Array) Div(s *Stream, b *Array) (*Array, error) {
	return a.binary(s, "mlx_divide", b, a.s.l.m.div)
}

// Maximum returns elementwise max(a, b).
func (a *Array) Maximum(s *Stream, b *Array) (*Array, error) {
	return a.binary(s, "mlx_maximum", b, a.s.l.m.max)
}

// Matmul returns a @ b.
func (a *Array) Matmul(s *Stream, b *Array) (*Array, error) {
	return a.binary(s, "mlx_matmul", b, a.s.l.m.matmul)
}

// Pow returns a ** b elementwise.
func (a *Array) Pow(s *Stream, b *Array) (*Array, error) {
	return a.binary(s, "mlx_power", b, a.s.l.m.pow)
}

// Clip clamps a to [min, max]; nil bounds are open.
func (a *Array) Clip(s *Stream, min, max *Array) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var lo, hi handle
	if min != nil {
		if lo, err = min.handle(); err != nil {
			return nil, err
		}
	}
	if max != nil {
		if hi, err = max.handle(); err != nil {
			return nil, err
		}
	}
	var out handle
	err = a.s.l.call("mlx_clip", func() int32 {
		return a.s.l.m.clip(&out, h, lo, hi, sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Exp returns exp(a).
func (a *Array) Exp(s *Stream) (*Array, error) {
	return a.unary(s, "mlx_exp", a.s.l.m.exp)
}

// Log returns log(a).
func (a *Array) Log(s *Stream) (*Array, error) {
	return a.unary(s, "mlx_log", a.s.l.m.log)
}

// Erf returns the Gauss error function of a.
func (a *Array) Erf(s *Stream) (*Array, error) {
	return a.unary(s, "mlx_erf", a.s.l.m.erf)
}

// Sigmoid returns 1/(1+exp(-a)).
func (a *Array) Sigmoid(s *Stream) (*Array, error) {
	return a.unary(s, "mlx_sigmoid", a.s.l.m.sigmoid)
}

// Tanh returns tanh(a).
func (a *Array) Tanh(s *Stream) (*Array, error) {
	return a.unary(s, "mlx_tanh", a.s.l.m.tanh)
}

// Cos returns cos(a).
func (a *Array) Cos(s *Stream) (*Array, error) {
	return a.unary(s, "mlx_cos", a.s.l.m.cos)
}

// Sin returns sin(a).
func (a *Array) Sin(s *Stream) (*Array, error) {
	return a.unary(s, "mlx_sin", a.s.l.m.sin)
}

// Negative returns -a.
func (a *Array) Negative(s *Stream) (*Array, error) {
	return a.unary(s, "mlx_negative", a.s.l.m.negative)
}

// Softmax returns softmax along axis. precise selects the slower, more
// accurate accumulation; mlx-lm uses the default (false).
func (a *Array) Softmax(s *Stream, axis int, precise bool) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_softmax_axis", func() int32 {
		return a.s.l.m.softmaxAxis(&out, h, int32(axis), precise, sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Sum reduces along axis.
func (a *Array) Sum(s *Stream, axis int, keepdims bool) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_sum_axis", func() int32 {
		return a.s.l.m.sumAxis(&out, h, int32(axis), keepdims, sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Argmax returns the index of the maximum along axis (uint32 in MLX
// 0.32.5; read it with Uint32s).
func (a *Array) Argmax(s *Stream, axis int, keepdims bool) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_argmax_axis", func() int32 {
		return a.s.l.m.argmaxAxis(&out, h, int32(axis), keepdims, sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// ArgPartition returns indices that partition a around kth along axis
// (uint32 in MLX 0.32.5; read it with Uint32s).
// Together with TakeAxis it gives the top-k candidate set for sampling.
func (a *Array) ArgPartition(s *Stream, kth, axis int) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_argpartition_axis", func() int32 {
		return a.s.l.m.argpartitionAxis(&out, h, int32(kth), int32(axis), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// TopK returns the k largest elements along axis, sorted ascending.
func (a *Array) TopK(s *Stream, k, axis int) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_topk_axis", func() int32 {
		return a.s.l.m.topkAxis(&out, h, int32(k), int32(axis), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Where returns x where condition is true, y otherwise.
func (l *Library) Where(s *Stream, condition, x, y *Array) (*Array, error) {
	ch, err := condition.handle()
	if err != nil {
		return nil, err
	}
	xh, err := x.handle()
	if err != nil {
		return nil, err
	}
	yh, err := y.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = l.call("mlx_where", func() int32 {
		return l.m.where(&out, ch, xh, yh, sh)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(out), nil
}
