package mlxrt

// RMSNorm is mlx_fast_rms_norm: x / rms(x) * weight over the last axis.
// weight may be nil. eps is added to the mean square.
func (l *Library) RMSNorm(s *Stream, x, weight *Array, eps float32) (*Array, error) {
	xh, err := x.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var wh handle
	if weight != nil {
		if wh, err = weight.handle(); err != nil {
			return nil, err
		}
	}
	var out handle
	err = l.call("mlx_fast_rms_norm", func() int32 {
		return l.m.fastRMSNorm(&out, xh, wh, eps, sh)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(out), nil
}

// LayerNorm is mlx_fast_layer_norm: (x - mean) / sqrt(var + eps) * weight +
// bias over the last axis. weight and bias may be nil.
func (l *Library) LayerNorm(s *Stream, x, weight, bias *Array, eps float32) (*Array, error) {
	xh, err := x.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var wh, bh handle
	if weight != nil {
		if wh, err = weight.handle(); err != nil {
			return nil, err
		}
	}
	if bias != nil {
		if bh, err = bias.handle(); err != nil {
			return nil, err
		}
	}
	var out handle
	err = l.call("mlx_fast_layer_norm", func() int32 {
		return l.m.fastLayerNorm(&out, xh, wh, bh, eps, sh)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(out), nil
}
