package mlxrt

import "fmt"

// Quantized holds the output of Quantize: packed weights plus per-group
// scales and (for affine mode) biases.
type Quantized struct {
	Weights *Array
	Scales  *Array
	Biases  *Array // nil for two-output modes
}

// Quantize packs w with group-wise affine quantization (mlx_quantize). mode
// "" selects "affine", the mode mlx-community checkpoints use. groupSize and
// bits must match the checkpoint's quantization config (for example 64/4).
func (l *Library) Quantize(s *Stream, w *Array, groupSize, bits int, mode string) (Quantized, error) {
	wh, err := w.handle()
	if err != nil {
		return Quantized{}, err
	}
	sh, err := s.handle()
	if err != nil {
		return Quantized{}, err
	}
	if groupSize <= 0 || bits <= 0 {
		return Quantized{}, fmt.Errorf("mlxrt: quantize: invalid group %d / bits %d", groupSize, bits)
	}
	if mode == "" {
		mode = "affine"
	}
	var vec handle
	err = l.call("mlx_quantize", func() int32 {
		return l.m.quantize(&vec, wh, optionalInt{int32(groupSize), true}, optionalInt{int32(bits), true}, mode, 0, sh)
	})
	if err != nil {
		return Quantized{}, err
	}
	var out Quantized
	err = l.call("mlx_vector_array_get", func() int32 {
		n := l.m.vecSize(vec)
		if n < 2 {
			return 1
		}
		for i, dst := range []**Array{&out.Weights, &out.Scales, &out.Biases} {
			if uintptr(i) >= n {
				break
			}
			var h handle
			if rc := l.m.vecGet(&h, vec, uintptr(i)); rc != 0 {
				return rc
			}
			*dst = l.wrap(h)
		}
		return 0
	})
	l.call("mlx_vector_array_free", func() int32 { return l.m.vecFree(vec) })
	if err != nil {
		out.Release()
		return Quantized{}, err
	}
	return out, nil
}

// Release frees all three arrays.
func (q Quantized) Release() {
	if q.Weights != nil {
		q.Weights.Release()
	}
	if q.Scales != nil {
		q.Scales.Release()
	}
	if q.Biases != nil {
		q.Biases.Release()
	}
}

// Dequantize expands packed affine weights (mlx_dequantize): w, scales and
// biases as stored in an mlx-community checkpoint. biases may be nil for
// two-output modes. The result has scales' dtype, which is what
// QuantizedEmbedding returns after dequantizing the rows it looked up.
func (a *Array) Dequantize(s *Stream, scales, biases *Array, groupSize, bits int, mode string) (*Array, error) {
	if a == nil || scales == nil {
		return nil, fmt.Errorf("mlxrt: dequantize: missing weights or scales")
	}
	wh, err := a.handle()
	if err != nil {
		return nil, err
	}
	sch, err := scales.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var bh handle
	if biases != nil {
		if bh, err = biases.handle(); err != nil {
			return nil, err
		}
	}
	if groupSize <= 0 || bits <= 0 {
		return nil, fmt.Errorf("mlxrt: dequantize: invalid group %d / bits %d", groupSize, bits)
	}
	if mode == "" {
		mode = "affine"
	}
	var out handle
	err = a.s.l.call("mlx_dequantize", func() int32 {
		return a.s.l.m.dequantize(&out, wh, sch, bh, optionalInt{int32(groupSize), true}, optionalInt{int32(bits), true}, mode, 0, optionalDtype{}, sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// QuantizedMatmul computes x @ dequantize(w) (mlx_quantized_matmul). w is the
// packed uint32 weight, scales/biases come from the checkpoint or Quantize.
// transpose matches nn.QuantizedLinear: weights are [out, in] and transposed
// for the multiply. groupSize/bits/mode must match the packing.
func (a *Array) QuantizedMatmul(s *Stream, w, scales, biases *Array, transpose bool, groupSize, bits int, mode string) (*Array, error) {
	xh, err := a.handle()
	if err != nil {
		return nil, err
	}
	wh, err := w.handle()
	if err != nil {
		return nil, err
	}
	sch, err := scales.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var bh handle
	if biases != nil {
		if bh, err = biases.handle(); err != nil {
			return nil, err
		}
	}
	if groupSize <= 0 || bits <= 0 {
		return nil, fmt.Errorf("mlxrt: quantized_matmul: invalid group %d / bits %d", groupSize, bits)
	}
	if mode == "" {
		mode = "affine"
	}
	var out handle
	err = a.s.l.call("mlx_quantized_matmul", func() int32 {
		return a.s.l.m.quantizedMatmul(&out, xh, wh, sch, bh, transpose, optionalInt{int32(groupSize), true}, optionalInt{int32(bits), true}, mode, sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}
