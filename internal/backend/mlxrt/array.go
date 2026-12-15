package mlxrt

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"
)

// Array is one owned MLX array. It is a reference-counted value; call Release
// when done. A cleanup frees the native array if the Go value is collected
// first. Pointers are stable across ops: every op allocates a new Array.
type Array struct {
	s *arrayState
}

type arrayState struct {
	l       *Library
	h       handle
	cleanup runtime.Cleanup
}

// ErrReleased matches use of an array after Release.
var ErrReleased = errors.New("mlxrt: array released")

func (l *Library) wrap(h handle) *Array {
	st := &arrayState{l: l, h: h}
	a := &Array{s: st}
	st.cleanup = runtime.AddCleanup(st, func(h handle) {
		l.freeArray(h)
	}, h)
	return a
}

// Release frees this array's native handle. It is safe to call twice.
func (a *Array) Release() {
	if a == nil || a.s == nil {
		return
	}
	st := a.s
	// Stop the cleanup first. Cleanup.Stop only takes effect while the
	// attached pointer is reachable, so KeepAlive across it keeps the runtime
	// from queuing a second free of the same handle.
	st.cleanup.Stop()
	runtime.KeepAlive(st)
	callMu.Lock()
	h := st.h
	st.h = 0
	if h != 0 {
		st.l.m.arrFree(h)
	}
	callMu.Unlock()
}

func (a *Array) handle() (handle, error) {
	if a == nil || a.s == nil || a.s.h == 0 {
		return 0, ErrReleased
	}
	return a.s.h, nil
}

func (a *Array) lib() *Library { return a.s.l }

// Shape returns the array shape.
func (a *Array) Shape() (Dims, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	var d Dims
	err = a.s.l.call("mlx_array_shape", func() int32 {
		n := a.s.l.m.arrNdim(h)
		shape := a.s.l.m.arrShape(h)
		if n > 0 && shape == nil {
			return 1
		}
		d = append(Dims(nil), unsafe.Slice(shape, int(n))...)
		return 0
	})
	return d, err
}

// Ndim returns the number of dimensions.
func (a *Array) Ndim() (int, error) {
	h, err := a.handle()
	if err != nil {
		return 0, err
	}
	var n int
	err = a.s.l.call("mlx_array_ndim", func() int32 {
		n = int(a.s.l.m.arrNdim(h))
		return 0
	})
	return n, err
}

// Dtype returns the element type.
func (a *Array) Dtype() (Dtype, error) {
	h, err := a.handle()
	if err != nil {
		return 0, err
	}
	var d Dtype
	err = a.s.l.call("mlx_array_dtype", func() int32 {
		d = Dtype(a.s.l.m.arrDtype(h))
		return 0
	})
	return d, err
}

// Size returns the number of elements.
func (a *Array) Size() (int, error) {
	h, err := a.handle()
	if err != nil {
		return 0, err
	}
	var n int
	err = a.s.l.call("mlx_array_size", func() int32 {
		n = int(a.s.l.m.arrSize(h))
		return 0
	})
	return n, err
}

// Nbytes returns the array size in bytes.
func (a *Array) Nbytes() (int, error) {
	h, err := a.handle()
	if err != nil {
		return 0, err
	}
	var n int
	err = a.s.l.call("mlx_array_nbytes", func() int32 {
		n = int(a.s.l.m.arrNbytes(h))
		return 0
	})
	return n, err
}

// Eval materializes this array now.
func (a *Array) Eval() error {
	h, err := a.handle()
	if err != nil {
		return err
	}
	return a.s.l.call("mlx_array_eval", func() int32 {
		return a.s.l.m.arrEval(h)
	})
}

// Float32s evaluates the array and copies its data out. The array must
// already be float32; use Astype first otherwise.
func (a *Array) Float32s(s *Stream) ([]float32, error) {
	return readData(a, s, Float32, a.s.l.m.arrF32)
}

// Int32s evaluates the array and copies its data out (dtype must be int32).
func (a *Array) Int32s(s *Stream) ([]int32, error) { return readData(a, s, Int32, a.s.l.m.arrI32) }

// Uint32s evaluates the array and copies its data out (dtype must be uint32).
func (a *Array) Uint32s(s *Stream) ([]uint32, error) { return readData(a, s, Uint32, a.s.l.m.arrU32) }

// Bools evaluates the array and copies its data out (dtype must be bool).
func (a *Array) Bools(s *Stream) ([]bool, error) { return readData(a, s, Bool, a.s.l.m.arrBool) }

func readData[T any](a *Array, s *Stream, want Dtype, data func(handle) *T) ([]T, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out []T
	err = a.s.l.call("mlx_array_data", func() int32 {
		if got := Dtype(a.s.l.m.arrDtype(h)); got != want {
			// Report before the copy so the caller sees the mismatch.
			return 1
		}
		// A transposed/sliced MLX array is a view over strides; its data
		// pointer is not in logical order. Materialize a contiguous copy.
		var c handle
		if rc := a.s.l.m.contiguous(&c, h, false, sh); rc != 0 {
			return rc
		}
		defer a.s.l.m.arrFree(c)
		if rc := a.s.l.m.arrEval(c); rc != 0 {
			return rc
		}
		n := int(a.s.l.m.arrSize(c))
		if n == 0 {
			out = []T{}
			return 0
		}
		p := data(c)
		if p == nil {
			return 1
		}
		out = append([]T(nil), unsafe.Slice(p, n)...)
		return 0
	})
	if err != nil {
		if d, derr := a.Dtype(); derr == nil && d != want {
			return nil, fmt.Errorf("mlxrt: array dtype is %s, want %s", d, want)
		}
		return nil, err
	}
	return out, nil
}

func shapePtr(shape Dims) *int32 {
	if len(shape) == 0 {
		return nil
	}
	return &shape[0]
}

func (l *Library) newFromData(op string, ptr unsafe.Pointer, shape Dims, d Dtype) (*Array, error) {
	if shape.Vol() < 0 {
		return nil, fmt.Errorf("mlxrt: %s: negative dimension in %s", op, shape)
	}
	h, err := l.callHandle(op, func() handle {
		return l.m.arrNewData(ptr, shapePtr(shape), int32(len(shape)), int32(d))
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(h), nil
}

func (l *Library) newTyped(op string, n int, shape Dims, d Dtype, ptr unsafe.Pointer) (*Array, error) {
	if want := shape.Vol(); want != n {
		return nil, fmt.Errorf("mlxrt: %s: %d elements for shape %s (%d)", op, n, shape, want)
	}
	if n == 0 {
		return l.newFromData(op, nil, shape, d)
	}
	return l.newFromData(op, ptr, shape, d)
}

// NewFloat32 creates a float32 array from Go data. The data is copied.
func (l *Library) NewFloat32(data []float32, shape Dims) (*Array, error) {
	var p unsafe.Pointer
	if len(data) > 0 {
		p = unsafe.Pointer(&data[0])
	}
	a, err := l.newTyped("mlx_array_new_data", len(data), shape, Float32, p)
	runtime.KeepAlive(data)
	return a, err
}

// NewFloat16 creates a float16 array from raw IEEE half bit patterns (as
// produced by a safetensors loader, for example). The bits are copied.
func (l *Library) NewFloat16(bits []uint16, shape Dims) (*Array, error) {
	var p unsafe.Pointer
	if len(bits) > 0 {
		p = unsafe.Pointer(&bits[0])
	}
	a, err := l.newTyped("mlx_array_new_data", len(bits), shape, Float16, p)
	runtime.KeepAlive(bits)
	return a, err
}

// NewBFloat16 creates a bfloat16 array from raw bit patterns (the upper 16
// bits of a float32). The bits are copied.
func (l *Library) NewBFloat16(bits []uint16, shape Dims) (*Array, error) {
	var p unsafe.Pointer
	if len(bits) > 0 {
		p = unsafe.Pointer(&bits[0])
	}
	a, err := l.newTyped("mlx_array_new_data", len(bits), shape, BFloat16, p)
	runtime.KeepAlive(bits)
	return a, err
}

// NewInt32 creates an int32 array from Go data.
func (l *Library) NewInt32(data []int32, shape Dims) (*Array, error) {
	var p unsafe.Pointer
	if len(data) > 0 {
		p = unsafe.Pointer(&data[0])
	}
	a, err := l.newTyped("mlx_array_new_data", len(data), shape, Int32, p)
	runtime.KeepAlive(data)
	return a, err
}

// NewUint32 creates a uint32 array from Go data (quantized weights, for
// example).
func (l *Library) NewUint32(data []uint32, shape Dims) (*Array, error) {
	var p unsafe.Pointer
	if len(data) > 0 {
		p = unsafe.Pointer(&data[0])
	}
	a, err := l.newTyped("mlx_array_new_data", len(data), shape, Uint32, p)
	runtime.KeepAlive(data)
	return a, err
}

// NewBool creates a boolean array from Go data. A true element keeps the
// position in an attention mask.
func (l *Library) NewBool(data []bool, shape Dims) (*Array, error) {
	var p unsafe.Pointer
	if len(data) > 0 {
		p = unsafe.Pointer(&data[0])
	}
	a, err := l.newTyped("mlx_array_new_data", len(data), shape, Bool, p)
	runtime.KeepAlive(data)
	return a, err
}

// NewScalarInt creates a 0-d int32 array.
func (l *Library) NewScalarInt(v int32) (*Array, error) {
	h, err := l.callHandle("mlx_array_new_int", func() handle {
		return l.m.arrNewInt(v)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(h), nil
}

// NewScalarFloat32 creates a 0-d float32 array.
func (l *Library) NewScalarFloat32(v float32) (*Array, error) {
	h, err := l.callHandle("mlx_array_new_float32", func() handle {
		return l.m.arrNewF32(v)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(h), nil
}

// Zeros creates an array of zeros.
func (l *Library) Zeros(s *Stream, shape Dims, d Dtype) (*Array, error) {
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	if shape.Vol() < 0 {
		return nil, fmt.Errorf("mlxrt: zeros: negative dimension in %s", shape)
	}
	var h handle
	err = l.call("mlx_zeros", func() int32 {
		return l.m.zeros(&h, shapePtr(shape), uintptr(len(shape)), int32(d), sh)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(h), nil
}

// Arange creates [start, stop) with step.
func (l *Library) Arange(s *Stream, start, stop, step float64, d Dtype) (*Array, error) {
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var h handle
	err = l.call("mlx_arange", func() int32 {
		return l.m.arange(&h, start, stop, step, int32(d), sh)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(h), nil
}

// Astype converts to dtype.
func (a *Array) Astype(s *Stream, d Dtype) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_astype", func() int32 {
		return a.s.l.m.astype(&out, h, int32(d), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Contiguous returns a contiguous copy of a (mlx_contiguous). Data access
// already does this internally, but a graph that keeps a transposed KV view
// may want it explicitly.
func (a *Array) Contiguous(s *Stream) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_contiguous", func() int32 {
		return a.s.l.m.contiguous(&out, h, false, sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Reshape returns an array with a new shape.
func (a *Array) Reshape(s *Stream, shape Dims) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_reshape", func() int32 {
		return a.s.l.m.reshape(&out, h, shapePtr(shape), uintptr(len(shape)), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Transpose permutes axes; nil means reverse all axes.
func (a *Array) Transpose(s *Stream, axes Dims) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_transpose_axes", func() int32 {
		return a.s.l.m.transpose(&out, h, shapePtr(axes), uintptr(len(axes)), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Slice returns a[start:stop:strides]. The three slices must have the same
// length; nil strides mean 1.
func (a *Array) Slice(s *Stream, start, stop, strides Dims) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	if len(start) != len(stop) || (len(strides) != 0 && len(strides) != len(start)) {
		return nil, fmt.Errorf("mlxrt: slice: start %s, stop %s, strides %s differ", start, stop, strides)
	}
	var out handle
	err = a.s.l.call("mlx_slice", func() int32 {
		return a.s.l.m.slice(&out, h, shapePtr(start), uintptr(len(start)), shapePtr(stop), uintptr(len(stop)), shapePtr(strides), uintptr(len(strides)), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// BroadcastTo broadcasts to shape.
func (a *Array) BroadcastTo(s *Stream, shape Dims) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_broadcast_to", func() int32 {
		return a.s.l.m.broadcast(&out, h, shapePtr(shape), uintptr(len(shape)), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// SliceUpdate returns a copy of a with update written at start:stop:strides.
func (a *Array) SliceUpdate(s *Stream, update *Array, start, stop, strides Dims) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	uh, err := update.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_slice_update", func() int32 {
		return a.s.l.m.sliceUpdate(&out, h, uh, shapePtr(start), uintptr(len(start)), shapePtr(stop), uintptr(len(stop)), shapePtr(strides), uintptr(len(strides)), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// SliceUpdateDynamic writes update into a at the array-valued start. This is
// how a KV buffer is updated at the decode offset: a is [1,H,cap,D], update
// is [1,H,L,D], start is [offset], axes is {2}.
func (a *Array) SliceUpdateDynamic(s *Stream, update, start *Array, axes Dims) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	uh, err := update.handle()
	if err != nil {
		return nil, err
	}
	sth, err := start.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_slice_update_dynamic", func() int32 {
		return a.s.l.m.sliceDyn(&out, h, uh, sth, shapePtr(axes), uintptr(len(axes)), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// Concatenate joins arrays along axis.
func (l *Library) Concatenate(s *Stream, axis int, arrays ...*Array) (*Array, error) {
	if len(arrays) == 0 {
		return nil, errors.New("mlxrt: concatenate: no arrays")
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = l.call("mlx_concatenate_axis", func() int32 {
		v, rc := l.vector(arrays)
		if rc != 0 {
			return rc
		}
		defer l.m.vecFree(v)
		return l.m.concat(&out, v, int32(axis), sh)
	})
	if err != nil {
		return nil, err
	}
	return l.wrap(out), nil
}

// TakeAxis returns a.take(indices, axis).
func (a *Array) TakeAxis(s *Stream, indices *Array, axis int) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	ih, err := indices.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_take_axis", func() int32 {
		return a.s.l.m.takeAxis(&out, h, ih, int32(axis), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}

// PutAlongAxis writes values at indices along axis (mlx_put_along_axis).
func (a *Array) PutAlongAxis(s *Stream, indices, values *Array, axis int) (*Array, error) {
	h, err := a.handle()
	if err != nil {
		return nil, err
	}
	ih, err := indices.handle()
	if err != nil {
		return nil, err
	}
	vh, err := values.handle()
	if err != nil {
		return nil, err
	}
	sh, err := s.handle()
	if err != nil {
		return nil, err
	}
	var out handle
	err = a.s.l.call("mlx_put_along_axis", func() int32 {
		return a.s.l.m.putAxis(&out, h, ih, vh, int32(axis), sh)
	})
	if err != nil {
		return nil, err
	}
	return a.s.l.wrap(out), nil
}
