package mlxrt

import (
	"fmt"
)

// Dtype mirrors mlx_dtype. The values are the C enum, so a Dtype can be
// passed to mlx-c directly.
type Dtype int32

const (
	Bool      Dtype = 0
	Uint8     Dtype = 1
	Uint16    Dtype = 2
	Uint32    Dtype = 3
	Uint64    Dtype = 4
	Int8      Dtype = 5
	Int16     Dtype = 6
	Int32     Dtype = 7
	Int64     Dtype = 8
	Float16   Dtype = 9
	Float32   Dtype = 10
	Float64   Dtype = 11
	BFloat16  Dtype = 12
	Complex64 Dtype = 13
)

var dtypeNames = [...]string{
	"bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32",
	"int64", "float16", "float32", "float64", "bfloat16", "complex64",
}

func (d Dtype) String() string {
	if d >= 0 && int(d) < len(dtypeNames) {
		return dtypeNames[d]
	}
	return fmt.Sprintf("dtype(%d)", int32(d))
}

// DtypeSize returns the element size in bytes (mlx_dtype_size).
func (l *Library) DtypeSize(d Dtype) (int, error) {
	// mlx_dtype_size takes the enum by value and cannot fail, but it is a
	// native call, so serialize it like the rest.
	var n uintptr
	err := l.call("mlx_dtype_size", func() int32 {
		n = l.m.dtypeSizeFn(int32(d))
		return 0
	})
	return int(n), err
}

// Dims is an array shape. The elements are int32 because mlx-c shapes are C
// ints.
type Dims []int32

// Len is the number of dimensions.
func (d Dims) Len() int { return len(d) }

// Clone returns a copy, so callers can hand Dims to the library and keep
// theirs.
func (d Dims) Clone() Dims {
	if d == nil {
		return nil
	}
	return append(Dims(nil), d...)
}

// Vol is the number of elements, or -1 when a dimension is negative.
func (d Dims) Vol() int {
	n := 1
	for _, v := range d {
		if v < 0 {
			return -1
		}
		n *= int(v)
	}
	return n
}

func (d Dims) String() string { return fmt.Sprint([]int32(d)) }

// Device mirrors mlx_device_type.
type Device int32

const (
	CPU Device = 0
	GPU Device = 1
)

func (d Device) String() string {
	switch d {
	case CPU:
		return "cpu"
	case GPU:
		return "gpu"
	}
	return fmt.Sprintf("device(%d)", int32(d))
}
