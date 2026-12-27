package gguf

import (
	"math/bits"
	"strconv"
)

// ValueType is a GGUF metadata value type (enum gguf_type).
type ValueType uint32

// GGUF metadata value types.
const (
	TypeUint8 ValueType = iota
	TypeInt8
	TypeUint16
	TypeInt16
	TypeUint32
	TypeInt32
	TypeFloat32
	TypeBool
	TypeString
	TypeArray
	TypeUint64
	TypeInt64
	TypeFloat64
)

var valueTypeNames = [...]string{"u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "str", "arr", "u64", "i64", "f64"}

func (t ValueType) String() string {
	if int(t) < len(valueTypeNames) {
		return valueTypeNames[t]
	}
	return "type(" + strconv.FormatUint(uint64(t), 10) + ")"
}

// size is the encoded size of a fixed-size scalar, 0 for string and array.
func (t ValueType) size() int64 {
	switch t {
	case TypeUint8, TypeInt8, TypeBool:
		return 1
	case TypeUint16, TypeInt16:
		return 2
	case TypeUint32, TypeInt32, TypeFloat32:
		return 4
	case TypeUint64, TypeInt64, TypeFloat64:
		return 8
	}
	return 0
}

// Type is a ggml tensor type (enum ggml_type).
type Type uint32

// ggml tensor types as of llama.cpp b13368 (ggml/include/ggml.h). Numbers
// upstream removed (4, 5, 31–33, 36–38) are not defined.
const (
	F32     Type = 0
	F16     Type = 1
	Q4_0    Type = 2
	Q4_1    Type = 3
	Q5_0    Type = 6
	Q5_1    Type = 7
	Q8_0    Type = 8
	Q8_1    Type = 9
	Q2_K    Type = 10
	Q3_K    Type = 11
	Q4_K    Type = 12
	Q5_K    Type = 13
	Q6_K    Type = 14
	Q8_K    Type = 15
	IQ2_XXS Type = 16
	IQ2_XS  Type = 17
	IQ3_XXS Type = 18
	IQ1_S   Type = 19
	IQ4_NL  Type = 20
	IQ3_S   Type = 21
	IQ2_S   Type = 22
	IQ4_XS  Type = 23
	I8      Type = 24
	I16     Type = 25
	I32     Type = 26
	I64     Type = 27
	F64     Type = 28
	IQ1_M   Type = 29
	BF16    Type = 30
	TQ1_0   Type = 34
	TQ2_0   Type = 35
	MXFP4   Type = 39
	NVFP4   Type = 40
	Q1_0    Type = 41
	Q2_0    Type = 42
	F8_E4M3 Type = 43
	PTQ1_0  Type = 143
)

type layout struct {
	name          string
	elems, nbytes uint64
}

// layouts is ggml's type_traits: elements per block and bytes per block
// (sizeof(block_*) from ggml/src/ggml-common.h, b13368).
var layouts = map[Type]layout{
	F32: {"f32", 1, 4}, F16: {"f16", 1, 2},
	Q4_0: {"q4_0", 32, 18}, Q4_1: {"q4_1", 32, 20}, Q5_0: {"q5_0", 32, 22}, Q5_1: {"q5_1", 32, 24},
	Q8_0: {"q8_0", 32, 34}, Q8_1: {"q8_1", 32, 36},
	Q2_K: {"q2_K", 256, 84}, Q3_K: {"q3_K", 256, 110}, Q4_K: {"q4_K", 256, 144}, Q5_K: {"q5_K", 256, 176},
	Q6_K: {"q6_K", 256, 210}, Q8_K: {"q8_K", 256, 292},
	IQ2_XXS: {"iq2_xxs", 256, 66}, IQ2_XS: {"iq2_xs", 256, 74}, IQ3_XXS: {"iq3_xxs", 256, 98},
	IQ1_S: {"iq1_s", 256, 50}, IQ4_NL: {"iq4_nl", 32, 18}, IQ3_S: {"iq3_s", 256, 110}, IQ2_S: {"iq2_s", 256, 82},
	IQ4_XS: {"iq4_xs", 256, 136},
	I8:     {"i8", 1, 1}, I16: {"i16", 1, 2}, I32: {"i32", 1, 4}, I64: {"i64", 1, 8}, F64: {"f64", 1, 8},
	IQ1_M: {"iq1_m", 256, 56}, BF16: {"bf16", 1, 2},
	TQ1_0: {"tq1_0", 256, 54}, TQ2_0: {"tq2_0", 256, 66},
	MXFP4: {"mxfp4", 32, 17}, NVFP4: {"nvfp4", 64, 36}, Q1_0: {"q1_0", 128, 18}, Q2_0: {"q2_0", 64, 18},
	F8_E4M3: {"f8_e4m3", 1, 1}, PTQ1_0: {"ptq1_0", 128, 28},
}

// String is ggml's type name ("q4_K", "f16"), or "type(N)" when unknown.
func (t Type) String() string {
	if l, ok := layouts[t]; ok {
		return l.name
	}
	return "type(" + strconv.FormatUint(uint64(t), 10) + ")"
}

// Layout reports the elements and bytes of one block of t. ok is false for
// a type this package does not know.
func (t Type) Layout() (elems, nbytes uint64, ok bool) {
	l, ok := layouts[t]
	return l.elems, l.nbytes, ok
}

// TensorInfo is one entry of the tensor table.
type TensorInfo struct {
	Name string
	Type Type
	// Dims is in GGUF order: Dims[0] is the innermost (contiguous) axis.
	Dims []uint64
	// Offset is relative to File.DataOffset.
	Offset uint64
}

// Elements is the tensor's element count (1 for a zero-dimensional tensor).
// Parse rejects tables whose counts exceed int64, so it cannot overflow.
func (t TensorInfo) Elements() uint64 {
	n := uint64(1)
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

// Bytes is the tensor's stored size, from its type's block layout. ok is
// false when the type is unknown, the innermost dimension is not a whole
// number of blocks (llama.cpp refuses such a tensor), or the size overflows.
func (t TensorInfo) Bytes() (uint64, bool) {
	elems, nbytes, ok := t.Type.Layout()
	if !ok {
		return 0, false
	}
	if len(t.Dims) > 0 && t.Dims[0]%elems != 0 {
		return 0, false
	}
	n := t.Elements()
	if n%elems != 0 {
		return 0, false
	}
	hi, lo := bits.Mul64(n/elems, nbytes)
	if hi != 0 {
		return 0, false
	}
	return lo, true
}
