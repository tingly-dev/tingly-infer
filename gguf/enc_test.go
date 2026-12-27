package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
)

// enc builds GGUF bytes for tests. Values use the same Go types the reader
// produces, so encode(parse(x)) round-trips.
type enc struct{ bytes.Buffer }

func (e *enc) u32(v uint32) { _ = binary.Write(e, binary.LittleEndian, v) }
func (e *enc) u64(v uint64) { _ = binary.Write(e, binary.LittleEndian, v) }
func (e *enc) str(s string) { e.u64(uint64(len(s))); e.WriteString(s) }

type kv struct {
	key string
	val any
}

type tensor struct {
	name   string
	typ    Type
	dims   []uint64
	offset uint64
}

// typeOf maps a Go value to its GGUF type.
func typeOf(v any) ValueType {
	switch v.(type) {
	case uint8, []uint8:
		return TypeUint8
	case int8, []int8:
		return TypeInt8
	case uint16, []uint16:
		return TypeUint16
	case int16, []int16:
		return TypeInt16
	case uint32, []uint32:
		return TypeUint32
	case int32, []int32:
		return TypeInt32
	case float32, []float32:
		return TypeFloat32
	case bool, []bool:
		return TypeBool
	case string, []string:
		return TypeString
	case uint64, []uint64:
		return TypeUint64
	case int64, []int64:
		return TypeInt64
	case float64, []float64:
		return TypeFloat64
	case []any:
		return TypeArray
	}
	panic("unsupported value")
}

func isArray(v any) bool {
	switch v.(type) {
	case []uint8, []int8, []uint16, []int16, []uint32, []int32, []float32, []bool, []string, []uint64, []int64, []float64, []any:
		return true
	}
	return false
}

func (e *enc) value(v any) {
	if isArray(v) {
		e.array(v)
		return
	}
	switch x := v.(type) {
	case uint8:
		e.WriteByte(x)
	case int8:
		e.WriteByte(byte(x))
	case bool:
		if x {
			e.WriteByte(1)
		} else {
			e.WriteByte(0)
		}
	case string:
		e.str(x)
	case float32:
		e.u32(math.Float32bits(x))
	case float64:
		e.u64(math.Float64bits(x))
	default:
		_ = binary.Write(e, binary.LittleEndian, x)
	}
}

func (e *enc) array(v any) {
	switch x := v.(type) {
	case []string:
		e.u32(uint32(TypeString))
		e.u64(uint64(len(x)))
		for _, s := range x {
			e.str(s)
		}
	case []bool:
		e.u32(uint32(TypeBool))
		e.u64(uint64(len(x)))
		for _, b := range x {
			e.value(b)
		}
	case []any:
		e.u32(uint32(TypeArray))
		e.u64(uint64(len(x)))
		for _, a := range x {
			e.array(a)
		}
	default:
		e.u32(uint32(typeOf(v)))
		n := binary.Size(v) / int(typeOf(v).size())
		e.u64(uint64(n))
		_ = binary.Write(e, binary.LittleEndian, v)
	}
}

// build encodes a version-3 header with the given metadata and tensors and
// pads it to the alignment, plus extra trailing data bytes.
func build(kvs []kv, ts []tensor, data int) []byte {
	var e enc
	e.u32(Magic)
	e.u32(3)
	e.u64(uint64(len(ts)))
	e.u64(uint64(len(kvs)))
	align := 32
	for _, p := range kvs {
		e.str(p.key)
		if isArray(p.val) {
			e.u32(uint32(TypeArray))
		} else {
			e.u32(uint32(typeOf(p.val)))
		}
		e.value(p.val)
		if p.key == "general.alignment" {
			if a, ok := p.val.(uint32); ok {
				align = int(a)
			}
		}
	}
	for _, t := range ts {
		e.str(t.name)
		e.u32(uint32(len(t.dims)))
		for _, d := range t.dims {
			e.u64(d)
		}
		e.u32(uint32(t.typ))
		e.u64(t.offset)
	}
	for align > 0 && e.Len()%align != 0 {
		e.WriteByte(0)
	}
	e.Write(make([]byte, data))
	return e.Bytes()
}

// encodeFile re-encodes a parsed header (keys in file order).
func encodeFile(f *File) []byte {
	kvs := make([]kv, 0, len(f.Keys))
	for _, k := range f.Keys {
		kvs = append(kvs, kv{k, f.Metadata[k]})
	}
	ts := make([]tensor, 0, len(f.Tensors))
	for _, t := range f.Tensors {
		ts = append(ts, tensor{t.Name, t.Type, t.Dims, t.Offset})
	}
	return build(kvs, ts, 0)
}
