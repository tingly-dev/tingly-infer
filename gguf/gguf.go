package gguf

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
)

// Magic is "GGUF" read as a little-endian uint32.
const Magic = 0x46554747

// DefaultLimit bounds the header bytes Read consumes when Options.Limit is
// zero. Real headers are a few MiB; the largest vocabularies stay well below.
const DefaultLimit = 32 << 20

// DefaultAlignment is the data-section alignment when general.alignment is
// absent.
const DefaultAlignment = 32

// MaxArrayDepth caps nested metadata arrays. Real files nest at most twice.
const MaxArrayDepth = 16

// MaxDims is ggml's GGML_MAX_DIMS.
const MaxDims = 4

var (
	// ErrFormat reports a malformed or truncated header.
	ErrFormat = errors.New("gguf: invalid file")
	// ErrHeaderTooLarge reports a header longer than Options.Limit.
	ErrHeaderTooLarge = errors.New("gguf: header exceeds limit")
)

// Options tunes Read and Open. The zero value reads every key with
// DefaultLimit.
type Options struct {
	// Limit caps the header bytes read; zero means DefaultLimit.
	Limit int64
	// Keep, when set, selects the metadata keys stored in File.Metadata.
	// Other values are still validated but skipped without being decoded,
	// which keeps a probe for one key from materialising the vocabulary.
	Keep func(key string) bool
	// MetadataOnly stops after the metadata section: Tensors stays empty
	// and HeaderSize/DataOffset are zero, so a prefix holding only the
	// metadata is enough.
	MetadataOnly bool
}

// File is a parsed GGUF header.
type File struct {
	Version uint32
	// Metadata maps each key to its value (see the package documentation).
	Metadata map[string]any
	// Keys lists every key in file order, including skipped ones.
	Keys []string
	// Tensors is the tensor table in file order.
	Tensors []TensorInfo
	// Alignment is the data-section alignment.
	Alignment uint64
	// HeaderSize is the byte length of the header up to the end of the
	// tensor table; DataOffset is that rounded up to Alignment, where tensor
	// data starts. Reading a header-only prefix leaves DataOffset unchecked:
	// it may lie past the bytes given, and tensor offsets are not checked
	// against the file size.
	HeaderSize, DataOffset uint64

	index map[string]int
}

// Parse parses a GGUF header held in memory. b may be the whole file or a
// prefix that contains the full header; it is not retained.
func Parse(b []byte) (*File, error) {
	return Read(bytes.NewReader(b), int64(len(b)), Options{Limit: int64(len(b))})
}

// Open reads the header of the GGUF file at path without reading tensor
// data. The path must name a regular file.
func Open(path string, opts Options) (*File, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("gguf: %w", err)
	}
	defer fh.Close()
	st, err := fh.Stat()
	if err != nil {
		return nil, fmt.Errorf("gguf: %w", err)
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("gguf: %s is not a regular file", path)
	}
	return Read(fh, st.Size(), opts)
}

// Read parses a GGUF header from r, whose total length is size bytes (the
// file size). Counts in the header are checked against size before any
// allocation. Read stops after the header, but buffers up to 64 KiB ahead,
// so r's position afterwards is unspecified.
func Read(r io.Reader, size int64, opts Options) (*File, error) {
	limit := opts.Limit
	if limit <= 0 {
		limit = DefaultLimit
	}
	if size < 0 {
		return nil, fmt.Errorf("%w: negative size", ErrFormat)
	}
	d := &decoder{r: bufio.NewReaderSize(r, 64<<10), size: size, limit: limit, keep: opts.Keep, metaOnly: opts.MetadataOnly}
	f, err := d.file()
	if err != nil {
		return nil, err
	}
	return f, nil
}

type decoder struct {
	r           *bufio.Reader
	pos         int64
	size, limit int64
	keep        func(string) bool
	metaOnly    bool
	scratch     [8]byte
	depth       int
}

// budget checks that n more bytes (n may be a count times an element size;
// a negative n means it overflowed) can still be read.
func (d *decoder) budget(n int64, what string) error {
	switch {
	case n < 0 || n > d.size-d.pos:
		return fmt.Errorf("%w: %s needs more bytes than remain at offset %d", ErrFormat, what, d.pos)
	case n > d.limit-d.pos:
		return fmt.Errorf("%w (%d bytes) at offset %d", ErrHeaderTooLarge, d.limit, d.pos)
	}
	return nil
}

func (d *decoder) fill(b []byte) error {
	if err := d.budget(int64(len(b)), "value"); err != nil {
		return err
	}
	n, err := io.ReadFull(d.r, b)
	d.pos += int64(n)
	if err != nil {
		return fmt.Errorf("%w: read at offset %d: %v", ErrFormat, d.pos, err)
	}
	return nil
}

func (d *decoder) discard(n int64) error {
	if err := d.budget(n, "value"); err != nil {
		return err
	}
	for n > 0 {
		k, err := d.r.Discard(int(min(n, 1<<30)))
		d.pos += int64(k)
		n -= int64(k)
		if err != nil {
			return fmt.Errorf("%w: read at offset %d: %v", ErrFormat, d.pos, err)
		}
	}
	return nil
}

func (d *decoder) u32() (uint32, error) {
	if err := d.fill(d.scratch[:4]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(d.scratch[:4]), nil
}

func (d *decoder) u64() (uint64, error) {
	if err := d.fill(d.scratch[:8]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(d.scratch[:8]), nil
}

// count reads a uint64 count and checks that count elements of at least
// min bytes each fit in what remains.
func (d *decoder) count(minBytes int64, what string) (int64, error) {
	n, err := d.u64()
	if err != nil {
		return 0, err
	}
	if n > math.MaxInt64/uint64(minBytes) {
		return 0, d.budget(-1, what)
	}
	return int64(n), d.budget(int64(n)*minBytes, what)
}

func (d *decoder) str() (string, error) {
	n, err := d.count(1, "string")
	if err != nil {
		return "", err
	}
	b := make([]byte, n)
	if err := d.fill(b); err != nil {
		return "", err
	}
	return string(b), nil
}

func (d *decoder) skipStr() error {
	n, err := d.count(1, "string")
	if err != nil {
		return err
	}
	return d.discard(n)
}

func (d *decoder) file() (*File, error) {
	magic, err := d.u32()
	if err != nil {
		return nil, err
	}
	if magic != Magic {
		return nil, fmt.Errorf("%w: bad magic (not a GGUF file)", ErrFormat)
	}
	f := &File{}
	if f.Version, err = d.u32(); err != nil {
		return nil, err
	}
	if f.Version != 2 && f.Version != 3 {
		return nil, fmt.Errorf("%w: unsupported version %d (want 2 or 3)", ErrFormat, f.Version)
	}
	// A tensor entry is at least 8 (name length) + 4 + 4 + 8 bytes, a KV pair
	// 8 (key length) + 4 + 1.
	nt, err := d.count(1, "tensor count")
	if err != nil {
		return nil, err
	}
	nkv, err := d.count(1, "metadata count")
	if err != nil {
		return nil, err
	}
	if d.metaOnly {
		nt = 0
	}
	if err := d.budget(sat(nt, 24)+sat(nkv, 13), "header counts"); err != nil {
		return nil, err
	}
	f.Metadata = make(map[string]any, min(nkv, 1<<12))
	f.Keys = make([]string, 0, min(nkv, 1<<12))
	seen := make(map[string]struct{}, min(nkv, 1<<12))
	alignType := TypeUint32
	for range nkv {
		key, err := d.str()
		if err != nil {
			return nil, err
		}
		if _, dup := seen[key]; dup {
			return nil, fmt.Errorf("%w: duplicate key %q", ErrFormat, key)
		}
		seen[key] = struct{}{}
		vt, err := d.u32()
		if err != nil {
			return nil, err
		}
		if key == "general.alignment" {
			alignType = ValueType(vt)
		}
		f.Keys = append(f.Keys, key)
		if d.keep != nil && !d.keep(key) && key != "general.alignment" {
			if err := d.skip(ValueType(vt)); err != nil {
				return nil, fmt.Errorf("key %q: %w", key, err)
			}
			continue
		}
		v, err := d.value(ValueType(vt))
		if err != nil {
			return nil, fmt.Errorf("key %q: %w", key, err)
		}
		f.Metadata[key] = v
	}
	f.Alignment = DefaultAlignment
	if v, ok := f.Metadata["general.alignment"]; ok {
		a, isU32 := v.(uint32)
		if alignType != TypeUint32 || !isU32 {
			return nil, fmt.Errorf("%w: general.alignment has type %s, want u32", ErrFormat, alignType)
		}
		if a == 0 || a&(a-1) != 0 {
			return nil, fmt.Errorf("%w: general.alignment %d is not a power of 2", ErrFormat, a)
		}
		f.Alignment = uint64(a)
		if d.keep != nil && !d.keep("general.alignment") {
			delete(f.Metadata, "general.alignment")
		}
	}

	f.Tensors = make([]TensorInfo, 0, min(nt, 1<<14))
	f.index = make(map[string]int, min(nt, 1<<14))
	for i := range nt {
		var t TensorInfo
		if t.Name, err = d.str(); err != nil {
			return nil, err
		}
		if _, dup := f.index[t.Name]; dup {
			return nil, fmt.Errorf("%w: duplicate tensor name %q", ErrFormat, t.Name)
		}
		nd, err := d.u32()
		if err != nil {
			return nil, err
		}
		if nd > MaxDims {
			return nil, fmt.Errorf("%w: tensor %q has %d dimensions (max %d)", ErrFormat, t.Name, nd, MaxDims)
		}
		t.Dims = make([]uint64, nd)
		elems := uint64(1)
		for j := range t.Dims {
			if t.Dims[j], err = d.u64(); err != nil {
				return nil, err
			}
			dim := t.Dims[j]
			if dim > math.MaxInt64 || dim != 0 && elems > math.MaxInt64/dim {
				return nil, fmt.Errorf("%w: tensor %q element count exceeds int64", ErrFormat, t.Name)
			}
			elems *= dim
		}
		typ, err := d.u32()
		if err != nil {
			return nil, err
		}
		t.Type = Type(typ)
		if t.Offset, err = d.u64(); err != nil {
			return nil, err
		}
		f.index[t.Name] = int(i)
		f.Tensors = append(f.Tensors, t)
	}
	if d.metaOnly {
		return f, nil
	}
	f.HeaderSize = uint64(d.pos)
	f.DataOffset = (f.HeaderSize + f.Alignment - 1) / f.Alignment * f.Alignment
	return f, nil
}

// sat multiplies a non-negative count by a small factor, saturating at
// MaxInt64 so the budget check rejects it.
func sat(n, k int64) int64 {
	if n > math.MaxInt64/k {
		return math.MaxInt64
	}
	return n * k
}

func (d *decoder) value(vt ValueType) (any, error) {
	switch vt {
	case TypeString:
		return d.str()
	case TypeArray:
		return d.array()
	}
	sz := vt.size()
	if sz == 0 {
		return nil, fmt.Errorf("%w: unknown value type %d", ErrFormat, uint32(vt))
	}
	b := d.scratch[:sz]
	if err := d.fill(b); err != nil {
		return nil, err
	}
	return scalar(vt, b), nil
}

func scalar(vt ValueType, b []byte) any {
	le := binary.LittleEndian
	switch vt {
	case TypeUint8:
		return b[0]
	case TypeInt8:
		return int8(b[0])
	case TypeBool:
		return b[0] != 0
	case TypeUint16:
		return le.Uint16(b)
	case TypeInt16:
		return int16(le.Uint16(b))
	case TypeUint32:
		return le.Uint32(b)
	case TypeInt32:
		return int32(le.Uint32(b))
	case TypeFloat32:
		return math.Float32frombits(le.Uint32(b))
	case TypeUint64:
		return le.Uint64(b)
	case TypeInt64:
		return int64(le.Uint64(b))
	default: // TypeFloat64
		return math.Float64frombits(le.Uint64(b))
	}
}

func (d *decoder) enter() error {
	if d.depth >= MaxArrayDepth {
		return fmt.Errorf("%w: arrays nested deeper than %d", ErrFormat, MaxArrayDepth)
	}
	d.depth++
	return nil
}

// elemMin is the fewest bytes one array element of type et occupies.
func elemMin(et ValueType) (int64, error) {
	switch et {
	case TypeString:
		return 8, nil
	case TypeArray:
		return 12, nil
	}
	if sz := et.size(); sz > 0 {
		return sz, nil
	}
	return 0, fmt.Errorf("%w: unknown array element type %d", ErrFormat, uint32(et))
}

func (d *decoder) arrayHeader() (ValueType, int64, error) {
	et, err := d.u32()
	if err != nil {
		return 0, 0, err
	}
	m, err := elemMin(ValueType(et))
	if err != nil {
		return 0, 0, err
	}
	n, err := d.count(m, "array")
	return ValueType(et), n, err
}

func (d *decoder) array() (any, error) {
	if err := d.enter(); err != nil {
		return nil, err
	}
	defer func() { d.depth-- }()
	et, n, err := d.arrayHeader()
	if err != nil {
		return nil, err
	}
	switch et {
	case TypeString:
		// Grow by append: each element is at least 8 encoded bytes, so the
		// final slice is bounded by the input, and a short read stops early.
		out := make([]string, 0, min(n, 1<<12))
		for range n {
			s, err := d.str()
			if err != nil {
				return nil, err
			}
			out = append(out, s)
		}
		return out, nil
	case TypeArray:
		out := make([]any, 0, min(n, 64))
		for range n {
			v, err := d.array()
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
		return out, nil
	}
	// Fixed-size elements: n*size already fits in the remaining bytes, and
	// each Go element is as large as its encoding.
	switch et {
	case TypeUint8:
		return readScalars(d, n, et, func(b []byte) uint8 { return b[0] })
	case TypeInt8:
		return readScalars(d, n, et, func(b []byte) int8 { return int8(b[0]) })
	case TypeBool:
		return readScalars(d, n, et, func(b []byte) bool { return b[0] != 0 })
	case TypeUint16:
		return readScalars(d, n, et, binary.LittleEndian.Uint16)
	case TypeInt16:
		return readScalars(d, n, et, func(b []byte) int16 { return int16(binary.LittleEndian.Uint16(b)) })
	case TypeUint32:
		return readScalars(d, n, et, binary.LittleEndian.Uint32)
	case TypeInt32:
		return readScalars(d, n, et, func(b []byte) int32 { return int32(binary.LittleEndian.Uint32(b)) })
	case TypeFloat32:
		return readScalars(d, n, et, func(b []byte) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(b)) })
	case TypeUint64:
		return readScalars(d, n, et, binary.LittleEndian.Uint64)
	case TypeInt64:
		return readScalars(d, n, et, func(b []byte) int64 { return int64(binary.LittleEndian.Uint64(b)) })
	default: // TypeFloat64
		return readScalars(d, n, et, func(b []byte) float64 { return math.Float64frombits(binary.LittleEndian.Uint64(b)) })
	}
}

func readScalars[T any](d *decoder, n int64, et ValueType, conv func([]byte) T) ([]T, error) {
	sz := et.size()
	out := make([]T, n)
	var chunk [4096]byte
	per := int64(len(chunk)) / sz
	for i := int64(0); i < n; i += per {
		k := min(per, n-i)
		b := chunk[:k*sz]
		if err := d.fill(b); err != nil {
			return nil, err
		}
		for j := range k {
			out[i+j] = conv(b[j*sz : (j+1)*sz])
		}
	}
	return out, nil
}

// skip consumes a value of type vt without decoding it.
func (d *decoder) skip(vt ValueType) error {
	switch vt {
	case TypeString:
		return d.skipStr()
	case TypeArray:
		if err := d.enter(); err != nil {
			return err
		}
		defer func() { d.depth-- }()
		et, n, err := d.arrayHeader()
		if err != nil {
			return err
		}
		if sz := et.size(); sz > 0 {
			return d.discard(n * sz)
		}
		for range n {
			if err := d.skip(et); err != nil {
				return err
			}
		}
		return nil
	}
	sz := vt.size()
	if sz == 0 {
		return fmt.Errorf("%w: unknown value type %d", ErrFormat, uint32(vt))
	}
	return d.discard(sz)
}

// Tensor looks up a tensor by name.
func (f *File) Tensor(name string) (TensorInfo, bool) {
	i, ok := f.index[name]
	if !ok {
		return TensorInfo{}, false
	}
	return f.Tensors[i], true
}

// String returns a string value.
func (f *File) String(key string) (string, bool) {
	s, ok := f.Metadata[key].(string)
	return s, ok
}

// Bool returns a bool value.
func (f *File) Bool(key string) (bool, bool) {
	b, ok := f.Metadata[key].(bool)
	return b, ok
}

// Strings returns a string array.
func (f *File) Strings(key string) ([]string, bool) {
	s, ok := f.Metadata[key].([]string)
	return s, ok
}

// Uint returns an integer value as uint64. Signed values must be
// non-negative; floats and other types report false.
func (f *File) Uint(key string) (uint64, bool) {
	switch v := f.Metadata[key].(type) {
	case uint8:
		return uint64(v), true
	case uint16:
		return uint64(v), true
	case uint32:
		return uint64(v), true
	case uint64:
		return v, true
	}
	if i, ok := f.Int(key); ok && i >= 0 {
		return uint64(i), true
	}
	return 0, false
}

// Int returns an integer value as int64. Unsigned values above MaxInt64
// report false.
func (f *File) Int(key string) (int64, bool) {
	switch v := f.Metadata[key].(type) {
	case int8:
		return int64(v), true
	case int16:
		return int64(v), true
	case int32:
		return int64(v), true
	case int64:
		return v, true
	case uint8:
		return int64(v), true
	case uint16:
		return int64(v), true
	case uint32:
		return int64(v), true
	case uint64:
		if v <= math.MaxInt64 {
			return int64(v), true
		}
	}
	return 0, false
}

// Float returns a float32 or float64 value as float64.
func (f *File) Float(key string) (float64, bool) {
	switch v := f.Metadata[key].(type) {
	case float32:
		return float64(v), true
	case float64:
		return v, true
	}
	return 0, false
}
