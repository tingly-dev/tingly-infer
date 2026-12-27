package gguf

import (
	"bytes"
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func sampleKVs() []kv {
	return []kv{
		{"general.architecture", "llama"},
		{"general.alignment", uint32(64)},
		{"u8", uint8(250)}, {"i8", int8(-5)}, {"u16", uint16(65000)}, {"i16", int16(-300)},
		{"u32", uint32(4e9)}, {"i32", int32(-7)}, {"f32", float32(1.5)}, {"bool", true},
		{"u64", uint64(math.MaxUint64)}, {"i64", int64(-1 << 40)}, {"f64", math.Pi},
		{"a.u8", []uint8{1, 2}}, {"a.i8", []int8{-1}}, {"a.u16", []uint16{3}}, {"a.i16", []int16{-3}},
		{"a.u32", []uint32{5, 6, 7}}, {"a.i32", []int32{-1, 2}}, {"a.f32", []float32{0.25}},
		{"a.bool", []bool{true, false}}, {"a.str", []string{"a", "", "日本"}},
		{"a.u64", []uint64{9}}, {"a.i64", []int64{-9}}, {"a.f64", []float64{2.5}},
		{"a.empty", []uint32{}},
		{"a.nested", []any{[]uint32{1, 2}, []string{"x"}, []any{[]int8{-1}}, []any{}}},
	}
}

func sampleTensors() []tensor {
	return []tensor{
		{"token_embd.weight", Q8_0, []uint64{64, 10}, 0},
		{"blk.0.attn_norm.weight", F32, []uint64{64}, 704},
		{"scalar", F16, nil, 960},
		{"blk.0.ffn_down_exps.weight", Q4_K, []uint64{256, 2, 4}, 1024},
		{"future", Type(999), []uint64{8}, 2176},
	}
}

func TestParseRoundTrip(t *testing.T) {
	raw := build(sampleKVs(), sampleTensors(), 4096)
	f, err := Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	if f.Version != 3 || f.Alignment != 64 || f.DataOffset%64 != 0 || f.DataOffset < f.HeaderSize {
		t.Fatalf("header: version %d alignment %d header %d data %d", f.Version, f.Alignment, f.HeaderSize, f.DataOffset)
	}
	for i, p := range sampleKVs() {
		if f.Keys[i] != p.key {
			t.Fatalf("key %d = %q, want %q", i, f.Keys[i], p.key)
		}
		if got := f.Metadata[p.key]; !reflect.DeepEqual(got, p.val) {
			t.Errorf("%s = %#v, want %#v", p.key, got, p.val)
		}
	}
	for i, want := range sampleTensors() {
		got := f.Tensors[i]
		if got.Name != want.name || got.Type != want.typ || got.Offset != want.offset || len(got.Dims) != len(want.dims) {
			t.Errorf("tensor %d = %+v, want %+v", i, got, want)
		}
		if lk, ok := f.Tensor(want.name); !ok || lk.Name != want.name {
			t.Errorf("Tensor(%q) = %+v, %v", want.name, lk, ok)
		}
	}
	if !bytes.Equal(encodeFile(f), raw[:len(encodeFile(f))]) {
		t.Fatal("re-encoding differs from the input")
	}
}

func TestAccessors(t *testing.T) {
	f, err := Parse(build(sampleKVs(), nil, 0))
	if err != nil {
		t.Fatal(err)
	}
	if s, ok := f.String("general.architecture"); !ok || s != "llama" {
		t.Fatalf("String = %q, %v", s, ok)
	}
	for key, want := range map[string]uint64{"u8": 250, "u16": 65000, "u32": 4e9, "u64": math.MaxUint64} {
		if v, ok := f.Uint(key); !ok || v != want {
			t.Errorf("Uint(%s) = %d, %v", key, v, ok)
		}
	}
	for _, key := range []string{"i8", "i64", "f32", "general.architecture", "missing", "a.u32"} {
		if v, ok := f.Uint(key); ok {
			t.Errorf("Uint(%s) = %d, want false", key, v)
		}
	}
	if v, ok := f.Int("i64"); !ok || v != -1<<40 {
		t.Errorf("Int(i64) = %d, %v", v, ok)
	}
	if _, ok := f.Int("u64"); ok {
		t.Error("Int(u64 max) should not fit")
	}
	if v, ok := f.Float("f64"); !ok || v != math.Pi {
		t.Errorf("Float = %v, %v", v, ok)
	}
	if v, ok := f.Bool("bool"); !ok || !v {
		t.Errorf("Bool = %v, %v", v, ok)
	}
	if v, ok := f.Strings("a.str"); !ok || len(v) != 3 {
		t.Errorf("Strings = %v, %v", v, ok)
	}
}

func TestTensorBytesEveryType(t *testing.T) {
	for typ, l := range layouts {
		ti := TensorInfo{Type: typ, Dims: []uint64{l.elems * 3, 5}}
		n, ok := ti.Bytes()
		if !ok || n != 15*l.nbytes {
			t.Errorf("%s: Bytes = %d, %v, want %d", typ, n, ok, 15*l.nbytes)
		}
		if l.elems > 1 {
			ti.Dims = []uint64{l.elems + 1, 1}
			if _, ok := ti.Bytes(); ok {
				t.Errorf("%s: partial block should not size", typ)
			}
		}
	}
	if _, ok := (TensorInfo{Type: Type(4), Dims: []uint64{32}}).Bytes(); ok {
		t.Error("removed type 4 should not size")
	}
	if Type(4).String() != "type(4)" || Q4_K.String() != "q4_K" {
		t.Errorf("names: %s %s", Type(4), Q4_K)
	}
	if n, ok := (TensorInfo{Type: F32}).Bytes(); !ok || n != 4 {
		t.Errorf("scalar = %d, %v", n, ok)
	}
	if _, ok := (TensorInfo{Type: F64, Dims: []uint64{1 << 62, 2}}).Bytes(); ok {
		t.Error("overflowing size should not report")
	}
}

func TestKeepSkipsValues(t *testing.T) {
	raw := build(sampleKVs(), sampleTensors(), 4096)
	f, err := Read(bytes.NewReader(raw), int64(len(raw)), Options{Keep: func(k string) bool { return k == "u8" }})
	if err != nil {
		t.Fatal(err)
	}
	if len(f.Metadata) != 1 || f.Metadata["u8"] != uint8(250) || len(f.Keys) != len(sampleKVs()) || f.Alignment != 64 {
		t.Fatalf("metadata %v keys %d alignment %d", f.Metadata, len(f.Keys), f.Alignment)
	}
	if len(f.Tensors) != len(sampleTensors()) {
		t.Fatalf("tensors = %d", len(f.Tensors))
	}
}

func TestMetadataOnly(t *testing.T) {
	raw := build(sampleKVs(), sampleTensors(), 0)
	full, err := Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	// Cut inside the tensor table: a full parse fails, metadata-only succeeds.
	cut := raw[:full.HeaderSize-10]
	if _, err := Parse(cut); err == nil {
		t.Fatal("truncated tensor table accepted")
	}
	f, err := Read(bytes.NewReader(cut), int64(len(cut)), Options{MetadataOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(f.Tensors) != 0 || f.DataOffset != 0 || !reflect.DeepEqual(f.Metadata, full.Metadata) {
		t.Fatalf("metadata-only = %+v", f)
	}
}

func TestRejects(t *testing.T) {
	base := func(kvs []kv, ts []tensor) []byte { return build(kvs, ts, 0) }
	cases := map[string][]byte{
		"magic":          append([]byte("GGUX"), base(nil, nil)[4:]...),
		"duplicate key":  base([]kv{{"a", uint8(1)}, {"a", uint8(2)}}, nil),
		"duplicate name": base(nil, []tensor{{"t", F32, []uint64{1}, 0}, {"t", F32, []uint64{1}, 32}}),
		"align type":     base([]kv{{"general.alignment", uint64(32)}}, nil),
		"align pow2":     base([]kv{{"general.alignment", uint32(48)}}, nil),
		"align zero":     base([]kv{{"general.alignment", uint32(0)}}, nil),
		"dims":           base(nil, []tensor{{"t", F32, []uint64{1, 1, 1, 1, 1}, 0}}),
		"elements":       base(nil, []tensor{{"t", F32, []uint64{1 << 32, 1 << 32}, 0}}),
		"dim sign":       base(nil, []tensor{{"t", F32, []uint64{1 << 63}, 0}}),
	}
	v := base(nil, nil)
	v[4] = 1
	cases["version"] = v
	for name, raw := range cases {
		if _, err := Parse(raw); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: err = %v, want ErrFormat", name, err)
		}
	}
}

// TestTruncatedPrefixes checks every prefix of a valid header fails cleanly.
func TestTruncatedPrefixes(t *testing.T) {
	raw := build(sampleKVs(), sampleTensors(), 0)
	f, err := Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	for n := range int(f.HeaderSize) {
		if _, err := Parse(raw[:n]); !errors.Is(err, ErrFormat) {
			t.Fatalf("prefix %d: err = %v", n, err)
		}
	}
}

func TestLimit(t *testing.T) {
	raw := build([]kv{{"big", strings.Repeat("x", 1000)}}, nil, 0)
	if _, err := Read(bytes.NewReader(raw), int64(len(raw)), Options{Limit: 500}); !errors.Is(err, ErrHeaderTooLarge) {
		t.Fatalf("err = %v, want ErrHeaderTooLarge", err)
	}
	if _, err := Read(bytes.NewReader(raw), int64(len(raw)), Options{Limit: int64(len(raw))}); err != nil {
		t.Fatal(err)
	}
}

// TestHostileCountsDoNotAllocate checks counts claiming far more than the
// input holds fail before allocating.
func TestHostileCountsDoNotAllocate(t *testing.T) {
	var e enc
	e.u32(Magic)
	e.u32(3)
	e.u64(0)
	e.u64(1)
	e.str("k")
	e.u32(uint32(TypeArray))
	e.u32(uint32(TypeUint64))
	e.u64(1 << 40)
	hostile := map[string][]byte{"array": e.Bytes()}

	var s enc
	s.u32(Magic)
	s.u32(3)
	s.u64(math.MaxUint64)
	s.u64(math.MaxUint64)
	hostile["counts"] = s.Bytes()

	var st enc
	st.u32(Magic)
	st.u32(3)
	st.u64(0)
	st.u64(1)
	st.u64(1 << 50) // key length
	hostile["string"] = st.Bytes()

	for name, raw := range hostile {
		allocs := testing.AllocsPerRun(5, func() {
			if _, err := Parse(raw); !errors.Is(err, ErrFormat) {
				t.Fatalf("%s: err = %v", name, err)
			}
		})
		if allocs > 40 {
			t.Errorf("%s: %v allocations", name, allocs)
		}
	}
}

func TestNestingDepth(t *testing.T) {
	nest := func(depth int) []byte {
		var e enc
		e.u32(Magic)
		e.u32(3)
		e.u64(0)
		e.u64(1)
		e.str("k")
		e.u32(uint32(TypeArray))
		for range depth - 1 {
			e.u32(uint32(TypeArray))
			e.u64(1)
		}
		e.u32(uint32(TypeUint8))
		e.u64(0)
		return e.Bytes()
	}
	if _, err := Parse(nest(MaxArrayDepth)); err != nil {
		t.Fatalf("depth %d: %v", MaxArrayDepth, err)
	}
	if _, err := Parse(nest(MaxArrayDepth + 1)); !errors.Is(err, ErrFormat) {
		t.Fatalf("depth %d: err = %v", MaxArrayDepth+1, err)
	}
	raw := nest(MaxArrayDepth + 1)
	if _, err := Read(bytes.NewReader(raw), int64(len(raw)), Options{Keep: func(string) bool { return false }}); !errors.Is(err, ErrFormat) {
		t.Fatalf("skipped depth: err = %v", err)
	}
}

// TestHeaderOnlyPrefix accepts a header that stops at the end of the tensor
// table, before the alignment padding.
func TestHeaderOnlyPrefix(t *testing.T) {
	raw := build([]kv{{"k", uint8(1)}}, []tensor{{"t", F32, []uint64{1}, 0}}, 0)
	f, err := Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	g, err := Parse(raw[:f.HeaderSize])
	if err != nil || g.DataOffset != f.DataOffset || g.DataOffset <= g.HeaderSize {
		t.Fatalf("prefix: %+v, %v", g, err)
	}
}

func TestOpen(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "m.gguf")
	raw := build(sampleKVs(), sampleTensors(), 1<<20)
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if len(f.Tensors) != 5 {
		t.Fatalf("tensors = %d", len(f.Tensors))
	}
	if _, err := Open(dir, Options{}); err == nil || !strings.Contains(err.Error(), "not a regular file") {
		t.Fatalf("directory: err = %v", err)
	}
}

// TestImportBoundary keeps the package reusable: standard library only.
func TestImportBoundary(t *testing.T) {
	if _, err := os.Stat("doc.go"); err != nil {
		t.Skip("not in the package directory")
	}
	out, err := exec.Command("go", "list", "-deps", "-f", "{{if not .Standard}}{{.ImportPath}}{{end}}", ".").CombinedOutput()
	if err != nil {
		t.Fatalf("go list: %v\n%s", err, out)
	}
	for _, dep := range strings.Fields(string(out)) {
		if dep != "github.com/tingly-dev/tingly-infer/gguf" {
			t.Errorf("non-standard dependency %q", dep)
		}
	}
}
