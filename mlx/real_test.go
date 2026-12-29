// This file is in the external mlx_test package because internal/testassets
// imports internal/mlxpack, which imports mlx on darwin: an in-package test
// importing testassets is an import cycle there.
package mlx_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
	. "github.com/tingly-dev/tingly-infer/mlx"
)

// The reference values in testdata/ops.json come from Python MLX 0.32.5 via
// script/mlxrt/gen_testdata.py. Tests skip when MLX_LIB is unset; no Python is
// run here.

type refTensor struct {
	Dtype string          `json:"dtype"`
	Shape []int32         `json:"shape"`
	Data  json.RawMessage `json:"data"`
}

type refCase struct {
	In          string   `json:"in_"`
	Ins         []string `json:"ins"`
	A           string   `json:"a"`
	B           string   `json:"b"`
	Cond        string   `json:"cond"`
	X           string   `json:"x"`
	Y           string   `json:"y"`
	Q           string   `json:"q"`
	K           string   `json:"k"`
	V           string   `json:"v"`
	Scores      string   `json:"scores"`
	Mask        string   `json:"mask"`
	Values      string   `json:"values"`
	Indices     string   `json:"indices"`
	Weight      string   `json:"weight"`
	Bias        string   `json:"bias"`
	Update      string   `json:"update"`
	StartTensor string   `json:"start_tensor"`
	Weights     string   `json:"weights"`
	Scales      string   `json:"scales"`
	Biases      string   `json:"biases"`
	OffsetRows  string   `json:"offset_rows"`
	Out         string   `json:"out"`

	Shape       []int32 `json:"shape"`
	Axes        []int32 `json:"axes"`
	StartIdx    []int32 `json:"start"`
	Stop        []int32 `json:"stop"`
	Strides     []int32 `json:"strides"`
	Axis        int     `json:"axis"`
	Kth         int     `json:"kth"`
	TopK        int     `json:"top_k"`
	Keepdims    bool    `json:"keepdims"`
	Precise     bool    `json:"precise"`
	Dtype       string  `json:"dtype"`
	Scale       float64 `json:"scale"`
	WindowSize  int     `json:"window_size"`
	MaskMode    string  `json:"mask_mode"`
	Eps         float64 `json:"eps"`
	Dims        int     `json:"dims"`
	Traditional bool    `json:"traditional"`
	Base        float64 `json:"base"`
	Offset      int     `json:"offset"`
	GroupSize   int     `json:"group_size"`
	Bits        int     `json:"bits"`
	Mode        string  `json:"mode"`
	Transpose   bool    `json:"transpose"`
}

type refData struct {
	MLX     string                `json:"mlx"`
	Tensors map[string]*refTensor `json:"tensors"`
	Cases   map[string]refCase    `json:"cases"`
}

type env struct {
	t      *testing.T
	lib    *Library
	data   *refData
	stream *Stream
	arrays map[string]*Array
	// exactHalf compares float16/bfloat16 results bit for bit instead of
	// within halfULPs: conversions round deterministically on every host;
	// only computed ops may differ in the last place.
	exactHalf bool
	// keepGoing reports a value mismatch with Errorf instead of Fatalf, so
	// one run shows every failing case of a table (TestActivations).
	keepGoing bool
}

func newEnv(t *testing.T) *env {
	t.Helper()
	path := testassets.Getenv("MLX_LIB")
	if path == "" {
		testassets.Skip(t, "MLX_LIB is not set; skipping MLX op tests")
	}
	raw, err := os.ReadFile("testdata/ops.json")
	if err != nil {
		t.Fatalf("read testdata: %v", err)
	}
	var data refData
	if err := json.Unmarshal(raw, &data); err != nil {
		t.Fatalf("decode testdata: %v", err)
	}
	if data.MLX != MLXVersion {
		t.Fatalf("testdata was generated with MLX %s, binding is pinned to %s", data.MLX, MLXVersion)
	}
	lib, err := Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	if !strings.HasPrefix(lib.Version(), MLXVersion) {
		t.Fatalf("library reports MLX %s, testdata and binding are pinned to %s", lib.Version(), MLXVersion)
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	stream, err := lib.Stream(CPU)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	t.Cleanup(stream.Release)
	e := &env{t: t, lib: lib, data: &data, stream: stream, arrays: map[string]*Array{}}
	t.Cleanup(e.release)
	return e
}

func (e *env) release() {
	for _, a := range e.arrays {
		a.Release()
	}
}

func (e *env) arr(name string) *Array {
	e.t.Helper()
	if a, ok := e.arrays[name]; ok {
		return a
	}
	tn, ok := e.data.Tensors[name]
	if !ok {
		e.t.Fatalf("testdata has no tensor %q", name)
	}
	var (
		a   *Array
		err error
	)
	switch tn.Dtype {
	case "float32":
		var d []float64
		if err = json.Unmarshal(tn.Data, &d); err != nil {
			break
		}
		v := make([]float32, len(d))
		for i := range d {
			v[i] = float32(d[i])
		}
		a, err = e.lib.NewFloat32(v, Dims(tn.Shape))
	case "float16", "bfloat16":
		var d []uint16
		if err = json.Unmarshal(tn.Data, &d); err != nil {
			break
		}
		if tn.Dtype == "float16" {
			a, err = e.lib.NewFloat16(d, Dims(tn.Shape))
		} else {
			a, err = e.lib.NewBFloat16(d, Dims(tn.Shape))
		}
	case "int32":
		var d []int32
		if err = json.Unmarshal(tn.Data, &d); err != nil {
			break
		}
		a, err = e.lib.NewInt32(d, Dims(tn.Shape))
	case "uint32":
		var d []uint32
		if err = json.Unmarshal(tn.Data, &d); err != nil {
			break
		}
		a, err = e.lib.NewUint32(d, Dims(tn.Shape))
	case "bool":
		var d []bool
		if err = json.Unmarshal(tn.Data, &d); err != nil {
			break
		}
		a, err = e.lib.NewBool(d, Dims(tn.Shape))
	default:
		err = fmt.Errorf("unknown dtype %q", tn.Dtype)
	}
	if err != nil {
		e.t.Fatalf("load tensor %s: %v", name, err)
	}
	e.arrays[name] = a
	return a
}

func (e *env) spec(name string) refCase {
	e.t.Helper()
	c, ok := e.data.Cases[name]
	if !ok {
		e.t.Fatalf("testdata has no case %q", name)
	}
	return c
}

// check compares got with the case's out tensor. Floating results are cast to
// float32; float32 results are compared with an absolute tolerance, results
// whose op output or reference is float16/bfloat16 in units in the last place
// of that dtype (see compareDtype and halfULPs). Integer and bool results must match exactly.
func (e *env) check(c refCase, got *Array, err error) {
	e.t.Helper()
	if err != nil {
		e.t.Fatalf("%s: %v", c.Out, err)
	}
	if got == nil {
		e.t.Fatalf("%s: nil result", c.Out)
	}
	defer got.Release()
	want := e.arr(c.Out)
	wantShape, err := want.Shape()
	if err != nil {
		e.t.Fatalf("%s shape: %v", c.Out, err)
	}
	gotShape, err := got.Shape()
	if err != nil {
		e.t.Fatalf("%s shape: %v", c.Out, err)
	}
	if fmt.Sprint(gotShape) != fmt.Sprint(wantShape) {
		e.t.Fatalf("%s: shape %s, want %s", c.Out, gotShape, wantShape)
	}
	wd, _ := want.Dtype()
	gd, _ := got.Dtype()

	switch wd {
	case Float32, Float16, BFloat16:
		g := got
		if gd != Float32 {
			var err error
			g, err = got.Astype(e.stream, Float32)
			if err != nil {
				e.t.Fatalf("%s astype: %v", c.Out, err)
			}
			defer g.Release()
		}
		gv, err := g.Float32s(e.stream)
		if err != nil {
			e.t.Fatalf("%s data: %v", c.Out, err)
		}
		wv, err := wantF32(e.data.Tensors[c.Out])
		if err != nil {
			e.t.Fatalf("%s ref: %v", c.Out, err)
		}
		// ops.json stores half-precision results widened to float32 (the
		// generator casts before saving), so the reference dtype alone
		// would compare a float16 op at float32's 1e-5. A result is judged at
		// the half-precision dtype on either side.
		e.compareF32(c.Out, compareDtype(gd, wd), gv, wv)
	case Uint32:
		gv, err := got.Uint32s(e.stream)
		if err != nil {
			e.t.Fatalf("%s data (got %s): %v", c.Out, gd, err)
		}
		var wv []uint32
		if err := json.Unmarshal(e.data.Tensors[c.Out].Data, &wv); err != nil {
			e.t.Fatalf("%s ref: %v", c.Out, err)
		}
		e.compareInt(c.Out, len(gv), func(i int) (int64, int64) {
			return int64(gv[i]), int64(wv[i])
		})
	case Int32:
		gv, err := got.Int32s(e.stream)
		if err != nil {
			e.t.Fatalf("%s data (got %s): %v", c.Out, gd, err)
		}
		var wv []int32
		if err := json.Unmarshal(e.data.Tensors[c.Out].Data, &wv); err != nil {
			e.t.Fatalf("%s ref: %v", c.Out, err)
		}
		e.compareInt(c.Out, len(gv), func(i int) (int64, int64) {
			return int64(gv[i]), int64(wv[i])
		})
	case Bool:
		gv, err := got.Bools(e.stream)
		if err != nil {
			e.t.Fatalf("%s data (got %s): %v", c.Out, gd, err)
		}
		var wv []bool
		if err := json.Unmarshal(e.data.Tensors[c.Out].Data, &wv); err != nil {
			e.t.Fatalf("%s ref: %v", c.Out, err)
		}
		e.compareInt(c.Out, len(gv), func(i int) (int64, int64) {
			return boolInt(gv[i]), boolInt(wv[i])
		})
	default:
		e.t.Fatalf("%s: unexpected ref dtype %s", c.Out, wd)
	}
}

func boolInt(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

func wantF32(t *refTensor) ([]float32, error) {
	var d []float64
	if err := json.Unmarshal(t.Data, &d); err != nil {
		return nil, err
	}
	out := make([]float32, len(d))
	for i := range d {
		out[i] = float32(d[i])
	}
	return out, nil
}

// compareDtype is the precision a float result is judged at: a half-precision
// result (or reference) carries only its own significand bits, whichever side
// holds them.
func compareDtype(got, want Dtype) Dtype {
	for _, d := range []Dtype{BFloat16, Float16} {
		if got == d || want == d {
			return d
		}
	}
	return Float32
}

// halfULPs is how far, in units in the last place of the result dtype, a
// float16 or bfloat16 element may be from the reference. The references come
// from Python MLX on one host; another host's CPU kernels may compute in
// native half precision instead of widening to float32 (the M2 Max's silu
// float16 is one ULP off at -0.109), so each rounded intermediate of an
// elementwise op can move the last bit. Two ULPs admits that and still fails
// on any real error: a wrong formula is off by far more than 2^-9 relative.
// float32 keeps its absolute 1e-5.
const halfULPs = 2

// halfULP is the spacing of dtype values at magnitude x: float16 keeps 10
// stored significand bits (subnormal spacing 2^-24), bfloat16 7 (2^-133).
func halfULP(dtype Dtype, x float64) float64 {
	bits, minExp := 10, -14
	if dtype == BFloat16 {
		bits, minExp = 7, -126
	}
	if x == 0 || math.IsInf(x, 0) || math.IsNaN(x) {
		return math.Ldexp(1, minExp-bits)
	}
	_, exp := math.Frexp(math.Abs(x)) // |x| = frac * 2^exp, frac in [0.5, 1)
	return math.Ldexp(1, max(exp-1, minExp)-bits)
}

func (e *env) compareF32(name string, dtype Dtype, got, want []float32) {
	e.t.Helper()
	if len(got) != len(want) {
		e.t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		tol := 1e-5
		if dtype == Float16 || dtype == BFloat16 {
			ulps := float64(halfULPs)
			if e.exactHalf {
				ulps = 0
			}
			// The larger magnitude's spacing, so a pair straddling a
			// power of two is measured in the coarser binade.
			tol = ulps * halfULP(dtype, max(math.Abs(float64(got[i])), math.Abs(float64(want[i]))))
		}
		if d > tol || math.IsNaN(float64(got[i])) != math.IsNaN(float64(want[i])) {
			n := min(len(got), len(want), 8)
			report := e.t.Fatalf
			if e.keepGoing {
				report = e.t.Errorf
			}
			report("%s: element %d is %v, want %v (diff %g, tolerance %g %s); got[0:%d]=%v want[0:%d]=%v", name, i, got[i], want[i], d, tol, dtype, n, got[:n], n, want[:n])
			return
		}
	}
}

func (e *env) compareInt(name string, n int, at func(int) (int64, int64)) {
	e.t.Helper()
	for i := 0; i < n; i++ {
		g, w := at(i)
		if g != w {
			e.t.Fatalf("%s: element %d is %d, want %d", name, i, g, w)
		}
	}
}

func TestShapeAndDtypeOps(t *testing.T) {
	e := newEnv(t)
	e.exactHalf = true // data movement and astype/creation round identically everywhere
	for _, name := range []string{"reshape", "transpose", "slice", "concat", "broadcast", "astype_f16", "create_f16", "astype_bf16", "create_bf16"} {
		c := e.spec(name)
		var got *Array
		var err error
		switch name {
		case "reshape":
			got, err = e.arr(c.In).Reshape(e.stream, Dims(c.Shape))
		case "transpose":
			got, err = e.arr(c.In).Transpose(e.stream, Dims(c.Axes))
		case "slice":
			got, err = e.arr(c.In).Slice(e.stream, Dims(c.StartIdx), Dims(c.Stop), Dims(c.Strides))
		case "concat":
			var as []*Array
			for _, n := range c.Ins {
				as = append(as, e.arr(n))
			}
			got, err = e.lib.Concatenate(e.stream, c.Axis, as...)
		case "broadcast":
			got, err = e.arr(c.In).BroadcastTo(e.stream, Dims(c.Shape))
		case "astype_f16":
			got, err = e.arr(c.In).Astype(e.stream, Float16)
		case "astype_bf16":
			got, err = e.arr(c.In).Astype(e.stream, BFloat16)
		case "create_f16", "create_bf16":
			// Creation already happens in arr; convert to f32 to compare.
			got, err = e.arr(c.In).Astype(e.stream, Float32)
		}
		e.check(c, got, err)
	}
}

func TestElementwise(t *testing.T) {
	e := newEnv(t)
	bins := map[string]func(a, b *Array, s *Stream) (*Array, error){
		"add":     func(a, b *Array, s *Stream) (*Array, error) { return a.Add(s, b) },
		"sub":     func(a, b *Array, s *Stream) (*Array, error) { return a.Sub(s, b) },
		"mul":     func(a, b *Array, s *Stream) (*Array, error) { return a.Mul(s, b) },
		"div":     func(a, b *Array, s *Stream) (*Array, error) { return a.Div(s, b) },
		"maximum": func(a, b *Array, s *Stream) (*Array, error) { return a.Maximum(s, b) },
		"matmul":  func(a, b *Array, s *Stream) (*Array, error) { return a.Matmul(s, b) },
	}
	for _, name := range []string{"add", "sub", "mul", "div", "maximum", "matmul", "where"} {
		c := e.spec(name)
		var got *Array
		var err error
		if fn, ok := bins[name]; ok {
			got, err = fn(e.arr(c.A), e.arr(c.B), e.stream)
		} else {
			got, err = e.lib.Where(e.stream, e.arr(c.Cond), e.arr(c.X), e.arr(c.Y))
		}
		e.check(c, got, err)
	}
}

func TestActivations(t *testing.T) {
	e := newEnv(t)
	e.keepGoing = true // report every activation that misses, not just the first
	cases := []struct {
		name string
		fn   func(*Array, *Stream) (*Array, error)
		want Dtype
	}{
		{"silu", (*Array).Silu, Float32},
		{"gelu", (*Array).Gelu, Float32},
		{"gelu_approx", (*Array).GeluApprox, Float32},
		{"gelu_fast", (*Array).GeluFastApprox, Float32},
		{"sin", (*Array).Sin, Float32},
		{"cos", (*Array).Cos, Float32},
		{"silu_f16", (*Array).Silu, Float16},
		{"gelu_f16", (*Array).Gelu, Float16},
		{"gelu_approx_f16", (*Array).GeluApprox, Float16},
	}
	for _, tc := range cases {
		c := e.spec(tc.name)
		got, err := tc.fn(e.arr(c.In), e.stream)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if d, err := got.Dtype(); err != nil || d != tc.want {
			got.Release()
			t.Fatalf("%s: dtype %s, want %s (%v)", tc.name, d, tc.want, err)
		}
		e.check(c, got, err)
	}
}

func TestNormSoftmax(t *testing.T) {
	e := newEnv(t)
	for _, name := range []string{"softmax", "rms_norm", "layer_norm"} {
		c := e.spec(name)
		var got *Array
		var err error
		switch name {
		case "softmax":
			got, err = e.arr(c.In).Softmax(e.stream, c.Axis, c.Precise)
		case "rms_norm":
			got, err = e.lib.RMSNorm(e.stream, e.arr(c.In), e.arr(c.Weight), float32(c.Eps))
		case "layer_norm":
			got, err = e.lib.LayerNorm(e.stream, e.arr(c.In), e.arr(c.Weight), e.arr(c.Bias), float32(c.Eps))
		}
		e.check(c, got, err)
	}
}

func TestSampling(t *testing.T) {
	e := newEnv(t)
	for _, name := range []string{"argmax", "topk", "argpartition", "take", "sum"} {
		c := e.spec(name)
		var got *Array
		var err error
		switch name {
		case "argmax":
			got, err = e.arr(c.In).Argmax(e.stream, c.Axis, c.Keepdims)
		case "topk":
			got, err = e.arr(c.In).TopK(e.stream, c.TopK, c.Axis)
		case "argpartition":
			got, err = e.arr(c.In).ArgPartition(e.stream, c.Kth, c.Axis)
		case "take":
			got, err = e.arr(c.In).TakeAxis(e.stream, e.arr(c.Indices), c.Axis)
		case "sum":
			got, err = e.arr(c.In).Sum(e.stream, c.Axis, c.Keepdims)
		}
		e.check(c, got, err)
	}
}

func TestAttention(t *testing.T) {
	e := newEnv(t)
	for _, name := range []string{"sdpa_bool", "sdpa_add", "sdpa_causal", "masked_softmax_matmul"} {
		c := e.spec(name)
		var got *Array
		var err error
		switch name {
		case "sdpa_bool", "sdpa_add", "sdpa_causal":
			o := SDPAOptions{Scale: float32(c.Scale), WindowSize: c.WindowSize, MaskMode: c.MaskMode}
			if c.Mask != "" {
				o.Mask = e.arr(c.Mask)
			}
			got, err = e.lib.ScaledDotProductAttention(e.stream, e.arr(c.Q), e.arr(c.K), e.arr(c.V), o)
		case "masked_softmax_matmul":
			got, err = e.lib.MaskedSoftmaxMatmul(e.stream, e.arr(c.Scores), e.arr(c.Mask), e.arr(c.Values))
		}
		e.check(c, got, err)
	}
}

func TestRope(t *testing.T) {
	e := newEnv(t)
	for _, name := range []string{"rope", "rope_dynamic"} {
		c := e.spec(name)
		o := RopeOptions{
			Dims:        c.Dims,
			Traditional: c.Traditional,
			Base:        float32(c.Base),
			Scale:       float32(c.Scale),
			Offset:      c.Offset,
		}
		if c.OffsetRows != "" {
			o.OffsetRows = e.arr(c.OffsetRows)
		}
		got, err := e.lib.FastRope(e.stream, e.arr(c.In), o)
		e.check(c, got, err)
	}
}

func TestQuantization(t *testing.T) {
	e := newEnv(t)
	for _, bits := range []int{4, 8} {
		qname := fmt.Sprintf("quantizeq%d", bits)
		c := e.spec(qname)
		q, err := e.lib.Quantize(e.stream, e.arr(c.In), c.GroupSize, c.Bits, c.Mode)
		if err != nil {
			t.Fatalf("%s: %v", qname, err)
		}
		for _, item := range []struct {
			name string
			got  *Array
		}{{c.Weights, q.Weights}, {c.Scales, q.Scales}, {c.Biases, q.Biases}} {
			if item.name == "" || item.got == nil {
				continue
			}
			e.check(refCase{Out: item.name}, item.got, nil)
		}
		q.Release()

		mname := fmt.Sprintf("quantized_matmulq%d", bits)
		mc := e.spec(mname)
		got, err := e.arr(mc.In).QuantizedMatmul(e.stream, e.arr(mc.Weights), e.arr(mc.Scales), e.arr(mc.Biases), mc.Transpose, mc.GroupSize, mc.Bits, mc.Mode)
		e.check(mc, got, err)
	}
}

func TestKVBuffers(t *testing.T) {
	e := newEnv(t)
	for _, name := range []string{"slice_update", "slice_update_dynamic", "put_along_axis"} {
		c := e.spec(name)
		var got *Array
		var err error
		switch name {
		case "slice_update":
			got, err = e.arr(c.In).SliceUpdate(e.stream, e.arr(c.Update), Dims(c.StartIdx), Dims(c.Stop), Dims(c.Strides))
		case "slice_update_dynamic":
			got, err = e.arr(c.In).SliceUpdateDynamic(e.stream, e.arr(c.Update), e.arr(c.StartTensor), Dims(c.Axes))
		case "put_along_axis":
			got, err = e.arr(c.In).PutAlongAxis(e.stream, e.arr(c.Indices), e.arr(c.Values), c.Axis)
		}
		e.check(c, got, err)
	}
}

func TestStreamsEvalAndMemory(t *testing.T) {
	e := newEnv(t)
	for _, tc := range []struct {
		d Dtype
		n int
	}{{Bool, 1}, {Int32, 4}, {Float16, 2}, {Float32, 4}, {BFloat16, 2}} {
		if n, err := e.lib.DtypeSize(tc.d); err != nil || n != tc.n {
			t.Fatalf("DtypeSize(%s) = %d, %v; want %d", tc.d, n, err, tc.n)
		}
	}
	dev, err := e.lib.DefaultDevice()
	if err != nil {
		t.Fatalf("default device: %v", err)
	}
	if dev != CPU && dev != GPU {
		t.Fatalf("unexpected device %d", dev)
	}
	if d, idx, err := e.stream.Device(); err != nil || d != CPU || idx < 0 {
		t.Fatalf("stream device: %v %d %v", d, idx, err)
	}
	s2, err := e.lib.NewStream(CPU)
	if err != nil {
		t.Fatalf("new stream: %v", err)
	}
	s2.Release()

	z, err := e.lib.Zeros(e.stream, Dims{2, 3}, Float32)
	if err != nil {
		t.Fatalf("zeros: %v", err)
	}
	defer z.Release()
	a, err := e.lib.Arange(e.stream, 0, 6, 1, Float32)
	if err != nil {
		t.Fatalf("arange: %v", err)
	}
	defer a.Release()
	if err := e.lib.AsyncEval(z, a); err != nil {
		t.Fatalf("async eval: %v", err)
	}
	if err := e.lib.Eval(z, a); err != nil {
		t.Fatalf("eval: %v", err)
	}
	v, err := a.Reshape(e.stream, Dims{2, 3})
	if err != nil {
		t.Fatalf("reshape: %v", err)
	}
	vals, err := v.Float32s(e.stream)
	v.Release()
	if err != nil {
		t.Fatalf("values: %v", err)
	}
	for i := range vals {
		if vals[i] != float32(i) {
			t.Fatalf("arange[%d] = %v", i, vals[i])
		}
	}

	mem := e.lib.Memory()
	if err := mem.ResetPeak(); err != nil {
		t.Fatalf("reset peak: %v", err)
	}
	big, err := e.lib.Zeros(e.stream, Dims{1024, 1024}, Float32)
	if err != nil {
		t.Fatalf("big zeros: %v", err)
	}
	if err := big.Eval(); err != nil {
		t.Fatalf("eval big: %v", err)
	}
	active, err := mem.Active()
	if err != nil {
		t.Fatalf("active: %v", err)
	}
	peak, err := mem.Peak()
	if err != nil {
		t.Fatalf("peak: %v", err)
	}
	big.Release()
	if active < 4<<20 {
		t.Fatalf("active %d after a 4 MiB array", active)
	}
	if peak < active {
		t.Fatalf("peak %d < active %d", peak, active)
	}
	old, err := mem.SetCacheLimit(32 << 20)
	if err != nil {
		t.Fatalf("set cache limit: %v", err)
	}
	if _, err := mem.SetCacheLimit(old); err != nil {
		t.Fatalf("restore cache limit: %v", err)
	}
	if err := mem.ClearCache(); err != nil {
		t.Fatalf("clear cache: %v", err)
	}
}

func TestErrors(t *testing.T) {
	e := newEnv(t)
	x := e.arr("x")
	if _, err := x.Reshape(e.stream, Dims{5, 5}); err == nil {
		t.Fatal("reshape 24 elements to 5x5 succeeded")
	} else {
		var me *Error
		if !errors.As(err, &me) {
			t.Fatalf("reshape error is %T, want *Error", err)
		}
		if me.Detail == "" {
			t.Fatalf("reshape error has no MLX diagnostic: %v", err)
		}
		if !strings.Contains(err.Error(), "mlx_reshape") {
			t.Fatalf("reshape error lacks op name: %v", err)
		}
	}
	// The error slot is cleared per call, so a valid op still works.
	y, err := x.Reshape(e.stream, Dims{4, 6})
	if err != nil {
		t.Fatalf("valid reshape after an error: %v", err)
	}
	y.Release()

	rel, err := e.lib.Zeros(e.stream, Dims{1}, Float32)
	if err != nil {
		t.Fatal(err)
	}
	rel.Release()
	if _, err := rel.Shape(); !errors.Is(err, ErrReleased) {
		t.Fatalf("released array error = %v", err)
	}
	if _, err := x.Reshape(nil, Dims{4, 6}); !errors.Is(err, ErrNilStream) {
		t.Fatalf("nil stream error = %v", err)
	}
}

func TestLibraryIdentity(t *testing.T) {
	e := newEnv(t)
	again, err := Open(e.lib.Path())
	if err != nil || again != e.lib {
		t.Fatalf("Open of the loaded library = %v, %v", again, err)
	}
	if _, err := Open("/nonexistent/libmlxc.so"); err == nil {
		t.Fatal("opening a missing library succeeded")
	}
}

// TestCompareDtype pins which precision a float result is judged at. The
// half-precision activation references are stored widened to float32, which
// is why #235's dtype-aware tolerance missed silu16_out.
func TestCompareDtype(t *testing.T) {
	for _, c := range []struct{ got, want, is Dtype }{
		{Float16, Float32, Float16}, // silu_f16: f16 output, f32-stored reference
		{Float32, Float16, Float16},
		{BFloat16, Float32, BFloat16},
		{Float32, Float32, Float32},
	} {
		if d := compareDtype(c.got, c.want); d != c.is {
			t.Errorf("compareDtype(%s, %s) = %s, want %s", c.got, c.want, d, c.is)
		}
	}
}

// TestMacSiluF16Row replays the silu_f16 row the M2 Max CPU produced against
// the stored reference: two elements are one float16 ULP off (arm64 computes
// in native half precision). It must pass as an f16 result, and it does exceed
// float32's 1e-5, which is what the reference dtype alone selected in #235.
func TestMacSiluF16Row(t *testing.T) {
	mac := []float32{-0.14233398, -0.27368164, -0.109375, 0, 0.140625, 1.2265625, 2.8574219, 6.9921875}
	ref := []float32{-0.142333984375, -0.273681640625, -0.10943603515625, 0, 0.1405029296875, 1.2265625, 2.857421875, 6.9921875}
	(&env{t: t}).compareF32("silu16_out", compareDtype(Float16, Float32), mac, ref)
	if d := math.Abs(float64(mac[2]) - float64(ref[2])); d <= 1e-5 {
		t.Fatalf("the replayed row no longer exceeds float32's 1e-5 (diff %g); the test is vacuous", d)
	}
}

// TestHalfULP pins the spacing used for float16/bfloat16 comparisons; it needs
// no MLX library.
func TestHalfULP(t *testing.T) {
	for _, c := range []struct {
		dtype Dtype
		x     float64
		want  float64
	}{
		{Float16, 1, 0x1p-10},
		{Float16, 1.5, 0x1p-10},
		{Float16, 2, 0x1p-9},
		{Float16, -0.109436035, 0x1p-14}, // the M2 Max silu case: 0.109375 is one ULP away
		{Float16, 0x1p-20, 0x1p-24},      // subnormal
		{Float16, 0, 0x1p-24},
		{BFloat16, 1, 0x1p-7},
		{BFloat16, 30, 0x1p-3},
		{BFloat16, 0x1p-130, 0x1p-133},
	} {
		if got := halfULP(c.dtype, c.x); got != c.want {
			t.Errorf("halfULP(%s, %v) = %v, want %v", c.dtype, c.x, got, c.want)
		}
	}
	// The observed miss is within tolerance; three ULPs are not.
	if d := -0.109375 - -0.109436035; d > halfULPs*halfULP(Float16, 0.109436035) {
		t.Errorf("one-ULP silu difference %g rejected", d)
	}
	if d := 3 * 0x1p-14; d <= halfULPs*halfULP(Float16, 0.109436035) {
		t.Errorf("three-ULP difference %g accepted", d)
	}
}
