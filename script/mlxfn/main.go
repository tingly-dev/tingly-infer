//go:build mlxspike && (darwin || freebsd || linux || netbsd) && !android

// Command mlxfn is a throwaway spike for .design/mlx.md "路径 A": it loads an
// MLX function exported offline with mx.exporter (a whole mlx-lm forward step
// with explicit KV arrays), calls it through mlx-c from Go via purego
// (CGO_ENABLED=0), samples greedily in Go, and compares the logits with the
// Python reference saved at export time.
//
// Build and run (the libraries are not shipped with Infer):
//
//	CGO_ENABLED=0 go run -tags mlxspike ./script/mlxfn \
//	  -lib <dir>/libmlxc.so -dir <export dir>
//
// <export dir> must hold ref.json, ref_logits.npy and the graph files written
// by export_step.py (-mode concat: step_multi.mlxfn) and export_fixed.py
// (-mode fixed, the default: step_fixed.mlxfn + weights_fixed.safetensors).
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// mlx-c dtype enum values (mlx/c/array.h).
const (
	dtInt32   = 7
	dtFloat16 = 9
	dtFloat32 = 10
)

// Every mlx-c handle is a struct holding one pointer, passed and returned by
// value. On amd64 and arm64 that is ABI-identical to a uintptr.
type handle = uintptr

type mlxc struct {
	setErrorHandler func(cb, data, dtor uintptr)

	importNew   func(file string) handle
	importFree  func(handle) int32
	importApply func(res *handle, fn, args handle) int32
	importKw    func(res *handle, fn, args, kwargs handle) int32

	loadSafetensors func(res0, res1 *handle, file string, s handle) int32

	vecNew    func() handle
	vecFree   func(handle) int32
	vecAppend func(vec, arr handle) int32
	vecSize   func(handle) uintptr
	vecGet    func(res *handle, vec handle, idx uintptr) int32

	arrNewData func(data unsafe.Pointer, shape *int32, dim int32, dtype int32) handle
	arrNewInt  func(v int32) handle
	arrFree    func(handle) int32
	arrEval    func(handle) int32
	arrNdim    func(handle) uintptr
	arrShape   func(handle) *int32
	arrF32     func(handle) *float32

	zeros     func(res *handle, shape *int32, n uintptr, dtype int32, s handle) int32
	astype    func(res *handle, a handle, dtype int32, s handle) int32
	cpuStream func() handle
}

var lastErr string

// MLX (>= 0.32) keeps streams per OS thread, while Go moves goroutines between
// threads. Every mlx-c call must come from one locked thread, otherwise eval
// fails with "There is no Stream(cpu, 0) in current thread".
func init() { runtime.LockOSThread() }

func load(path string) (*mlxc, error) {
	h, err := purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return nil, err
	}
	m := &mlxc{}
	for name, fp := range map[string]any{
		"mlx_set_error_handler":              &m.setErrorHandler,
		"mlx_imported_function_new":          &m.importNew,
		"mlx_imported_function_free":         &m.importFree,
		"mlx_imported_function_apply":        &m.importApply,
		"mlx_imported_function_apply_kwargs": &m.importKw,
		"mlx_load_safetensors":               &m.loadSafetensors,
		"mlx_vector_array_new":               &m.vecNew,
		"mlx_vector_array_free":              &m.vecFree,
		"mlx_vector_array_append_value":      &m.vecAppend,
		"mlx_vector_array_size":              &m.vecSize,
		"mlx_vector_array_get":               &m.vecGet,
		"mlx_array_new_data":                 &m.arrNewData,
		"mlx_array_new_int":                  &m.arrNewInt,
		"mlx_array_free":                     &m.arrFree,
		"mlx_array_eval":                     &m.arrEval,
		"mlx_array_ndim":                     &m.arrNdim,
		"mlx_array_shape":                    &m.arrShape,
		"mlx_array_data_float32":             &m.arrF32,
		"mlx_zeros":                          &m.zeros,
		"mlx_astype":                         &m.astype,
		"mlx_default_cpu_stream_new":         &m.cpuStream,
	} {
		sym, err := purego.Dlsym(h, name)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		purego.RegisterFunc(fp, sym)
	}
	// Record errors instead of letting the default handler print and abort.
	m.setErrorHandler(purego.NewCallback(func(msg *byte, _ uintptr) uintptr {
		lastErr = cString(msg)
		return 0
	}), 0, 0)
	return m, nil
}

func cString(p *byte) string {
	var b strings.Builder
	for ; *p != 0; p = (*byte)(unsafe.Add(unsafe.Pointer(p), 1)) {
		b.WriteByte(*p)
	}
	return b.String()
}

func check(rc int32, what string) {
	if rc != 0 {
		fmt.Fprintf(os.Stderr, "%s failed: %s\n", what, lastErr)
		os.Exit(1)
	}
}

type ref struct {
	RefTokens  []int   `json:"ref_tokens"`
	PromptText string  `json:"prompt_text"`
	Prompt     []int32 `json:"prompt"`
	P          int     `json:"P"`
	NLayers    int     `json:"n_layers"`
	H          int     `json:"H"`
	D          int     `json:"D"`
}

// readNpyF32 reads a little-endian float32 C-order .npy file (version 1.0).
func readNpyF32(path string) ([]float32, []int, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	if len(b) < 10 || string(b[1:6]) != "NUMPY" || b[6] != 1 {
		return nil, nil, fmt.Errorf("%s: not a v1 .npy", path)
	}
	hl := int(binary.LittleEndian.Uint16(b[8:10]))
	hdr := string(b[10 : 10+hl])
	if !strings.Contains(hdr, "'<f4'") || strings.Contains(hdr, "'fortran_order': True") {
		return nil, nil, fmt.Errorf("%s: want C-order <f4, got %s", path, hdr)
	}
	var shape []int
	s := hdr[strings.Index(hdr, "(")+1 : strings.Index(hdr, ")")]
	for _, f := range strings.Split(s, ",") {
		if f = strings.TrimSpace(f); f != "" {
			var n int
			fmt.Sscan(f, &n)
			shape = append(shape, n)
		}
	}
	raw := b[10+hl:]
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out, shape, nil
}

func main() {
	lib := flag.String("lib", "", "path to libmlxc.so / libmlxc.dylib")
	dir := flag.String("dir", "", "export directory")
	steps := flag.Int("steps", 15, "decode steps after prefill")
	mode := flag.String("mode", "fixed", "concat: step_multi.mlxfn (weights embedded, KV grows by concat, one trace per length); "+
		"fixed: step_fixed.mlxfn + weights_fixed.safetensors (weights as kwargs, fixed KV buffer)")
	capacity := flag.Int("cap", 256, "fixed mode: KV buffer length the graph was traced with")
	chunk := flag.Int("chunk", 64, "fixed mode: prefill chunk length the graph was traced with")
	tokDir := flag.String("tokenizer", "", "optional MLX model dir: tokenize the prompt in Go (goinfer) and compare with Python")
	flag.Parse()

	m, err := load(*lib)
	if err != nil {
		fmt.Fprintln(os.Stderr, "load:", err)
		os.Exit(1)
	}
	var r ref
	rb, err := os.ReadFile(filepath.Join(*dir, "ref.json"))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if err := json.Unmarshal(rb, &r); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	refLogits, refShape, err := readNpyF32(filepath.Join(*dir, "ref_logits.npy"))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	vocab := refShape[1]
	if *mode != "fixed" && *mode != "concat" {
		fmt.Fprintln(os.Stderr, "-mode must be fixed or concat")
		os.Exit(1)
	}
	// The reference holds one logits row per position; concat mode only has
	// traces for offsets P..P+15.
	if *steps < 0 || *steps >= refShape[0] || *steps > 15 {
		fmt.Fprintf(os.Stderr, "-steps must be in [0, %d]\n", min(refShape[0]-1, 15))
		os.Exit(1)
	}

	var tk *tokenizer.Tokenizer
	if *tokDir != "" {
		if tk, err = tokenizer.Load(*tokDir); err != nil {
			fmt.Fprintln(os.Stderr, "tokenizer:", err)
			os.Exit(1)
		}
		ids, err := tk.Encode(r.PromptText, false)
		if err != nil {
			fmt.Fprintln(os.Stderr, "encode:", err)
			os.Exit(1)
		}
		same := len(ids) == len(r.Prompt)
		for i := 0; same && i < len(ids); i++ {
			same = ids[i] == int(r.Prompt[i])
		}
		fmt.Printf("go tokenizer ids identical to python (%d tokens): %v\n", len(ids), same)
		if !same {
			fmt.Println(ids)
			os.Exit(2)
		}
	}

	t0 := time.Now()
	fixed := *mode == "fixed"
	graph := "step_multi.mlxfn"
	if fixed {
		graph = "step_fixed.mlxfn"
	}
	fn := m.importNew(filepath.Join(*dir, graph))
	if fn == 0 {
		fmt.Fprintln(os.Stderr, "import failed:", lastErr)
		os.Exit(1)
	}
	cpu := m.cpuStream()
	// In fixed mode the weights are a separate safetensors file, passed to
	// every call as keyword inputs (the graph file holds no weights).
	var weights, wmeta handle
	if fixed {
		check(m.loadSafetensors(&weights, &wmeta, filepath.Join(*dir, "weights_fixed.safetensors"), cpu), "load_safetensors")
	}
	fmt.Printf("mode %s: import %s (+weights): %v\n", *mode, graph, time.Since(t0).Round(time.Millisecond))

	// KV: 2 arrays (K, V) per layer. concat mode starts from [1, H, 0, D] and
	// grows; fixed mode uses a [1, H, cap, D] buffer written in place by the graph.
	kv := make([]handle, 2*r.NLayers)
	kvShape := []int32{1, int32(r.H), 0, int32(r.D)}
	if fixed {
		kvShape[2] = int32(*capacity)
	}
	for i := range kv {
		check(m.zeros(&kv[i], &kvShape[0], 4, dtFloat16, cpu), "zeros")
	}

	// step runs one forward call: tokens [1, L], offset scalar, KV in; returns
	// float32 logits of the last position and replaces kv with the new history.
	step := func(tokens []int32, offset int) []float32 {
		args := m.vecNew()
		last := int32(len(tokens) - 1)
		if fixed && offset+len(tokens) > *capacity {
			fmt.Fprintln(os.Stderr, "sequence exceeds the traced KV capacity")
			os.Exit(1)
		}
		if fixed && len(tokens) > 1 {
			// pad the chunk to the traced length; `last` selects the real row
			if len(tokens) > *chunk || offset+*chunk > *capacity {
				fmt.Fprintln(os.Stderr, "prompt does not fit the traced chunk/capacity")
				os.Exit(1)
			}
			tokens = append(tokens[:len(tokens):len(tokens)], make([]int32, *chunk-len(tokens))...)
		}
		shape := []int32{1, int32(len(tokens))}
		tok := m.arrNewData(unsafe.Pointer(&tokens[0]), &shape[0], 2, dtInt32)
		off := m.arrNewInt(int32(offset))
		check(m.vecAppend(args, tok), "append")
		check(m.vecAppend(args, off), "append")
		var lastArr handle
		if fixed {
			one := []int32{1}
			lastArr = m.arrNewData(unsafe.Pointer(&last), &one[0], 1, dtInt32)
			check(m.vecAppend(args, lastArr), "append")
		}
		for _, a := range kv {
			check(m.vecAppend(args, a), "append")
		}
		var res handle = m.vecNew()
		if fixed {
			check(m.importKw(&res, fn, args, weights), "imported_function_apply_kwargs")
			m.arrFree(lastArr)
		} else {
			check(m.importApply(&res, fn, args), "imported_function_apply")
		}
		if n := m.vecSize(res); n != uintptr(1+len(kv)) {
			fmt.Fprintf(os.Stderr, "got %d outputs\n", n)
			os.Exit(1)
		}
		var logits, l32 handle
		check(m.vecGet(&logits, res, 0), "get")
		check(m.astype(&l32, logits, dtFloat32, cpu), "astype")
		check(m.arrEval(l32), "eval")
		if n := m.arrNdim(l32); unsafe.Slice(m.arrShape(l32), n)[n-1] != int32(vocab) {
			fmt.Fprintln(os.Stderr, "unexpected logits shape")
			os.Exit(1)
		}
		out := make([]float32, vocab)
		copy(out, unsafe.Slice(m.arrF32(l32), vocab))
		// mlx-c assigns into a non-nil output handle (mlx_array_set_), so the
		// old history is released by the assignment; do not free it first.
		for i := range kv {
			check(m.vecGet(&kv[i], res, uintptr(1+i)), "get")
		}
		m.arrFree(logits)
		m.arrFree(l32)
		m.arrFree(tok)
		m.arrFree(off)
		m.vecFree(args)
		m.vecFree(res)
		return out
	}

	argmax := func(x []float32) int {
		best := 0
		for i, v := range x {
			if v > x[best] {
				best = i
			}
		}
		return best
	}

	var maxDiff float64
	var got []int
	compare := func(i int, l []float32) {
		for j, v := range l {
			d := math.Abs(float64(v - refLogits[i*vocab+j]))
			maxDiff = max(maxDiff, d)
		}
		got = append(got, argmax(l))
	}

	t1 := time.Now()
	l := step(r.Prompt, 0)
	prefill := time.Since(t1)
	compare(0, l)
	t2 := time.Now()
	for i := 0; i < *steps; i++ {
		l = step([]int32{int32(got[len(got)-1])}, r.P+i)
		compare(i+1, l)
	}
	decode := time.Since(t2)

	same := len(got) == len(r.RefTokens)
	for i := range got {
		same = same && got[i] == r.RefTokens[i]
	}
	fmt.Printf("prefill %d tokens: %v; decode %d steps: %v (%.1f ms/step)\n",
		r.P, prefill.Round(time.Millisecond), *steps, decode.Round(time.Millisecond),
		float64(decode.Milliseconds())/float64(*steps))
	fmt.Printf("max |logit - python ref| over %d positions: %g\n", len(got), maxDiff)
	fmt.Printf("greedy tokens identical to python: %v\n%v\n", same, got)
	if tk != nil {
		text, _ := tk.Decode(got)
		fmt.Printf("decoded: %q\n", text)
	}
	if !same {
		os.Exit(2)
	}
}
