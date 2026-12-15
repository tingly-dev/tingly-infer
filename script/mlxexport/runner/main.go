//go:build mlxspike

// Command runner is the Go half of the script/mlxexport parity test (spike,
// not shipped). It finds the graph for a model in a graph store via
// internal/backend/mlxgraph (config match, safetensors header match, MLX
// version and device, SHA-256), loads the model's own safetensors shards
// directly, and runs chunked prefill plus greedy decode through mlx-c from Go
// (CGO_ENABLED=0, purego). Logits are compared with reference.py's output.
//
//	CGO_ENABLED=0 go run -tags mlxspike ./script/mlxexport/runner \
//	  -lib libmlxc.so -store <graph store> -model <model dir> -ref <ref dir>
//	... -tokenize "text"   # print goinfer token ids for reference.py and exit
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
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgraph"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// mlx-c dtype enum values (mlx/c/array.h).
var dtypes = map[string]int32{
	"bool": 0, "uint8": 1, "uint16": 2, "uint32": 3, "uint64": 4,
	"int8": 5, "int16": 6, "int32": 7, "int64": 8,
	"float16": 9, "float32": 10, "float64": 11, "bfloat16": 12,
}

const (
	dtInt32   = 7
	dtFloat32 = 10
)

// Every mlx-c handle is a struct holding one pointer, passed and returned by
// value; on amd64 and arm64 that is ABI-identical to a uintptr.
type handle = uintptr

type mlxc struct {
	setErrorHandler func(cb, data, dtor uintptr)
	version         func(res *handle) int32
	stringNew       func() handle
	stringData      func(handle) *byte
	stringFree      func(handle) int32

	importNew  func(file string) handle
	importFree func(handle) int32
	importKw   func(res *handle, fn, args, kwargs handle) int32
	loadST     func(res0, res1 *handle, file string, s handle) int32
	mapNew     func() handle
	mapFree    func(handle) int32
	mapInsert  func(m handle, key string, arr handle) int32
	mapGet     func(res *handle, m handle, key string) int32
	mapStrFree func(handle) int32
	vecNew     func() handle
	vecFree    func(handle) int32
	vecAppend  func(vec, arr handle) int32
	vecSize    func(handle) uintptr
	vecGet     func(res *handle, vec handle, idx uintptr) int32
	arrNewData func(data unsafe.Pointer, shape *int32, dim int32, dtype int32) handle
	arrNewInt  func(v int32) handle
	arrNew     func() handle
	arrFree    func(handle) int32
	arrEval    func(handle) int32
	arrNdim    func(handle) uintptr
	arrShape   func(handle) *int32
	arrF32     func(handle) *float32
	zeros      func(res *handle, shape *int32, n uintptr, dtype int32, s handle) int32
	astype     func(res *handle, a handle, dtype int32, s handle) int32
	cpuStream  func() handle
	gpuStream  func() handle
	getActive  func(res *uintptr) int32
	getPeak    func(res *uintptr) int32
}

var lastErr string

// MLX keeps streams per OS thread; every mlx-c call must come from one thread.
func init() { runtime.LockOSThread() }

func load(path string) (*mlxc, error) {
	h, err := purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return nil, err
	}
	m := &mlxc{}
	for name, fp := range map[string]any{
		"mlx_set_error_handler":              &m.setErrorHandler,
		"mlx_version":                        &m.version,
		"mlx_string_new":                     &m.stringNew,
		"mlx_string_data":                    &m.stringData,
		"mlx_string_free":                    &m.stringFree,
		"mlx_imported_function_new":          &m.importNew,
		"mlx_imported_function_free":         &m.importFree,
		"mlx_imported_function_apply_kwargs": &m.importKw,
		"mlx_load_safetensors":               &m.loadST,
		"mlx_map_string_to_array_new":        &m.mapNew,
		"mlx_map_string_to_array_free":       &m.mapFree,
		"mlx_map_string_to_array_insert":     &m.mapInsert,
		"mlx_map_string_to_array_get":        &m.mapGet,
		"mlx_map_string_to_string_free":      &m.mapStrFree,
		"mlx_vector_array_new":               &m.vecNew,
		"mlx_vector_array_free":              &m.vecFree,
		"mlx_vector_array_append_value":      &m.vecAppend,
		"mlx_vector_array_size":              &m.vecSize,
		"mlx_vector_array_get":               &m.vecGet,
		"mlx_array_new_data":                 &m.arrNewData,
		"mlx_array_new_int":                  &m.arrNewInt,
		"mlx_array_new":                      &m.arrNew,
		"mlx_array_free":                     &m.arrFree,
		"mlx_array_eval":                     &m.arrEval,
		"mlx_array_ndim":                     &m.arrNdim,
		"mlx_array_shape":                    &m.arrShape,
		"mlx_array_data_float32":             &m.arrF32,
		"mlx_zeros":                          &m.zeros,
		"mlx_astype":                         &m.astype,
		"mlx_default_cpu_stream_new":         &m.cpuStream,
		"mlx_default_gpu_stream_new":         &m.gpuStream,
		"mlx_get_active_memory":              &m.getActive,
		"mlx_get_peak_memory":                &m.getPeak,
	} {
		sym, err := purego.Dlsym(h, name)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		purego.RegisterFunc(fp, sym)
	}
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
		die("%s failed: %s", what, lastErr)
	}
}

func die(f string, a ...any) {
	fmt.Fprintf(os.Stderr, f+"\n", a...)
	os.Exit(1)
}

func (m *mlxc) mlxVersion() string {
	s := m.stringNew()
	defer m.stringFree(s)
	check(m.version(&s), "mlx_version")
	return cString(m.stringData(s))
}

// loadWeights loads the checkpoint's own shards and collects exactly the
// graph's parameters into one kwargs map (extra tensors are not passed).
func (m *mlxc) loadWeights(modelDir string, g *mlxgraph.Graph, s handle) handle {
	files, err := mlxgraph.Shards(modelDir)
	if err != nil {
		die("%v", err)
	}
	shards := map[string]handle{}
	for _, f := range files {
		var w, meta handle = m.mapNew(), 0
		check(m.loadST(&w, &meta, f, s), "load_safetensors "+f)
		m.mapStrFree(meta)
		shards[filepath.Base(f)] = w
	}
	tensors, err := mlxgraph.ReadTensors(modelDir)
	if err != nil {
		die("%v", err)
	}
	kw := m.mapNew()
	for _, p := range g.Params {
		arr := m.arrNew()
		check(m.mapGet(&arr, shards[tensors[p.Name].Shard], p.Name), "get "+p.Name)
		check(m.mapInsert(kw, p.Name, arr), "insert")
		m.arrFree(arr)
	}
	for _, w := range shards {
		m.mapFree(w)
	}
	return kw
}

type ref struct {
	Prompt    []int32 `json:"prompt"`
	RefTokens []int   `json:"ref_tokens"`
}

// readNpyF32 reads a little-endian float32 C-order .npy file (version 1.0).
func readNpyF32(path string) ([]float32, []int) {
	b, err := os.ReadFile(path)
	if err != nil {
		die("%v", err)
	}
	if len(b) < 10 || string(b[1:6]) != "NUMPY" || b[6] != 1 {
		die("%s: not a v1 .npy", path)
	}
	hl := int(binary.LittleEndian.Uint16(b[8:10]))
	hdr := string(b[10 : 10+hl])
	if !strings.Contains(hdr, "'<f4'") || strings.Contains(hdr, "'fortran_order': True") {
		die("%s: want C-order <f4, got %s", path, hdr)
	}
	var shape []int
	for _, f := range strings.Split(hdr[strings.Index(hdr, "(")+1:strings.Index(hdr, ")")], ",") {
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
	return out, shape
}

func main() {
	lib := flag.String("lib", "", "libmlxc.so / libmlxc.dylib")
	store := flag.String("store", "", "graph store written by mlxexport.py")
	modelDir := flag.String("model", "", "model directory (config.json + safetensors)")
	refDir := flag.String("ref", "", "directory with reference.py output")
	device := flag.String("device", "cpu", "cpu or gpu: must match the device the graph was exported for")
	tokenize := flag.String("tokenize", "", "print the goinfer token ids of this text (chat-templated by the caller) and exit")
	flag.Parse()

	if *tokenize != "" {
		tk, err := tokenizer.Load(*modelDir)
		if err != nil {
			die("tokenizer: %v", err)
		}
		ids, err := tk.Encode(*tokenize, false)
		if err != nil {
			die("encode: %v", err)
		}
		s := make([]string, len(ids))
		for i, id := range ids {
			s[i] = fmt.Sprint(id)
		}
		fmt.Println(strings.Join(s, ","))
		return
	}

	var r ref
	rb, err := os.ReadFile(filepath.Join(*refDir, "ref.json"))
	if err != nil {
		die("%v", err)
	}
	if err := json.Unmarshal(rb, &r); err != nil {
		die("%v", err)
	}
	refLogits, refShape := readNpyF32(filepath.Join(*refDir, "ref_logits.npy"))
	vocab, steps := refShape[1], refShape[0]-1

	m, err := load(*lib)
	if err != nil {
		die("load: %v", err)
	}
	t0 := time.Now()
	man, err := mlxgraph.Load(*store)
	if err != nil {
		die("%v", err)
	}
	rt := mlxgraph.Runtime{MLX: m.mlxVersion(), Device: *device}
	g, err := man.Find(*modelDir, rt)
	if err != nil {
		die("%v", err)
	}
	need := len(r.Prompt) + steps
	gf, err := g.File(need)
	if err != nil {
		die("%v", err)
	}
	path, err := g.Open(gf) // verifies SHA-256
	if err != nil {
		die("%v", err)
	}
	chunk := gf.Chunks[len(gf.Chunks)-1]
	fmt.Printf("graph %s (%s, mlx %s, %s) cap %d chunks %v: %s\n", g.Key, g.Arch, g.MLX, g.Device, gf.Cap, gf.Chunks, gf.Path)

	fn := m.importNew(path)
	if fn == 0 {
		die("import: %s", lastErr)
	}
	cpu := m.cpuStream() // stream for loading and casts
	if *device == "gpu" {
		cpu = m.gpuStream()
	}
	weights := m.loadWeights(*modelDir, g, cpu)
	fmt.Printf("matched, verified, imported and loaded weights in %v\n", time.Since(t0).Round(time.Millisecond))

	kvDT, ok := dtypes[g.KVDType]
	if !ok {
		die("kv dtype %s", g.KVDType)
	}
	kv := make([]handle, 0, 2*len(g.Layers))
	for _, l := range g.Layers {
		for _, d := range []int{l.KDim, l.VDim} {
			shape := []int32{1, int32(l.KVHeads), int32(gf.Cap), int32(d)}
			var a handle
			check(m.zeros(&a, &shape[0], 4, kvDT, cpu), "zeros")
			kv = append(kv, a)
		}
	}

	// step runs one traced call: L tokens (1 or the chunk length) at offset;
	// last picks the logits row of the final real token.
	step := func(tokens []int32, offset, last int) []float32 {
		if offset+len(tokens) > gf.Cap {
			die("offset %d + %d exceeds capacity %d", offset, len(tokens), gf.Cap)
		}
		args := m.vecNew()
		shape := []int32{1, int32(len(tokens))}
		tok := m.arrNewData(unsafe.Pointer(&tokens[0]), &shape[0], 2, dtInt32)
		off := m.arrNewInt(int32(offset))
		l32 := int32(last)
		one := []int32{1}
		lastArr := m.arrNewData(unsafe.Pointer(&l32), &one[0], 1, dtInt32)
		for _, a := range append([]handle{tok, off, lastArr}, kv...) {
			check(m.vecAppend(args, a), "append")
		}
		res := m.vecNew()
		check(m.importKw(&res, fn, args, weights), "imported_function_apply_kwargs")
		if n := m.vecSize(res); n != uintptr(1+len(kv)) {
			die("got %d outputs", n)
		}
		var logits, f32 handle
		check(m.vecGet(&logits, res, 0), "get")
		check(m.astype(&f32, logits, dtFloat32, cpu), "astype")
		check(m.arrEval(f32), "eval")
		if n := m.arrNdim(f32); unsafe.Slice(m.arrShape(f32), n)[n-1] != int32(vocab) {
			die("unexpected logits shape")
		}
		out := make([]float32, vocab)
		copy(out, unsafe.Slice(m.arrF32(f32), vocab))
		for i := range kv { // assigns into the existing handles
			check(m.vecGet(&kv[i], res, uintptr(1+i)), "get")
		}
		for _, a := range []handle{logits, f32, tok, off, lastArr} {
			m.arrFree(a)
		}
		m.vecFree(args)
		m.vecFree(res)
		return out
	}

	// Chunked prefill: full chunks, then the tail padded to the chunk length
	// (padded slots are overwritten later and masked meanwhile). When the
	// padded chunk would overrun the buffer, the tail goes token by token.
	t1 := time.Now()
	var logits []float32
	pos, calls := 0, 0
	for pos < len(r.Prompt) {
		n := min(chunk, len(r.Prompt)-pos)
		if n == 1 || pos+chunk > gf.Cap {
			logits = step(r.Prompt[pos:pos+1], pos, 0)
			pos++
		} else {
			buf := make([]int32, chunk)
			copy(buf, r.Prompt[pos:pos+n])
			logits = step(buf, pos, n-1)
			pos += n
		}
		calls++
	}
	prefill := time.Since(t1)

	var maxDiff float64
	var got []int
	compare := func(i int, l []float32) {
		for j, v := range l {
			maxDiff = max(maxDiff, math.Abs(float64(v-refLogits[i*vocab+j])))
		}
		best := 0
		for j, v := range l {
			if v > l[best] {
				best = j
			}
		}
		got = append(got, best)
	}
	compare(0, logits)
	t2 := time.Now()
	for i := 0; i < steps; i++ {
		compare(i+1, step([]int32{int32(got[len(got)-1])}, len(r.Prompt)+i, 0))
	}
	decode := time.Since(t2)

	same := len(got) == len(r.RefTokens)
	for i := range got {
		same = same && got[i] == r.RefTokens[i]
	}
	var active, peak uintptr
	m.getActive(&active)
	m.getPeak(&peak)
	fmt.Printf("prefill %d tokens in %d calls: %v; decode %d steps: %v (%.0f ms/step); mlx active %.0f MB peak %.0f MB\n",
		len(r.Prompt), calls, prefill.Round(time.Millisecond), steps, decode.Round(time.Millisecond),
		float64(decode.Milliseconds())/float64(max(steps, 1)), float64(active)/1e6, float64(peak)/1e6)
	fmt.Printf("max |logit - python mlx-lm| over %d positions: %g\n", len(got), maxDiff)
	fmt.Printf("greedy tokens identical to python: %v %v\n", same, got)
	if !same {
		os.Exit(2)
	}
}
