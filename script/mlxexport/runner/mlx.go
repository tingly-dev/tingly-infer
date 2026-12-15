//go:build mlxspike && (darwin || freebsd || linux || netbsd) && !android

package main

import (
	"fmt"
	"path/filepath"
	"runtime"
	"strings"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgraph"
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
	clearCache func() int32
}

var (
	lastErr string
	// errorCallback must outlive load: MLX keeps the pointer.
	errorCallback uintptr
)

// MLX keeps streams per OS thread; callers must pin their goroutine (the CLI
// does it here, tests do it before opening a graph).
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
		"mlx_clear_cache":                    &m.clearCache,
	} {
		sym, err := purego.Dlsym(h, name)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		purego.RegisterFunc(fp, sym)
	}
	errorCallback = purego.NewCallback(func(msg *byte, _ uintptr) uintptr {
		lastErr = cString(msg)
		return 0
	})
	m.setErrorHandler(errorCallback, 0, 0)
	return m, nil
}

func cString(p *byte) string {
	var b strings.Builder
	for ; *p != 0; p = (*byte)(unsafe.Add(unsafe.Pointer(p), 1)) {
		b.WriteByte(*p)
	}
	return b.String()
}

// must panics on an mlx-c failure so a test reports it instead of exiting the
// process; the CLI recovers and prints it.
func (m *mlxc) must(rc int32, what string) {
	if rc != 0 {
		panic(fmt.Sprintf("%s failed: %s", what, lastErr))
	}
}

func (m *mlxc) mlxVersion() string {
	s := m.stringNew()
	defer m.stringFree(s)
	m.must(m.version(&s), "mlx_version")
	return cString(m.stringData(s))
}

// loadWeights loads the checkpoint's own shards and collects exactly the
// graph's parameters into one kwargs map (extra tensors are not passed).
func (m *mlxc) loadWeights(modelDir string, g *mlxgraph.Graph, s handle) (handle, error) {
	files, err := mlxgraph.Shards(modelDir)
	if err != nil {
		return 0, err
	}
	shards := map[string]handle{}
	// The kwargs map holds its own references; the shard maps can go at any
	// return, including an error partway through.
	defer func() {
		for _, w := range shards {
			m.mapFree(w)
		}
	}()
	for _, f := range files {
		var w, meta handle = m.mapNew(), 0
		if rc := m.loadST(&w, &meta, f, s); rc != 0 {
			return 0, fmt.Errorf("load_safetensors %s: %s", f, lastErr)
		}
		m.mapStrFree(meta)
		shards[filepath.Base(f)] = w
	}
	tensors, err := mlxgraph.ReadTensors(modelDir)
	if err != nil {
		return 0, err
	}
	kw := m.mapNew()
	for _, p := range g.Params {
		arr := m.arrNew()
		if rc := m.mapGet(&arr, shards[tensors[p.Name].Shard], p.Name); rc != 0 {
			m.mapFree(kw)
			return 0, fmt.Errorf("get %s: %s", p.Name, lastErr)
		}
		if rc := m.mapInsert(kw, p.Name, arr); rc != 0 {
			m.arrFree(arr)
			m.mapFree(kw)
			return 0, fmt.Errorf("insert %s: %s", p.Name, lastErr)
		}
		m.arrFree(arr)
	}
	return kw, nil
}
