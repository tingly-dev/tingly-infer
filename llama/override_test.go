package llama

import (
	"errors"
	"testing"
	"unsafe"
)

// TestTensorOverridesNative checks the native tensor_buft_overrides array
// with stubbed symbols: one entry per override in order, each pattern a
// NUL-terminated copy, each buffer type from its device, a NULL terminator,
// and validation before the loader runs.
func TestTensorOverridesNative(t *testing.T) {
	l := &Library{handle: 1}
	l.sym.llamaModelDefaultParams = func() modelParams { return modelParams{} }
	l.sym.llamaMaxTensorBuftOverrides = func() uintptr { return 3 }
	l.sym.ggmlBackendDevBufferType = func(d backendDevHandle) backendBufferTypeHandle { return backendBufferTypeHandle(d * 10) }
	type entry struct {
		pattern string
		buft    backendBufferTypeHandle
	}
	var seen []entry
	l.sym.llamaModelLoadFromFile = func(_ string, raw modelParams) modelHandle {
		seen = nil
		for p := raw.tensorBuftOverrides; p != nil && p.pattern != nil; p = (*modelTensorBuftOverride)(unsafe.Add(unsafe.Pointer(p), unsafe.Sizeof(*p))) {
			var b []byte
			for q := p.pattern; *q != 0; q = (*byte)(unsafe.Add(unsafe.Pointer(q), 1)) {
				b = append(b, *q)
			}
			seen = append(seen, entry{string(b), p.buft})
		}
		return 0 // fail the load: the test only inspects the parameters
	}
	cpu := Device{Name: "CPU", lib: l, handle: 1}
	gpu := Device{Name: "CUDA1", lib: l, handle: 2}
	params := ModelParams{TensorOverrides: []TensorOverride{{Pattern: `blk\.(0|1)\.ffn_(up|down|gate)_exps`, Device: cpu}, {Pattern: "output", Device: gpu}}}
	if _, err := l.LoadModel("m.gguf", params); !errors.Is(err, ErrModelLoad) {
		t.Fatal(err)
	}
	if len(seen) != 2 || seen[0] != (entry{`blk\.(0|1)\.ffn_(up|down|gate)_exps`, 10}) || seen[1] != (entry{"output", 20}) {
		t.Fatalf("%+v", seen)
	}
	for name, bad := range map[string][]TensorOverride{
		"empty":   {{Pattern: "", Device: cpu}},
		"nul":     {{Pattern: "a\x00b", Device: cpu}},
		"foreign": {{Pattern: "x", Device: Device{Name: "CUDA0", handle: 3}}},
		"limit":   {{"a", cpu}, {"b", cpu}, {"c", cpu}, {"d", cpu}},
	} {
		if _, err := l.LoadModel("m.gguf", ModelParams{TensorOverrides: bad}); !errors.Is(err, ErrBadParam) {
			t.Errorf("%s: %v", name, err)
		}
	}
}
