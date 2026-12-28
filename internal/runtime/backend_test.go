package runtime

import (
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestStrictBackend: only llama.cpp and MLX remain. The GoInfer names
// (cpu, cuda, metal) are rejected like any other unknown backend.
func TestStrictBackend(t *testing.T) {
	for _, b := range []string{"gpu", "cpu", "cuda", "metal"} {
		o, err := (CPUOptions{Backend: b}).normalized()
		if err == nil {
			_, err = o.resolve(testSpec(model.QwenID))
		}
		if err == nil {
			t.Fatalf("accepted backend %q", b)
		}
	}
	for _, b := range []string{"", "auto"} {
		if got := (CPUOptions{Backend: b}).backendName(); got != "llama" {
			t.Fatalf("backend %q resolves to %q, want llama", b, got)
		}
	}
}

// openLlama loads a real checkpoint on llama.cpp for the live tests. There is
// no pure-Go engine, so they skip without YZMA_LIB.
func openLlama(tb testing.TB, path string, o CPUOptions) *Runtime {
	tb.Helper()
	lib := testassets.Getenv("YZMA_LIB")
	if lib == "" {
		tb.Skip("set YZMA_LIB to the llama.cpp directory")
	}
	o.Backend, o.Library = "llama", lib
	m, err := Open(path, o)
	if err != nil {
		tb.Fatal(err)
	}
	return m
}
