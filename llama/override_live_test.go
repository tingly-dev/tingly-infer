package llama_test

import (
	"errors"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/llama"
)

// TestTensorOverridesLive loads a real checkpoint with tensor_buft_overrides
// on the host CPU device: the load must succeed and the model tokenize. A malformed std::regex must fail the load, not the
// process.
func TestTensorOverridesLive(t *testing.T) {
	libPath := testassets.Getenv("LLAMA_LIB")
	modelPath := firstEnv("TINGLY_QWEN", "LLAMART_MODEL")
	if libPath == "" || modelPath == "" {
		testassets.Skip(t, "set LLAMA_LIB and TINGLY_QWEN to run the live test")
	}
	lib, err := llama.New(llama.Options{LibraryPath: libPath, Logger: &testLogger{}})
	if err != nil {
		t.Fatal(err)
	}
	defer lib.Close()
	devices, err := lib.Devices()
	if err != nil {
		t.Fatal(err)
	}
	var cpu llama.Device
	for _, d := range devices {
		if d.Type == llama.DeviceTypeCPU {
			cpu = d
		}
	}
	params, err := lib.DefaultModelParams()
	if err != nil {
		t.Fatal(err)
	}
	params.TensorOverrides = []llama.TensorOverride{{Pattern: `^blk\.(0|1)\.ffn_(up|down|gate)`, Device: cpu}, {Pattern: `output`, Device: cpu}}
	m, err := lib.LoadModel(modelPath, params)
	if err != nil {
		t.Fatal(err)
	}
	if toks, err := m.Tokenize("hello world", false, false); err != nil || len(toks) == 0 {
		t.Fatal(toks, err)
	}
	m.Free()
	params.TensorOverrides = []llama.TensorOverride{{Pattern: `blk\.(`, Device: cpu}}
	if _, err := lib.LoadModel(modelPath, params); !errors.Is(err, llama.ErrModelLoad) {
		t.Fatalf("malformed regex: %v", err)
	}
}
