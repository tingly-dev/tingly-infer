package llamacpp

import (
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// TestOwnDeviceEnumerationLive checks the public device surface through the
// production initializer. A CPU-only build must expose the CPU device, and a
// GPU offload request must fail with the clear "CPU only" message instead of
// letting llama.cpp fall back silently.
func TestOwnDeviceEnumerationLive(t *testing.T) {
	libPath := testassets.Getenv("YZMA_LIB")
	if libPath == "" {
		testassets.Skip(t, "set YZMA_LIB to run")
	}
	lib, err := OpenLibrary(libPath)
	if err != nil {
		t.Fatal(err)
	}
	devices, err := lib.Devices()
	if err != nil {
		t.Fatal(err)
	}
	if len(devices) == 0 {
		t.Fatal("no devices enumerated")
	}
	var cpu, gpus int
	for _, d := range devices {
		t.Logf("device %d: %s (%s, %s) free=%d total=%d", d.Index, d.Name, d.Backend, d.Type, d.FreeBytes, d.TotalBytes)
		if d.Type == llamabind.DeviceTypeCPU {
			cpu++
			if d.TotalBytes == 0 {
				t.Errorf("CPU device reports total=0")
			}
		}
		if (d.Type == llamabind.DeviceTypeGPU || d.Type == llamabind.DeviceTypeIGPU) && d.Backend != "RPC" {
			gpus++
		}
	}
	if cpu == 0 {
		t.Fatalf("no CPU device in %+v", devices)
	}
	if gpus != 0 {
		t.Skip("GPU present; the CPU-only rejection path does not apply")
	}
	if _, err := ownOffloadDevices(lib, ""); err == nil || !strings.Contains(err.Error(), "CPU only") {
		t.Fatalf("automatic GPU device: %v", err)
	}
	// The production loader must reject before touching the model file.
	_, err = loadOwn("/nonexistent.gguf", model.Spec{}, backend.Config{Library: libPath, OffloadLayers: -1, Context: 64})
	if err == nil || !strings.Contains(err.Error(), "CPU only") {
		t.Fatalf("loadOwn GPU offload: %v", err)
	}
}

// TestOwnBindingBuiltinTemplateLive drives the production own adapter with a
// checkpoint whose adapter selected a llama.cpp built-in renderer. The pinned
// Qwen checkpoint embeds Jinja, so the explicit override makes the resolved
// Spec take the same path a GGUF declaring "chatml" would.
func TestOwnBindingBuiltinTemplateLive(t *testing.T) {
	path, lib := testassets.Getenv("TINGLY_QWEN"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_QWEN and YZMA_LIB")
	}
	spec, err := model.ResolveWith(path, false, nil, tpl.Options{LlamaBuiltin: "chatml"})
	if err != nil {
		t.Fatal(err)
	}
	if spec.Program == nil || spec.Program.Renderer != "llama" || spec.Program.Builtin != "chatml" {
		t.Fatalf("adapter selection: renderer=%q program=%+v", spec.Renderer, spec.Program)
	}
	// Production resolves with lazy tokenizers and attaches the Go tokenizer
	// before loading the backend; this test calls loadOwn directly.
	if err := model.AttachTokens(path, &spec); err != nil {
		t.Fatal(err)
	}
	engine, err := loadOwn(path, spec, backend.Config{Library: lib, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	if engine.Chat.NativeRender == nil {
		t.Fatal("own engine has no native renderer for a declared built-in template")
	}
	rendered, err := engine.Chat.NativeRender([]tpl.Message{{Role: "user", Content: "Hi"}})
	if err != nil {
		t.Fatal(err)
	}
	if want := "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"; rendered != want {
		t.Fatalf("rendered %q, want %q", rendered, want)
	}
	result, err := engine.Chat.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "The capital of France is"}}, contracts.ChatOptions{MaxTokens: 1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if result.CompletionTokens != 1 || result.Text == "" {
		t.Fatalf("generation through the built-in renderer: %+v", result)
	}
}

// TestOwnKVPlacementLive checks the context parameters a device-resident
// model asks for: KQV (and the KV cache) offloaded by default, kept on the
// host with KVOnHost, and both off for a CPU load.
func TestOwnKVPlacementLive(t *testing.T) {
	libPath := testassets.Getenv("YZMA_LIB")
	if libPath == "" {
		testassets.Skip(t, "set YZMA_LIB")
	}
	lib, err := OpenLibrary(libPath)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		offload, kvHost, kqv, op bool
	}{{true, false, true, true}, {true, true, false, true}, {false, false, false, false}} {
		m := &ownModel{lib: lib, window: 512, offload: tc.offload, kvHost: tc.kvHost}
		p, err := m.contextParams(1, 64)
		if err != nil {
			t.Fatal(err)
		}
		if p.OffloadKQV != tc.kqv || p.OpOffload != tc.op {
			t.Errorf("%+v: offload_kqv=%v op_offload=%v", tc, p.OffloadKQV, p.OpOffload)
		}
	}
}
