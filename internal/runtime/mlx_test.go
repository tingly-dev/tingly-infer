package runtime

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model/mlxfixture"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

func mlxFixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := mlxfixture.Write(dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

func withMLXPlatform(t *testing.T, ok bool) {
	t.Helper()
	prev := mlxPlatform
	mlxPlatform = func() bool { return ok }
	t.Cleanup(func() { mlxPlatform = prev })
}

func TestMLXRejectedOffAppleSilicon(t *testing.T) {
	withMLXPlatform(t, false)
	dir := mlxFixture(t)
	cfg := ModelConfig{ID: "mlx", Path: dir, Options: CPUOptions{Backend: BackendMLX, Library: dir}}
	if _, err := ValidateModel(cfg); !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "darwin/arm64") {
		t.Fatalf("validate: %v", err)
	}
	if _, err := NewManager([]ModelConfig{cfg}, 1); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("manager: %v", err)
	}
	if _, err := Open(dir, cfg.Options); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("open: %v", err)
	}
}

func TestMLXOptionValidation(t *testing.T) {
	withMLXPlatform(t, true)
	dir := mlxFixture(t)
	base := CPUOptions{Backend: BackendMLX, Library: dir, MLXDevice: "cpu"}
	spec, err := ValidateModel(ModelConfig{Path: dir, Options: base})
	if err != nil {
		t.Fatal(err)
	}
	if spec.MLX == nil || !strings.HasPrefix(spec.ID, "mlx-") {
		t.Fatalf("spec %+v", spec.Info)
	}
	cases := []struct {
		name string
		edit func(*CPUOptions)
		cfg  func(*ModelConfig)
		want string
	}{
		{name: "library", edit: func(o *CPUOptions) { o.Library = "" }, want: "needs Library"},
		{name: "device", edit: func(o *CPUOptions) { o.MLXDevice = "cuda" }, want: "gpu or cpu"},
		{name: "parallel", edit: func(o *CPUOptions) { o.Parallel = 2 }, want: "parallel=1"},
		{name: "sessions", edit: func(o *CPUOptions) { o.Sessions = 1 }, want: "sessions=0"},
		{name: "prefix", edit: func(o *CPUOptions) { o.PrefixSlots = 1 }, want: "prefix"},
		{name: "kv", edit: func(o *CPUOptions) { o.KVType = "q8_0" }, want: "llama backend"},
		{name: "mmproj", edit: func(o *CPUOptions) { o.MMProj = filepath.Join(dir, "x.gguf") }, want: "projector"},
		{name: "lora", edit: func(o *CPUOptions) {
			o.Adapters = []backend.LoRA{{Name: "a", Path: "/a", SHA256: strings.Repeat("0", 64)}}
		}, want: "LoRA"},
		{name: "offload layers", edit: func(o *CPUOptions) { o.OffloadLayers = -1 }, want: "llama backend"},
		{name: "isolation", edit: func(o *CPUOptions) { o.Isolation = &Isolation{} }, want: ""},
		{name: "pinned", cfg: func(c *ModelConfig) { c.PinnedOnly = true }, want: "pinned"},
		{name: "gguf path", cfg: func(c *ModelConfig) { c.Path = filepath.Join(dir, "config.json") }, want: "directory"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := ModelConfig{Path: dir, Options: base}
			if tc.edit != nil {
				tc.edit(&cfg.Options)
			}
			if tc.cfg != nil {
				tc.cfg(&cfg)
			}
			_, err := ValidateModel(cfg)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want %q", err, tc.want)
			}
		})
	}
	// An MLX device on another backend is a configuration error, not ignored.
	if _, err := (CPUOptions{MLXDevice: "gpu"}).resolve(spec); err == nil {
		t.Fatal("MLX device accepted on the cpu backend")
	}
}

// mlxLibrary returns MLX_LIB for the real-runtime tests: a CPU mlx-c build
// on Linux (see .design/mlx.md) or the setup-installed runtime on a Mac.
func mlxLibrary(t *testing.T) string {
	t.Helper()
	lib := testassets.Getenv("MLX_LIB")
	if lib == "" {
		testassets.Skip(t, "set MLX_LIB to an mlx-c library to run the MLX backend end to end")
	}
	withMLXPlatform(t, true)
	return lib
}

func mlxDevice() string {
	if d := os.Getenv("MLX_DEVICE"); d != "" {
		return d
	}
	return "cpu"
}

// TestMLXManagerFixture loads the synthetic one-layer graph through the
// Manager and streams a short completion. The weights are random, so only
// the plumbing is checked: load, admission, streaming, usage and unload.
func TestMLXManagerFixture(t *testing.T) {
	lib := mlxLibrary(t)
	dir := mlxFixture(t)
	m, err := NewManager([]ModelConfig{{ID: "tiny-mlx", Path: dir, Options: CPUOptions{Backend: BackendMLX, Library: lib, MLXDevice: mlxDevice()}}}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var streamed strings.Builder
	res, err := m.Chat(context.Background(), "tiny-mlx", []contracts.Message{{Role: "user", Content: "hello"}},
		contracts.ChatOptions{MaxTokens: 6}, func(s string) error { streamed.WriteString(s); return nil })
	if err != nil {
		t.Fatal(err)
	}
	if res.PromptTokens == 0 || res.CompletionTokens == 0 || res.Text != streamed.String() {
		t.Fatalf("result %+v streamed %q", res, streamed.String())
	}
	st := m.Status()["tiny-mlx"]
	if st.Runtime == nil || st.Runtime.Backend != "mlx" || st.Runtime.Parallel != 1 {
		t.Fatalf("status %+v", st.Runtime)
	}
	if err := m.Unload("tiny-mlx"); err != nil {
		t.Fatal(err)
	}
}

// TestMLXManagerRealModel is the smallest real-weight smoke: SmolLM2-135M
// (8-bit) from the shared HF cache, one greedy chat of a few tokens. On the
// Linux CPU build this takes tens of seconds; on a Mac set MLX_DEVICE=gpu.
func TestMLXManagerRealModel(t *testing.T) {
	lib := mlxLibrary(t)
	root := testassets.Getenv("MLX_GO_MODELS")
	if root == "" {
		testassets.Skip(t, "set MLX_GO_MODELS to a Hugging Face hub cache holding mlx-community/SmolLM2-135M-Instruct-8bit")
	}
	dir := filepath.Join(root, "models--mlx-community--SmolLM2-135M-Instruct-8bit", "snapshots", "0f0d9b8218915bc34d401e1a340b8c049d300d5e")
	if _, err := os.Stat(dir); err != nil {
		t.Skip(err)
	}
	m, err := NewManager([]ModelConfig{{ID: "smol", Path: dir, Options: CPUOptions{Backend: BackendMLX, Library: lib, MLXDevice: mlxDevice(), Context: 512}}}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	res, err := m.Chat(context.Background(), "smol", []contracts.Message{{Role: "user", Content: "What is the capital of France?"}},
		contracts.ChatOptions{MaxTokens: 8}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("prompt %d tokens, %d completion tokens, finish %s: %q", res.PromptTokens, res.CompletionTokens, res.FinishReason, res.Text)
	if res.CompletionTokens == 0 || !strings.Contains(res.Text, "Paris") {
		t.Fatalf("unexpected reply %+v", res)
	}
}
