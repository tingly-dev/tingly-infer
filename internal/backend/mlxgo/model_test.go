package mlxgo

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgraph/oracle"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxplan"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxrt"
)

// The parity tests need the mlx-c library (MLX_LIB) and the model weights. The
// references are committed under script/mlxexport/refs; point MLX_GO_MODELS at
// an HF cache root holding
// models--mlx-community--<name>/snapshots/<sha>/model*.safetensors. Without
// both, they skip: no Python and no downloads happen here.

var (
	libOnce sync.Once
	lib     *mlxrt.Library
	libErr  error
)

func openLib(t *testing.T) *mlxrt.Library {
	t.Helper()
	path := os.Getenv("MLX_LIB")
	if path == "" {
		t.Skip("MLX_LIB is not set; skipping MLX graph parity")
	}
	libOnce.Do(func() { lib, libErr = mlxrt.Open(path) })
	if libErr != nil {
		t.Fatalf("open MLX library %s: %v", path, libErr)
	}
	return lib
}

// refDir is the committed references directory, relative to this package.
func refDir() string { return filepath.Join("..", "..", "..", "script", "mlxexport", "refs") }

// modelDir resolves a reference's HF repo id to a snapshot directory under the
// HF cache root. A reference records the revision it was captured from, so the
// matching snapshot is required rather than whichever one sorts first.
func modelDir(root, repo, revision string) (string, error) {
	base := filepath.Join(root, "models--"+strings.ReplaceAll(repo, "/", "--"), "snapshots")
	if revision != "" {
		d := filepath.Join(base, revision)
		if m, _ := filepath.Glob(filepath.Join(d, "model*.safetensors")); len(m) > 0 {
			return d, nil
		}
		return "", fmt.Errorf("no weights for revision %s under %s", revision, base)
	}
	entries, err := os.ReadDir(base)
	if err != nil {
		return "", err
	}
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		d := filepath.Join(base, e.Name())
		if _, err := os.Stat(filepath.Join(d, "config.json")); err != nil {
			continue
		}
		if m, _ := filepath.Glob(filepath.Join(d, "model*.safetensors")); len(m) > 0 {
			return d, nil
		}
	}
	return "", fmt.Errorf("no snapshot with weights under %s", base)
}

func TestParity(t *testing.T) {
	root := os.Getenv("MLX_GO_MODELS")
	if root == "" {
		t.Skip("MLX_GO_MODELS is not set; set it to the HF cache root holding the reference models")
	}
	files, err := filepath.Glob(filepath.Join(refDir(), "*.json"))
	if err != nil || len(files) == 0 {
		t.Fatalf("no references under %s: %v", refDir(), err)
	}
	sort.Strings(files)
	library := openLib(t)

	for _, file := range files {
		ref, err := oracle.Load(file)
		if err != nil {
			t.Fatalf("%s: %v", file, err)
		}
		name := ref.Model
		t.Run(name, func(t *testing.T) {
			dir, err := modelDir(root, ref.Model, ref.Revision)
			if err != nil {
				t.Skipf("model weights not found: %v", err)
			}
			m, err := Open(dir, Options{Library: library})
			if err != nil {
				t.Fatalf("open %s: %v", dir, err)
			}
			defer m.Close()
			rep, err := oracle.Run(m, ref, oracle.Options{})
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			t.Logf("\n%s", rep.String())
			if !rep.OK {
				t.Fatalf("parity failed for %s", name)
			}
		})
	}
}

// TestThroughput records prefill and decode speed on the host running it. It
// makes no performance claim; run it manually with -v to see the numbers.
func TestThroughput(t *testing.T) {
	root := os.Getenv("MLX_GO_MODELS")
	if root == "" {
		t.Skip("MLX_GO_MODELS is not set")
	}
	repo := os.Getenv("MLX_GO_THROUGHPUT_MODEL")
	if repo == "" {
		repo = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
	}
	dir, err := modelDir(root, repo, "")
	if err != nil {
		t.Skip(err)
	}
	library := openLib(t)
	m, err := Open(dir, Options{Library: library})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	ref, err := oracle.Load(filepath.Join(refDir(), strings.ReplaceAll(repo, "/", "--")+".json"))
	if err != nil {
		t.Skipf("no reference for %s: %v", repo, err)
	}
	if len(ref.Greedy) == 0 {
		t.Skipf("%s reference has no decode steps", repo)
	}

	start := time.Now()
	if _, err := m.Prefill(ref.Prompt); err != nil {
		t.Fatal(err)
	}
	prefill := time.Since(start)
	const steps = 32
	tok := ref.Greedy[len(ref.Greedy)-1]
	start = time.Now()
	for i := 0; i < steps; i++ {
		if _, err := m.Step(tok); err != nil {
			t.Fatal(err)
		}
	}
	decode := time.Since(start)
	t.Logf("%s: prefill %d tokens in %v (%.1f tok/s), decode %d steps in %v (%.1f tok/s)",
		ref.Model, len(ref.Prompt), prefill, float64(len(ref.Prompt))/prefill.Seconds(),
		steps, decode, float64(steps)/decode.Seconds())
}

func TestCausalMask(t *testing.T) {
	// No MLX needed: the mask is plain Go before it becomes an array.
	cases := []struct{ L, offset int }{
		{1, 0},
		{3, 0},
		{2, 3},
	}
	for _, c := range cases {
		data := causalMask(c.L, c.offset)
		S := c.offset + c.L
		if len(data) != c.L*S {
			t.Fatalf("L=%d offset=%d: %d values", c.L, c.offset, len(data))
		}
		for i := 0; i < c.L; i++ {
			for j := 0; j < S; j++ {
				got := data[i*S+j]
				want := j <= c.offset+i
				if got != want {
					t.Fatalf("L=%d offset=%d: keep(%d,%d)=%v, want %v", c.L, c.offset, i, j, got, want)
				}
			}
		}
	}
}

func TestCheckPlan(t *testing.T) {
	ok := func(f mlxplan.Family) *mlxplan.Plan {
		return &mlxplan.Plan{
			Format:       mlxplan.Format,
			Architecture: mlxplan.Architecture{Family: f},
			Dims:         mlxplan.Dims{Layers: 1, HeadDim: 64},
			Norm:         mlxplan.Norm{Type: "rmsnorm"},
			Attention:    mlxplan.Attention{Scale: 0.125, PartialRotaryFactor: 1, Rope: mlxplan.Rope{Theta: 10000}},
			MLP:          mlxplan.MLP{Act: "silu", Gated: true},
			Layers:       []mlxplan.Layer{{Index: 0, Attention: "full", MLP: "dense"}},
		}
	}
	for _, f := range []mlxplan.Family{mlxplan.Qwen2, mlxplan.Llama, mlxplan.Qwen3} {
		if err := checkPlan(ok(f)); err != nil {
			t.Errorf("%s: %v", f, err)
		}
	}
	for _, f := range []mlxplan.Family{mlxplan.Mistral, mlxplan.Gemma3, mlxplan.Qwen3MoE} {
		if err := checkPlan(ok(f)); err == nil {
			t.Errorf("%s was accepted", f)
		}
	}
	p := ok(mlxplan.Qwen2)
	p.MLP.MoE = &mlxplan.MoE{Experts: 4}
	if err := checkPlan(p); err == nil {
		t.Error("moe mlp was accepted")
	}
	p = ok(mlxplan.Llama)
	p.Layers[0].MLP = "moe"
	if err := checkPlan(p); err == nil {
		t.Error("moe layer was accepted")
	}
	p = ok(mlxplan.Llama)
	p.Norm.Type = "rmsnorm_offset"
	if err := checkPlan(p); err == nil {
		t.Error("gemma3 norm type was accepted")
	}
	p = ok(mlxplan.Llama)
	p.Attention.SlidingWindow = 512
	if err := checkPlan(p); err == nil {
		t.Error("sliding window was accepted")
	}
	p = ok(mlxplan.Llama)
	p.Layers[0].Attention = "sliding"
	if err := checkPlan(p); err == nil {
		t.Error("sliding layer was accepted")
	}
}

func TestRopeFor(t *testing.T) {
	base := &mlxplan.Plan{Dims: mlxplan.Dims{HeadDim: 64}, Attention: mlxplan.Attention{PartialRotaryFactor: 1, Rope: mlxplan.Rope{Theta: 10000}}}
	r, err := ropeFor(base)
	if err != nil || r.dims != 64 || r.base != 10000 || r.scale != 1 {
		t.Fatalf("plain rope: %+v, %v", r, err)
	}
	linear := *base
	linear.Attention.Rope.Scaling = &mlxplan.RopeScaling{Type: "linear", Factor: 2}
	r, err = ropeFor(&linear)
	if err != nil || math.Abs(float64(r.scale)-0.5) > 1e-6 {
		t.Fatalf("linear rope: %+v, %v", r, err)
	}
	yarn := *base
	yarn.Attention.Rope.Scaling = &mlxplan.RopeScaling{Type: "yarn", Factor: 4}
	if _, err := ropeFor(&yarn); err == nil {
		t.Fatal("yarn scaling was accepted")
	}
	partial := *base
	partial.Attention.PartialRotaryFactor = 0.5
	if _, err := ropeFor(&partial); err == nil {
		t.Fatal("partial rotary was accepted")
	}
}

func TestQuantFor(t *testing.T) {
	p := &mlxplan.Plan{Quantization: mlxplan.Quantization{
		Enabled: true, Bits: 4, GroupSize: 64, Mode: "affine",
		Embedding: &mlxplan.QuantSpec{Quantized: false},
		Overrides: map[string]mlxplan.QuantSpec{"model.layers.0.mlp.down_proj": {Quantized: true, Bits: 8, GroupSize: 32, Mode: "affine"}},
	}}
	if s := quantFor(p, "model.layers.1.mlp.up_proj"); !s.Quantized || s.Bits != 4 {
		t.Errorf("default: %+v", s)
	}
	if s := quantFor(p, "model.embed_tokens"); s.Quantized {
		t.Errorf("embedding override: %+v", s)
	}
	if s := quantFor(p, "model.layers.0.mlp.down_proj"); !s.Quantized || s.Bits != 8 || s.GroupSize != 32 {
		t.Errorf("path override: %+v", s)
	}
}
