package graph_test

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/tingly-dev/tingly-infer/mlx/graph"
)

// TestPublicLoad uses only the exported API, as an external consumer would.
func TestPublicLoad(t *testing.T) {
	dir := t.TempDir()
	manifest := `{"format":1,"graphs":{},"models":{}}`
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}
	m, err := graph.Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if m.Format != graph.Format {
		t.Fatalf("Format = %d, want %d", m.Format, graph.Format)
	}
	if m.Graphs == nil || m.Models == nil {
		t.Fatal("Load returned nil maps")
	}
	model := t.TempDir()
	if err := os.WriteFile(filepath.Join(model, "config.json"), []byte(`{"model_type":"qwen2"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Find(model, graph.Runtime{MLX: "0.32.5", Device: "cpu"}); !errors.Is(err, graph.ErrNoGraph) {
		t.Fatalf("Find on an empty store = %v, want ErrNoGraph", err)
	}
	if _, err := graph.Load(filepath.Join(dir, "missing")); err == nil {
		t.Fatal("Load of a missing store succeeded")
	}
	// The exported header type is usable without any unexported state.
	tensor := graph.Tensor{DType: "float32", Shape: []int{2, 3}}
	if tensor.DType != "float32" || len(tensor.Shape) != 2 {
		t.Fatalf("unexpected Tensor value: %+v", tensor)
	}
}
