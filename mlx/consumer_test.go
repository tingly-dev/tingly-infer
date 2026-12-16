package mlx_test

import (
	"path/filepath"
	"testing"

	"github.com/tingly-dev/tingly-infer/mlx"
)

// TestPublicSurface uses only the exported API, as an external consumer would.
// It needs no MLX library: Open on a missing path is the only native entry
// point and must fail cleanly.
func TestPublicSurface(t *testing.T) {
	if mlx.MLXVersion == "" || mlx.MlxCCommit == "" {
		t.Fatal("build identity constants are empty")
	}
	if got := mlx.LibraryFile(); got == "" {
		t.Fatal("LibraryFile is empty")
	}
	if got := (mlx.Dims{2, 3}).Vol(); got != 6 {
		t.Fatalf("Dims{2,3}.Vol() = %d, want 6", got)
	}
	if got := mlx.Float16.String(); got != "float16" {
		t.Fatalf("Float16.String() = %q, want float16", got)
	}
	if got := mlx.GPU.String(); got != "gpu" {
		t.Fatalf("GPU.String() = %q, want gpu", got)
	}
	if _, err := mlx.Open(filepath.Join(t.TempDir(), "absent")); err == nil {
		t.Fatal("Open of a missing library succeeded")
	}
}
