package oracle_test

import (
	"path/filepath"
	"testing"

	"github.com/tingly-dev/tingly-infer/mlx/graph/oracle"
)

// TestPublicSurface uses only the exported API, as an external consumer would.
func TestPublicSurface(t *testing.T) {
	if oracle.Format != 1 {
		t.Fatalf("Format = %d, want 1", oracle.Format)
	}
	if oracle.DefaultTolerance <= 0 {
		t.Fatalf("DefaultTolerance = %v, want a positive tolerance", oracle.DefaultTolerance)
	}
	var _ oracle.Step // the comparison hook is a public interface
	if _, err := oracle.Load(filepath.Join(t.TempDir(), "absent.json")); err == nil {
		t.Fatal("Load of a missing reference succeeded")
	}
}
