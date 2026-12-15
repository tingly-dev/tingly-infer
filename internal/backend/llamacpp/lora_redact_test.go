package llamacpp

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
)

// A missing adapter records a failure that API callers and /healthz can read.
// It must name the cause without disclosing where the file was expected.
func TestInspectLoRAHidesPath(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "secret", "adapter.gguf")
	_, err := inspectLoRA(backend.LoRA{Name: "tone", Path: path, SHA256: strings.Repeat("0", 64)}, "llama", 2)
	if err == nil {
		t.Fatal("expected an open failure")
	}
	if strings.Contains(err.Error(), dir) || strings.Contains(err.Error(), "secret") {
		t.Fatalf("error discloses the adapter path: %v", err)
	}
	if !strings.Contains(err.Error(), "open") {
		t.Fatalf("error lost the operation: %v", err)
	}
}

func TestPathless(t *testing.T) {
	if got := pathless(nil); got != nil {
		t.Fatal(got)
	}
}
