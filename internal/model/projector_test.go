package model

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestResolveProjectorRejectsInvalid(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.gguf")
	if err := os.WriteFile(bad, []byte("not a GGUF projector"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveProjector(bad); err == nil || !strings.Contains(err.Error(), "invalid projector GGUF") {
		t.Fatalf("got %v", err)
	}
	if _, err := ResolveProjector(filepath.Join(dir, "missing.gguf")); err == nil {
		t.Fatal("missing file accepted")
	}
	if err := os.WriteFile(filepath.Join(dir, "empty.gguf"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveProjector(filepath.Join(dir, "empty.gguf")); err == nil || !strings.Contains(err.Error(), "nonempty") {
		t.Fatalf("got %v", err)
	}
}
