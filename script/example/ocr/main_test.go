package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/catalog"
)

func TestMediaType(t *testing.T) {
	for _, tc := range []struct {
		path, want string
		ok         bool
	}{
		{"receipt.png", "image/png", true},
		{"photo.JPG", "image/jpeg", true},
		{"scan.jpeg", "image/jpeg", true},
		{"anim.gif", "image/gif", true},
		{"page.webp", "", false},
		{"noext", "", false},
	} {
		got, err := mediaType(tc.path)
		if tc.ok {
			if err != nil || got != tc.want {
				t.Errorf("mediaType(%q) = %q, %v; want %q", tc.path, got, err, tc.want)
			}
			continue
		}
		if err == nil {
			t.Errorf("mediaType(%q) = %q; want an error", tc.path, got)
		}
	}
}

// TestForeignPin covers the fetch guard: a destination holding another pinned
// catalog model must not be overwritten, while a partial or corrupt file that
// matches no pin can still be replaced.
func TestForeignPin(t *testing.T) {
	dir := t.TempDir()
	oldPath := filepath.Join(dir, "old.gguf")
	content := []byte("old model bytes")
	if err := os.WriteFile(oldPath, content, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(content)
	oldSHA := hex.EncodeToString(sum[:])
	rev := strings.Repeat("a", 40)
	newSHA := strings.Repeat("b", 64)

	doc := fmt.Sprintf(`
version: 1
default: new
models:
  - name: old
    title: Old
    description: d
    license: MIT
    hardware: cpu
    min_ram_gib: 1
    recommended_ram_gib: 2
    files:
      - role: weights
        repo: org/old
        revision: %s
        path: old.gguf
        size: %d
        sha256: %s
        dest: model.gguf
  - name: new
    title: New
    description: d
    license: MIT
    hardware: cpu
    min_ram_gib: 1
    recommended_ram_gib: 2
    files:
      - role: weights
        repo: org/new
        revision: %s
        path: new.gguf
        size: 10
        sha256: %s
        dest: model.gguf
`, rev, len(content), oldSHA, rev, newSHA)
	cat, err := catalog.Parse([]byte(doc))
	if err != nil {
		t.Fatal(err)
	}

	target := catalog.File{Size: 10, SHA256: newSHA}
	if owner, ok := foreignPin(cat, "new", oldPath, target); !ok || owner != "old" {
		t.Fatalf("foreignPin = %q, %v; want old, true", owner, ok)
	}
	// The same bytes are not foreign: the destination already satisfies the
	// requested pin, so replacing it would be a no-op.
	if owner, ok := foreignPin(cat, "new", oldPath, catalog.File{Size: int64(len(content)), SHA256: oldSHA}); ok {
		t.Fatalf("foreignPin matched identical pin as %q", owner)
	}
	// A partial file matches no pin and stays replaceable.
	partial := filepath.Join(dir, "partial.gguf")
	if err := os.WriteFile(partial, content[:4], 0o644); err != nil {
		t.Fatal(err)
	}
	if owner, ok := foreignPin(cat, "new", partial, target); ok {
		t.Fatalf("foreignPin matched partial file as %q", owner)
	}
}
