package limitread_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/limitread"
)

// TestPublicSurface uses only the exported API, as an external consumer would.
func TestPublicSurface(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	b, err := limitread.File(path, 5)
	if err != nil || string(b) != "hello" {
		t.Fatalf("File = %q, %v", b, err)
	}
	if _, err := limitread.File(path, 4); err == nil || !strings.Contains(err.Error(), "larger than 4 bytes") {
		t.Fatalf("want a size error, got %v", err)
	}
}
