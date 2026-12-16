package limitread

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFileReadsWithinLimit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f")
	if err := os.WriteFile(path, []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	b, err := File(path, 5)
	if err != nil || string(b) != "hello" {
		t.Fatalf("File = %q, %v", b, err)
	}
}

func TestFileRejectsOverLimit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f")
	if err := os.WriteFile(path, []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := File(path, 4); err == nil || !strings.Contains(err.Error(), "larger than 4 bytes") {
		t.Fatalf("want a size error, got %v", err)
	}
}

func TestFileMissing(t *testing.T) {
	if _, err := File(filepath.Join(t.TempDir(), "absent"), 8); !os.IsNotExist(err) {
		t.Fatalf("want a not-exist error, got %v", err)
	}
}

func TestFileExtremeLimits(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f")
	if err := os.WriteFile(path, []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	if b, err := File(path, math.MaxInt64); err != nil || string(b) != "hello" {
		t.Fatalf("MaxInt64 limit = %q, %v", b, err)
	}
	if _, err := File(path, -1); err == nil || !strings.Contains(err.Error(), "invalid read limit") {
		t.Fatalf("want an invalid limit error, got %v", err)
	}
}
