package ggml_test

import (
	"testing"

	"github.com/tingly-dev/tingly-infer/ggml"
)

// TestPublicSurface uses only the exported API, as an external consumer would.
func TestPublicSurface(t *testing.T) {
	if got := ggml.FileName(); got == "" {
		t.Fatal("FileName is empty")
	}
	ggml.ResetForTest()
	dir := t.TempDir()
	called := false
	if err := ggml.Guard("test-engine", dir, func() error {
		called = true
		return nil
	}); err != nil {
		t.Fatalf("Guard: %v", err)
	}
	if !called {
		t.Fatal("Guard did not run the loader")
	}
	// The same engine directory may retry.
	if err := ggml.Guard("test-engine", dir, func() error { return nil }); err != nil {
		t.Fatalf("Guard retry: %v", err)
	}
}
