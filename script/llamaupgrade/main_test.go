package main

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestPinLibDefaultSkipsInvalidBackups(t *testing.T) {
	t.Chdir(t.TempDir())
	t.Setenv("YZMA_LIB", "")
	base := filepath.Join("lib", pinVersion)
	target := runtime.GOOS + "-" + runtime.GOARCH
	invalid := target + "-cpu.invalid-20200101T000000Z"
	for _, name := range []string{invalid, target + "-cuda"} {
		if err := os.MkdirAll(filepath.Join(base, name), 0755); err != nil {
			t.Fatal(err)
		}
	}
	want := filepath.Join(base, target+"-cuda")
	if got := pinLibDefault(); got != want {
		t.Fatalf("pinLibDefault = %q, want %q", got, want)
	}
}
