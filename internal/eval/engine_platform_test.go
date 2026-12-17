package eval

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestLlamaLibraryPlatformNameAndAvailability(t *testing.T) {
	cases := []struct {
		goos string
		name string
	}{
		{"linux", "libllama.so"},
		{"darwin", "libllama.dylib"},
		{"windows", "llama.dll"},
	}
	for _, tc := range cases {
		if got := llamaLibraryName(tc.goos); got != tc.name {
			t.Errorf("llamaLibraryName(%q) = %q, want %q", tc.goos, got, tc.name)
		}
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, tc.name), []byte("lib"), 0o644); err != nil {
			t.Fatal(err)
		}
		if !libraryDirContains(dir, tc.goos) {
			t.Errorf("libraryDirContains(%s, %q) = false, want true", tc.name, tc.goos)
		}
		// A library file for another platform must not count as usable.
		other := "linux"
		if tc.goos == "linux" {
			other = "windows"
		}
		if libraryDirContains(dir, other) {
			t.Errorf("libraryDirContains(%s) accepted %s library", tc.goos, other)
		}
	}

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, llamaLibraryName(runtime.GOOS)), []byte("lib"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !libraryDirAvailable(dir) {
		t.Fatalf("libraryDirAvailable rejected a directory holding %s on %s", llamaLibraryName(runtime.GOOS), runtime.GOOS)
	}
}
