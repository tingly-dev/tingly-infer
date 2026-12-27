package engineversion

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLlama(t *testing.T) {
	const pin = "b13368"
	root := t.TempDir()
	libDir := filepath.Join(root, "lib", "b13171", "linux-amd64-cpu")
	if err := os.MkdirAll(libDir, 0o755); err != nil {
		t.Fatal(err)
	}
	soPath := filepath.Join(libDir, "libllama.so")
	if err := os.WriteFile(soPath, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	cases := map[string]string{
		"lib/b13368/linux-amd64-cpu":            "b13368",
		"/opt/infer/lib/b13171/linux-amd64-cpu": "b13171",
		"/home/alice/v2/checkout/lib":           pin,
		"/opt/llama/lib":                        pin,
		soPath:                                  "b13171",
		"":                                      pin,
	}
	for lib, want := range cases {
		if got := Llama(lib, pin); got != want {
			t.Errorf("Llama(%q, %q) = %q, want %q", lib, pin, got, want)
		}
	}
}
