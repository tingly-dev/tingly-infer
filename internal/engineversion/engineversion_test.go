package engineversion

import (
	"os"
	"path/filepath"
	"runtime/debug"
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

func TestFromBuildInfo(t *testing.T) {
	bi := &debug.BuildInfo{Deps: []*debug.Module{
		{Path: "example.com/other", Version: "v1.0.0"},
		{Path: "github.com/townsendmerino/goinfer", Version: "v0.27.0"},
	}}
	if got := FromBuildInfo(bi); got != "v0.27.0" {
		t.Errorf("release version = %q, want v0.27.0", got)
	}
	bi.Deps[1].Replace = &debug.Module{Path: "../goinfer"}
	if got := FromBuildInfo(bi); got != "" {
		t.Errorf("local replace version = %q, want empty", got)
	}
	bi.Deps[1].Replace = &debug.Module{Path: "github.com/fork/goinfer", Version: "v0.28.0"}
	if got := FromBuildInfo(bi); got != "v0.28.0" {
		t.Errorf("replaced module version = %q, want v0.28.0", got)
	}
	bi.Deps[1] = &debug.Module{Path: "github.com/townsendmerino/goinfer", Version: "(devel)"}
	if got := FromBuildInfo(bi); got != "" {
		t.Errorf("devel version = %q, want empty", got)
	}
	if got := FromBuildInfo(nil); got != "" {
		t.Errorf("nil build info = %q, want empty", got)
	}
}

func TestSDCPP(t *testing.T) {
	cases := map[string]string{
		"unknown bb5af6a":             "master-1247-bb5af6a",
		"master-1247-bb5af6a bb5af6a": "master-1247-bb5af6a",
		"1.0 abc123":                  "1.0-abc123",
		"1.0":                         "1.0",
		"unknown deadbee":             "deadbee",
		"unknown":                     "",
		"":                            "",
	}
	for raw, want := range cases {
		if got := SDCPP(raw); got != want {
			t.Errorf("SDCPP(%q) = %q, want %q", raw, got, want)
		}
	}
}
