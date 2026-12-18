package eval

import (
	"runtime/debug"
	"testing"
)

func TestLlamaEngineVersion(t *testing.T) {
	cases := map[string]string{
		"lib/b13368/linux-amd64-cpu":            "b13368",
		"/opt/infer/lib/b13171/linux-amd64-cpu": "b13171",
		"/opt/llama/lib":                        "b13368",
		"":                                      "b13368",
	}
	for lib, want := range cases {
		if got := llamaEngineVersion(lib); got != want {
			t.Errorf("llamaEngineVersion(%q) = %q, want %q", lib, got, want)
		}
	}
}

func TestGoInferVersionFrom(t *testing.T) {
	bi := &debug.BuildInfo{Deps: []*debug.Module{
		{Path: "example.com/other", Version: "v1.0.0"},
		{Path: "github.com/townsendmerino/goinfer", Version: "v0.27.0"},
	}}
	if got := goInferVersionFrom(bi); got != "v0.27.0" {
		t.Errorf("release version = %q, want v0.27.0", got)
	}
	bi.Deps[1].Replace = &debug.Module{Path: "../goinfer"}
	if got := goInferVersionFrom(bi); got != "" {
		t.Errorf("local replace version = %q, want empty", got)
	}
	bi.Deps[1].Replace = &debug.Module{Path: "github.com/fork/goinfer", Version: "v0.28.0"}
	if got := goInferVersionFrom(bi); got != "v0.28.0" {
		t.Errorf("replaced module version = %q, want v0.28.0", got)
	}
	bi.Deps[1] = &debug.Module{Path: "github.com/townsendmerino/goinfer", Version: "(devel)"}
	if got := goInferVersionFrom(bi); got != "" {
		t.Errorf("devel version = %q, want empty", got)
	}
	if got := goInferVersionFrom(nil); got != "" {
		t.Errorf("nil build info = %q, want empty", got)
	}
}
