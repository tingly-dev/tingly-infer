package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer"
)

func TestCatalog(t *testing.T) {
	path := filepath.Join(t.TempDir(), "models.json")
	read := func(body string) ([]infer.ModelConfig, error) {
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
		return readModels(path, infer.CPUOptions{GPULayers: -1, GPUDevice: "A,B", GPUSplit: "1,1"}, true)
	}
	digest := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	for _, body := range []string{"[]", "null", "[{}]", `[{"path":"x","bad":true}]`, `[{"path":"x","keep_alive":"-1s"}]`, `[{"path":"x"}] {}`,
		`[{"path":"x","adapters":[{"name":"tone","path":""}]}]`, `[{"path":"x","adapters":[{"name":"tone","path":"a","digest":"a"}]}]`,
		`[{"path":"x","adapters":[{"name":"tone","path":"a"}]}]`,
		`[{"path":"x","adapters":[{"name":"tone","path":"a","sha256":"` + digest + `"},{"name":"tone","path":"b","sha256":"` + digest + `"}]}]`} {
		if _, err := read(body); err == nil {
			t.Fatal(body)
		}
	}
	cfg, err := read(`[{"path":"x","gpu_layers":0,"keep_alive":"2m","adapters":[{"name":"tone","path":"a.gguf","sha256":"` + digest + `"}]},{"path":"y","gpu_device":"B","preload":true}]`)
	if err != nil || len(cfg) != 2 {
		t.Fatal(cfg, err)
	}
	if cfg[0].KeepAlive != 2*time.Minute || cfg[0].Options.GPUDevice != "" || !cfg[0].PinnedOnly || cfg[0].Path != filepath.Join(filepath.Dir(path), "x") || !cfg[1].Preload || cfg[1].Options.GPUSplit != "" || cfg[1].Options.GPUDevice != "B" {
		t.Fatal(cfg)
	}
	if len(cfg[0].Options.Adapters) != 1 || cfg[0].Options.Adapters[0].Name != "tone" || cfg[0].Options.Adapters[0].SHA256 != digest || cfg[0].Options.Adapters[0].Path != filepath.Join(filepath.Dir(path), "a.gguf") {
		t.Fatalf("adapters: %+v", cfg[0].Options.Adapters)
	}
}
