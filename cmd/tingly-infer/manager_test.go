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
	for _, body := range []string{"[]", "null", "[{}]", `[{"path":"x","bad":true}]`, `[{"path":"x","keep_alive":"-1s"}]`, `[{"path":"x"}] {}`} {
		if _, err := read(body); err == nil {
			t.Fatal(body)
		}
	}
	cfg, err := read(`[{"path":"x","gpu_layers":0,"keep_alive":"2m"},{"path":"y","gpu_device":"B","preload":true}]`)
	if err != nil || len(cfg) != 2 {
		t.Fatal(cfg, err)
	}
	if cfg[0].KeepAlive != 2*time.Minute || cfg[0].Options.GPUDevice != "" || !cfg[0].PinnedOnly || cfg[0].Path != filepath.Join(filepath.Dir(path), "x") || !cfg[1].Preload || cfg[1].Options.GPUSplit != "" || cfg[1].Options.GPUDevice != "B" {
		t.Fatal(cfg)
	}
}
