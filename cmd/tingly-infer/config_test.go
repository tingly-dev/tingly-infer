package main

import (
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer"
)

const service = `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: local
  labels: {env: test}
spec:
  server: {port: 18200, timeout: 2m}
  runtime: {library: ./lib, gpuLayers: -1, batch: false}
  resources: {maxLoaded: 1}
  models:
    - id: large
      path: large.gguf
      lifecycle: {keepAlive: 3m, preload: true}
      placement:
        devices: [CUDA0, CUDA1]
        split: [3, 2]
    - id: small
      path: small.gguf
      placement: {layers: 0}
`

func configFlags() *flag.FlagSet {
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	fs.Int("port", 0, "")
	fs.Duration("timeout", 0, "")
	fs.String("lib", "", "")
	fs.Int("gpu-layers", 0, "")
	fs.Bool("batch", true, "")
	fs.Int("max-loaded", 0, "")
	return fs
}

func TestConfig(t *testing.T) {
	fs := configFlags()
	if err := fs.Parse([]string{"-port", "18100", "-max-loaded", "0"}); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(service), 0600); err != nil {
		t.Fatal(err)
	}
	entries, err := readConfig(path, fs)
	if err != nil {
		t.Fatal(err)
	}
	for k, want := range map[string]string{"port": "18100", "max-loaded": "0", "lib": filepath.Join(dir, "lib"), "gpu-layers": "-1", "timeout": "2m0s", "batch": "false"} {
		if got := fs.Lookup(k).Value.String(); got != want {
			t.Errorf("%s = %s, want %s", k, got, want)
		}
	}
	configs, err := resolveModels(path, entries, infer.CPUOptions{GPULayers: -1}, true)
	if err != nil || len(configs) != 2 {
		t.Fatal(configs, err)
	}
	big, small := configs[0], configs[1]
	if big.ID != "large" || big.Path != filepath.Join(dir, "large.gguf") || !big.Preload || big.KeepAlive != 3*time.Minute || big.Options.GPUDevice != "CUDA0,CUDA1" || big.Options.GPUSplit != "3,2" || !big.PinnedOnly || small.Options.GPULayers != 0 {
		t.Fatal(configs)
	}
}

func TestInvalidConfig(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	for _, pair := range [][2]string{
		{"v1alpha1", "v2"}, {"InferenceService", "Pod"}, {"name: local", "name: ''"}, {"port: 18200", "port: 90000"}, {"timeout: 2m", "timeout: later"},
		{"batch: false", "batch: false, batch: true"}, {"preload: true", "preLoad: true"}, {"keepAlive: 3m", "keepAlive: -1s"}, {"preload: true", "persistent: true"},
		{"CUDA1", "CUDA0"}, {"[3, 2]", "[1]"}, {"[3, 2]", "[0, 1]"}, {"[3, 2]", "[.nan, 2]"}, {"layers: 0}", "layers: 0}\n---\n{}"},
	} {
		body := strings.Replace(service, pair[0], pair[1], 1)
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := readConfig(path, configFlags()); err == nil {
			t.Errorf("accepted %v", pair)
		}
	}
}

func TestServiceExamples(t *testing.T) {
	for _, file := range []string{"local.yaml", "multi-gpu.yaml"} {
		fs := configFlags()
		fs.Int("context", 0, "")
		fs.Bool("observe", false, "")
		fs.Uint64("vram-mib", 0, "")
		fs.Uint64("vram-context-mib", 0, "")
		if _, err := readConfig(filepath.Join("..", "..", "config", file), fs); err != nil {
			t.Fatal(err)
		}
	}
}
