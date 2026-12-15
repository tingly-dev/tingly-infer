package main

import (
	"flag"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/tingly-dev/tingly-infer"
)

// FuzzReadConfig parses arbitrary InferenceService YAML through the same
// path as startup and hot reload: decode, per-model validation, flag
// defaults and model resolution. Malformed files must return an error.
func FuzzReadConfig(f *testing.F) {
	f.Add([]byte(service))
	for _, name := range []string{"local.yaml", "multi-gpu.yaml", "replicas.yaml"} {
		if b, err := os.ReadFile(filepath.Join("..", "..", "config", name)); err == nil {
			f.Add(b)
		}
	}
	f.Add([]byte("apiVersion: infer.tingly.dev/v1alpha1\nkind: InferenceService\nmetadata: {name: x}\nspec:\n  models: [{id: a, path: a.gguf, replicas: {count: 16}}]\n"))
	f.Add([]byte("a: &a [*a, *a]\n"))
	f.Add([]byte("---\n---\n"))
	dir := f.TempDir()
	path := filepath.Join(dir, "service.yaml")
	f.Fuzz(func(t *testing.T, body []byte) {
		if err := os.WriteFile(path, body, 0o600); err != nil {
			t.Fatal(err)
		}
		fs := flag.NewFlagSet("fuzz", flag.ContinueOnError)
		fs.SetOutput(io.Discard)
		var opts infer.CPUOptions
		defineServiceFlags(fs, &opts)
		entries, err := readConfig(path, fs)
		if err != nil {
			return
		}
		if len(entries) == 0 {
			t.Fatal("accepted a config without models")
		}
		for _, e := range entries {
			if len(e.Replicas) > infer.MaxReplicas {
				t.Fatalf("accepted %d replicas", len(e.Replicas))
			}
		}
		configs, err := resolveModels(path, entries, opts, false)
		if err == nil && len(configs) != len(entries) {
			t.Fatal("resolved a different number of models")
		}
	})
}
