package mlxgraph

import (
	"os"
	"path/filepath"
	"testing"
)

// FuzzManifest parses arbitrary manifest.json bytes through Load, the reader
// the runtime uses for a model's graph store. Malformed and hostile manifests
// must return an error, and an accepted manifest must respect the entry
// bounds. The f.Add seeds also run as ordinary tests.
func FuzzManifest(f *testing.F) {
	f.Add([]byte(`{"format":1,"models":{},"graphs":{}}`))
	f.Add([]byte(`{"format":1,"graphs":{"k":{"key":"k","format":1,"mlx":"0.32.5","device":"cpu","layers":[],"params":[],"files":[],"matches":[]}}}`))
	f.Add([]byte(`{"format":1,"graphs":{"k":null}}`))
	f.Add([]byte(`{"format":1,"graphs":{"k":{"key":"other"}}}`))
	f.Add([]byte(`{"format":1,"graphs":{"k":{"key":"k","params":[["p","float16",[1,2]]]}}}`))
	f.Add([]byte(`{"format":1,"graphs":{"k":{"key":"k","layers":[{"kv_heads":1,"k_dim":1,"v_dim":1}]}}}`))
	f.Add([]byte(`{"format":1,"models":{"m":{"key":"k"}},"graphs":{}}`))
	f.Add([]byte(`{`))
	dir := f.TempDir()
	path := filepath.Join(dir, "manifest.json")
	f.Fuzz(func(t *testing.T, body []byte) {
		if err := os.WriteFile(path, body, 0o600); err != nil {
			t.Fatal(err)
		}
		m, err := Load(dir)
		if err != nil {
			return
		}
		if len(m.Graphs) > maxGraphs || len(m.Models) > maxModels {
			t.Fatalf("accepted %d graphs and %d models", len(m.Graphs), len(m.Models))
		}
		for k, g := range m.Graphs {
			if g == nil || g.Key != k {
				t.Fatalf("accepted graph %q = %+v", k, g)
			}
			if len(g.Layers) > maxGraphLayers || len(g.Params) > maxGraphParams ||
				len(g.Files) > maxGraphFiles || len(g.Matches) > maxGraphMatches {
				t.Fatalf("accepted graph %q beyond the entry bounds", k)
			}
		}
	})
}
