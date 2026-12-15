package mlxgraph

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writeSafetensors writes a header-only safetensors file (no tensor data is
// needed: only headers are read).
func writeSafetensors(t *testing.T, path string, hdr map[string]any) {
	t.Helper()
	b, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(b)))
	if err := os.WriteFile(path, append(out, b...), 0o644); err != nil {
		t.Fatal(err)
	}
}

func writeJSON(t *testing.T, path string, v any) {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// fixture builds a store with one graph and a model directory that matches it.
func fixture(t *testing.T) (store, model string) {
	t.Helper()
	store, model = t.TempDir(), t.TempDir()
	graph := []byte("not a real graph")
	if err := os.MkdirAll(filepath.Join(store, "graphs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(store, "graphs", "k1-cap256.mlxfn"), graph, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(graph)
	// Written as raw JSON so number spellings match what Python emits.
	man := `{"format": 1, "models": {}, "graphs": {"k1": {
	  "key": "k1", "format": 1, "arch": "llama", "model_type": "llama",
	  "mlx": "0.32.5", "mlx_lm": "0.32.2", "device": "cpu", "cache": "kv",
	  "matches": [{"model_type": "llama",
	    "config": {"hidden_size": 576, "rms_norm_eps": 1e-05, "rope_scaling": null, "tie_word_embeddings": true},
	    "defaults": {"head_dim": null, "attention_bias": false}, "quantization": {"bits": 8, "group_size": 64}}],
	  "kv_dtype": "float16", "layers": [{"kv_heads": 3, "k_dim": 64, "v_dim": 64}],
	  "params": [["model.norm.weight", "float16", [576]], ["model.embed_tokens.weight", "uint32", [49152, 144]]],
	  "files": [{"cap": 256, "chunks": [1, 16], "path": "graphs/k1-cap256.mlxfn", "sha256": "` + hex.EncodeToString(sum[:]) + `", "bytes": 16},
	            {"cap": 4096, "chunks": [1, 16], "path": "graphs/k1-cap4096.mlxfn", "sha256": "00", "bytes": 1}]}}}`
	if err := os.WriteFile(filepath.Join(store, "manifest.json"), []byte(man), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(model, "config.json"), []byte(`{
	  "model_type": "llama", "hidden_size": 576, "rms_norm_eps": 0.00001, "rope_scaling": null,
	  "tie_word_embeddings": true, "transformers_version": "4.42.3", "eos_token_id": 2,
	  "quantization": {"group_size": 64, "bits": 8}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	writeSafetensors(t, filepath.Join(model, "model-00001-of-00002.safetensors"), map[string]any{
		"__metadata__":      map[string]string{"format": "mlx"},
		"model.norm.weight": map[string]any{"dtype": "F16", "shape": []int{576}, "data_offsets": []int{0, 0}},
	})
	writeSafetensors(t, filepath.Join(model, "model-00002-of-00002.safetensors"), map[string]any{
		"model.embed_tokens.weight": map[string]any{"dtype": "U32", "shape": []int{49152, 144}, "data_offsets": []int{0, 0}},
		"lm_head.extra":             map[string]any{"dtype": "F16", "shape": []int{1}, "data_offsets": []int{0, 0}},
	})
	return store, model
}

var rt = Runtime{MLX: "0.32.5", Device: "cpu"}

func TestFindMatchesAndVerifies(t *testing.T) {
	store, model := fixture(t)
	m, err := Load(store)
	if err != nil {
		t.Fatal(err)
	}
	g, err := m.Find(model, rt)
	if err != nil {
		t.Fatal(err)
	}
	if g.Key != "k1" || len(g.Layers) != 1 || g.Params[1].Shape[1] != 144 {
		t.Fatalf("unexpected graph %+v", g)
	}
	f, err := g.File(200)
	if err != nil || f.Cap != 256 {
		t.Fatalf("File(200) = %+v, %v", f, err)
	}
	if f, _ := g.File(300); f.Cap != 4096 {
		t.Fatalf("File(300) cap %d, want 4096", f.Cap)
	}
	if _, err := g.File(5000); err == nil {
		t.Fatal("File(5000) should fail")
	}
	if _, err := g.Open(f); err != nil {
		t.Fatal(err)
	}
	bad, _ := g.File(300)
	if _, err := g.Open(bad); err == nil {
		t.Fatal("missing file should fail")
	}
}

func TestDefaultsMayBeSpelledOut(t *testing.T) {
	store, model := fixture(t)
	b, _ := os.ReadFile(filepath.Join(model, "config.json"))
	var c map[string]any
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatal(err)
	}
	c["attention_bias"] = false // the default, written out
	c["head_dim"] = nil
	writeJSON(t, filepath.Join(model, "config.json"), c)
	m, _ := Load(store)
	if _, err := m.Find(model, rt); err != nil {
		t.Fatal(err)
	}
}

func TestUnknownDTypeOnlyMattersForParams(t *testing.T) {
	store, model := fixture(t)
	writeSafetensors(t, filepath.Join(model, "model-00002-of-00002.safetensors"), map[string]any{
		"model.embed_tokens.weight": map[string]any{"dtype": "U32", "shape": []int{49152, 144}, "data_offsets": []int{0, 0}},
		"aux.fp8":                   map[string]any{"dtype": "F8_E4M3", "shape": []int{4}, "data_offsets": []int{0, 0}},
	})
	m, _ := Load(store)
	if _, err := m.Find(model, rt); err != nil {
		t.Fatal(err)
	}
	writeSafetensors(t, filepath.Join(model, "model-00001-of-00002.safetensors"), map[string]any{
		"model.norm.weight": map[string]any{"dtype": "F8_E4M3", "shape": []int{576}, "data_offsets": []int{0, 0}},
	})
	if _, err := m.Find(model, rt); !errors.Is(err, ErrNoGraph) || !strings.Contains(err.Error(), "safetensors:F8_E4M3") {
		t.Fatalf("want dtype mismatch, got %v", err)
	}
}

func TestDigestMismatch(t *testing.T) {
	store, model := fixture(t)
	if err := os.WriteFile(filepath.Join(store, "graphs", "k1-cap256.mlxfn"), []byte("tampered content"), 0o644); err != nil {
		t.Fatal(err)
	}
	m, _ := Load(store)
	g, err := m.Find(model, rt)
	if err != nil {
		t.Fatal(err)
	}
	f, _ := g.File(1)
	if _, err := g.Open(f); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("want sha256 error, got %v", err)
	}
}

func TestFindRejects(t *testing.T) {
	for _, tc := range []struct {
		name   string
		config func(map[string]any)
		rt     Runtime
		shard  map[string]any
		want   string
	}{
		{name: "config field", config: func(c map[string]any) { c["hidden_size"] = 577 }, want: "config hidden_size"},
		{name: "default overridden", config: func(c map[string]any) { c["head_dim"] = 64 }, want: "head_dim"},
		{name: "quantization", config: func(c map[string]any) { c["quantization"] = map[string]any{"group_size": 64, "bits": 4} }, want: "quantization"},
		{name: "model type", config: func(c map[string]any) { c["model_type"] = "qwen2" }},
		{name: "mlx version", rt: Runtime{MLX: "0.33.0", Device: "cpu"}, want: "MLX 0.32.5"},
		{name: "device", rt: Runtime{MLX: "0.32.5", Device: "gpu"}, want: "exported for cpu"},
		{name: "param dtype", shard: map[string]any{
			"model.norm.weight": map[string]any{"dtype": "BF16", "shape": []int{576}, "data_offsets": []int{0, 0}},
		}, want: "model.norm.weight is bfloat16"},
		{name: "param missing", shard: map[string]any{}, want: "lacks model.norm.weight"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store, model := fixture(t)
			if tc.config != nil {
				var c map[string]any
				b, _ := os.ReadFile(filepath.Join(model, "config.json"))
				if err := json.Unmarshal(b, &c); err != nil {
					t.Fatal(err)
				}
				tc.config(c)
				writeJSON(t, filepath.Join(model, "config.json"), c)
			}
			if tc.shard != nil {
				writeSafetensors(t, filepath.Join(model, "model-00001-of-00002.safetensors"), tc.shard)
			}
			r := rt
			if tc.rt != (Runtime{}) {
				r = tc.rt
			}
			m, err := Load(store)
			if err != nil {
				t.Fatal(err)
			}
			_, err = m.Find(model, r)
			if !errors.Is(err, ErrNoGraph) {
				t.Fatalf("want ErrNoGraph, got %v", err)
			}
			if tc.want != "" && !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %q lacks %q", err, tc.want)
			}
		})
	}
}

func TestReadTensorsDuplicate(t *testing.T) {
	_, model := fixture(t)
	writeSafetensors(t, filepath.Join(model, "model-00002-of-00002.safetensors"), map[string]any{
		"model.norm.weight": map[string]any{"dtype": "F16", "shape": []int{576}, "data_offsets": []int{0, 0}},
	})
	if _, err := ReadTensors(model); err == nil || !strings.Contains(err.Error(), "also in") {
		t.Fatalf("want duplicate error, got %v", err)
	}
}

func TestReadTensorsRejectsAbsurdCount(t *testing.T) {
	_, model := fixture(t)
	hdr := make(map[string]any, maxTensors+1)
	for i := 0; i <= maxTensors; i++ {
		hdr[fmt.Sprintf("t%d", i)] = map[string]any{}
	}
	writeSafetensors(t, filepath.Join(model, "model-00001-of-00002.safetensors"), hdr)
	if _, err := ReadTensors(model); err == nil || !strings.Contains(err.Error(), "more than") {
		t.Fatalf("want a tensor count error, got %v", err)
	}
}

func TestShardsRejectsTooMany(t *testing.T) {
	dir := t.TempDir()
	for i := 0; i <= maxShards; i++ {
		name := filepath.Join(dir, fmt.Sprintf("model%04d.safetensors", i))
		if err := os.WriteFile(name, nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := Shards(dir); err == nil || !strings.Contains(err.Error(), "safetensors shards") {
		t.Fatalf("want a shard count error, got %v", err)
	}
}

func TestOpenRejectsEscape(t *testing.T) {
	root := t.TempDir()
	store := filepath.Join(root, "store")
	if err := os.MkdirAll(store, 0o755); err != nil {
		t.Fatal(err)
	}
	outside := []byte("x")
	if err := os.WriteFile(filepath.Join(root, "outside.mlxfn"), outside, 0o600); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(outside)
	man := fmt.Sprintf(`{"format":1,"graphs":{"g":{"key":"g","files":[{"cap":1,"path":"../outside.mlxfn","sha256":%q,"bytes":1}]}}}`, hex.EncodeToString(sum[:]))
	if err := os.WriteFile(filepath.Join(store, "manifest.json"), []byte(man), 0o600); err != nil {
		t.Fatal(err)
	}
	m, err := Load(store)
	if err != nil {
		t.Fatal(err)
	}
	g := m.Graphs["g"]
	if g == nil || len(g.Files) != 1 {
		t.Fatalf("unexpected graph %+v", g)
	}
	// The digest is correct; only the escape itself must be rejected.
	if _, err := g.Open(g.Files[0]); err == nil || !strings.Contains(err.Error(), "escapes the graph store") {
		t.Fatalf("want an escape error, got %v", err)
	}
}

func TestOpenRejectsSizeMismatch(t *testing.T) {
	store, model := fixture(t)
	m, err := Load(store)
	if err != nil {
		t.Fatal(err)
	}
	g, err := m.Find(model, rt)
	if err != nil {
		t.Fatal(err)
	}
	f, err := g.File(1)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(store, "graphs", "k1-cap256.mlxfn"), []byte("longer than the manifest says"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := g.Open(f); err == nil || !strings.Contains(err.Error(), "manifest has 16") {
		t.Fatalf("want a size mismatch, got %v", err)
	}
}

func TestLoadRejectsFormat(t *testing.T) {
	dir := t.TempDir()
	writeJSON(t, filepath.Join(dir, "manifest.json"), map[string]any{"format": 2})
	if _, err := Load(dir); err == nil {
		t.Fatal("want format error")
	}
}

func TestLoadRejectsOversizedManifest(t *testing.T) {
	dir := t.TempDir()
	f, err := os.Create(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(maxManifestBytes + 1); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(dir); err == nil || !strings.Contains(err.Error(), "larger than") {
		t.Fatalf("want a size error, got %v", err)
	}
}

func TestFindRejectsOversizedConfig(t *testing.T) {
	store, model := fixture(t)
	f, err := os.Create(filepath.Join(model, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(maxConfigBytes + 1); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	m, err := Load(store)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Find(model, rt); err == nil || !strings.Contains(err.Error(), "larger than") {
		t.Fatalf("want a size error, got %v", err)
	}
}

func TestLoadRejectsNullGraph(t *testing.T) {
	dir := t.TempDir()
	writeJSON(t, filepath.Join(dir, "manifest.json"), map[string]any{
		"format": 1, "graphs": map[string]any{"g": nil},
	})
	if _, err := Load(dir); err == nil || !strings.Contains(err.Error(), `graph "g" is null`) {
		t.Fatalf("want a null graph error, got %v", err)
	}
}

func TestLoadRejectsAbsurdEntryCounts(t *testing.T) {
	t.Run("graphs", func(t *testing.T) {
		var b strings.Builder
		b.WriteString(`{"format":1,"graphs":{`)
		for i := 0; i <= maxGraphs; i++ {
			if i > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, `"g%d":{"key":"g%d"}`, i, i)
		}
		b.WriteString(`}}`)
		wantLoadError(t, b.String(), "graphs, limit")
	})

	t.Run("layers", func(t *testing.T) {
		var b strings.Builder
		b.WriteString(`{"format":1,"graphs":{"g":{"key":"g","layers":[`)
		for i := 0; i <= maxGraphLayers; i++ {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(`{"kv_heads":1,"k_dim":1,"v_dim":1}`)
		}
		b.WriteString(`]}}}`)
		wantLoadError(t, b.String(), "layers, limit")
	})

	t.Run("params", func(t *testing.T) {
		var b strings.Builder
		b.WriteString(`{"format":1,"graphs":{"g":{"key":"g","params":[`)
		for i := 0; i <= maxGraphParams; i++ {
			if i > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, `["p%d","float16",[1]]`, i)
		}
		b.WriteString(`]}}}`)
		wantLoadError(t, b.String(), "params, limit")
	})
}

func wantLoadError(t *testing.T, manifest, want string) {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(dir); err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("want an error containing %q, got %v", want, err)
	}
}
