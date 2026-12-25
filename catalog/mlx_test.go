package catalog

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func mlxFileYAML(role, name string) string {
	return fmt.Sprintf(`      - role: %s
        repo: mlx-community/Tiny-4bit
        revision: %s
        path: %s
        size: 10
        sha256: %s
        dest: %s
`, role, revision, name, digest, name)
}

func mlxYAML(files string) string {
	return fmt.Sprintf(`version: 1
default: tiny
models:
  - name: tiny
    title: Tiny MLX
    license: Apache-2.0
    hardware: mlx
    min_ram_gib: 1
    recommended_ram_gib: 1
    files:
%s`, files)
}

func validMLXFiles() string {
	return mlxFileYAML("config", "config.json") + mlxFileYAML("weights", "model.safetensors") +
		mlxFileYAML("tokenizer", "tokenizer.json") + mlxFileYAML("tokenizer", "tokenizer_config.json")
}

func TestParseMLX(t *testing.T) {
	c, err := Parse([]byte(mlxYAML(validMLXFiles())))
	if err != nil {
		t.Fatal(err)
	}
	m, _ := c.Get("tiny")
	if p, ok := m.Primary(); !ok || p.Dest != "model.safetensors" {
		t.Fatalf("primary = %+v", p)
	}
}

func TestRejectsBadMLXLayout(t *testing.T) {
	cases := map[string]string{
		"missing tokenizer_config": mlxFileYAML("config", "config.json") + mlxFileYAML("weights", "model.safetensors") + mlxFileYAML("tokenizer", "tokenizer.json"),
		"weights name":             strings.Replace(validMLXFiles(), "model.safetensors", "weights.bin", 2),
		"renamed dest":             strings.Replace(validMLXFiles(), "dest: config.json", "dest: cfg.json", 1),
		"foreign role":             validMLXFiles() + mlxFileYAML("projector", "mmproj.gguf"),
		"two revisions":            validMLXFiles() + strings.Replace(mlxFileYAML("tokenizer", "vocab.json"), revision, strings.Repeat("a", 40), 1),
	}
	for name, files := range cases {
		if _, err := Parse([]byte(mlxYAML(files))); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	doc := modelYAML("tiny", "") +
		"      - role: tokenizer\n        repo: org/x\n        revision: " + revision + "\n        path: tokenizer.json\n        size: 1\n        sha256: " + digest + "\n        dest: tokenizer.json\n"
	if _, err := Parse([]byte(doc)); err == nil {
		t.Error("a GGUF entry accepted the MLX-only tokenizer role")
	}
}

func TestEmbeddedMLX(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	refs := map[string]string{
		"mlx-qwen2.5-0.5b": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
		"mlx-qwen3-0.6b":   "mlx-community/Qwen3-0.6B-4bit",
		"mlx-smollm2-135m": "mlx-community/SmolLM2-135M-Instruct-8bit",
	}
	for name, repo := range refs {
		m, ok := c.Get(name)
		if !ok || m.Hardware != HardwareMLX {
			t.Fatalf("missing MLX entry %s", name)
		}
		// The pinned revision is the one the mlxgo parity reference was
		// captured from.
		ref, err := os.ReadFile(filepath.Join("..", "script", "mlxexport", "refs", strings.ReplaceAll(repo, "/", "--")+".json"))
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range m.Files {
			if f.Repo != repo || !strings.Contains(string(ref), `"revision":"`+f.Revision+`"`) {
				t.Errorf("%s/%s: %s@%s does not match the parity reference", name, f.Dest, f.Repo, f.Revision)
			}
		}
		// With the shared hub cache available, verify every pin offline.
		root := os.Getenv("MLX_GO_MODELS")
		if root == "" {
			continue
		}
		for _, f := range m.Files {
			p := filepath.Join(root, "models--"+strings.ReplaceAll(repo, "/", "--"), "snapshots", f.Revision, f.Path)
			if _, err := os.Stat(p); err != nil {
				t.Logf("skip %s: %v", p, err)
				continue
			}
			if err := VerifyFile(p, f.Size, f.SHA256); err != nil {
				t.Errorf("%s: %v", name, err)
			}
		}
	}
}
