package model_test

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/model/mlxfixture"
)

func fixtureDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := mlxfixture.Write(dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestResolveMLXFixture(t *testing.T) {
	dir := fixtureDir(t)
	spec, err := model.ResolveMLX(dir, false, model.ResolveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if spec.MLX == nil || spec.MLX.Plan == nil || spec.MLX.Plan.Dims.Vocab != mlxfixture.Vocab {
		t.Fatalf("plan = %+v", spec.MLX)
	}
	if !strings.HasPrefix(spec.ID, "mlx-") || spec.Architecture != "qwen2" || spec.Tokens == nil {
		t.Fatalf("spec = %+v", spec.Info)
	}
	if spec.LlamaOnly || spec.NativeTokenizer {
		t.Fatalf("MLX spec must stay on the Go tokenizer: %+v", spec.Info)
	}
	if spec.Context != 4096 || spec.Quantization != "unquantized" {
		t.Fatalf("context %d quantization %q", spec.Context, spec.Quantization)
	}
	if len(spec.MLX.EOG) != 1 || spec.MLX.EOG[0] != mlxfixture.EOS {
		t.Fatalf("EOG = %v", spec.MLX.EOG)
	}

	// Same bytes, same identity; a changed template changes it.
	again, err := model.ResolveMLX(dir, false, model.ResolveOptions{})
	if err != nil || again.SHA256 != spec.SHA256 {
		t.Fatalf("second resolve %v %s != %s", err, again.SHA256, spec.SHA256)
	}
	if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), []byte(mlxfixture.Template+" "), 0o644); err != nil {
		t.Fatal(err)
	}
	changed, err := model.ResolveMLX(dir, false, model.ResolveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if changed.SHA256 == spec.SHA256 {
		t.Fatal("chat_template.jinja is not part of the directory identity")
	}
}

func TestResolveMLXRejects(t *testing.T) {
	dir := fixtureDir(t)
	if _, err := model.ResolveMLX(dir, true, model.ResolveOptions{}); !errors.Is(err, model.ErrMLXPinned) {
		t.Fatalf("pinned: %v", err)
	}
	if _, err := model.ResolveMLX(filepath.Join(dir, "config.json"), false, model.ResolveOptions{}); err == nil {
		t.Fatal("a file path must be rejected")
	}
	if err := os.Remove(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
	if _, err := model.ResolveMLX(dir, false, model.ResolveOptions{}); err == nil {
		t.Fatal("a directory without weights must be rejected")
	}

	noTemplate := fixtureDir(t)
	if err := os.WriteFile(filepath.Join(noTemplate, "tokenizer_config.json"), []byte(`{"eos_token":"<|eot_id|>"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := model.ResolveMLX(noTemplate, false, model.ResolveOptions{}); err == nil || !strings.Contains(err.Error(), "chat template") {
		t.Fatalf("missing template: %v", err)
	}
}
