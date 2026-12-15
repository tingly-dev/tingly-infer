package runtime

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/model"
)

func writeProjectorFile(t testing.TB, dir, name string, marker byte) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, projectorFixture(t, marker), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestResolveSpecDeclaresProjector(t *testing.T) {
	dir := t.TempDir()
	weights := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(weights, textFixture(t, 3), 0o600); err != nil {
		t.Fatal(err)
	}
	proj := writeProjectorFile(t, dir, "proj.gguf", 1)
	spec, err := resolveSpec(ModelConfig{Path: weights, Options: CPUOptions{MMProj: proj}})
	if err != nil {
		t.Fatal(err)
	}
	if !spec.Vision || spec.Projector.Role != model.RoleProjector || spec.Projector.SHA256 == "" || spec.Projector.Size == 0 || spec.Identity == "" {
		t.Fatalf("projector not declared: %+v", spec.Info)
	}
	if spec.Identity == model.WithoutProjector(spec).Identity {
		t.Fatal("identity does not cover the projector")
	}

	// A bad projector is an unsupported capability and names the file.
	bad := filepath.Join(dir, "bad.gguf")
	if err := os.WriteFile(bad, []byte("not a GGUF"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := resolveSpec(ModelConfig{Path: weights, Options: CPUOptions{MMProj: bad}}); !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), bad) {
		t.Fatalf("got %v", err)
	}
}

// TestWorkerRejectsSwappedProjector proves the worker compares the composite
// identity, so a projector swapped after the host check is refused.
func TestWorkerRejectsSwappedProjector(t *testing.T) {
	dir := t.TempDir()
	weights := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(weights, textFixture(t, 3), 0o600); err != nil {
		t.Fatal(err)
	}
	first := writeProjectorFile(t, dir, "first.gguf", 1)
	second := writeProjectorFile(t, dir, "second.gguf", 2)
	spec, err := resolveSpec(ModelConfig{Path: weights, Options: CPUOptions{MMProj: first}})
	if err != nil {
		t.Fatal(err)
	}
	// The host registered the first projector; the worker is handed the second.
	req := workerLoad{Path: weights, SHA256: spec.SHA256, TemplateSHA: spec.TemplateSHA, Identity: spec.Identity,
		Options: CPUOptions{MMProj: second, Library: t.TempDir()}}
	_, err = openWorkerModel(req)
	if err == nil || !strings.Contains(err.Error(), "projector changed") {
		t.Fatalf("swapped projector accepted: %v", err)
	}
}
