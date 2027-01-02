package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/bundle"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
)

func writeConfig(t *testing.T, path string, body []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, body, 0o644); err != nil {
		t.Fatal(err)
	}
}

func manifestOf(t *testing.T, archive string) (bundle.Manifest, map[string][]byte) {
	t.Helper()
	f, err := os.Open(archive)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	files := map[string][]byte{}
	var manifest bundle.Manifest
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(tr)
		if err != nil {
			t.Fatal(err)
		}
		if hdr.Name == bundle.ManifestName {
			if err := json.Unmarshal(data, &manifest); err != nil {
				t.Fatal(err)
			}
			continue
		}
		files[strings.TrimPrefix(hdr.Name, "payload/")] = data
	}
	return manifest, files
}

func runBundleCommand(t *testing.T, fn func(io.Writer) error) (string, error) {
	t.Helper()
	var buf bytes.Buffer
	err := fn(&buf)
	return buf.String(), err
}

const twoModelConfig = `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: demo
spec:
  server:
    port: 18210
  runtime:
    library: none
    context: 2048
  models:
    - id: first
      path: models/first.gguf
    - id: second
      path: models/second.gguf
`

func TestBundleExportImportCLI(t *testing.T) {
	root := t.TempDir()
	writeConfig(t, filepath.Join(root, "service.yaml"), []byte(twoModelConfig))
	for _, name := range []string{"first.gguf", "second.gguf"} {
		writeConfig(t, filepath.Join(root, "models", name), []byte("weights-"+name))
	}
	archive := filepath.Join(t.TempDir(), "demo.tar.gz")

	out, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleExport([]string{"--config", filepath.Join(root, "service.yaml"), "--model", "first", "--out", archive}, w)
	})
	if err != nil {
		t.Fatalf("export: %v\n%s", err, out)
	}
	if !strings.Contains(out, "wrote "+archive) {
		t.Fatalf("export output: %s", out)
	}

	m, files := manifestOf(t, archive)
	if m.Config != "service.yaml" {
		t.Fatalf("config dest = %q", m.Config)
	}
	if _, ok := files["models/first.gguf"]; !ok {
		t.Fatal("first model is missing from the bundle")
	}
	if _, ok := files["models/second.gguf"]; ok {
		t.Fatal("unselected model was bundled")
	}
	if got := string(files["service.yaml"]); strings.Contains(got, "second") || !strings.Contains(got, "first") {
		t.Fatalf("filtered config:\n%s", got)
	}

	// Archive first, flags after: runbook order must work.
	dest := filepath.Join(t.TempDir(), "dest")
	out, err = runBundleCommand(t, func(w io.Writer) error {
		return runBundleImport([]string{archive, "--dest", dest}, w)
	})
	if err != nil {
		t.Fatalf("import: %v\n%s", err, out)
	}
	if _, err := os.Stat(filepath.Join(dest, "models", "first.gguf")); err != nil {
		t.Fatalf("first model not installed: %v", err)
	}
	got, err := os.ReadFile(filepath.Join(dest, "service.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(got), "second") {
		t.Fatalf("installed config still lists the unselected model:\n%s", got)
	}
	if !strings.Contains(out, "next: cd "+dest+" && tingly-infer validate --config service.yaml") {
		t.Fatalf("missing next command:\n%s", out)
	}
}

func TestBundleExcludeFlags(t *testing.T) {
	root := t.TempDir()
	writeConfig(t, filepath.Join(root, "service.yaml"), []byte(twoModelConfig))
	writeConfig(t, filepath.Join(root, "models", "first.gguf"), []byte("weights"))
	writeConfig(t, filepath.Join(root, "models", "second.gguf"), []byte("weights"))
	archive := filepath.Join(t.TempDir(), "libs.tar.gz")

	if _, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleExport([]string{"--config", filepath.Join(root, "service.yaml"), "--exclude-libs", "--exclude-models", "--out", archive}, w)
	}); err != nil {
		t.Fatalf("export: %v", err)
	}
	m, _ := manifestOf(t, archive)
	if len(m.Entries) != 1 || m.Entries[0].Role != "config" {
		t.Fatalf("excluded bundle entries: %+v", m.Entries)
	}
}

func TestBundleRewritesAbsolutePaths(t *testing.T) {
	root := t.TempDir()
	model := filepath.Join(root, "models", "tiny.gguf")
	writeConfig(t, model, []byte("tiny"))
	cfg := fmt.Sprintf(`apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: absolute
spec:
  runtime:
    library: none
  models:
    - id: tiny
      path: %s
`, model)
	writeConfig(t, filepath.Join(root, "service.yaml"), []byte(cfg))
	archive := filepath.Join(t.TempDir(), "abs.tar.gz")
	if _, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleExport([]string{"--config", filepath.Join(root, "service.yaml"), "--out", archive}, w)
	}); err != nil {
		t.Fatalf("export: %v", err)
	}

	_, files := manifestOf(t, archive)
	if got := string(files["service.yaml"]); strings.Contains(got, root) || !strings.Contains(got, "models/tiny.gguf") {
		t.Fatalf("absolute path was not rewritten:\n%s", got)
	}
	dest := filepath.Join(t.TempDir(), "dest")
	if _, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleImport([]string{"--dest", dest, archive}, w)
	}); err != nil {
		t.Fatalf("import: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dest, "models", "tiny.gguf")); err != nil {
		t.Fatalf("model not installed at the rewritten path: %v", err)
	}
}

func TestBundleExportDryRun(t *testing.T) {
	root := t.TempDir()
	writeConfig(t, filepath.Join(root, "service.yaml"), []byte(twoModelConfig))
	writeConfig(t, filepath.Join(root, "models", "first.gguf"), []byte("weights"))
	writeConfig(t, filepath.Join(root, "models", "second.gguf"), []byte("weights"))
	archive := filepath.Join(t.TempDir(), "dry.tar.gz")
	out, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleExport([]string{"--config", filepath.Join(root, "service.yaml"), "--out", archive, "--dry-run"}, w)
	})
	if err != nil {
		t.Fatalf("dry run: %v\n%s", err, out)
	}
	if _, err := os.Stat(archive); !os.IsNotExist(err) {
		t.Fatalf("dry run wrote %s", archive)
	}
	if !strings.Contains(out, "dry run") || !strings.Contains(out, "component model:first") {
		t.Fatalf("dry run output:\n%s", out)
	}
}

func TestBundleSplitConfigsMatch(t *testing.T) {
	root := t.TempDir()
	target := "linux-amd64-cpu"
	if runtime.GOOS != "linux" {
		t.Skip("fixture uses a linux runtime directory name")
	}
	libDir := filepath.Join(root, "lib", "b13368", target)
	writeConfig(t, filepath.Join(libDir, "libllama.so"), []byte("llama"))
	// A relative model path and an absolute runtime.library: export must
	// rewrite the latter the same way in every split.
	cfg := fmt.Sprintf(`apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: split
spec:
  runtime:
    library: %s
  models:
    - id: tiny
      path: models/tiny.gguf
`, libDir)
	writeConfig(t, filepath.Join(root, "service.yaml"), []byte(cfg))
	writeConfig(t, filepath.Join(root, "models", "tiny.gguf"), []byte("tiny"))

	exports := map[string][]string{
		"all":    {},
		"libs":   {"--exclude-models"},
		"models": {"--exclude-libs"},
	}
	configs := map[string][]byte{}
	for name, extra := range exports {
		archive := filepath.Join(t.TempDir(), name+".tar.gz")
		args := append([]string{"--config", filepath.Join(root, "service.yaml"), "--out", archive}, extra...)
		if _, err := runBundleCommand(t, func(w io.Writer) error { return runBundleExport(args, w) }); err != nil {
			t.Fatalf("%s export: %v", name, err)
		}
		_, files := manifestOf(t, archive)
		configs[name] = files["service.yaml"]
		if !strings.Contains(string(files["service.yaml"]), "lib/b13368/"+target) {
			t.Fatalf("%s config was not normalized:\n%s", name, files["service.yaml"])
		}
	}
	if !bytes.Equal(configs["all"], configs["libs"]) || !bytes.Equal(configs["all"], configs["models"]) {
		t.Fatalf("split bundles disagree on the config:\nall:\n%s\nlibs:\n%s\nmodels:\n%s",
			configs["all"], configs["libs"], configs["models"])
	}
}

func TestBundleFindsLibUnderRoot(t *testing.T) {
	root := t.TempDir()
	target := runtime.GOOS + "-" + runtime.GOARCH + "-cpu"
	writeConfig(t, filepath.Join(root, "lib", "b13368", target, "libllama.so"), []byte("llama"))
	cfg := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: auto-lib
spec:
  runtime:
    library: auto
  models:
    - id: tiny
      path: models/tiny.gguf
`
	writeConfig(t, filepath.Join(root, "service.yaml"), []byte(cfg))
	writeConfig(t, filepath.Join(root, "models", "tiny.gguf"), []byte("tiny"))
	archive := filepath.Join(t.TempDir(), "auto.tar.gz")
	if _, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleExport([]string{"--config", filepath.Join(root, "service.yaml"), "--out", archive}, w)
	}); err != nil {
		t.Fatalf("export: %v", err)
	}
	m, _ := manifestOf(t, archive)
	if m.Platform != target {
		t.Fatalf("platform = %q, want %q", m.Platform, target)
	}
	found := false
	for _, c := range m.Components {
		if strings.HasPrefix(c.Name, "llama:b13368:"+target) && c.Files == 1 {
			found = true
		}
	}
	if !found {
		t.Fatalf("root lib/ was not bundled: %+v", m.Components)
	}
}

func TestBundleDeduplicatesSharedModelFiles(t *testing.T) {
	root := t.TempDir()
	cfg := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: shared
spec:
  runtime:
    library: none
  models:
    - id: first
      path: models/shared.gguf
      mmproj: models/shared-mmproj.gguf
    - id: second
      path: models/shared.gguf
      mmproj: models/shared-mmproj.gguf
`
	writeConfig(t, filepath.Join(root, "service.yaml"), []byte(cfg))
	writeConfig(t, filepath.Join(root, "models", "shared.gguf"), []byte("weights"))
	writeConfig(t, filepath.Join(root, "models", "shared-mmproj.gguf"), []byte("mmproj"))
	archive := filepath.Join(t.TempDir(), "shared.tar.gz")
	if _, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleExport([]string{"--config", filepath.Join(root, "service.yaml"), "--out", archive}, w)
	}); err != nil {
		t.Fatalf("export: %v", err)
	}
	m, files := manifestOf(t, archive)
	for _, dest := range []string{"models/shared.gguf", "models/shared-mmproj.gguf"} {
		count := 0
		for _, e := range m.Entries {
			if e.Dest == dest {
				count++
			}
		}
		if count != 1 {
			t.Fatalf("%s appears %d times", dest, count)
		}
		if _, ok := files[dest]; !ok {
			t.Fatalf("%s is missing from the payload", dest)
		}
	}
}

func TestBundleMLXTargetName(t *testing.T) {
	root := t.TempDir()
	cfg := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: mlx
spec:
  runtime:
    library: none
  models:
    - id: tiny
      path: models/tiny.gguf
`
	writeConfig(t, filepath.Join(root, "service.yaml"), []byte(cfg))
	writeConfig(t, filepath.Join(root, "models", "tiny.gguf"), []byte("tiny"))
	mlxDir := filepath.Join(t.TempDir(), "darwin-arm64")
	for _, name := range mlxpack.Files {
		writeConfig(t, filepath.Join(mlxDir, name), []byte("mlx-"+name))
	}
	writeConfig(t, filepath.Join(mlxDir, "install.json"),
		[]byte(`{"mlx":"`+mlxpack.Version+`","mlxc_commit":"`+mlxpack.MlxCCommit+`","mlxc_source":"test","mlxc_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}`))
	archive := filepath.Join(t.TempDir(), "mlx.tar.gz")
	if _, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleExport([]string{"--config", filepath.Join(root, "service.yaml"), "--mlx-lib", mlxDir, "--out", archive}, w)
	}); err != nil {
		t.Fatalf("export: %v", err)
	}
	m, _ := manifestOf(t, archive)
	found := false
	for _, c := range m.Components {
		if c.Name == "mlx:"+mlxpack.Version+":darwin-arm64" {
			found = true
		}
	}
	if !found {
		t.Fatalf("MLX runtime was not bundled: %+v", m.Components)
	}
	dest := filepath.Join(t.TempDir(), "dest")
	if _, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleImport([]string{"--dest", dest, archive}, w)
	}); err != nil {
		t.Fatalf("import: %v", err)
	}
	if err := mlxpack.Verify(filepath.Join(dest, filepath.FromSlash(mlxpack.Dir("darwin-arm64")))); err != nil {
		t.Fatalf("MLX receipt: %v", err)
	}

	// A stale runtime directory (for example a leftover 0.32.5 install) must
	// not be exported under the current pin's version and path.
	writeConfig(t, filepath.Join(mlxDir, "install.json"),
		[]byte(`{"mlx":"0.32.5","mlxc_commit":"`+mlxpack.MlxCCommit+`","mlxc_source":"test","mlxc_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}`))
	staleOut, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleExport([]string{"--config", filepath.Join(root, "service.yaml"), "--mlx-lib", mlxDir, "--out", filepath.Join(t.TempDir(), "stale.tar.gz")}, w)
	})
	if err == nil || !strings.Contains(staleOut, "installed runtime is MLX 0.32.5") || !strings.Contains(staleOut, "task mlx:fetch") {
		t.Fatalf("stale MLX runtime export: err=%v out=%s", err, staleOut)
	}
}

func TestWhisperRuntimeSymlinks(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "libwhisper.so.1.9.6"), []byte("lib"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "libggml.so"), []byte("ggml"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("libwhisper.so.1.9.6", filepath.Join(dir, "libwhisper.so")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	files, links, err := whisperRuntime(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 2 || links["libwhisper.so"] != "libwhisper.so.1.9.6" {
		t.Fatalf("files %v links %v", files, links)
	}
}

func TestBundleModelPathOutsideRoot(t *testing.T) {
	root := t.TempDir()
	outside := filepath.Join(t.TempDir(), "outside.gguf")
	writeConfig(t, outside, []byte("weights"))
	cfg := fmt.Sprintf(`apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: outside
spec:
  runtime:
    library: none
  models:
    - id: tiny
      path: %s
`, outside)
	writeConfig(t, filepath.Join(root, "service.yaml"), []byte(cfg))
	_, err := runBundleCommand(t, func(w io.Writer) error {
		return runBundleExport([]string{"--config", filepath.Join(root, "service.yaml"), "--out", filepath.Join(root, "x.tar.gz")}, w)
	})
	if err == nil {
		t.Fatal("export accepted a model outside --root")
	}
}
