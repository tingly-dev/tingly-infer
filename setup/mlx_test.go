package setup

import (
	"context"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/model/mlxfixture"
)

// mlxCatalog pins the synthetic MLX fixture directory. edit may replace a
// file's bytes before they are pinned.
func mlxCatalog(t *testing.T, edit func(name string, body []byte) []byte) (*catalog.Catalog, map[string][]byte) {
	t.Helper()
	src := t.TempDir()
	if err := mlxfixture.Write(src); err != nil {
		t.Fatal(err)
	}
	roles := map[string]string{
		"config.json": catalog.RoleConfig, "model.safetensors": catalog.RoleWeights,
		"tokenizer.json": catalog.RoleTokenizer, "tokenizer_config.json": catalog.RoleTokenizer,
	}
	files := map[string][]byte{}
	var pins []catalog.File
	for _, name := range []string{"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"} {
		body, err := os.ReadFile(filepath.Join(src, name))
		if err != nil {
			t.Fatal(err)
		}
		if edit != nil {
			body = edit(name, body)
		}
		files[name] = body
		pins = append(pins, catalog.File{Role: roles[name], Repo: "org/tiny", Revision: testRevision,
			Path: name, Size: int64(len(body)), SHA256: shaHex(body), Dest: name})
	}
	return &catalog.Catalog{Version: 1, Default: "tiny-mlx", Models: []catalog.Model{{
		Name: "tiny-mlx", Title: "Tiny MLX", License: "MIT", Hardware: catalog.HardwareMLX,
		MinRAMGiB: 1, RecommendedRAMGiB: 1, Files: pins,
	}}}, files
}

func TestPlanMLXRuntime(t *testing.T) {
	cat, _ := mlxCatalog(t, nil)
	mac, err := PlanFromCatalog(context.Background(), cat, "tiny-mlx", Host{GOOS: "darwin", GOARCH: "arm64", Profile: "metal"})
	if err != nil {
		t.Fatal(err)
	}
	if len(mac.Runtimes) != 1 || mac.Runtimes[0].Runtime != RuntimeMLX || !mac.Runtimes[0].Supported || !mac.Runtimes[0].Required {
		t.Fatalf("mac runtimes %+v", mac.Runtimes)
	}
	if len(mac.Files) != 4 || filepath.Dir(mac.Files[0].RelPath) != filepath.Join("models", "tiny-mlx") {
		t.Fatalf("files %+v", mac.Files)
	}
	linux, err := PlanFromCatalog(context.Background(), cat, "tiny-mlx", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	if linux.Runtimes[0].Supported || len(linux.Warnings) == 0 || !strings.Contains(linux.Warnings[0], "macOS arm64") {
		t.Fatalf("linux plan %+v warnings %v", linux.Runtimes, linux.Warnings)
	}
}

func TestEnsureMLXDirectoryAndModelConfig(t *testing.T) {
	cat, files := mlxCatalog(t, nil)
	hub := newFakeHF(t, files)
	srv := httptest.NewServer(hub)
	defer srv.Close()
	dir := t.TempDir()
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny-mlx", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	opts := Options{Dir: dir, Endpoint: srv.URL, CacheDir: hfCacheDir(t)}
	res, err := Ensure(context.Background(), plan, opts)
	if err != nil {
		t.Fatal(err)
	}
	if res.Path != filepath.Join(res.Dir, "model.safetensors") {
		t.Fatalf("weights path %s in %s", res.Path, res.Dir)
	}
	for name := range files {
		if _, err := os.Stat(filepath.Join(res.Dir, name)); err != nil {
			t.Fatalf("%s not installed: %v", name, err)
		}
	}
	// No MLX runtime on Linux: a ready config cannot be built.
	if _, err := res.ModelConfig("chat"); err == nil || !strings.Contains(err.Error(), "MLX runtime") {
		t.Fatalf("config without runtime: %v", err)
	}
	// As on a Mac after EnsureRuntime installed the pinned pair.
	lib := filepath.Join(dir, "lib", "mlx")
	res.Runtimes = []RuntimeResult{{Runtime: RuntimeMLX, Dir: lib, State: StateInstalled}}
	cfg, err := res.ModelConfig("chat")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ID != "chat" || cfg.Path != res.Dir || cfg.Options.Backend != infer.BackendMLX || cfg.Options.Library != lib {
		t.Fatalf("config %+v", cfg)
	}

	rep, err := Doctor(context.Background(), plan, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !rep.OK || len(rep.Files) != 4 {
		t.Fatalf("doctor %+v", rep)
	}
	// Second Ensure reuses the verified files without the network.
	hits := hub.hits.Load()
	if _, err := Ensure(context.Background(), plan, Options{Dir: dir, Offline: true, CacheDir: opts.CacheDir}); err != nil {
		t.Fatal(err)
	}
	if hub.hits.Load() != hits {
		t.Fatal("idempotent Ensure used the network")
	}
}

func TestDoctorRejectsUnservableMLXDirectory(t *testing.T) {
	// Pinned bytes that verify but describe an architecture the Go graph
	// does not recognise.
	cat, files := mlxCatalog(t, func(name string, body []byte) []byte {
		if name == "config.json" {
			return []byte(strings.Replace(string(body), `"Qwen2ForCausalLM"`, `"Gpt2LMHeadModel"`, 1))
		}
		return body
	})
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny-mlx", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	for _, f := range plan.Files {
		p := filepath.Join(dir, f.RelPath)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, files[f.Path], 0o644); err != nil {
			t.Fatal(err)
		}
	}
	rep, err := Doctor(context.Background(), plan, Options{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if rep.OK || len(rep.Errors) == 0 || !strings.Contains(strings.Join(rep.Errors, "\n"), "model directory") {
		t.Fatalf("doctor accepted an unservable directory: %+v", rep)
	}
}
