package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func writeFixture(t *testing.T, dir, name, body string) {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0644); err != nil {
		t.Fatal(err)
	}
}

func TestGenerateManifestClassifiesPrepBlocks(t *testing.T) {
	dir := t.TempDir()
	writeFixture(t, dir, "pkg/llama/model.go", `
func loadModelFuncs(lib loader.Lib) error {
	if a, err = lib.Prep("llama_required", &ffi.TypeVoid); err != nil {
		return loadError("llama_required", err)
	}
	if b, err = lib.Prep("llama_optional", &ffi.TypeVoid); err != nil {
		return nil
	}
	if c, err = lib.Prep("llama_multiline", &ffi.TypeVoid,
		&ffi.TypePointer); err != nil {

		return loadError("llama_multiline", err)
	}
	return nil
}
`)
	writeFixture(t, dir, "pkg/llama/ggml.go", `
func loadGGML(lib loader.Lib) error {
	if a, err = lib.Prep("ggml_backend_dev_count", &ffi.TypeVoid); err != nil {
		return loadError("ggml_backend_dev_count", err)
	}
	return nil
}
`)
	writeFixture(t, dir, "pkg/llama/ggml_base.go", `
func loadGGMLBase(lib loader.Lib) error {
	if a, err = lib.Prep("ggml_backend_buffer_type", &ffi.TypeVoid); err != nil {
		return loadError("ggml_backend_buffer_type", err)
	}
	return nil
}
`)
	writeFixture(t, dir, "pkg/mtmd/loader.go", `
func loadFuncs(lib loader.Lib) error {
	hasStaging = false
	prepStaging(lib, &fn, []string{
		"mtmd_staging_c",
		"?mtmd_staging_win@@YAXXZ",
	}, &ffi.TypeVoid)
	if a, err = lib.Prep("mtmd_required", &ffi.TypeVoid); err != nil {
		return loadError("mtmd_required", err)
	}
	return nil
}
`)
	m, err := generateManifest(dir, "b100", "v1")
	if err != nil {
		t.Fatal(err)
	}
	if got := m.Libraries["llama"].Required; !reflect.DeepEqual(got, []string{"llama_multiline", "llama_required"}) {
		t.Fatalf("llama required = %v", got)
	}
	if got := m.Libraries["llama"].Optional; !reflect.DeepEqual(got, []string{"llama_optional"}) {
		t.Fatalf("llama optional = %v", got)
	}
	if got := m.Libraries["ggml"].Required; !reflect.DeepEqual(got, []string{"ggml_backend_dev_count"}) {
		t.Fatalf("ggml = %v", got)
	}
	if got := m.Libraries["mtmd"].Optional; !reflect.DeepEqual(got, []string{"mtmd_staging_c"}) {
		t.Fatalf("mtmd optional = %v", got)
	}
}

// TestManifestMatchesYzmaSource keeps the committed manifest in step with the
// yzma version pinned in go.mod. It skips when the module source is not in the
// local module cache, so offline test runs still pass.
func TestManifestMatchesYzmaSource(t *testing.T) {
	dir, version, err := yzmaModule()
	if err != nil {
		t.Skip("yzma source unavailable:", err)
	}
	generated, err := generateManifest(dir, pinVersion, version)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join("manifest", "symbols.json"))
	if err != nil {
		t.Fatal(err)
	}
	var committed symManifest
	if err := json.Unmarshal(data, &committed); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(generated, &committed) {
		t.Fatalf("manifest is stale for yzma %s; run go run ./script/llamaupgrade -emit-manifest", version)
	}
}

func TestWriteAndLoadManifest(t *testing.T) {
	m := &symManifest{Pin: "b1", Yzma: "v1", Libraries: map[string]symSet{
		"llama": {Required: []string{"a"}, Optional: []string{}},
	}}
	path := filepath.Join(t.TempDir(), "nested", "symbols.json")
	if err := writeManifest(path, m); err != nil {
		t.Fatal(err)
	}
	got, err := loadManifest(path)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(m, got) {
		t.Fatalf("roundtrip %+v != %+v", m, got)
	}
}

func TestUninspectedLibraryIsABlocker(t *testing.T) {
	blockers, caveats := symbolVerdict([]symbolDiff{{Library: "mtmd", LoadError: "libmtmd.so: no such file"}})
	if len(blockers) != 1 || len(caveats) != 0 {
		t.Fatalf("blockers=%v caveats=%v", blockers, caveats)
	}
}
