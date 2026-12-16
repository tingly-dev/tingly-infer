package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestGoldenTiny pins the exact generated Go for a small header excerpt.
func TestGoldenTiny(t *testing.T) {
	m, err := loadManifest("testdata/tiny.yaml")
	if err != nil {
		t.Fatal(err)
	}
	fresh, p, err := compute(m, "testdata")
	if err != nil {
		t.Fatal(err)
	}
	src, err := generate(fresh, p, "tiny")
	if err != nil {
		t.Fatal(err)
	}
	want, err := os.ReadFile("testdata/tiny.golden.go")
	if err != nil {
		t.Fatal(err)
	}
	if string(src) != string(want) {
		t.Fatalf("generated output differs from testdata/tiny.golden.go\n--- got ---\n%s", src)
	}
}

// TestManifestMatchesHeaders re-derives the public contract from the pinned
// headers. It fails when a symbol signature, struct layout or enum value in
// llama/headers changed without regenerating llama/surface.yaml.
func TestManifestMatchesHeaders(t *testing.T) {
	const path = "../../llama/surface.yaml"
	m, err := loadManifest(path)
	if err != nil {
		t.Fatal(err)
	}
	fresh, _, err := compute(m, filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	if !equalManifests(m, fresh) {
		t.Fatalf("surface.yaml is stale: %s\nrun: go run ./script/llamagen -update", diffManifests(m, fresh))
	}
	if len(fresh.Symbols) == 0 || len(fresh.Structs) == 0 {
		t.Fatal("manifest parsed to an empty surface")
	}
}

// TestSignatureChangeDetected proves that a changed C signature changes both
// the hash and the human-readable diff used by the manifest test.
func TestSignatureChangeDetected(t *testing.T) {
	oldManifest, err := loadManifest("testdata/tiny.yaml")
	if err != nil {
		t.Fatal(err)
	}
	old, _, err := compute(oldManifest, "testdata")
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	header, err := os.ReadFile("testdata/tiny.h")
	if err != nil {
		t.Fatal(err)
	}
	changed := strings.Replace(string(header), "int32_t tiny_decode", "int64_t tiny_decode", 1)
	if changed == string(header) {
		t.Fatal("test header does not contain the expected declaration")
	}
	if err := os.WriteFile(filepath.Join(dir, "tiny.h"), []byte(changed), 0o644); err != nil {
		t.Fatal(err)
	}
	fresh := *oldManifest
	fresh.Headers = []Header{{Path: "tiny.h"}}
	fresh.Enums = nil
	fresh.Defines = nil
	got, _, err := compute(&fresh, dir)
	if err != nil {
		t.Fatal(err)
	}
	if got.Symbols[0].Hash == "" {
		t.Fatal("no hash computed")
	}
	if equalManifests(old, got) {
		t.Fatal("signature change was not detected")
	}
	if diff := diffManifests(old, got); !strings.Contains(diff, "tiny_decode") {
		t.Fatalf("diff does not name the changed symbol: %q", diff)
	}
}

// TestHeaderChangeDetected proves the diff names a header digest change even
// when every symbol signature and struct layout stays the same.
func TestHeaderChangeDetected(t *testing.T) {
	oldManifest, err := loadManifest("testdata/tiny.yaml")
	if err != nil {
		t.Fatal(err)
	}
	old, _, err := compute(oldManifest, "testdata")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	header, err := os.ReadFile("testdata/tiny.h")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tiny.h"), append(header, []byte("\n/* changed */\n")...), 0o644); err != nil {
		t.Fatal(err)
	}
	fresh := *oldManifest
	fresh.Headers = []Header{{Path: "tiny.h"}}
	fresh.Enums = nil
	fresh.Defines = nil
	got, _, err := compute(&fresh, dir)
	if err != nil {
		t.Fatal(err)
	}
	if diff := diffManifests(old, got); !strings.Contains(diff, "header changed") {
		t.Fatalf("diff does not name the header change: %q", diff)
	}
}

// TestMissingSymbol checks the error a manifest with an unknown name produces.
func TestMissingSymbol(t *testing.T) {
	m := &Manifest{
		Version:        "test",
		LibraryVersion: "test-1",
		Headers:        []Header{{Path: "tiny.h"}},
		Symbols:        []Symbol{{Name: "tiny_absent"}},
	}
	_, _, err := compute(m, "testdata")
	if err == nil || !strings.Contains(err.Error(), "tiny_absent") {
		t.Fatalf("err = %v, want a missing-symbol error naming tiny_absent", err)
	}
}
