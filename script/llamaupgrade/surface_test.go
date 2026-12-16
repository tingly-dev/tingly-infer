package main

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const surfaceFixture = `
version: b100
library_version: 1.2.3
headers:
  - path: headers/llama.h
    sha256: HEADER_SHA
symbols:
  - name: llama_model_free
    signature: void llama_model_free(struct llama_model*)
    hash: a
  - name: ggml_backend_dev_count
    signature: size_t ggml_backend_dev_count()
    hash: b
structs:
  - name: llama_batch
    size: 56
    align: 8
    fields:
      - name: n_tokens
        offset: 0
      - name: token
        offset: 8
`

func TestLoadSurfaceAndApply(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "surface.yaml")
	data := sha256.Sum256([]byte("header"))
	body := strings.ReplaceAll(surfaceFixture, "HEADER_SHA", hex.EncodeToString(data[:]))
	if err := os.WriteFile(path, []byte(body), 0644); err != nil {
		t.Fatal(err)
	}
	s, err := loadSurface(path)
	if err != nil {
		t.Fatal(err)
	}
	if s.Version != "b100" || len(s.Symbols) != 2 || len(s.Structs) != 1 {
		t.Fatalf("surface %+v", s)
	}
	m := &symManifest{Libraries: map[string]symSet{"llama": {}, "ggml": {}, "ggml-base": {}, "mtmd": {}}}
	applySurface(m, s)
	if !containsString(m.Libraries["llama"].Required, "llama_model_free") {
		t.Fatal("llama symbol not added")
	}
	if !containsString(m.Libraries["ggml"].Required, "ggml_backend_dev_count") {
		t.Fatal("ggml symbol not added")
	}
	fields := surfaceFields(s)
	if !containsString(fields["llama_batch"], "token") {
		t.Fatalf("fields %+v", fields)
	}
	// The manifest-only fields stay present when a surface is merged.
	if !containsString(fields["llama_model_params"], "load_mtp") {
		t.Fatal("base layout fields were dropped")
	}
}

func TestSurfaceHeaderAndLayoutProblems(t *testing.T) {
	s := &surfaceDoc{}
	s.Headers = append(s.Headers, struct {
		Path   string `yaml:"path"`
		SHA256 string `yaml:"sha256"`
	}{Path: "headers/llama.h", SHA256: "deadbeef"})
	s.Structs = append(s.Structs, struct {
		Name   string `yaml:"name"`
		Size   int    `yaml:"size"`
		Align  int    `yaml:"align"`
		Fields []struct {
			Name   string `yaml:"name"`
			Offset int    `yaml:"offset"`
			Size   int    `yaml:"size"`
		} `yaml:"fields"`
	}{Name: "llama_batch", Size: 56})
	s.Structs[0].Fields = append(s.Structs[0].Fields, struct {
		Name   string `yaml:"name"`
		Offset int    `yaml:"offset"`
		Size   int    `yaml:"size"`
	}{Name: "n_tokens", Offset: 0})

	mismatch, missing := surfaceHeaderProblems(s, map[string][]byte{"llama.h": []byte("x")})
	if len(mismatch) != 1 || len(missing) != 0 {
		t.Fatalf("header problems: mismatch=%v missing=%v", mismatch, missing)
	}
	if _, missing := surfaceHeaderProblems(s, nil); len(missing) != 1 {
		t.Fatalf("missing header not reported: %v", missing)
	}
	probe := map[string]string{"sizeof:llama_batch": "56", "offset:llama_batch.n_tokens": "0"}
	if got := surfaceLayoutProblems(s, probe); len(got) != 0 {
		t.Fatalf("unexpected layout problems %v", got)
	}
	probe["offset:llama_batch.n_tokens"] = "4"
	if got := surfaceLayoutProblems(s, probe); len(got) != 1 {
		t.Fatalf("stale offset accepted: %v", got)
	}
}
