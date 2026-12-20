package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch/hubtest"
)

func TestCommittedManifest(t *testing.T) {
	path := filepath.Join("..", "..", "..", "internal", "model", "testdata", "tokenizer", "assets.json")
	m, err := loadManifest(path)
	if err != nil {
		t.Fatal(err)
	}
	var models []string
	for _, target := range m.Targets {
		models = append(models, target.Model)
		if strings.HasSuffix(strings.ToLower(target.Ref), ".json") {
			if _, err := os.Stat(filepath.Join(filepath.Dir(path), target.Ref)); err != nil {
				t.Errorf("%s: reference %s: %v", target.Model, target.Ref, err)
			}
		}
	}
	for _, want := range []string{
		"qwen2.5-7b-instruct", "qwen3-8b", "qwen3.5-27b",
		"llama-3.1-8b-instruct", "gemma-3-27b-it", "mistral-small-3.1-24b-instruct-2503",
	} {
		found := false
		for _, got := range models {
			found = found || got == want
		}
		if !found {
			t.Errorf("manifest lacks target %q (have %v)", want, models)
		}
	}
	if _, err := selectTargets(m, "qwen3-8b"); err != nil {
		t.Fatal(err)
	}
	if _, err := selectTargets(m, "no-such-model"); err == nil {
		t.Fatal("unknown model accepted")
	}
}

func TestManifestRejectsWeightFiles(t *testing.T) {
	valid := func() manifest {
		return manifest{Schema: 1, Targets: []target{{
			Model: "m", Ref: "m.json", Repo: "org/repo",
			Revision: strings.Repeat("a", 40),
			Files: map[string]string{
				"tokenizer.json":        strings.Repeat("b", 64),
				"tokenizer_config.json": strings.Repeat("c", 64),
			},
		}}}
	}
	if err := validateManifest(func() *manifest { m := valid(); return &m }()); err != nil {
		t.Fatalf("valid manifest rejected: %v", err)
	}
	for _, name := range []string{
		"model.safetensors", "weights.gguf", "pytorch_model.bin",
		"model.onnx", "model.pt", "pytorch_model.pth", "model.h5", "model.msgpack",
	} {
		m := valid()
		m.Targets[0].Files[name] = strings.Repeat("b", 64)
		if err := validateManifest(&m); err == nil {
			t.Errorf("weight file %q accepted", name)
		}
	}
	m := valid()
	delete(m.Targets[0].Files, "tokenizer_config.json")
	if err := validateManifest(&m); err == nil {
		t.Fatal("manifest without tokenizer_config.json accepted")
	}
	m = valid()
	m.Targets[0].Files["tokenizer.json"] = "not-a-digest"
	if err := validateManifest(&m); err == nil {
		t.Fatal("invalid digest accepted")
	}
	m = valid()
	m.Targets[0].Revision = "main"
	if err := validateManifest(&m); err == nil {
		t.Fatal("unpinned revision accepted")
	}
}

func digest(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func TestFetchFromMirrorAndOfflineCache(t *testing.T) {
	files := map[string]string{
		"tokenizer.json":        `{"model":{"type":"BPE"}}`,
		"tokenizer_config.json": `{"chat_template":"x"}`,
		"model.safetensors":     "weights must never be requested",
	}
	hub := hubtest.New("org/model", files)
	server := httptest.NewServer(hub)
	defer server.Close()

	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, "xdg"))
	t.Setenv("HF_HUB_CACHE", filepath.Join(home, "hub"))
	t.Setenv("HF_ENDPOINT", server.URL)
	t.Setenv("HF_HUB_OFFLINE", "")
	t.Setenv("HF_TOKEN", "")

	tt := target{
		Model: "test-model", Ref: "test.json", Repo: "org/model", Revision: hub.SHA,
		Files: map[string]string{
			"tokenizer.json":        digest(files["tokenizer.json"]),
			"tokenizer_config.json": digest(files["tokenizer_config.json"]),
		},
	}
	r, err := hfcache.New(hfcache.Options{MaxFileBytes: maxTokenizerFileBytes})
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := fetchTargets(context.Background(), r, []target{tt}, &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "source=download") {
		t.Fatalf("first fetch output = %q, want download", out.String())
	}
	if hub.Hits.Load() == 0 {
		t.Fatal("fake mirror was never contacted")
	}
	dir := filepath.Join(home, "hub", "models--org--model", "snapshots", hub.SHA)
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); !os.IsNotExist(err) {
		t.Fatalf("weights were downloaded or linked: err=%v", err)
	}
	if err := verifyTarget(dir, tt); err != nil {
		t.Fatalf("downloaded files failed verification: %v", err)
	}

	// Second run offline: the snapshot is complete, so no network request is
	// made and the digest verification still runs.
	hub.Hits.Store(0)
	offline, err := hfcache.New(hfcache.Options{Offline: true, MaxFileBytes: maxTokenizerFileBytes})
	if err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := fetchTargets(context.Background(), offline, []target{tt}, &out); err != nil {
		t.Fatal(err)
	}
	if hub.Hits.Load() != 0 {
		t.Fatalf("offline cache hit contacted the mirror %d times", hub.Hits.Load())
	}
	if !strings.Contains(out.String(), "source=cache") {
		t.Fatalf("offline output = %q, want cache", out.String())
	}

	// A cached file whose contents no longer match the pinned digest fails.
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := fetchTargets(context.Background(), offline, []target{tt}, &bytes.Buffer{}); err == nil {
		t.Fatal("digest mismatch was not reported")
	}
}
