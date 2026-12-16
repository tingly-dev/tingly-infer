package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestResolveAssets(t *testing.T) {
	rel := &release{Tag: "b20000", Assets: []releaseAsset{
		{Name: "llama-b20000-bin-ubuntu-x64.tar.gz"},
		{Name: "llama-b20000-bin-ubuntu-vulkan-x64.tar.gz"},
		{Name: "llama-b20000-bin-win-cpu-x64.zip"},
	}}
	got, err := resolveAssets(rel, "linux-amd64-cpu", "b20000")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Name != "llama-b20000-bin-ubuntu-x64.tar.gz" {
		t.Fatalf("got %+v", got)
	}
	if _, err := resolveAssets(rel, "linux-amd64-cpu", "b19999"); err == nil {
		t.Fatal("accepted a release with renamed assets")
	}
	if _, err := resolveAssets(rel, "plan9-amd64-cpu", "b20000"); err == nil {
		t.Fatal("accepted an unknown target")
	}
}

func TestPublishedAndExplicitDigest(t *testing.T) {
	sum := sha256.Sum256([]byte("archive"))
	digest := hex.EncodeToString(sum[:])
	a := releaseAsset{Digest: "sha256:" + digest}
	if got := publishedDigest(a); got != digest {
		t.Fatalf("publishedDigest = %q", got)
	}
	if got := publishedDigest(releaseAsset{Digest: "not-a-digest"}); got != "" {
		t.Fatal("accepted a malformed release digest")
	}
	if got, err := checkExplicitDigest("", digest); err != nil || got != digest {
		t.Fatalf("checkExplicitDigest: %q %v", got, err)
	}
	if got, err := checkExplicitDigest(digest, digest); err != nil || got != digest {
		t.Fatalf("matching explicit digest: %q %v", got, err)
	}
	if _, err := checkExplicitDigest(strings.Repeat("0", 64), digest); err == nil {
		t.Fatal("accepted a mismatched explicit digest")
	}
	if _, err := checkExplicitDigest("abc", ""); err == nil {
		t.Fatal("accepted a short explicit digest")
	}
	if _, err := checkExplicitDigest(strings.Repeat("z", 64), ""); err == nil {
		t.Fatal("accepted a non-hex explicit digest")
	}
}

func TestFetchArchiveVerifies(t *testing.T) {
	body := []byte("candidate-archive")
	sum := sha256.Sum256(body)
	digest := hex.EncodeToString(sum[:])
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write(body)
	}))
	defer srv.Close()
	a := releaseAsset{Name: "llama.tar.gz", Size: int64(len(body)), URL: srv.URL, Digest: "sha256:" + digest}
	dir := t.TempDir()
	path, err := fetchArchive(t.Context(), a, digest, dir)
	if err != nil {
		t.Fatal(err)
	}
	// A second call must reuse the verified file instead of downloading.
	srv.Close()
	if _, err := fetchArchive(t.Context(), a, digest, dir); err != nil {
		t.Fatal(err)
	}
	if filepath.Base(path) != a.Name {
		t.Fatalf("path %q", path)
	}
	if _, err := fetchArchive(t.Context(), a, strings.Repeat("0", 64), dir); err == nil {
		t.Fatal("accepted the wrong digest")
	}
}

func TestParseExports(t *testing.T) {
	nm := "llama_model_free T 27a0b0 40\nllama_model_load_from_file T 27b000 500\nllama_internal_data D 27c000 8\n"
	got := parseExports(nm, "linux")
	for _, sym := range []string{"llama_model_free", "llama_model_load_from_file", "llama_internal_data"} {
		if _, ok := got[sym]; !ok {
			t.Fatalf("missing %s in %+v", sym, got)
		}
	}
	dump := `
File Type: DLL
    ordinal hint RVA      name
          1    0 00001000 llama_model_free
          2    1 00002000 mtmd_init_from_file
`
	wgot := parseExports(dump, "windows")
	if _, ok := wgot["llama_model_free"]; !ok {
		t.Fatalf("dumpbin parse: %+v", wgot)
	}
	if _, ok := wgot["mtmd_init_from_file"]; !ok {
		t.Fatalf("dumpbin parse: %+v", wgot)
	}
}

func TestFileDigestRejectsSizeChange(t *testing.T) {
	body := []byte("abc")
	sum := sha256.Sum256(body)
	digest := hex.EncodeToString(sum[:])
	path := filepath.Join(t.TempDir(), "a")
	if err := os.WriteFile(path, body, 0644); err != nil {
		t.Fatal(err)
	}
	if ok, err := fileDigest(path, 3, digest); err != nil || !ok {
		t.Fatalf("fileDigest = %v %v", ok, err)
	}
	if ok, _ := fileDigest(path, 4, digest); ok {
		t.Fatal("accepted a size mismatch")
	}
}

func TestLibraryFile(t *testing.T) {
	cases := map[string]string{
		"linux-amd64-cpu":    "libllama.so",
		"darwin-arm64-metal": "libllama.dylib",
		"windows-amd64-cpu":  "llama.dll",
	}
	for target, want := range cases {
		got, err := libraryFile(target, "llama")
		if err != nil || got != want {
			t.Fatalf("%s: %q %v", target, got, err)
		}
	}
	if _, err := libraryFile("plan9", "llama"); err == nil {
		t.Fatal("accepted an unknown OS")
	}
}

func TestIntegrationCommandsQuotesNothing(t *testing.T) {
	o := options{model: "qwen.gguf", soakDuration: 60_000_000_000}
	plan := integrationPlan(o, "/tmp/lib")
	if len(plan.Steps) != 2 || !strings.Contains(plan.Steps[0].Command, "YZMA_LIB=/tmp/lib") ||
		!strings.Contains(plan.Steps[1].Command, "-duration 1m0s") {
		t.Fatalf("plan %+v", plan)
	}
	if fmt.Sprint(plan.Steps[0].Status) != "SKIP" {
		t.Fatal("planned commands must not claim to have run")
	}
}
