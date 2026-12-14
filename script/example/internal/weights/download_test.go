package weights

import (
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestDownloadRejectsCorruptionAndOverwrite(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "qwen.gguf")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("bad checkpoint")) }))
	defer server.Close()
	if err := Download(path, server.URL, "invalid", 100); err == nil {
		t.Fatal("accepted bad checksum")
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 0 {
		t.Fatal(files, err)
	}
	if err := os.WriteFile(path, []byte("existing"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := Download(path, server.URL, "invalid", 100); err == nil {
		t.Fatal("accepted existing path")
	}
	if got, err := os.ReadFile(path); err != nil || string(got) != "existing" {
		t.Fatal(string(got), err)
	}
}

func TestDownloadPublishesOnlyExactBytes(t *testing.T) {
	const data = "example checkpoint"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, data) }))
	defer server.Close()
	path := filepath.Join(t.TempDir(), "model.gguf")
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(data)))
	if err := Download(path, server.URL, digest, int64(len(data)-2)); err == nil {
		t.Fatal("accepted oversized checkpoint")
	}
	if err := Download(path, server.URL, digest, int64(len(data))); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil || string(b) != data {
		t.Fatal(err)
	}
}
