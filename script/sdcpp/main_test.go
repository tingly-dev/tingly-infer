package main

import (
	"archive/zip"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
)

func TestDownload(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "pack") }))
	defer s.Close()
	a := asset{"test", 4, fmt.Sprintf("%x", sha256.Sum256([]byte("pack")))}
	path := filepath.Join(t.TempDir(), "archive")
	if err := download(s.URL, path, a); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []asset{{"test", 3, a.sha256}, {"test", 5, a.sha256}, {"test", 4, "wrong"}} {
		if err := download(s.URL, path, bad); err == nil {
			t.Fatal("accepted", bad)
		}
	}
}

// addLink writes a zip symlink whose content is the link target.
func addLink(t *testing.T, z *zip.Writer, name, target string) {
	t.Helper()
	h := &zip.FileHeader{Name: name, Method: zip.Store}
	h.SetMode(os.ModeSymlink | 0o777)
	w, err := z.CreateHeader(h)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte(target)); err != nil {
		t.Fatal(err)
	}
}

func TestZIPSymlinksAndReceipt(t *testing.T) {
	file2, err := os.CreateTemp(t.TempDir(), "*.zip")
	if err != nil {
		t.Fatal(err)
	}
	z := zip.NewWriter(file2)
	for _, f := range []struct{ name, body string }{{"libstable-diffusion.so", "sd"}, {"libggml.so.1.0.0", "ggml"}, {"sd-cli", "bin"}} {
		w, err := z.Create("release/" + f.name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(f.body)); err != nil {
			t.Fatal(err)
		}
	}
	addLink(t, z, "release/libggml.so.1", "libggml.so.1.0.0")
	addLink(t, z, "release/libggml.so", "libggml.so.1")
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	file2.Close()

	dir := t.TempDir()
	if err := extract(file2.Name(), dir); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Lstat(filepath.Join(dir, "sd-cli")); !os.IsNotExist(err) {
		t.Fatal("unexpected executable")
	}
	link, err := os.Readlink(filepath.Join(dir, "libggml.so"))
	if err != nil || link != "libggml.so.1" {
		t.Fatalf("symlink not preserved: %q %v", link, err)
	}
	const target = "linux-amd64-cpu"
	if err := sdcpppack.Seal(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := sdcpppack.Verify(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "libggml.so.1.0.0"), []byte("changed"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := sdcpppack.Verify(dir, target); err == nil {
		t.Fatal("accepted modified library")
	}
}

func TestInvalidLinks(t *testing.T) {
	for _, tc := range []struct{ name, target string }{
		{"libggml.so", "../../etc/passwd"},
		{"libggml.so", "missing.so"},
		{"libggml.so", "sd-cli"},
	} {
		file, err := os.CreateTemp(t.TempDir(), "*.zip")
		if err != nil {
			t.Fatal(err)
		}
		z := zip.NewWriter(file)
		w, err := z.Create("libstable-diffusion.so")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte("sd")); err != nil {
			t.Fatal(err)
		}
		addLink(t, z, tc.name, tc.target)
		if err := z.Close(); err != nil {
			t.Fatal(err)
		}
		file.Close()
		if err := extract(file.Name(), t.TempDir()); err == nil {
			t.Fatalf("accepted %s -> %s", tc.name, tc.target)
		}
	}
}

func TestTargets(t *testing.T) {
	for key, assets := range packages {
		if len(assets) == 0 || len(assets[0].sha256) != 64 || assets[0].size < 1 {
			t.Fatal(key, assets)
		}
		switch key {
		case "linux-amd64-cpu", "linux-amd64-amd", "darwin-arm64-metal", "darwin-arm64-cpu",
			"windows-amd64-cpu", "windows-amd64-amd":
		default:
			t.Fatalf("unexpected target %q", key)
		}
	}
	for _, target := range []string{"linux-amd64-cpu", "darwin-arm64-metal", "windows-amd64-cpu"} {
		if sdcpppack.LibraryName(target) == "" {
			t.Fatal(target)
		}
	}
}

func TestArchiveCache(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.zip")
	a := asset{"test.zip", 4, fmt.Sprintf("%x", sha256.Sum256([]byte("pack")))}
	for _, data := range []string{"partial", "xxxx"} {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "pack") }))
		err := download(s.URL, path, a)
		s.Close()
		if err != nil {
			t.Fatal(err)
		}
		if err := download("offline", path, a); err != nil {
			t.Fatal(err)
		}
	}
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "oops") }))
	defer bad.Close()
	changed := asset{"test.zip", 4, fmt.Sprintf("%x", sha256.Sum256([]byte("next")))}
	if err := download(bad.URL, path, changed); err == nil {
		t.Fatal("accepted wrong digest")
	}
	if err := download("offline", path, a); err != nil {
		t.Fatal("lost original archive:", err)
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 1 {
		t.Fatal("temporary archive leaked", files, err)
	}
}

func TestInstallOffline(t *testing.T) {
	t.Chdir(t.TempDir())
	const target = "linux-amd64-cpu"
	dir := sdcpppack.Dir(target)
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "libstable-diffusion.so"), []byte("lib"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := sdcpppack.Seal(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := install(target); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "libstable-diffusion.so"), []byte("bad"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := install(target); err == nil {
		t.Fatal("accepted modified installation")
	}
	if !strings.HasPrefix(dir, filepath.Join("lib", "sdcpp")) {
		t.Fatal(dir)
	}
}
