package main

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/llamapack"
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

func TestZIPAndReceipt(t *testing.T) {
	file, err := os.CreateTemp(t.TempDir(), "*.zip")
	if err != nil {
		t.Fatal(err)
	}
	z := zip.NewWriter(file)
	for _, name := range []string{"bin/llama.dll", "bin/ggml.dll", "bin/llama.exe"} {
		entry, err := z.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := entry.Write([]byte("lib")); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	file.Close()
	dir := t.TempDir()
	if err := extract(file.Name(), dir); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "llama.exe")); !os.IsNotExist(err) {
		t.Fatal("unexpected executable")
	}
	const target = "windows-amd64-cpu"
	if err := llamapack.Seal(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := llamapack.Verify(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "ggml.dll"), []byte("changed"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := llamapack.Verify(dir, target); err == nil {
		t.Fatal("accepted modified plugin")
	}
}

func TestTARLinks(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "*.tar.gz")
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(f)
	w := tar.NewWriter(gz)
	for _, h := range []tar.Header{
		{Name: "pack/libllama.so", Typeflag: tar.TypeSymlink, Linkname: "libllama.so.1"},
		{Name: "pack/libllama.so.1", Typeflag: tar.TypeSymlink, Linkname: "libllama.so.1.2"},
		{Name: "pack/libllama.so.1.2", Typeflag: tar.TypeReg, Size: 0},
	} {
		if err := w.WriteHeader(&h); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	f.Close()
	dir := t.TempDir()
	if err := extract(f.Name(), dir); err != nil {
		t.Fatal(err)
	}
	if err := llamapack.Seal(dir, "linux-amd64-cpu"); err != nil {
		t.Fatal(err)
	}
	if err := writeFile(dir, "../outside.so", strings.NewReader("")); err == nil {
		t.Fatal("accepted traversal")
	}
}

func TestTargets(t *testing.T) {
	if err := validateManifest(packages); err != nil {
		t.Fatal(err)
	}
	if got, want := releaseURL("cudart-llama-bin-win-cuda-12.4-x64.zip"), "https://github.com/ggml-org/llama.cpp/releases/download/b13171/cudart-llama-bin-win-cuda-12.4-x64.zip"; got != want {
		t.Fatalf("releaseURL = %q, want %q", got, want)
	}
}

// TestExpectedAssets pins the naming scheme itself, including the Windows
// cudart form (no build number in the name) that differs from Linux.
func TestExpectedAssets(t *testing.T) {
	cases := map[string][]string{
		"linux-amd64-cpu":   {"llama-b13171-bin-ubuntu-x64.tar.gz"},
		"linux-arm64-amd":   {"llama-b13171-bin-ubuntu-vulkan-arm64.tar.gz"},
		"windows-amd64-cpu": {"llama-b13171-bin-win-cpu-x64.zip"},
		"darwin-arm64-metal": {
			"llama-b13171-bin-macos-arm64.tar.gz",
		},
		"windows-amd64-cuda": {
			"llama-b13171-bin-win-cuda-12.4-x64.zip",
			"cudart-llama-bin-win-cuda-12.4-x64.zip",
		},
		"windows-arm64-cuda": {
			"llama-b13171-bin-win-cuda-13.5-arm64.zip",
			"cudart-llama-bin-win-cuda-13.5-arm64.zip",
		},
		"linux-amd64-cuda": {
			"llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
			"cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
		},
	}
	for target, want := range cases {
		got, err := expectedAssets(target)
		if err != nil {
			t.Errorf("%s: %v", target, err)
			continue
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s: got %v, want %v", target, got, want)
		}
	}
	for _, target := range []string{"darwin-amd64-cuda", "windows-amd64-metal", "aix-amd64-cpu", "linux-amd64-tpu"} {
		if _, err := expectedAssets(target); err == nil {
			t.Errorf("%s: accepted invalid target", target)
		}
	}
}

// TestManifestRejectsWrongName proves the offline check catches the reported
// typo: a Windows cudart archive without the -x64 suffix.
func TestManifestRejectsWrongName(t *testing.T) {
	broken := make(map[string][]asset, len(packages))
	for target, assets := range packages {
		broken[target] = slices.Clone(assets)
	}
	broken["windows-amd64-cuda"][1].name = "cudart-llama-bin-win-cuda-12.4.zip"
	if err := validateManifest(broken); err == nil {
		t.Fatal("accepted misnamed Windows cudart archive")
	}
	broken["windows-amd64-cuda"][1].name = "cudart-llama-bin-win-cuda-12.4-x64.zip"
	broken["windows-amd64-cuda"][1].sha256 = strings.ToUpper(broken["windows-amd64-cuda"][1].sha256)
	if err := validateManifest(broken); err == nil {
		t.Fatal("accepted non-canonical SHA-256")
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
	const target = "windows-amd64-cpu"
	dir := llamapack.Dir(target)
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "llama.dll"), []byte("lib"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := llamapack.Seal(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := install(target); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "llama.dll"), []byte("bad"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := install(target); err == nil {
		t.Fatal("accepted modified installation")
	}
}
