package whisperpack

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/installpack"
)

func TestDownload(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "pack") }))
	defer s.Close()
	a := Asset{"test", 4, fmt.Sprintf("%x", sha256.Sum256([]byte("pack")))}
	path := filepath.Join(t.TempDir(), "archive")
	if _, err := installpack.Download(context.Background(), s.Client(), s.URL, path, a.Name, a.Size, a.SHA256, false, nil); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []Asset{{"test", 3, a.SHA256}, {"test", 5, a.SHA256}, {"test", 4, "wrong"}} {
		if _, err := installpack.Download(context.Background(), s.Client(), s.URL, path, bad.Name, bad.Size, bad.SHA256, false, nil); err == nil {
			t.Fatal("accepted", bad)
		}
	}
}

type tarEntry struct {
	name, body, link string
	linkType         bool
}

func makeTarGz(t *testing.T, entries []tarEntry) string {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for _, e := range entries {
		h := &tar.Header{Name: "whisper-bin/" + e.name, Mode: 0644}
		if e.linkType {
			h.Typeflag = tar.TypeSymlink
			h.Linkname = e.link
			h.Mode = 0777
		} else {
			h.Typeflag = tar.TypeReg
			h.Size = int64(len(e.body))
		}
		if err := tw.WriteHeader(h); err != nil {
			t.Fatal(err)
		}
		if !e.linkType {
			if _, err := tw.Write([]byte(e.body)); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "release.tar.gz")
	if err := os.WriteFile(path, buf.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestExtractTarGz(t *testing.T) {
	dir := t.TempDir()
	archive := makeTarGz(t, []tarEntry{
		{name: "libwhisper.so.1.9.6", body: "whisper"},
		{name: "libwhisper.so.1", link: "libwhisper.so.1.9.6", linkType: true},
		{name: "libwhisper.so", link: "libwhisper.so.1", linkType: true},
		{name: "libggml.so.1.0.0", body: "ggml"},
		{name: "libggml.so", link: "libggml.so.1.0.0", linkType: true},
		{name: "libggml-cpu-x64.so", body: "cpu"},
		{name: "whisper-cli", body: "executable"},
		{name: "LICENSE", body: "MIT"},
	})
	const target = "linux-amd64-cpu"
	if err := extract(archive, dir, target); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Lstat(filepath.Join(dir, "whisper-cli")); !os.IsNotExist(err) {
		t.Fatal("unexpected executable")
	}
	link, err := os.Readlink(filepath.Join(dir, "libwhisper.so"))
	if err != nil || link != "libwhisper.so.1" {
		t.Fatalf("symlink not preserved: %q %v", link, err)
	}
	if got, err := os.ReadFile(filepath.Join(dir, "LICENSE")); err != nil || string(got) != "MIT" {
		t.Fatalf("license = %q %v", got, err)
	}
	if err := Seal(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := Verify(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "libggml.so.1.0.0"), []byte("changed"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := Verify(dir, target); err == nil {
		t.Fatal("accepted modified library")
	}
}

func TestExtractZip(t *testing.T) {
	var buf bytes.Buffer
	z := zip.NewWriter(&buf)
	for _, e := range []struct{ name, body string }{
		{"Release/whisper.dll", "whisper"},
		{"Release/ggml.dll", "ggml"},
		{"Release/ggml-cpu-x64.dll", "cpu"},
		{"Release/llama.dll", "other engine"},
		{"Release/whisper-cli.exe", "executable"},
		{"Release/SDL2.dll", "unrelated"},
	} {
		w, err := z.Create(e.name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(e.body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "release.zip")
	if err := os.WriteFile(path, buf.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	const target = "windows-amd64-cpu"
	if err := extract(path, dir, target); err != nil {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	want := []string{"ggml-cpu-x64.dll", "ggml.dll", "whisper.dll"}
	if strings.Join(names, ",") != strings.Join(want, ",") {
		t.Fatalf("extracted %v, want %v", names, want)
	}
	if err := ensureLicense(dir); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "LICENSE")); err != nil {
		t.Fatalf("license not written for an archive without one: %v", err)
	}
	if err := Seal(dir, target); err != nil {
		t.Fatal(err)
	}
}

func TestEnsureLicense(t *testing.T) {
	dir := t.TempDir()
	if err := ensureLicense(dir); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "LICENSE"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(data), "MIT License") {
		t.Fatalf("license = %q", data)
	}
	if err := ensureLicense(dir); err != nil {
		t.Fatal(err)
	}
	// An archive-provided license is never overwritten.
	custom := filepath.Join(dir, "LICENSE.upstream")
	if err := os.WriteFile(custom, []byte("upstream"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(dir, "LICENSE")); err != nil {
		t.Fatal(err)
	}
	if err := ensureLicense(dir); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "LICENSE")); !os.IsNotExist(err) {
		t.Fatal("overwrote an existing license file")
	}
}

func TestInvalidLinks(t *testing.T) {
	for _, tc := range []tarEntry{
		{name: "libggml.so", link: "../../etc/passwd", linkType: true},
		{name: "libggml.so", link: "missing.so", linkType: true},
		{name: "libggml.so", link: "whisper-cli", linkType: true},
	} {
		archive := makeTarGz(t, []tarEntry{
			{name: "libwhisper.so", body: "whisper"},
			{name: "whisper-cli", body: "excluded"},
			tc,
		})
		if err := extract(archive, t.TempDir(), "linux-amd64-cpu"); err == nil {
			t.Fatalf("accepted %s -> %s", tc.name, tc.link)
		}
	}
}

func TestTargets(t *testing.T) {
	var keys []string
	for key, assets := range Packages {
		keys = append(keys, key)
		if len(assets) == 0 || len(assets[0].SHA256) != 64 || assets[0].Size < 1 {
			t.Fatal(key, assets)
		}
	}
	want := append([]string(nil), Targets...)
	slices.Sort(keys)
	slices.Sort(want)
	if got := strings.Join(keys, ","); got != strings.Join(want, ",") {
		t.Fatalf("packages = %v, Targets = %v", keys, want)
	}
	for _, target := range append(append([]string(nil), Targets...), "darwin-arm64-cpu") {
		if LibraryName(target) == "" || GgmlName(target) == "" {
			t.Fatal(target)
		}
	}
}

func TestDarwinMessage(t *testing.T) {
	msg := DarwinMessage("darwin-arm64-cpu")
	for _, want := range []string{SourceCommit, "darwin-arm64-cpu", "WHISPER_LIB"} {
		if !strings.Contains(msg, want) {
			t.Errorf("recipe does not mention %q", want)
		}
	}
}

// offlineRelease makes every archive download fail fast. Tests that seed the
// cache use it so a cache regression fails locally instead of reaching GitHub.
func offlineRelease(t *testing.T) {
	t.Helper()
	saved := ReleaseURL
	ReleaseURL = func(string) string { return "http://127.0.0.1:1/offline" }
	t.Cleanup(func() { ReleaseURL = saved })
}

// seedArchive points target at one tiny archive built locally and seeded in
// the cache, so install() can run without network access.
func seedArchive(t *testing.T, target, archive string, data []byte) {
	t.Helper()
	offlineRelease(t)
	saved, ok := Packages[target]
	Packages[target] = []Asset{{archive, int64(len(data)), fmt.Sprintf("%x", sha256.Sum256(data))}}
	t.Cleanup(func() {
		if ok {
			Packages[target] = saved
		} else {
			delete(Packages, target)
		}
	})
	cache := filepath.Join(filepath.Dir(Dir(target)), ".archives")
	if err := os.MkdirAll(cache, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cache, archive), data, 0644); err != nil {
		t.Fatal(err)
	}
}

func TestInstallOffline(t *testing.T) {
	t.Chdir(t.TempDir())
	const target = "linux-amd64-cpu"
	archive := makeTarGz(t, []tarEntry{
		{name: "libwhisper.so.1.9.6", body: "whisper"},
		{name: "libwhisper.so", link: "libwhisper.so.1.9.6", linkType: true},
		{name: "libggml.so.1.0.0", body: "ggml"},
		{name: "libggml.so", link: "libggml.so.1.0.0", linkType: true},
	})
	data, err := os.ReadFile(archive)
	if err != nil {
		t.Fatal(err)
	}
	seedArchive(t, target, "release.tar.gz", data)
	if _, err := Install(context.Background(), target, InstallOptions{NoRepair: true}); err != nil {
		t.Fatal(err)
	}
	dir := Dir(target)
	if err := Verify(dir, target); err != nil {
		t.Fatal(err)
	}
	before, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Install(context.Background(), target, InstallOptions{}); err != nil {
		t.Fatal(err)
	}
	after, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !os.SameFile(before, after) {
		t.Fatal("clean installation was replaced")
	}

	// A tampered library is refused without -repair and replaced with it.
	if err := os.WriteFile(filepath.Join(dir, "libwhisper.so.1.9.6"), []byte("bad"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := Install(context.Background(), target, InstallOptions{NoRepair: true}); err == nil {
		t.Fatal("accepted modified installation")
	}
	if _, err := Install(context.Background(), target, InstallOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := Verify(dir, target); err != nil {
		t.Fatal(err)
	}
	backups, err := filepath.Glob(dir + ".invalid-*")
	if err != nil || len(backups) == 0 {
		t.Fatalf("repair kept no backup: %v %v", backups, err)
	}
}

func TestInstallUnknownTarget(t *testing.T) {
	t.Chdir(t.TempDir())
	if _, err := Install(context.Background(), "plan9-amd64-cpu", InstallOptions{NoRepair: true}); err == nil {
		t.Fatal("accepted unknown target")
	}
	if _, err := Install(context.Background(), "darwin-arm64-cpu", InstallOptions{NoRepair: true}); err == nil {
		t.Fatal("accepted unsupported target")
	}
}

// TestReceiptIsJSON guards the on-disk receipt shape doctor and Verify share.
func TestReceiptIsJSON(t *testing.T) {
	dir := t.TempDir()
	archive := makeTarGz(t, []tarEntry{
		{name: "libwhisper.so", body: "whisper"},
		{name: "libggml.so", body: "ggml"},
	})
	if err := extract(archive, dir, "linux-amd64-cpu"); err != nil {
		t.Fatal(err)
	}
	if err := Seal(dir, "linux-amd64-cpu"); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, ".sha256.json"))
	if err != nil {
		t.Fatal(err)
	}
	var receipt map[string]string
	if err := json.Unmarshal(data, &receipt); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(receipt["libwhisper.so"], "sha256:") {
		t.Fatalf("receipt = %v", receipt)
	}
}
