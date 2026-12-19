package main

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/json"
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

// offlineRelease makes every archive download fail fast. Tests that seed the
// cache use it so a cache regression fails locally instead of reaching GitHub.
func offlineRelease(t *testing.T) {
	t.Helper()
	saved := releaseURL
	releaseURL = func(string) string { return "http://127.0.0.1:1/offline" }
	t.Cleanup(func() { releaseURL = saved })
}

// testManifest points target at one tiny archive built locally and seeded in
// the cache, so install() can run without network access. The pinned entry is
// restored when the test ends.
func testManifest(t *testing.T, target string, files map[string]string) {
	t.Helper()
	offlineRelease(t)
	var buf bytes.Buffer
	z := zip.NewWriter(&buf)
	for name, body := range files {
		entry, err := z.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := entry.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	data := buf.Bytes()
	const archive = "test-runtime.zip"
	saved, ok := packages[target]
	packages[target] = []asset{{archive, int64(len(data)), fmt.Sprintf("%x", sha256.Sum256(data))}}
	t.Cleanup(func() {
		if ok {
			packages[target] = saved
		} else {
			delete(packages, target)
		}
	})
	cache := filepath.Join(filepath.Dir(filepath.Dir(sdcpppack.Dir(target))), ".archives")
	if err := os.MkdirAll(cache, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cache, archive), data, 0644); err != nil {
		t.Fatal(err)
	}
}

func installOK(t *testing.T, target string) {
	t.Helper()
	if err := install(target, true); err != nil {
		t.Fatal(err)
	}
	if err := sdcpppack.Verify(sdcpppack.Dir(target), target); err != nil {
		t.Fatal(err)
	}
}

func invalidBackups(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(filepath.Dir(dir))
	if err != nil {
		t.Fatal(err)
	}
	prefix := filepath.Base(dir) + ".invalid-"
	var out []string
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), prefix) {
			out = append(out, filepath.Join(filepath.Dir(dir), entry.Name()))
		}
	}
	return out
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
	before, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := install(target, true); err != nil {
		t.Fatal(err)
	}
	after, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !os.SameFile(before, after) {
		t.Fatal("clean installation was replaced")
	}
	if backups := invalidBackups(t, dir); len(backups) != 0 {
		t.Fatalf("clean installation created backups: %v", backups)
	}
	if err := os.WriteFile(filepath.Join(dir, "libstable-diffusion.so"), []byte("bad"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := install(target, false); err == nil {
		t.Fatal("accepted modified installation")
	}
	if backups := invalidBackups(t, dir); len(backups) != 0 {
		t.Fatalf("-no-repair moved the installation: %v", backups)
	}
	if !strings.HasPrefix(dir, filepath.Join("lib", "sdcpp")) {
		t.Fatal(dir)
	}
}

// TestInstallRepairsDamage covers a missing file, a changed file and a tampered
// receipt: each must move the old directory aside and install a fresh copy.
func TestInstallRepairsDamage(t *testing.T) {
	const target = "linux-amd64-cpu"
	damages := map[string]func(t *testing.T, dir string){
		"missing-file": func(t *testing.T, dir string) {
			if err := os.Remove(filepath.Join(dir, "libstable-diffusion.so")); err != nil {
				t.Fatal(err)
			}
		},
		"corrupted-file": func(t *testing.T, dir string) {
			if err := os.WriteFile(filepath.Join(dir, "libggml.so"), []byte("changed"), 0644); err != nil {
				t.Fatal(err)
			}
		},
		"wrong-digest": func(t *testing.T, dir string) {
			path := filepath.Join(dir, ".sha256.json")
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			var receipt map[string]string
			if err := json.Unmarshal(data, &receipt); err != nil {
				t.Fatal(err)
			}
			receipt["libstable-diffusion.so"] = "sha256:" + strings.Repeat("0", 64)
			if data, err = json.Marshal(receipt); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, data, 0644); err != nil {
				t.Fatal(err)
			}
		},
	}
	for name, damage := range damages {
		t.Run(name, func(t *testing.T) {
			t.Chdir(t.TempDir())
			testManifest(t, target, map[string]string{
				"release/libstable-diffusion.so": "sd",
				"release/libggml.so":             "ggml",
			})
			dir := sdcpppack.Dir(target)
			installOK(t, target)

			before, err := os.Stat(dir)
			if err != nil {
				t.Fatal(err)
			}
			installOK(t, target)
			after, err := os.Stat(dir)
			if err != nil {
				t.Fatal(err)
			}
			if !os.SameFile(before, after) {
				t.Fatal("up-to-date installation was replaced")
			}
			if backups := invalidBackups(t, dir); len(backups) != 0 {
				t.Fatalf("up-to-date installation created backups: %v", backups)
			}

			damage(t, dir)
			if err := sdcpppack.Verify(dir, target); err == nil {
				t.Fatal("damage did not break verification")
			}
			installOK(t, target)
			backups := invalidBackups(t, dir)
			if len(backups) != 1 {
				t.Fatalf("backups = %v, want one", backups)
			}
			if err := sdcpppack.Verify(backups[0], target); err == nil {
				t.Fatal("backup retained a clean receipt")
			}
		})
	}
}

// TestInstallRepairsOffline points the download URL at a closed port and still
// installs and repairs from the verified archive cache.
func TestInstallRepairsOffline(t *testing.T) {
	t.Chdir(t.TempDir())
	const target = "linux-amd64-cpu"
	testManifest(t, target, map[string]string{
		"release/libstable-diffusion.so": "sd",
		"release/libggml.so":             "ggml",
	})
	dir := sdcpppack.Dir(target)
	installOK(t, target)
	if err := os.WriteFile(filepath.Join(dir, "libstable-diffusion.so"), []byte("bad"), 0644); err != nil {
		t.Fatal(err)
	}
	installOK(t, target)
}

// TestInstallRepairKeepsRuntimeWhenDownloadFails proves the old directory is
// moved aside only after a verified replacement is staged.
func TestInstallRepairKeepsRuntimeWhenDownloadFails(t *testing.T) {
	t.Chdir(t.TempDir())
	const target = "linux-amd64-cpu"
	offlineRelease(t)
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
	if err := os.WriteFile(filepath.Join(dir, "libstable-diffusion.so"), []byte("bad"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := install(target, true); err == nil {
		t.Fatal("expected the download to fail")
	}
	if _, err := os.Lstat(dir); err != nil {
		t.Fatalf("damaged runtime removed after a failed download: %v", err)
	}
	if backups := invalidBackups(t, dir); len(backups) != 0 {
		t.Fatalf("backups = %v, want none", backups)
	}
}

// TestInstallKeepsTwoInvalidBackups proves the rotation bound: two pre-existing
// backups plus two repairs leave the two newest and delete the older ones.
func TestInstallKeepsTwoInvalidBackups(t *testing.T) {
	t.Chdir(t.TempDir())
	const target = "linux-amd64-cpu"
	testManifest(t, target, map[string]string{
		"release/libstable-diffusion.so": "sd",
		"release/libggml.so":             "ggml",
	})
	dir := sdcpppack.Dir(target)
	installOK(t, target)
	parent := filepath.Dir(dir)
	base := filepath.Base(dir)
	old := []string{
		filepath.Join(parent, base+".invalid-20200101T000000Z"),
		filepath.Join(parent, base+".invalid-20200102T000000Z"),
	}
	for _, path := range old {
		if err := os.MkdirAll(path, 0755); err != nil {
			t.Fatal(err)
		}
	}
	for range 2 {
		if err := os.WriteFile(filepath.Join(dir, "libstable-diffusion.so"), []byte("bad"), 0644); err != nil {
			t.Fatal(err)
		}
		installOK(t, target)
	}
	if backups := invalidBackups(t, dir); len(backups) != 2 {
		t.Fatalf("backups = %v, want two", backups)
	}
	for _, path := range old {
		if _, err := os.Lstat(path); !os.IsNotExist(err) {
			t.Fatalf("old backup kept: %s", path)
		}
	}
}

// TestPinnedTargetsMatchPackage keeps script/sdcpp/assets.go and
// internal/sdcpppack.Targets in sync so the unified evaluator never skips a
// pinned target or tries to install one the installer does not know.
func TestPinnedTargetsMatchPackage(t *testing.T) {
	want := map[string]bool{}
	for _, target := range sdcpppack.Targets {
		want[target] = true
	}
	if len(want) != len(sdcpppack.Targets) {
		t.Fatalf("duplicate target in sdcpppack.Targets: %v", sdcpppack.Targets)
	}
	for target := range packages {
		if !want[target] {
			t.Errorf("script/sdcpp has target %q missing from sdcpppack.Targets", target)
		}
		delete(want, target)
	}
	for target := range want {
		t.Errorf("sdcpppack.Targets lists %q missing from script/sdcpp packages", target)
	}
}
