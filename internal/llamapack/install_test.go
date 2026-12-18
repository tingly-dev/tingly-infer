package llamapack

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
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
)

func TestDownload(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "pack") }))
	defer s.Close()
	a := Asset{"test", 4, fmt.Sprintf("%x", sha256.Sum256([]byte("pack")))}
	path := filepath.Join(t.TempDir(), "archive")
	if err := download(&http.Client{}, s.URL, path, a, t.Logf); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []Asset{{"test", 3, a.SHA256}, {"test", 5, a.SHA256}, {"test", 4, "wrong"}} {
		if err := download(&http.Client{}, s.URL, path, bad, t.Logf); err == nil {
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
	if err := Extract(file.Name(), dir); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "llama.exe")); !os.IsNotExist(err) {
		t.Fatal("unexpected executable")
	}
	const target = "windows-amd64-cpu"
	if err := Seal(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := Verify(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "ggml.dll"), []byte("changed"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := Verify(dir, target); err == nil {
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
	if err := Extract(f.Name(), dir); err != nil {
		t.Fatal(err)
	}
	if err := Seal(dir, "linux-amd64-cpu"); err != nil {
		t.Fatal(err)
	}
}

func TestTargets(t *testing.T) {
	if err := ValidateManifest(Packages); err != nil {
		t.Fatal(err)
	}
	if got, want := ReleaseURL("cudart-llama-bin-win-cuda-12.4-x64.zip"), "https://github.com/ggml-org/llama.cpp/releases/download/b13368/cudart-llama-bin-win-cuda-12.4-x64.zip"; got != want {
		t.Fatalf("ReleaseURL = %q, want %q", got, want)
	}
}

// TestExpectedAssets pins the naming scheme itself, including the Windows
// cudart form (no build number in the name) that differs from Linux.
func TestExpectedAssets(t *testing.T) {
	cases := map[string][]string{
		"linux-amd64-cpu":   {"llama-b13368-bin-ubuntu-x64.tar.gz"},
		"linux-arm64-amd":   {"llama-b13368-bin-ubuntu-vulkan-arm64.tar.gz"},
		"windows-amd64-cpu": {"llama-b13368-bin-win-cpu-x64.zip"},
		"darwin-arm64-metal": {
			"llama-b13368-bin-macos-arm64.tar.gz",
		},
		"windows-amd64-cuda": {
			"llama-b13368-bin-win-cuda-12.4-x64.zip",
			"cudart-llama-bin-win-cuda-12.4-x64.zip",
		},
		"windows-arm64-cuda": {
			"llama-b13368-bin-win-cuda-13.5-arm64.zip",
			"cudart-llama-bin-win-cuda-13.5-arm64.zip",
		},
		"linux-amd64-cuda": {
			"llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
			"cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
		},
	}
	for target, want := range cases {
		got, err := ExpectedAssets(target)
		if err != nil {
			t.Errorf("%s: %v", target, err)
			continue
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s: got %v, want %v", target, got, want)
		}
	}
	for _, target := range []string{"darwin-amd64-cpu", "darwin-amd64-metal", "darwin-amd64-cuda", "windows-amd64-metal", "aix-amd64-cpu", "linux-amd64-tpu"} {
		if _, err := ExpectedAssets(target); err == nil {
			t.Errorf("%s: accepted invalid target", target)
		}
	}
}

// TestManifestRejectsWrongName proves the offline check catches the reported
// typo: a Windows cudart archive without the -x64 suffix.
func TestManifestRejectsWrongName(t *testing.T) {
	broken := make(map[string][]Asset, len(Packages))
	for target, assets := range Packages {
		broken[target] = slices.Clone(assets)
	}
	broken["windows-amd64-cuda"][1].Name = "cudart-llama-bin-win-cuda-12.4.zip"
	if err := ValidateManifest(broken); err == nil {
		t.Fatal("accepted misnamed Windows cudart archive")
	}
	broken["windows-amd64-cuda"][1].Name = "cudart-llama-bin-win-cuda-12.4-x64.zip"
	broken["windows-amd64-cuda"][1].SHA256 = strings.ToUpper(broken["windows-amd64-cuda"][1].SHA256)
	if err := ValidateManifest(broken); err == nil {
		t.Fatal("accepted non-canonical SHA-256")
	}
}

func TestArchiveCache(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.zip")
	a := Asset{"test.zip", 4, fmt.Sprintf("%x", sha256.Sum256([]byte("pack")))}
	for _, data := range []string{"partial", "xxxx"} {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "pack") }))
		err := download(&http.Client{}, s.URL, path, a, t.Logf)
		s.Close()
		if err != nil {
			t.Fatal(err)
		}
		if err := download(&http.Client{}, "offline", path, a, t.Logf); err != nil {
			t.Fatal("lost verified archive:", err)
		}
	}
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "oops") }))
	defer bad.Close()
	changed := Asset{"test.zip", 4, fmt.Sprintf("%x", sha256.Sum256([]byte("next")))}
	if err := download(&http.Client{}, bad.URL, path, changed, t.Logf); err == nil {
		t.Fatal("accepted wrong digest")
	}
	if err := download(&http.Client{}, "offline", path, a, t.Logf); err != nil {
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
	saved := ReleaseURL
	ReleaseURL = func(string) string { return "http://127.0.0.1:1/offline" }
	t.Cleanup(func() { ReleaseURL = saved })
}

// testManifest points target at one tiny archive built locally and seeded in
// the cache, so Install can run without network access. The pinned entry is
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

func installOK(t *testing.T, target string) {
	t.Helper()
	if _, err := Install(target, InstallOptions{Logf: t.Logf}); err != nil {
		t.Fatal(err)
	}
	if err := Verify(Dir(target), target); err != nil {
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
	const target = "windows-amd64-cpu"
	dir := Dir(target)
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "llama.dll"), []byte("lib"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := Seal(dir, target); err != nil {
		t.Fatal(err)
	}
	before, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Install(target, InstallOptions{Logf: t.Logf}); err != nil {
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
	if err := os.WriteFile(filepath.Join(dir, "llama.dll"), []byte("bad"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := Install(target, InstallOptions{NoRepair: true, Logf: t.Logf}); err == nil {
		t.Fatal("accepted modified installation")
	}
	if backups := invalidBackups(t, dir); len(backups) != 0 {
		t.Fatalf("-no-repair moved the installation: %v", backups)
	}
}

// TestInstallRepairsDamage covers a missing file, a changed file and a tampered
// receipt: each must move the old directory aside and install a fresh copy.
func TestInstallRepairsDamage(t *testing.T) {
	const target = "windows-amd64-cpu"
	damages := map[string]func(t *testing.T, dir string){
		"missing-file": func(t *testing.T, dir string) {
			if err := os.Remove(filepath.Join(dir, "llama.dll")); err != nil {
				t.Fatal(err)
			}
		},
		"corrupted-file": func(t *testing.T, dir string) {
			if err := os.WriteFile(filepath.Join(dir, "ggml.dll"), []byte("changed"), 0644); err != nil {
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
			receipt["llama.dll"] = strings.Repeat("0", 64)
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
				"release/llama.dll": "lib",
				"release/ggml.dll":  "ggml",
			})
			dir := Dir(target)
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
			if err := Verify(dir, target); err == nil {
				t.Fatal("damage did not break verification")
			}
			installOK(t, target)
			backups := invalidBackups(t, dir)
			if len(backups) != 1 {
				t.Fatalf("backups = %v, want one", backups)
			}
			if err := Verify(backups[0], target); err == nil {
				t.Fatal("backup retained a clean receipt")
			}
		})
	}
}

// TestInstallRepairsOffline points the download URL at a closed port and still
// installs and repairs from the verified archive cache.
func TestInstallRepairsOffline(t *testing.T) {
	t.Chdir(t.TempDir())
	const target = "windows-amd64-cpu"
	testManifest(t, target, map[string]string{
		"release/llama.dll": "lib",
		"release/ggml.dll":  "ggml",
	})
	dir := Dir(target)
	installOK(t, target)
	if err := os.WriteFile(filepath.Join(dir, "llama.dll"), []byte("bad"), 0644); err != nil {
		t.Fatal(err)
	}
	installOK(t, target)
}

// TestInstallRepairKeepsRuntimeWhenDownloadFails proves the old directory is
// moved aside only after a verified replacement is staged.
func TestInstallRepairKeepsRuntimeWhenDownloadFails(t *testing.T) {
	t.Chdir(t.TempDir())
	const target = "windows-amd64-cpu"
	offlineRelease(t)
	dir := Dir(target)
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "llama.dll"), []byte("lib"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := Seal(dir, target); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "llama.dll"), []byte("bad"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := Install(target, InstallOptions{Logf: t.Logf}); err == nil {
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
	const target = "windows-amd64-cpu"
	testManifest(t, target, map[string]string{
		"release/llama.dll": "lib",
		"release/ggml.dll":  "ggml",
	})
	dir := Dir(target)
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
		if err := os.WriteFile(filepath.Join(dir, "llama.dll"), []byte("bad"), 0644); err != nil {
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
