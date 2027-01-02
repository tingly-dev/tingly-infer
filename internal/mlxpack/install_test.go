package mlxpack

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/mlx"
)

func sum(data []byte) string { return fmt.Sprintf("%x", sha256.Sum256(data)) }

// TestMain replaces the dynamic loader: tests write fake libraries, and this
// keeps them green on macOS too (where verifiedVersion would dlopen them).
func TestMain(m *testing.M) {
	loadRuntime = func(string) (string, error) { return Version, nil }
	os.Exit(m.Run())
}

func TestDownload(t *testing.T) {
	payload := []byte("wheel")
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(payload) }))
	defer s.Close()
	path := filepath.Join(t.TempDir(), "pkg.whl")
	if err := download(s.URL, path, "pkg.whl", int64(len(payload)), sum(payload)); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []struct {
		size int64
		sum  string
	}{
		{int64(len(payload)) - 1, sum(payload)},
		{int64(len(payload)) + 1, sum(payload)},
		{int64(len(payload)), sum([]byte("next"))},
	} {
		if err := download(s.URL, path, "pkg.whl", bad.size, bad.sum); err == nil {
			t.Fatalf("accepted size=%d sha256=%s", bad.size, bad.sum)
		}
	}
	// A verified archive is reused without the server.
	if err := download("offline", path, "pkg.whl", int64(len(payload)), sum(payload)); err != nil {
		t.Fatal(err)
	}
}

func TestExtractZipMember(t *testing.T) {
	wheel := filepath.Join(t.TempDir(), "pkg.whl")
	writeTestZip(t, wheel, map[string][]byte{
		"pkg/libmlx.dylib": []byte("libmlx"),
		"pkg/other.txt":    []byte("other"),
	})
	dest := filepath.Join(t.TempDir(), "libmlx.dylib")
	if err := extractZipMember(wheel, "pkg/libmlx.dylib", dest, 6, sum([]byte("libmlx"))); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(dest); err != nil || string(data) != "libmlx" {
		t.Fatal(data, err)
	}
	if err := extractZipMember(wheel, "pkg/libmlx.dylib", filepath.Join(t.TempDir(), "x"), 6, sum([]byte("bad"))); err == nil {
		t.Fatal("accepted wrong member digest")
	}
	if err := extractZipMember(wheel, "pkg/missing", filepath.Join(t.TempDir(), "x"), 6, sum([]byte("libmlx"))); err == nil {
		t.Fatal("accepted missing member")
	}
}

func TestExtractTarMember(t *testing.T) {
	archive := filepath.Join(t.TempDir(), "libmlxc.tar.gz")
	writeTestTarGz(t, archive, "prefix/libmlxc.dylib", []byte("mlxc"))
	dest := filepath.Join(t.TempDir(), "libmlxc.dylib")
	if err := extractTarMember(archive, "libmlxc.dylib", dest, 4, sum([]byte("mlxc"))); err != nil {
		t.Fatal(err)
	}
	if err := extractTarMember(archive, "libmlxc.dylib", filepath.Join(t.TempDir(), "x"), 4, sum([]byte("bad"))); err == nil {
		t.Fatal("accepted wrong archive member digest")
	}
}

func TestInstallReuseAndModification(t *testing.T) {
	t.Chdir(t.TempDir())
	sp := fakeSpec(t)
	target := "darwin-arm64"
	lib := filepath.Join(t.TempDir(), "libmlxc.dylib")
	if err := os.WriteFile(lib, []byte("mlxc"), 0644); err != nil {
		t.Fatal(err)
	}
	opt := options{mlxc: lib, finalize: func(string) error { return nil }}
	if err := installRuntime(target, sp, opt); err != nil {
		t.Fatal(err)
	}
	dir := Dir(target)
	meta, err := ReadMeta(dir)
	if err != nil {
		t.Fatal(err)
	}
	if meta.MLX != sp.mlxVersion || meta.MlxCCommit != sp.mlxc.commit {
		t.Fatalf("unexpected provenance: %+v", meta)
	}

	// A second run reuses the verified installation, even with the server gone.
	sp.wheels[0].url = "offline"
	if err := installRuntime(target, sp, opt); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(dir, "libmlx.dylib"), []byte("changed"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := installRuntime(target, sp, opt); err == nil {
		t.Fatal("accepted modified installation")
	}
}

func TestInstallReusesCachedWheelOffline(t *testing.T) {
	t.Chdir(t.TempDir())
	sp := fakeSpec(t)
	lib := filepath.Join(t.TempDir(), "libmlxc.dylib")
	if err := os.WriteFile(lib, []byte("mlxc"), 0644); err != nil {
		t.Fatal(err)
	}
	opt := options{mlxc: lib, finalize: func(string) error { return nil }}
	target := "darwin-arm64"
	if err := installRuntime(target, sp, opt); err != nil {
		t.Fatal(err)
	}
	if err := os.RemoveAll(Dir(target)); err != nil {
		t.Fatal(err)
	}
	// The wheel is already in .archives; the server is unreachable now.
	sp.wheels[0].url = "http://127.0.0.1:1/unreachable"
	if err := installRuntime(target, sp, opt); err != nil {
		t.Fatalf("did not reuse the cached wheel: %v", err)
	}
}

func TestInstallUnsupportedTarget(t *testing.T) {
	if err := installRuntime("linux-amd64", spec{}, options{}); err == nil {
		t.Fatal("accepted an unpinned target")
	}
}

func TestVerifyRejectsStaleVersion(t *testing.T) {
	dir := t.TempDir()
	for _, name := range Files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(name), 0644); err != nil {
			t.Fatal(err)
		}
	}
	sp := packages["darwin-arm64"]
	if err := Seal(dir, Meta{
		MLX:        "0.32.4",
		MlxCCommit: sp.mlxc.commit,
		MlxCSource: "test",
		MlxCSHA256: sum([]byte("libmlxc.dylib")),
	}); err != nil {
		t.Fatal(err)
	}
	if err := Verify(dir); err != nil {
		t.Fatal("fresh seal did not verify:", err)
	}
	if _, err := verifiedVersion(dir, sp); err == nil || !strings.Contains(err.Error(), "pins") {
		t.Fatalf("accepted a stale MLX version: %v", err)
	}
	if err := Seal(dir, Meta{
		MLX:        sp.mlxVersion,
		MlxCCommit: "deadbeef",
		MlxCSource: "test",
		MlxCSHA256: sum([]byte("libmlxc.dylib")),
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := verifiedVersion(dir, sp); err == nil || !strings.Contains(err.Error(), "pins") {
		t.Fatalf("accepted a stale mlx-c commit: %v", err)
	}
}

func TestBuildFromSource(t *testing.T) {
	dir := t.TempDir()
	stage := filepath.Join(dir, "runtime")
	venv := filepath.Join(dir, "venv")
	for _, p := range []string{stage, filepath.Join(venv, "bin")} {
		if err := os.MkdirAll(p, 0755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python"), nil, 0755); err != nil {
		t.Fatal(err)
	}
	script := filepath.Join(dir, "build.sh")
	if err := os.WriteFile(script, []byte("#!/bin/sh\n"), 0755); err != nil {
		t.Fatal(err)
	}

	old := lookPath
	lookPath = func(string) (string, error) { return "/bin/true", nil }
	defer func() { lookPath = old }()

	var calls []string
	run := func(name string, args ...string) ([]byte, error) {
		calls = append(calls, strings.Join(append([]string{name}, args...), " "))
		if name == "bash" {
			out := args[2]
			if err := os.MkdirAll(filepath.Join(out, "build"), 0755); err != nil {
				return nil, err
			}
			return nil, os.WriteFile(filepath.Join(out, "libmlxc.dylib"), []byte("built"), 0644)
		}
		return nil, nil
	}
	if err := buildFromSource(stage, spec{python: "3.12"}, options{venv: venv, buildScript: script, run: run}, dir); err != nil {
		t.Fatal(err)
	}
	if len(calls) < 2 || !strings.HasPrefix(calls[len(calls)-1], "bash "+script) {
		t.Fatalf("build.sh was not invoked with the venv and output: %v", calls)
	}
	if data, err := os.ReadFile(filepath.Join(stage, "libmlxc.dylib")); err != nil || string(data) != "built" {
		t.Fatal(data, err)
	}
}

func TestManifest(t *testing.T) {
	if len(packages) != 1 {
		t.Fatalf("expected only darwin-arm64 to be provisioned, got %v", packages)
	}
	sp := packages["darwin-arm64"]
	for _, want := range []string{Version, mlx.MLXVersion} {
		if sp.mlxVersion != want {
			t.Fatalf("manifest MLX %q, want %q", sp.mlxVersion, want)
		}
	}
	for _, want := range []string{MlxCCommit, mlx.MlxCCommit} {
		if sp.mlxc.commit != want {
			t.Fatalf("manifest mlx-c %q, want %q", sp.mlxc.commit, want)
		}
	}
	wheels := map[string]bool{}
	for _, w := range sp.wheels {
		if len(w.sha256) != 64 || w.size <= 0 || !strings.HasPrefix(w.url, "https://") {
			t.Fatalf("bad wheel pin: %+v", w)
		}
		wheels[w.name] = true
	}
	seen := map[string]bool{}
	for _, m := range sp.files {
		if !wheels[m.wheel] || len(m.sha256) != 64 || m.size <= 0 {
			t.Fatalf("bad member pin: %+v", m)
		}
		seen[m.file] = true
	}
	for _, name := range Files {
		if name != "libmlxc.dylib" && !seen[name] {
			t.Fatalf("manifest does not install %s", name)
		}
	}
	if len(sp.mlxc.flags) == 0 {
		t.Fatal("build flags are not recorded")
	}
	if sp.mlxc.archive != nil {
		a := sp.mlxc.archive
		if len(a.sha256) != 64 || a.size <= 0 || a.member == "" || len(a.memberSHA256) != 64 {
			t.Fatalf("bad archive pin: %+v", a)
		}
	}
}

func TestSameVersion(t *testing.T) {
	for _, c := range []struct {
		a, b string
		ok   bool
	}{
		{"0.32.5", "0.32.5", true},
		{"0.32.5-rc1", "0.32.5", true},
		{"0.32.5", "0.32.6", false},
		{"0.32.50", "0.32.5", false},
	} {
		if got := sameVersion(c.a, c.b); got != c.ok {
			t.Fatalf("sameVersion(%q, %q) = %v, want %v", c.a, c.b, got, c.ok)
		}
	}
}

func TestCheckMacOSVersion(t *testing.T) {
	for _, version := range []string{"15", "15.0", "15.7.2", "26.0", "27.3"} {
		if err := checkMacOSVersion(version, Version); err != nil {
			t.Fatalf("checkMacOSVersion(%q) = %v, want nil", version, err)
		}
	}
	for _, version := range []string{"13.6", "14.0", "14.7.1"} {
		err := checkMacOSVersion(version, Version)
		if err == nil || !strings.Contains(err.Error(), "requires macOS 15 or newer") || !strings.Contains(err.Error(), version) {
			t.Fatalf("checkMacOSVersion(%q) = %v, want macOS 15 error naming the host", version, err)
		}
	}
	if err := checkMacOSVersion("garbage", Version); err == nil {
		t.Fatal("accepted an unparseable macOS version")
	}
}

// fakeSpec serves a two-member fake wheel over HTTP.
func fakeSpec(t *testing.T) spec {
	t.Helper()
	const wheelName = "fake-1.0.whl"
	lib := []byte("libmlx")
	metal := []byte("metallib")
	path := filepath.Join(t.TempDir(), wheelName)
	writeTestZip(t, path, map[string][]byte{
		"pkg/libmlx.dylib": lib,
		"pkg/mlx.metallib": metal,
	})
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(data) }))
	t.Cleanup(s.Close)
	return spec{
		mlxVersion: Version,
		python:     "3.12",
		wheels: []wheel{{
			name:   wheelName,
			url:    s.URL + "/" + wheelName,
			size:   int64(len(data)),
			sha256: sum(data),
		}},
		files: []member{
			{wheel: wheelName, path: "pkg/libmlx.dylib", file: "libmlx.dylib", size: int64(len(lib)), sha256: sum(lib)},
			{wheel: wheelName, path: "pkg/mlx.metallib", file: "mlx.metallib", size: int64(len(metal)), sha256: sum(metal)},
		},
		mlxc: mlxcSpec{commit: MlxCCommit},
	}
}

func writeTestZip(t *testing.T, path string, files map[string][]byte) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	z := zip.NewWriter(f)
	for name, data := range files {
		entry, err := z.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := entry.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func writeTestTarGz(t *testing.T, path, name string, data []byte) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(f)
	tw := tar.NewWriter(gz)
	if err := tw.WriteHeader(&tar.Header{Name: name, Mode: 0755, Size: int64(len(data)), Typeflag: tar.TypeReg}); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write(data); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestInstallRejectsOtherHosts(t *testing.T) {
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		t.Skip("running on a supported host")
	}
	if _, err := Install(context.Background(), "darwin-arm64", InstallOptions{}); err == nil {
		t.Fatal("Install accepted an MLX runtime install on an unsupported host")
	}
}
