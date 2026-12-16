package main

import (
	"archive/tar"
	"compress/gzip"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestArchiveName(t *testing.T) {
	for _, tc := range []struct {
		t    target
		want string
	}{
		{target{"linux", "amd64"}, "tingly-infer_v0.1.0_linux_amd64.tar.gz"},
		{target{"linux", "arm64"}, "tingly-infer_v0.1.0_linux_arm64.tar.gz"},
		{target{"darwin", "arm64"}, "tingly-infer_v0.1.0_darwin_arm64.tar.gz"},
		{target{"windows", "amd64"}, "tingly-infer_v0.1.0_windows_amd64.zip"},
	} {
		if got := tc.t.archiveName("v0.1.0"); got != tc.want {
			t.Errorf("%s: archiveName = %q, want %q", tc.t, got, tc.want)
		}
	}
	if got := (target{"windows", "amd64"}).binaryName(); got != "tingly-infer.exe" {
		t.Errorf("windows binaryName = %q", got)
	}
	for _, tc := range []struct {
		t    target
		want string
	}{
		{target{"linux", "amd64"}, "cpu"},
		{target{"linux", "arm64"}, "cpu"},
		{target{"windows", "amd64"}, "cpu"},
		{target{"darwin", "arm64"}, "metal"},
	} {
		if got := tc.t.profile(); got != tc.want {
			t.Errorf("%s: profile = %q, want %q", tc.t, got, tc.want)
		}
	}
}

func TestValidateVersion(t *testing.T) {
	for _, ok := range []string{"v0.1.0", "0.1.0", "v1.2.3-rc.1", "v1.2.3-4-gabc-dirty"} {
		if err := validateVersion(ok); err != nil {
			t.Errorf("validateVersion(%q) = %v", ok, err)
		}
	}
	for _, bad := range []string{"", "v1/2", "v1 2", "v1:2", "v1?2"} {
		if err := validateVersion(bad); err == nil {
			t.Errorf("validateVersion(%q) accepted", bad)
		}
	}
}

func TestArchiveRoundTrip(t *testing.T) {
	src := t.TempDir()
	bin := filepath.Join(src, "tingly-infer")
	if err := os.WriteFile(bin, []byte("binary"), 0o755); err != nil {
		t.Fatal(err)
	}
	lic := filepath.Join(src, "LICENSE.txt")
	if err := os.WriteFile(lic, []byte("license"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a.tar.gz", "a.zip"} {
		path := filepath.Join(t.TempDir(), name)
		if err := writeArchive(path, []archiveFile{{Path: bin, Mode: 0o755}, {Path: lic, Mode: 0o644}}, "2026-01-02T03:04:05Z"); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		out := t.TempDir()
		if err := extractArchive(path, out); err != nil {
			t.Fatalf("%s extract: %v", name, err)
		}
		got, err := os.ReadFile(filepath.Join(out, "tingly-infer"))
		if err != nil || string(got) != "binary" {
			t.Fatalf("%s binary = %q, %v", name, got, err)
		}
		info, err := os.Stat(filepath.Join(out, "tingly-infer"))
		if err != nil || info.Mode()&0o111 == 0 {
			t.Fatalf("%s binary is not executable: %v %v", name, info, err)
		}
		if got, err := os.ReadFile(filepath.Join(out, "LICENSE.txt")); err != nil || string(got) != "license" {
			t.Fatalf("%s license = %q, %v", name, got, err)
		}
	}
}

func TestExtractRejectsEscapes(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bad.tar.gz")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	gw := gzip.NewWriter(f)
	tw := tar.NewWriter(gw)
	body := []byte("escape")
	if err := tw.WriteHeader(&tar.Header{Name: "../escape", Mode: 0o644, Size: int64(len(body))}); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write(body); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if err := extractArchive(path, t.TempDir()); err == nil {
		t.Fatal("archive entry escaping the destination was accepted")
	}
}

func TestWriteSums(t *testing.T) {
	dir := t.TempDir()
	if err := writeSums(dir, []artifact{
		{Name: "b.tar.gz", SHA256: strings.Repeat("b", 64)},
		{Name: "a.tar.gz", SHA256: strings.Repeat("a", 64)},
	}); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "SHA256SUMS"))
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Repeat("a", 64) + "  a.tar.gz\n" + strings.Repeat("b", 64) + "  b.tar.gz\n"
	if string(data) != want {
		t.Fatalf("SHA256SUMS = %q, want %q", data, want)
	}
}
