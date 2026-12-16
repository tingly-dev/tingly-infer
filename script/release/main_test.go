package main

import (
	"archive/tar"
	"compress/gzip"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/licenses"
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

func TestVersionFromFlagOrEnv(t *testing.T) {
	t.Setenv("VERSION", "v9.9.9")
	if got := versionFromFlagOrEnv(" v1.2.3 "); got != "v1.2.3" {
		t.Errorf("flag should win over VERSION, got %q", got)
	}
	if got := versionFromFlagOrEnv(""); got != "v9.9.9" {
		t.Errorf("VERSION fallback = %q, want v9.9.9", got)
	}
	t.Setenv("VERSION", "")
	if got := versionFromFlagOrEnv(""); got != "" {
		t.Errorf("empty flag and env = %q, want empty", got)
	}
}

func TestDockerTag(t *testing.T) {
	// From the distribution reference grammar, independent of dockerTag.
	tagGrammar := regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$`)
	for _, tc := range []struct{ version, want string }{
		{"v1.2.3", "v1.2.3"},
		{"v1.2.3-rc.1", "v1.2.3-rc.1"},
		{"v1.2.3+build.5", "v1.2.3_build.5"},
		{"V1.2.3+BUILD.5", "v1.2.3_build.5"},
		{"v1.2.3-4-gabc-dirty", "v1.2.3-4-gabc-dirty"},
	} {
		got, err := dockerTag(tc.version)
		if err != nil {
			t.Errorf("dockerTag(%q) = %v", tc.version, err)
			continue
		}
		if got != tc.want {
			t.Errorf("dockerTag(%q) = %q, want %q", tc.version, got, tc.want)
		}
		if !tagGrammar.MatchString(got) {
			t.Errorf("dockerTag(%q) = %q, not a valid Docker tag", tc.version, got)
		}
	}

	// These pass validateVersion but still cannot be a Docker tag, so the
	// early check must reject them instead of letting the image job fail.
	for _, bad := range []string{".1.2.3", "-1.2.3", strings.Repeat("v", 129)} {
		if err := validateVersion(bad); err != nil {
			t.Fatalf("test input %q should pass validateVersion: %v", bad, err)
		}
		if got, err := dockerTag(bad); err == nil {
			t.Errorf("dockerTag(%q) = %q, want error", bad, got)
		}
	}
	// Characters validateVersion already rejects are dropped; a value with
	// nothing left is rejected rather than producing an empty tag.
	if got, err := dockerTag("!!!"); err == nil {
		t.Errorf("dockerTag(%q) = %q, want error", "!!!", got)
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

func TestDefaultTargetsMatchLicenceGenerator(t *testing.T) {
	got, err := parseTargets(defaultTargets)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(licenses.DefaultTargets) {
		t.Fatalf("release targets %v differ from licences.DefaultTargets %v", got, licenses.DefaultTargets)
	}
	for i, want := range licenses.DefaultTargets {
		if got[i].OS != want.OS || got[i].Arch != want.Arch {
			t.Fatalf("release target %d = %s, licence generator has %s", i, got[i], want)
		}
	}
}

func TestLegalArchiveFiles(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"LICENSE.txt", "LICENSE-COMMERCIAL.txt", "THIRD_PARTY_NOTICES.md", licenses.FileName} {
		if err := os.WriteFile(filepath.Join(root, name), []byte(name), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	files, err := legalArchiveFiles(root)
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]bool{}
	for _, f := range files {
		got[filepath.Base(f.Path)] = true
	}
	for _, want := range []string{"LICENSE.txt", "LICENSE-COMMERCIAL.txt", "THIRD_PARTY_NOTICES.md", licenses.FileName} {
		if !got[want] {
			t.Errorf("archive files miss %s: %v", want, got)
		}
	}

	// The project licences may be absent from a trimmed tree, but the
	// third-party files may not.
	if err := os.Remove(filepath.Join(root, "LICENSE.txt")); err != nil {
		t.Fatal(err)
	}
	if _, err := legalArchiveFiles(root); err != nil {
		t.Fatalf("missing project licence should be skipped: %v", err)
	}
	if err := os.Remove(filepath.Join(root, licenses.FileName)); err != nil {
		t.Fatal(err)
	}
	if _, err := legalArchiveFiles(root); err == nil || !strings.Contains(err.Error(), licenses.FileName) {
		t.Fatalf("missing %s: got %v", licenses.FileName, err)
	}
	if err := os.Remove(filepath.Join(root, "THIRD_PARTY_NOTICES.md")); err != nil {
		t.Fatal(err)
	}
	if _, err := legalArchiveFiles(root); err == nil || !strings.Contains(err.Error(), "THIRD_PARTY_NOTICES.md") {
		t.Fatalf("missing notice: got %v", err)
	}
}

func TestArchiveContainsBothThirdPartyFiles(t *testing.T) {
	src := t.TempDir()
	bin := filepath.Join(src, "tingly-infer")
	if err := os.WriteFile(bin, []byte("binary"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"THIRD_PARTY_NOTICES.md", licenses.FileName} {
		if err := os.WriteFile(filepath.Join(src, name), []byte("text of "+name), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	files, err := legalArchiveFiles(src)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "a.tar.gz")
	if err := writeArchive(path, append([]archiveFile{{Path: bin, Mode: 0o755}}, files...), "2026-01-02T03:04:05Z"); err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	if err := extractArchive(path, out); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"THIRD_PARTY_NOTICES.md", licenses.FileName} {
		got, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatalf("archive misses %s: %v", name, err)
		}
		if string(got) != "text of "+name {
			t.Errorf("%s = %q", name, got)
		}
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

func TestExpectedAssets(t *testing.T) {
	dir := t.TempDir()
	files := []string{
		"tingly-infer_v1.2.3_linux_amd64.tar.gz",
		"tingly-infer_v1.2.3_linux_arm64.tar.gz",
		"tingly-infer_v1.2.3_darwin_arm64.tar.gz",
		"tingly-infer_v1.2.3_windows_amd64.zip",
		"SHA256SUMS",
		"manifest.json",
	}
	for i, name := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(strings.Repeat("x", i+1)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	got, err := expectedAssets("v1.2.3", dir, defaultTargets)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(files) {
		t.Fatalf("expectedAssets returned %d assets, want %d: %v", len(got), len(files), got)
	}
	for i, name := range files {
		if got[i].Name != name {
			t.Errorf("asset %d = %s, want %s", i, got[i].Name, name)
		}
		if want := int64(i + 1); got[i].Size != want {
			t.Errorf("%s size = %d, want %d", name, got[i].Size, want)
		}
	}
	// A build that skipped a target must fail verification instead of
	// producing a release that is merely missing an archive.
	partial := t.TempDir()
	for _, name := range files[1:] {
		if err := os.WriteFile(filepath.Join(partial, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := expectedAssets("v1.2.3", partial, defaultTargets); err == nil {
		t.Fatal("missing archive was accepted")
	}
	// A run that built a custom matrix verifies against that matrix, not the
	// default one, so its release can pass verification.
	custom := t.TempDir()
	for _, name := range []string{files[0], "SHA256SUMS", "manifest.json"} {
		if err := os.WriteFile(filepath.Join(custom, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	got, err = expectedAssets("v1.2.3", custom, "linux/amd64")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 || got[0].Name != files[0] {
		t.Fatalf("custom matrix assets = %v", got)
	}
}

func TestCompareAssets(t *testing.T) {
	expected := []releaseAsset{
		{Name: "a.tar.gz", Size: 10},
		{Name: "SHA256SUMS", Size: 5},
	}
	if problems := compareAssets(expected, expected); len(problems) != 0 {
		t.Fatalf("complete release reported problems: %v", problems)
	}
	problems := compareAssets(expected, []releaseAsset{
		{Name: "a.tar.gz", Size: 4},
		{Name: "manifest.json", Size: 5},
	})
	joined := strings.Join(problems, "\n")
	if len(problems) != 2 || !strings.Contains(joined, "size mismatch: a.tar.gz") || !strings.Contains(joined, "missing: SHA256SUMS") {
		t.Fatalf("partial release problems = %v", problems)
	}
}

func TestCheckPublishedReadsGhAssets(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fake gh is a shell script")
	}
	dir := t.TempDir()
	files := map[string]string{
		"tingly-infer_v1.2.3_linux_amd64.tar.gz":  "archive",
		"tingly-infer_v1.2.3_linux_arm64.tar.gz":  "archive",
		"tingly-infer_v1.2.3_darwin_arm64.tar.gz": "archive",
		"tingly-infer_v1.2.3_windows_amd64.zip":   "archive",
		"SHA256SUMS":                              "sums",
		"manifest.json":                           "{}",
	}
	var assets []string
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		assets = append(assets, `{"name":"`+name+`","size":`+strconv.Itoa(len(body))+`}`)
	}
	sort.Strings(assets)

	// The fake gh only knows the assets this test declares, which is how the
	// test drives a complete and a partial release through the real command
	// path, argument parsing included.
	bin := t.TempDir()
	respond := func(body string) {
		script := "#!/bin/sh\necho '" + body + "'\n"
		if err := os.WriteFile(filepath.Join(bin, "gh"), []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	respond(`{"assets":[` + strings.Join(assets, ",") + `]}`)
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	if err := checkPublished("v1.2.3", dir, "", defaultTargets); err != nil {
		t.Fatalf("complete release rejected: %v", err)
	}

	respond(`{"assets":[` + strings.Join(assets[:len(assets)-1], ",") + `]}`)
	if err := checkPublished("v1.2.3", dir, "", defaultTargets); err == nil {
		t.Fatal("partial release accepted")
	}

	respond(`{"message":"Not Found"}`)
	if err := checkPublished("v1.2.3", dir, "", defaultTargets); err == nil {
		t.Fatal("missing assets field accepted")
	}
}
