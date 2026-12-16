package licenses

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func links() []Link {
	return []Link{
		{Name: "example.com/alpha", License: "Apache-2.0", LicenseURL: "https://example.com/alpha/LICENSE", Upstream: "https://example.com/alpha"},
		{Name: "example.com/beta", License: "BSD-3-Clause", LicenseURL: "https://example.com/beta/LICENSE", Upstream: "https://example.com/beta"},
		{Name: "example.com/zeta", License: "MIT", LicenseURL: "https://example.com/zeta/LICENSE", Upstream: "https://example.com/zeta"},
	}
}

func TestRenderLinksStable(t *testing.T) {
	mods := []Module{
		{Path: "example.com/zeta", Version: "v1.0.0", Dir: "/cache/zeta"},
		{Path: "example.com/alpha", Version: "v0.2.0", Dir: "/cache/alpha"},
		{Path: "example.com/beta", Version: "v0.0.0-20260101000000-abcdefabcdef", Dir: "/cache/beta"},
	}

	first, err := Render(mods, links())
	if err != nil {
		t.Fatal(err)
	}
	second, err := Render([]Module{mods[2], mods[0], mods[1]}, links())
	if err != nil {
		t.Fatal(err)
	}
	if string(first) != string(second) {
		t.Fatal("Render is not stable across input order")
	}
	out := string(first)
	for _, want := range []string{
		"Tingly Infer third-party licence links",
		"Module:       example.com/alpha",
		"Version:      v0.2.0",
		"License:      Apache-2.0",
		"License text: https://example.com/alpha/LICENSE",
		"Upstream:     https://example.com/alpha",
		"Source:       https://pkg.go.dev/example.com/alpha@v0.2.0",
		"llama.cpp, stable-diffusion.cpp, MLX",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("generated text misses %q", want)
		}
	}
	if strings.Contains(out, "Copyright") || strings.Contains(out, "Permission is hereby granted") {
		t.Error("link file contains licence text; only links belong here")
	}
	// Sorted by module path, and local cache directories never leak.
	ia := strings.Index(out, "Module:       example.com/alpha")
	ib := strings.Index(out, "Module:       example.com/beta")
	iz := strings.Index(out, "Module:       example.com/zeta")
	if !(ia >= 0 && ia < ib && ib < iz) {
		t.Errorf("modules are not sorted by path: alpha=%d beta=%d zeta=%d", ia, ib, iz)
	}
	for _, dir := range []string{"/cache/alpha", "/cache/beta", "/cache/zeta"} {
		if strings.Contains(out, dir) {
			t.Errorf("generated text leaks module cache path %q", dir)
		}
	}
}

func TestRenderMissingLinkFails(t *testing.T) {
	mods := []Module{{Path: "example.com/unlisted", Version: "v1.0.0"}}
	_, err := Render(mods, links())
	if err == nil {
		t.Fatal("module without a notice entry was accepted")
	}
	for _, want := range []string{"example.com/unlisted", "components.json"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q misses %q", err, want)
		}
	}
}

func TestRenderMissingURLFails(t *testing.T) {
	mods := []Module{{Path: "example.com/alpha", Version: "v1.0.0"}}
	_, err := Render(mods, []Link{{Name: "example.com/alpha", License: "MIT", Upstream: ""}})
	if err == nil {
		t.Fatal("notice entry without a licence link was accepted")
	}
}

func TestSubmoduleUsesParentLink(t *testing.T) {
	mods := []Module{
		{Path: "example.com/lib", Version: "v1.0.0"},
		{Path: "example.com/lib/backend/cuda", Version: "v1.0.0"},
	}
	out, err := Render(mods, []Link{{
		Name: "example.com/lib", License: "MIT",
		LicenseURL: "https://example.com/lib/LICENSE", Upstream: "https://example.com/lib",
	}})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(string(out), "License text: https://example.com/lib/LICENSE") != 2 {
		t.Errorf("submodule did not reuse the parent link:\n%s", out)
	}
}

func TestRenderReplacement(t *testing.T) {
	out, err := Render([]Module{{
		Path: "example.com/original", Version: "v1.0.0",
		Replacement: &Replacement{Path: "example.com/fork", Version: "v1.0.1"},
	}}, []Link{{
		Name: "example.com/original", License: "MIT",
		LicenseURL: "https://example.com/fork/LICENSE", Upstream: "https://example.com/fork",
	}})
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	if !strings.Contains(text, "Replaced by:  example.com/fork v1.0.1") {
		t.Errorf("replacement not recorded:\n%s", text)
	}
	if !strings.Contains(text, "Source:       https://pkg.go.dev/example.com/fork@v1.0.1") {
		t.Errorf("source does not point at the replacement:\n%s", text)
	}
}

// TestGeneratedFileIsCurrent keeps the checked-in file honest: upgrading a
// dependency without regenerating it fails `go test ./...`.
func TestGeneratedFileIsCurrent(t *testing.T) {
	root := repoRoot(t)
	if err := Check(root, DefaultTargets); err != nil {
		t.Fatal(err)
	}
}

// TestGeneratedLinksCoverReleaseModules is the link-only compliance guard:
// every module the release matrix links has an upstream licence link.
func TestGeneratedLinksCoverReleaseModules(t *testing.T) {
	root := repoRoot(t)
	mods, err := LinkedModules(root, DefaultTargets)
	if err != nil {
		t.Fatal(err)
	}
	links, err := noticeLinks()
	if err != nil {
		t.Fatal(err)
	}
	if len(mods) == 0 {
		t.Fatal("no modules linked")
	}
	for _, m := range mods {
		if _, ok := findLink(m.Path, links); !ok {
			t.Errorf("linked module %s has no notice entry", m.Path)
		}
	}
}

func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			if _, err := os.Stat(filepath.Join(dir, "cmd", "tingly-infer")); err == nil {
				return dir
			}
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("repository root not found")
		}
		dir = parent
	}
}
