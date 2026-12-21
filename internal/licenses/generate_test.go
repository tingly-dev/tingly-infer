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

func mitBody(copyright string) string {
	return "MIT License\n\n" + copyright + "\n\n" +
		"Permission is hereby granted, free of charge, to any person obtaining a copy\n" +
		"of this software and associated documentation files (the \"Software\"), to deal\n" +
		"in the Software without restriction, including without limitation the rights\n" +
		"to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n" +
		"copies of the Software, and to permit persons to whom the Software is\n" +
		"furnished to do so, subject to the following conditions:\n\n" +
		"The above copyright notice and this permission notice shall be included in all\n" +
		"copies or substantial portions of the Software.\n\n" +
		"THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\n" +
		"IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\n" +
		"FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\n" +
		"AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\n" +
		"LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\n" +
		"OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\n" +
		"SOFTWARE.\n"
}

func testEntries() []Entry {
	return []Entry{
		{
			Module:  Module{Path: "example.com/zeta", Version: "v1.0.0", Dir: "/cache/zeta"},
			Link:    Link{Name: "example.com/zeta", License: "MIT", LicenseURL: "https://example.com/zeta/LICENSE", Upstream: "https://example.com/zeta"},
			License: License{Type: TypeMIT, Body: mitBody("Copyright (c) 2020 Zeta"), Copyright: []string{"Copyright (c) 2020 Zeta"}},
		},
		{
			Module:  Module{Path: "example.com/alpha", Version: "v0.2.0", Dir: "/cache/alpha"},
			Link:    Link{Name: "example.com/alpha", License: "Apache-2.0", LicenseURL: "https://example.com/alpha/LICENSE", Upstream: "https://example.com/alpha"},
			License: License{Type: TypeApache, Body: "Apache License\nVersion 2.0\n\nApached terms.\n", Copyright: []string{"not stated in the licence text"}},
		},
		{
			Module:  Module{Path: "example.com/beta", Version: "v0.0.0-20260101000000-abcdefabcdef", Dir: "/cache/beta"},
			Link:    Link{Name: "example.com/beta", License: "BSD-3-Clause", LicenseURL: "https://example.com/beta/LICENSE", Upstream: "https://example.com/beta"},
			License: License{Type: TypeBSD3, Body: "BSD 3-Clause License\n\nCopyright 2009 The Go Authors.\n\nRedistribution and use in source and binary forms.\n", Copyright: []string{"Copyright 2009 The Go Authors."}},
		},
		{
			Module:  Module{Path: "example.com/eta", Version: "v1.1.0", Dir: "/cache/eta"},
			Link:    Link{Name: "example.com/eta", License: "MIT", LicenseURL: "https://example.com/eta/LICENSE", Upstream: "https://example.com/eta"},
			License: License{Type: TypeMIT, Body: mitBody("Copyright (c) 2019 Eta"), Copyright: []string{"Copyright (c) 2019 Eta"}}},
	}
}

func TestRenderTableAndAppendix(t *testing.T) {
	out, err := Render(testEntries())
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	for _, want := range []string{
		"Tingly Infer third-party licences",
		"| Module | Version | License | Copyright | Project | Upstream license | Source |",
		"| example.com/alpha | v0.2.0 | Apache-2.0 | not stated in the licence text | https://example.com/alpha | https://example.com/alpha/LICENSE | https://pkg.go.dev/example.com/alpha@v0.2.0 |",
		"| example.com/beta | v0.0.0-20260101000000-abcdefabcdef | BSD-3-Clause | Copyright 2009 The Go Authors. |",
		"| example.com/eta | v1.1.0 | MIT | Copyright (c) 2019 Eta |",
		"| example.com/zeta | v1.0.0 | MIT | Copyright (c) 2020 Zeta |",
		"llama.cpp, stable-diffusion.cpp,",
		"whisper.cpp, MLX and mlx-c",
		"License: MIT (",
		"License: Apache-2.0 (",
		"License: BSD-3-Clause (",
		"Used by: example.com/eta, example.com/zeta",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("generated text misses %q", want)
		}
	}
	// One body per licence type, not one per module.
	if got := strings.Count(text, "Permission is hereby granted"); got != 1 {
		t.Errorf("MIT body appears %d times, want 1", got)
	}
	// The per-module copyrights are kept in the table but not in the shared body.
	if got := strings.Count(text, "Copyright (c) 2019 Eta"); got != 1 {
		t.Errorf("eta copyright appears %d times, want once in the table", got)
	}
	if got := strings.Count(text, "Copyright (c) 2020 Zeta"); got != 1 {
		t.Errorf("zeta copyright appears %d times, want once in the table", got)
	}
	// Sorted by module path.
	ia := strings.Index(text, "| example.com/alpha ")
	ib := strings.Index(text, "| example.com/beta ")
	ie := strings.Index(text, "| example.com/eta ")
	iz := strings.Index(text, "| example.com/zeta ")
	if !(ia >= 0 && ia < ib && ib < ie && ie < iz) {
		t.Errorf("modules are not sorted by path: alpha=%d beta=%d eta=%d zeta=%d", ia, ib, ie, iz)
	}
	for _, dir := range []string{"/cache/alpha", "/cache/beta", "/cache/eta", "/cache/zeta"} {
		if strings.Contains(text, dir) {
			t.Errorf("generated text leaks module cache path %q", dir)
		}
	}
}

func TestRenderStable(t *testing.T) {
	entries := testEntries()
	first, err := Render(entries)
	if err != nil {
		t.Fatal(err)
	}
	second, err := Render([]Entry{entries[3], entries[2], entries[1], entries[0]})
	if err != nil {
		t.Fatal(err)
	}
	if string(first) != string(second) {
		t.Fatal("Render is not stable across input order")
	}
}

func TestPairModulesMissingLinkFails(t *testing.T) {
	_, err := pairModules([]Module{{Path: "example.com/unlisted", Version: "v1.0.0"}}, links())
	if err == nil {
		t.Fatal("module without a notice entry was accepted")
	}
	for _, want := range []string{"example.com/unlisted", "components.json"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q misses %q", err, want)
		}
	}
}

func TestPairModulesMissingURLFails(t *testing.T) {
	_, err := pairModules([]Module{{Path: "example.com/alpha", Version: "v1.0.0"}},
		[]Link{{Name: "example.com/alpha", License: "MIT", Upstream: ""}})
	if err == nil {
		t.Fatal("notice entry without a licence link was accepted")
	}
}

func TestPairModulesSubmoduleUsesParentLink(t *testing.T) {
	entries, err := pairModules([]Module{
		{Path: "example.com/lib", Version: "v1.0.0"},
		{Path: "example.com/lib/backend/cuda", Version: "v1.0.0"},
	}, []Link{{
		Name: "example.com/lib", License: "MIT",
		LicenseURL: "https://example.com/lib/LICENSE", Upstream: "https://example.com/lib",
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 2 || entries[1].Link.LicenseURL != "https://example.com/lib/LICENSE" {
		t.Fatalf("submodule did not reuse the parent link: %+v", entries)
	}
}

func TestRenderReplacement(t *testing.T) {
	entries := []Entry{{
		Module: Module{
			Path: "example.com/original", Version: "v1.0.0",
			Replacement: &Replacement{Path: "example.com/fork", Version: "v1.0.1"},
		},
		Link: Link{
			Name: "example.com/original", License: "MIT",
			LicenseURL: "https://example.com/fork/LICENSE", Upstream: "https://example.com/fork",
		},
		License: License{Type: TypeMIT, Body: mitBody("Copyright (c) 2020 Fork"), Copyright: []string{"Copyright (c) 2020 Fork"}},
	}}
	out, err := Render(entries)
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	if !strings.Contains(text, "https://pkg.go.dev/example.com/fork@v1.0.1") {
		t.Errorf("source does not point at the replacement:\n%s", text)
	}
	if !strings.Contains(text, "example.com/original v1.0.0 -> example.com/fork v1.0.1") {
		t.Errorf("replacement is not recorded:\n%s", text)
	}
}

func TestRenderLocalReplacement(t *testing.T) {
	entries := []Entry{{
		Module: Module{
			Path: "example.com/original", Version: "v1.0.0",
			Replacement: &Replacement{Path: "../local", Dir: "/home/dev/local"},
		},
		Link: Link{
			Name: "example.com/original", License: "MIT",
			LicenseURL: "https://example.com/original/LICENSE", Upstream: "https://example.com/original",
		},
		License: License{Type: TypeMIT, Body: mitBody("Copyright (c) 2020 Local"), Copyright: []string{"Copyright (c) 2020 Local"}},
	}}
	out, err := Render(entries)
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	if !strings.Contains(text, "example.com/original v1.0.0 -> a local replacement") {
		t.Errorf("local replacement is not recorded:\n%s", text)
	}
	if strings.Contains(text, "../local") || strings.Contains(text, "/home/dev/local") {
		t.Errorf("generated text leaks the local replacement path:\n%s", text)
	}
	if !strings.Contains(text, "https://pkg.go.dev/example.com/original@v1.0.0") {
		t.Errorf("local replacement produced an unusable source URL:\n%s", text)
	}
}

func TestDisplayBodyKeepsURLs(t *testing.T) {
	entries := []Entry{{
		Module: Module{Path: "example.com/apache", Version: "v1.0.0"},
		Link:   Link{License: "Apache-2.0", LicenseURL: "https://example.com/apache/LICENSE", Upstream: "https://example.com/apache"},
		License: License{
			Type:      TypeApache,
			Body:      "Apache License\nVersion 2.0\nhttp://www.apache.org/licenses/\n\nYou may obtain a copy of the License at\n\nhttp://www.apache.org/licenses/LICENSE-2.0\n",
			Copyright: []string{"not stated in the licence text"},
		},
	}}
	out, err := Render(entries)
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	for _, want := range []string{"http://www.apache.org/licenses/", "http://www.apache.org/licenses/LICENSE-2.0"} {
		if !strings.Contains(text, want) {
			t.Errorf("appendix dropped the URL %q from the licence text", want)
		}
	}
}

func TestRenderCustomBodiesKeepOwnEntry(t *testing.T) {
	entries := []Entry{
		{
			Module:  Module{Path: "example.com/one", Version: "v1.0.0"},
			Link:    Link{Name: "example.com/one", License: "MIT", LicenseURL: "https://example.com/one/LICENSE", Upstream: "https://example.com/one"},
			License: License{Body: "Custom grant one.", Copyright: []string{"Copyright 2020 One"}},
		},
		{
			Module:  Module{Path: "example.com/two", Version: "v1.0.0"},
			Link:    Link{Name: "example.com/two", License: "MIT", LicenseURL: "https://example.com/two/LICENSE", Upstream: "https://example.com/two"},
			License: License{Body: "Custom grant two.", Copyright: []string{"Copyright 2020 Two"}},
		},
	}
	out, err := Render(entries)
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	if strings.Count(text, "License: Custom licence text") != 2 {
		t.Errorf("two distinct custom bodies did not get two entries:\n%s", text)
	}
	for _, want := range []string{"Custom grant one.", "Custom grant two.", "sha256 "} {
		if !strings.Contains(text, want) {
			t.Errorf("custom appendix misses %q", want)
		}
	}
}

func TestRenderDedupesIdenticalCustomBodies(t *testing.T) {
	entries := []Entry{
		{
			Module:  Module{Path: "example.com/one", Version: "v1.0.0"},
			Link:    Link{Name: "example.com/one", License: "MIT", LicenseURL: "https://example.com/one/LICENSE", Upstream: "https://example.com/one"},
			License: License{Body: "Custom grant.", Copyright: []string{"Copyright 2020 One"}},
		},
		{
			Module:  Module{Path: "example.com/two", Version: "v1.0.0"},
			Link:    Link{Name: "example.com/two", License: "MIT", LicenseURL: "https://example.com/two/LICENSE", Upstream: "https://example.com/two"},
			License: License{Body: "Custom grant.", Copyright: []string{"Copyright 2020 Two"}},
		},
	}
	out, err := Render(entries)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Count(string(out), "License: Custom licence text"); got != 1 {
		t.Fatalf("identical custom bodies produced %d entries, want 1", got)
	}
}

func TestRenderNoticeSection(t *testing.T) {
	entries := testEntries()
	entries[0].License.Notice = "Copyright (c) 2020 Zeta\n\nThis product includes software.\n"
	entries[0].License.NoticeFile = "NOTICE"
	out, err := Render(entries)
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	if !strings.Contains(text, "NOTICE files") || !strings.Contains(text, "Module: example.com/zeta v1.0.0") ||
		!strings.Contains(text, "This product includes software.") {
		t.Errorf("NOTICE section is incomplete:\n%s", text)
	}

	plain, err := Render(testEntries())
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(plain), "No linked module ships a NOTICE file.") {
		t.Error("empty NOTICE section was not stated")
	}
}

func TestRenderHugeBodyIsNotTruncated(t *testing.T) {
	huge := strings.Repeat("x", hugeLicenseBytes+1024)
	entries := []Entry{{
		Module:  Module{Path: "example.com/huge", Version: "v1.0.0"},
		Link:    Link{Name: "example.com/huge", License: "MIT", LicenseURL: "https://example.com/huge/LICENSE", Upstream: "https://example.com/huge"},
		License: License{Body: huge + "\n", Copyright: []string{"Copyright 2020 Huge"}},
	}}
	out, err := Render(entries)
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	if !strings.Contains(text, "reproduced in full below, not truncated") {
		t.Error("huge body was not called out")
	}
	if !strings.Contains(text, huge) {
		t.Error("huge body was truncated")
	}
}

func TestClassify(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{"mit", mitBody("Copyright (c) 2020 X"), TypeMIT},
		{"bsd3", "Copyright 2009 The Go Authors.\nRedistribution and use in source and binary forms, with or without modification.\nNeither the name of Google Inc. nor the names of its contributors.\n", TypeBSD3},
		{"bsd2", "Copyright (c) 2015, Dave Cheney\nAll rights reserved.\nRedistribution and use in source and binary forms, with or without modification.\n", TypeBSD2},
		{"apache", "Apache License\nVersion 2.0, January 2004\nTERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n", TypeApache},
		{"mit and apache short notice", "# MIT License\n\nPermission is hereby granted, free of charge\nTHE SOFTWARE IS PROVIDED \"AS IS\"\n\n### Apache License ###\n\nLicensed under the Apache License, Version 2.0 (the \"License\");\n", TypeMITApache},
		{"mit plus bsd is not forced into mit", "Permission is hereby granted, free of charge\nTHE SOFTWARE IS PROVIDED \"AS IS\"\nRedistribution and use in source and binary forms, with or without modification.\n", ""},
		{"isc is custom", "Permission to use, copy, modify, and/or distribute this software for any purpose is hereby granted.\n", ""},
		{"custom", "This software may be used for evaluation only.\n", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := classify(tc.body); got != tc.want {
				t.Errorf("classify = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestCopyrightLines(t *testing.T) {
	got := copyrightLines("Copyright (c) 2015, Dave Cheney <dave@cheney.net>\nAll rights reserved.\n\nRedistribution and use.\n")
	want := []string{"Copyright (c) 2015, Dave Cheney <dave@cheney.net>", "All rights reserved."}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("copyright lines = %v, want %v", got, want)
	}
	if got := copyrightLines("   Copyright [yyyy] [name of copyright owner]\n"); len(got) != 0 {
		t.Errorf("Apache placeholder was treated as attribution: %v", got)
	}
}

func TestLoadLicense(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "LICENSE"), []byte(mitBody("Copyright (c) 2020 Example")), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "NOTICE"), []byte("Copyright (c) 2020 Example\n\nBundled component.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	lic, err := loadLicense(dir, "example.com/x", "v1.0.0")
	if err != nil {
		t.Fatal(err)
	}
	if lic.Type != TypeMIT || lic.File != "LICENSE" {
		t.Errorf("licence = %+v", lic)
	}
	if strings.Join(lic.Copyright, "|") != "Copyright (c) 2020 Example" {
		t.Errorf("copyright = %v", lic.Copyright)
	}
	if !strings.Contains(lic.Notice, "Bundled component.") || lic.NoticeFile != "NOTICE" {
		t.Errorf("notice = %q (%q)", lic.Notice, lic.NoticeFile)
	}
}

func TestLoadLicenseApacheWithoutCopyright(t *testing.T) {
	dir := t.TempDir()
	body := "Apache License\nVersion 2.0\nTERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n\nCopyright [yyyy] [name of copyright owner]\n"
	if err := os.WriteFile(filepath.Join(dir, "LICENSE"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	lic, err := loadLicense(dir, "example.com/apache", "v1.0.0")
	if err != nil {
		t.Fatal(err)
	}
	if lic.Type != TypeApache {
		t.Errorf("type = %q", lic.Type)
	}
	if strings.Join(lic.Copyright, "|") != "not stated in the licence text" {
		t.Errorf("copyright = %v", lic.Copyright)
	}
}

func TestLoadLicenseMissingFileFails(t *testing.T) {
	_, err := loadLicense(t.TempDir(), "example.com/missing", "v1.0.0")
	if err == nil {
		t.Fatal("module without a licence file was accepted")
	}
	if !strings.Contains(err.Error(), "example.com/missing") {
		t.Errorf("error %q does not name the module", err)
	}
}

func TestLoadLicenseCustomWithoutCopyrightFails(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "COPYING"), []byte("This software may be used for evaluation only.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := loadLicense(dir, "example.com/custom", "v1.0.0")
	if err == nil {
		t.Fatal("custom licence without a copyright line was accepted")
	}
	if !strings.Contains(err.Error(), "example.com/custom") {
		t.Errorf("error %q does not name the module", err)
	}
}

func TestEntriesRejectsDeclaredTypeMismatch(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "LICENSE"), []byte(mitBody("Copyright (c) 2020 Example")), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := Entries(
		[]Module{{Path: "example.com/x", Version: "v1.0.0", Dir: dir}},
		[]Link{{Name: "example.com/x", License: "BSD-3-Clause", LicenseURL: "https://example.com/x/LICENSE", Upstream: "https://example.com/x"}},
	)
	if err == nil {
		t.Fatal("a notice type that disagrees with the licence file was accepted")
	}
	for _, want := range []string{"example.com/x", "notice says BSD-3-Clause", "licence file is MIT"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q misses %q", err, want)
		}
	}
}

func TestEntriesRejectsUnrecognisedDeclaredType(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "LICENSE"), []byte("Custom terms.\n\nCopyright 2020 Example\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := Entries(
		[]Module{{Path: "example.com/x", Version: "v1.0.0", Dir: dir}},
		[]Link{{Name: "example.com/x", License: "MIT", LicenseURL: "https://example.com/x/LICENSE", Upstream: "https://example.com/x"}},
	)
	if err == nil {
		t.Fatal("a declared standard type with an unrecognised body was accepted")
	}
	if !strings.Contains(err.Error(), "not a recognised MIT text") {
		t.Errorf("error %q does not explain the mismatch", err)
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

// TestGeneratedLinksCoverReleaseModules is the compliance guard: every module
// the release matrix links has a licence and upstream link.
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

// TestGeneratedFileCarriesAttribution keeps every per-module copyright line in
// the committed file, which is the part that cannot be deduped.
func TestGeneratedFileCarriesAttribution(t *testing.T) {
	root := repoRoot(t)
	mods, err := LinkedModules(root, DefaultTargets)
	if err != nil {
		t.Fatal(err)
	}
	links, err := noticeLinks()
	if err != nil {
		t.Fatal(err)
	}
	entries, err := Entries(mods, links)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(root, FileName))
	if err != nil {
		t.Fatal(err)
	}
	text := string(data)
	for _, e := range entries {
		if !strings.Contains(text, e.Module.Path) {
			t.Errorf("generated file misses module %s", e.Module.Path)
		}
		for _, line := range e.License.Copyright {
			if !strings.Contains(text, line) {
				t.Errorf("generated file misses %s copyright %q", e.Module.Path, line)
			}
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
