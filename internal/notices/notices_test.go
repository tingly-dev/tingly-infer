package notices

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	var candidates []string
	if _, file, _, ok := runtime.Caller(0); ok {
		candidates = append(candidates, filepath.Join(filepath.Dir(file), "..", ".."))
	}
	if wd, err := os.Getwd(); err == nil {
		candidates = append(candidates, filepath.Join(wd, "..", ".."))
	}
	for _, root := range candidates {
		if _, err := os.Stat(filepath.Join(root, "go.mod")); err == nil {
			return filepath.Clean(root)
		}
	}
	t.Fatal("cannot locate the repository root (go.mod)")
	return ""
}

func TestEmbeddedDataValid(t *testing.T) {
	doc, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	groups := map[string]bool{}
	for _, g := range doc.Groups {
		groups[g.ID] = true
	}
	for _, want := range []string{"native", "go"} {
		if !groups[want] {
			t.Errorf("missing group %q", want)
		}
	}
}

// TestGeneratedFiles makes the data file authoritative: a component edit that
// skips `go run ./script/notices -write` fails here.
func TestGeneratedFiles(t *testing.T) {
	doc, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	root := repoRoot(t)
	english, err := doc.Section("en")
	if err != nil {
		t.Fatal(err)
	}
	chinese, err := doc.Section("zh")
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		path    string
		want    string
		markers bool
	}{
		{path: "THIRD_PARTY_NOTICES.md", want: doc.Markdown()},
		{path: "README.md", want: english, markers: true},
		{path: "README.zh-CN.md", want: chinese, markers: true},
	}
	for _, tc := range tests {
		t.Run(tc.path, func(t *testing.T) {
			data, err := os.ReadFile(filepath.Join(root, tc.path))
			if err != nil {
				t.Fatal(err)
			}
			got := string(data)
			if tc.markers {
				got, err = GeneratedSection(got)
				if err != nil {
					t.Fatal(err)
				}
			}
			got = strings.ReplaceAll(got, "\r\n", "\n")
			if strings.TrimSpace(got) != strings.TrimSpace(tc.want) {
				t.Fatalf("%s is stale; run `go run ./script/notices -write`\n--- got ---\n%s\n--- want ---\n%s",
					tc.path, got, strings.TrimSpace(tc.want))
			}
		})
	}
}

// TestGoModCovered fails when a dependency is added to go.mod without a notice
// entry. A nested module (goinfer/backend/cuda) is covered by its parent.
func TestGoModCovered(t *testing.T) {
	doc, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(repoRoot(t), "go.mod"))
	if err != nil {
		t.Fatal(err)
	}
	for _, module := range requiredModules(t, string(data)) {
		covered := false
		for _, g := range doc.Groups {
			for _, c := range g.Components {
				if module == c.Name || strings.HasPrefix(module, c.Name+"/") {
					covered = true
				}
			}
		}
		if !covered {
			t.Errorf("go.mod module %s has no entry in internal/notices/components.json", module)
		}
	}
}

// requiredModules reads require block and single-line require directives. It
// deliberately ignores retract, exclude, replace and tool lines.
func requiredModules(t *testing.T, gomod string) []string {
	t.Helper()
	var modules []string
	inRequire := false
	add := func(line string) {
		fields := strings.Fields(line)
		if len(fields) >= 2 && strings.HasPrefix(fields[1], "v") {
			modules = append(modules, fields[0])
		}
	}
	for _, line := range strings.Split(gomod, "\n") {
		trim := strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(trim, "require ("):
			inRequire = true
		case inRequire && trim == ")":
			inRequire = false
		case inRequire:
			add(trim)
		case strings.HasPrefix(trim, "require "):
			add(strings.TrimPrefix(trim, "require "))
		}
	}
	if len(modules) == 0 {
		t.Fatal("no require directives parsed from go.mod")
	}
	return modules
}

func TestSectionLanguages(t *testing.T) {
	doc, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	en, err := doc.Section("en")
	if err != nil {
		t.Fatal(err)
	}
	zh, err := doc.Section("zh")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"## Third-party components", "| Component | Role | License |", "llama.cpp", "THIRD_PARTY_NOTICES.md"} {
		if !strings.Contains(en, want) {
			t.Errorf("English section misses %q", want)
		}
	}
	for _, want := range []string{"## 第三方组件", "| 组件 | 用途 | 许可 |", "llama.cpp", "THIRD_PARTY_NOTICES.md"} {
		if !strings.Contains(zh, want) {
			t.Errorf("Chinese section misses %q", want)
		}
	}
	if _, err := doc.Section("fr"); err == nil {
		t.Error("Section accepted an unsupported language")
	}
}

func TestReplaceSectionRoundTrip(t *testing.T) {
	const doc = "before\n\n" + BeginMarker + "\nold\n" + EndMarker + "\n\nafter\n"
	next, err := ReplaceSection(doc, "new\nbody\n")
	if err != nil {
		t.Fatal(err)
	}
	got, err := GeneratedSection(next)
	if err != nil {
		t.Fatal(err)
	}
	if got != "new\nbody" {
		t.Fatalf("section = %q", got)
	}
	if !strings.HasPrefix(next, "before\n") || !strings.HasSuffix(next, "after\n") {
		t.Fatalf("surrounding text changed:\n%s", next)
	}
	if _, err := ReplaceSection("no markers", "x"); err == nil {
		t.Error("ReplaceSection accepted text without markers")
	}
}
