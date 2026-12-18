package eval

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// TestReadmeCurrentSuitesTableMatchesFiles keeps the human-readable suite
// table in eval/README.md in sync with eval/suites and eval/baselines.
func TestReadmeCurrentSuitesTableMatchesFiles(t *testing.T) {
	root := filepath.Join("..", "..")
	suites, err := LoadDir(filepath.Join(root, "eval", "suites"))
	if err != nil {
		t.Fatalf("load suites: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(root, "eval", "README.md"))
	if err != nil {
		t.Fatalf("read README: %v", err)
	}
	text := string(raw)
	start := strings.Index(text, "## Current suites")
	if start < 0 {
		t.Fatal("eval/README.md has no '## Current suites' section")
	}
	section := text[start:]
	if next := strings.Index(section[len("## Current suites"):], "\n## "); next >= 0 {
		section = section[:len("## Current suites")+next]
	}

	type row struct {
		cases  int
		models string
	}
	rows := map[string]row{}
	for _, line := range strings.Split(section, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "|") {
			continue
		}
		cells := strings.Split(strings.Trim(line, "|"), "|")
		if len(cells) < 3 {
			continue
		}
		name := strings.Trim(strings.TrimSpace(cells[0]), "`")
		if name == "" || name == "Suite" {
			continue
		}
		if strings.Trim(strings.TrimSpace(cells[1]), "-: ") == "" {
			continue
		}
		n, err := strconv.Atoi(strings.TrimSpace(cells[1]))
		if err != nil {
			t.Fatalf("suite %q row has a non-numeric case count %q", name, cells[1])
		}
		rows[name] = row{cases: n, models: cells[2]}
	}
	if len(rows) != len(suites) {
		t.Fatalf("README table lists %d suites, eval/suites has %d", len(rows), len(suites))
	}
	for _, s := range suites {
		r, ok := rows[s.Name]
		if !ok {
			t.Errorf("eval/README.md Current suites table is missing suite %q", s.Name)
			continue
		}
		if r.cases != len(s.Cases) {
			t.Errorf("suite %q: README says %d cases, suite has %d", s.Name, r.cases, len(s.Cases))
		}
		baselineFiles, err := filepath.Glob(filepath.Join(root, "eval", "baselines", s.Name+".*.json"))
		if err != nil {
			t.Fatal(err)
		}
		have := map[string]bool{}
		for _, f := range baselineFiles {
			b, err := LoadBaseline(f)
			if err != nil {
				t.Errorf("suite %q: load baseline %s: %v", s.Name, f, err)
				continue
			}
			model := b.Model
			if model == "" {
				t.Errorf("suite %q: baseline %s has no model field", s.Name, f)
				continue
			}
			have[model] = true
			if b.Suite != "" && b.Suite != s.Name {
				t.Errorf("suite %q: baseline %s records suite %q", s.Name, f, b.Suite)
			}
			want := BaselineFileName(s.Name, model, b.Fingerprint)
			if filepath.Base(f) != want {
				t.Errorf("suite %q: baseline file %q does not match versioned name %q", s.Name, filepath.Base(f), want)
			}
			if !strings.Contains(r.models, "`"+model+"`") {
				t.Errorf("suite %q: README model cell %q does not list baseline model %q", s.Name, strings.TrimSpace(r.models), model)
			}
		}
		// Every backticked model listed for the suite must have a baseline.
		parts := strings.Split(r.models, "`")
		listed := 0
		for i := 1; i < len(parts); i += 2 {
			listed++
			if !have[parts[i]] {
				t.Errorf("suite %q: README lists model %q but eval/baselines has no matching baseline", s.Name, parts[i])
			}
		}
		if listed != len(have) {
			t.Errorf("suite %q: README lists %d models, eval/baselines has %d: %v", s.Name, listed, len(have), have)
		}
	}
}
