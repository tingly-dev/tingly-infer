// Package docs keeps the project documentation honest: every relative link
// and anchor must resolve, every `task NAME` mentioned in prose must exist in
// the root Taskfile, and every topic document must be listed in the design
// index. It is pure Go so `CGO_ENABLED=0 go test ./...` covers it.
package docs

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"testing"
	"unicode"
)

// plannedTasks are commands a design document deliberately describes before
// the task exists. Keep this list short and explain each entry; everything
// else must be runnable today.
var plannedTasks = map[string]string{
	"serve:mlx": "proposed in .design/mlx.md, not implemented yet",
	"curl:mlx":  "proposed in .design/mlx.md, not implemented yet",
}

var (
	linkRE  = regexp.MustCompile(`\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)`)
	taskRE  = regexp.MustCompile(`\btask\s+([A-Za-z][A-Za-z0-9:_-]*)`)
	taskKey = regexp.MustCompile(`^  ([A-Za-z][A-Za-z0-9:_-]*):\s*$`)
	aliasRE = regexp.MustCompile(`^    aliases:\s*\[(.*)\]\s*$`)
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
	for _, dir := range candidates {
		if _, err := os.Stat(filepath.Join(dir, "Taskfile.yml")); err == nil {
			return filepath.Clean(dir)
		}
	}
	t.Fatal("cannot locate the repository root (Taskfile.yml)")
	return ""
}

func markdownFiles(t *testing.T, root string) []string {
	t.Helper()
	var files []string
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", ".local", "library", "node_modules":
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(d.Name(), ".md") {
			rel, err := filepath.Rel(root, path)
			if err != nil {
				return err
			}
			files = append(files, filepath.ToSlash(rel))
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	sort.Strings(files)
	return files
}

// slug mimics GitHub's heading id algorithm closely enough for this repo:
// lowercase, drop punctuation except '-' and '_', turn spaces into '-'.
func slug(s string) string {
	s = strings.ToLower(s)
	var b strings.Builder
	for _, r := range s {
		switch {
		case r == ' ':
			b.WriteRune('-')
		case r == '-' || r == '_':
			b.WriteRune(r)
		case unicode.IsLetter(r), unicode.IsDigit(r):
			b.WriteRune(r)
		}
	}
	return b.String()
}

// headings returns every ATX heading slug outside fenced code blocks.
func headings(text string) map[string]bool {
	out := map[string]bool{}
	fence := false
	for _, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
			fence = !fence
			continue
		}
		if fence {
			continue
		}
		if !strings.HasPrefix(trimmed, "#") {
			continue
		}
		level := 0
		for level < len(trimmed) && trimmed[level] == '#' {
			level++
		}
		if level == len(trimmed) || trimmed[level] != ' ' {
			continue
		}
		title := strings.TrimSpace(trimmed[level:])
		title = strings.TrimSuffix(title, "#")
		title = strings.ReplaceAll(title, "`", "")
		title = linkRE.ReplaceAllString(title, "$1")
		base := slug(title)
		if base == "" {
			continue
		}
		id := base
		for n := 1; out[id]; n++ {
			id = fmt.Sprintf("%s-%d", base, n)
		}
		out[id] = true
	}
	return out
}

func TestRelativeLinks(t *testing.T) {
	root := repoRoot(t)
	files := markdownFiles(t, root)
	cache := map[string]map[string]bool{}
	for _, rel := range files {
		path := filepath.Join(root, filepath.FromSlash(rel))
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("%s: %v", rel, err)
		}
		text := string(data)
		for _, m := range linkRE.FindAllStringSubmatch(text, -1) {
			target := strings.TrimSpace(m[1])
			if target == "" || strings.HasPrefix(target, "http://") ||
				strings.HasPrefix(target, "https://") || strings.HasPrefix(target, "mailto:") ||
				strings.HasPrefix(target, "/") {
				continue
			}
			filePart, anchor, _ := strings.Cut(target, "#")
			if filePart == "" {
				filePart = filepath.Base(rel)
			}
			destRel := filepath.ToSlash(filepath.Clean(filepath.Join(filepath.Dir(rel), filePart)))
			if destRel == ".." || strings.HasPrefix(destRel, "../") {
				t.Errorf("%s: link %q escapes the repository", rel, target)
				continue
			}
			dest := filepath.Join(root, filepath.FromSlash(destRel))
			if _, err := os.Stat(dest); err != nil {
				t.Errorf("%s: link %q points at missing %s", rel, target, destRel)
				continue
			}
			if anchor == "" {
				continue
			}
			if !strings.HasSuffix(destRel, ".md") {
				t.Errorf("%s: link %q uses an anchor on a non-markdown file", rel, target)
				continue
			}
			ids, ok := cache[destRel]
			if !ok {
				data, err := os.ReadFile(dest)
				if err != nil {
					t.Fatalf("%s: %v", destRel, err)
				}
				ids = headings(string(data))
				cache[destRel] = ids
			}
			if !ids[strings.ToLower(anchor)] {
				t.Errorf("%s: link %q has no heading anchor %q in %s", rel, target, anchor, destRel)
			}
		}
	}
}

func taskNames(t *testing.T, root string) map[string]bool {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, "Taskfile.yml"))
	if err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	inTasks := false
	for _, line := range strings.Split(string(data), "\n") {
		if strings.TrimRight(line, " ") == "tasks:" {
			inTasks = true
			continue
		}
		if inTasks && line != "" && line[0] != ' ' && line[0] != '\t' {
			inTasks = false
		}
		if !inTasks {
			continue
		}
		if m := taskKey.FindStringSubmatch(line); m != nil {
			names[m[1]] = true
		}
		if m := aliasRE.FindStringSubmatch(line); m != nil {
			for _, alias := range strings.Split(m[1], ",") {
				alias = strings.Trim(strings.TrimSpace(alias), `'"`)
				if alias != "" {
					names[alias] = true
				}
			}
		}
	}
	if len(names) == 0 {
		t.Fatal("no tasks parsed from Taskfile.yml")
	}
	return names
}

func TestTaskNames(t *testing.T) {
	root := repoRoot(t)
	names := taskNames(t, root)
	for _, rel := range markdownFiles(t, root) {
		data2, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("%s: %v", rel, err)
		}
		for _, m := range taskRE.FindAllStringSubmatch(string(data2), -1) {
			name := m[1]
			if names[name] || plannedTasks[name] != "" {
				continue
			}
			t.Errorf("%s: task %q is not defined in Taskfile.yml", rel, name)
		}
	}
}

func TestTaskNamesParsesTaskfile(t *testing.T) {
	names := taskNames(t, repoRoot(t))
	for _, name := range []string{"bench:mlx", "mlx:fetch", "serve:qwen", "mac:metal", "win", "linux"} {
		if !names[name] {
			t.Errorf("expected task or alias %q to be parsed", name)
		}
	}
	if names["TARGET"] || names["vars"] {
		t.Error("top-level variables must not be treated as tasks")
	}
}

func TestDesignIndex(t *testing.T) {
	root := repoRoot(t)
	index := filepath.Join(root, ".design", "README.md")
	data, err := os.ReadFile(index)
	if err != nil {
		t.Fatal(err)
	}
	linked := map[string]bool{}
	for _, m := range linkRE.FindAllStringSubmatch(string(data), -1) {
		target := strings.TrimSpace(m[1])
		filePart, _, _ := strings.Cut(target, "#")
		if strings.HasPrefix(filePart, "http") || filePart == "" {
			continue
		}
		linked[filepath.ToSlash(filepath.Clean(filepath.Join(".design", filePart)))] = true
	}
	entries, err := filepath.Glob(filepath.Join(root, ".design", "*.md"))
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		base := filepath.Base(entry)
		if base == "README.md" {
			continue
		}
		rel := ".design/" + base
		if !linked[rel] {
			t.Errorf("design topic %s is not listed in .design/README.md", rel)
		}
	}
}
