// Package docs keeps the project documentation honest: every relative link
// and anchor must resolve, every `task NAME` in code (and every namespaced
// task anywhere) must exist in the Taskfile, and every topic document must be
// listed in the design index. It is pure Go so `CGO_ENABLED=0 go test ./...`
// covers it; the Taskfile fallback needs no external task binary.
package docs

import (
	"fmt"
	"os"
	"os/exec"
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
	linkTextRE = regexp.MustCompile(`\[([^\]]*)\]\([^)]*\)`)
	taskRE     = regexp.MustCompile(`\btask\s+([A-Za-z][A-Za-z0-9:_-]*)`)
	taskKey    = regexp.MustCompile(`^  ([A-Za-z][A-Za-z0-9:_-]*):\s*$`)
	aliasRE    = regexp.MustCompile(`^    aliases:\s*\[(.*)\]\s*$`)
	listRE     = regexp.MustCompile(`^\* (\S+):\s`)
	listAlias  = regexp.MustCompile(`\(aliases: ([^)]*)\)`)
	closingRE  = regexp.MustCompile(`\s+#+\s*$`)
	inlineRE   = regexp.MustCompile("`[^`]*`")
)

// links extracts inline link destinations, handling balanced parentheses and
// <...> destinations. Reference-style links are not used in this repo.
func links(text string) []string {
	var out []string
	for i := 0; i+1 < len(text); i++ {
		if text[i] != ']' || text[i+1] != '(' {
			continue
		}
		j := i + 2
		for j < len(text) && (text[j] == ' ' || text[j] == '\t') {
			j++
		}
		var dest string
		if j < len(text) && text[j] == '<' {
			k := strings.IndexByte(text[j+1:], '>')
			if k < 0 {
				continue
			}
			dest = text[j+1 : j+1+k]
			j += k + 2
		} else {
			start, depth := j, 0
			for j < len(text) {
				switch c := text[j]; {
				case c == '(':
					depth++
				case c == ')':
					if depth == 0 {
						goto done
					}
					depth--
				case (c == ' ' || c == '\t' || c == '\n') && depth == 0:
					goto done
				}
				j++
			}
		done:
			dest = text[start:j]
		}
		if dest != "" {
			out = append(out, dest)
		}
		i = j
	}
	return out
}

// stripCode blanks fenced blocks and inline code so link-shaped examples are
// not validated as clickable links. Line count is preserved for error lines.
func stripCode(text string) string {
	var b strings.Builder
	fence := false
	for _, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimLeft(line, " \t")
		if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
			fence = !fence
			b.WriteString("\n")
			continue
		}
		if fence {
			b.WriteString("\n")
			continue
		}
		b.WriteString(inlineRE.ReplaceAllString(line, ""))
		b.WriteString("\n")
	}
	return b.String()
}

// codeOnly keeps fenced blocks and inline code, where command examples live.
func codeOnly(text string) string {
	var b strings.Builder
	fence := false
	for _, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimLeft(line, " \t")
		if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
			fence = !fence
			continue
		}
		if fence {
			b.WriteString(line)
			b.WriteString("\n")
			continue
		}
		for _, span := range inlineRE.FindAllString(line, -1) {
			b.WriteString(span)
			b.WriteString("\n")
		}
	}
	return b.String()
}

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
			case ".git", ".claude", ".local", "library", "lib", "dist", "vendor", "node_modules":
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
		trimmed := strings.TrimLeft(line, " \t")
		if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
			fence = !fence
			continue
		}
		if fence {
			continue
		}
		if len(line)-len(trimmed) > 3 {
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
		title = closingRE.ReplaceAllString(title, "")
		title = strings.ReplaceAll(title, "`", "")
		title = linkTextRE.ReplaceAllString(title, "$1")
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
		for _, target := range links(stripCode(text)) {
			target = strings.TrimSpace(target)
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
			if !ids[anchor] {
				t.Errorf("%s: link %q has no heading anchor %q in %s", rel, target, anchor, destRel)
			}
		}
	}
}

// taskNames merges Task's own listing (which resolves includes and aliases)
// with the Taskfile parser (which keeps desc-less and internal tasks). The
// parser alone is enough on hosts without the task binary.
func taskNames(t *testing.T, root string) map[string]bool {
	t.Helper()
	names := taskFileNames(t, root)
	for name := range taskList(root) {
		names[name] = true
	}
	return names
}

func taskList(root string) map[string]bool {
	cmd := exec.Command("task", "--list-all")
	cmd.Dir = root
	out, err := cmd.Output()
	if err != nil {
		return nil
	}
	names := map[string]bool{}
	for _, line := range strings.Split(string(out), "\n") {
		if m := listRE.FindStringSubmatch(line); m != nil {
			names[m[1]] = true
		}
		if m := listAlias.FindStringSubmatch(line); m != nil {
			for _, alias := range strings.Split(m[1], ",") {
				alias = strings.Trim(strings.TrimSpace(alias), `'"`)
				if alias != "" {
					names[alias] = true
				}
			}
		}
	}
	return names
}

func taskFileNames(t *testing.T, root string) map[string]bool {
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

// undefinedTaskRefs flags unknown namespaced commands anywhere and unknown
// bare words only inside code, where a command is unambiguous. This keeps
// English prose such as "the task runner restarts" from failing the check.
func undefinedTaskRefs(text string, names map[string]bool) []string {
	var bad []string
	seen := map[string]bool{}
	add := func(name string) {
		if !seen[name] {
			seen[name] = true
			bad = append(bad, name)
		}
	}
	for _, m := range taskRE.FindAllStringSubmatch(text, -1) {
		name := m[1]
		if names[name] || plannedTasks[name] != "" {
			continue
		}
		if strings.Contains(name, ":") {
			add(name)
		}
	}
	for _, m := range taskRE.FindAllStringSubmatch(codeOnly(text), -1) {
		name := m[1]
		if !names[name] && plannedTasks[name] == "" {
			add(name)
		}
	}
	return bad
}

func TestTaskNames(t *testing.T) {
	root := repoRoot(t)
	names := taskNames(t, root)
	for _, rel := range markdownFiles(t, root) {
		data2, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("%s: %v", rel, err)
		}
		for _, name := range undefinedTaskRefs(string(data2), names) {
			t.Errorf("%s: task %q is not defined in Taskfile.yml", rel, name)
		}
	}
}

func TestTaskNamesParsesTaskfile(t *testing.T) {
	root := repoRoot(t)
	sources := map[string]map[string]bool{"Taskfile": taskFileNames(t, root)}
	if names := taskList(root); len(names) > 0 {
		sources["task --list-all"] = names
	}
	for label, names := range sources {
		if len(names) == 0 {
			t.Fatalf("%s: no tasks found", label)
		}
		for _, name := range []string{"bench:mlx", "mlx:fetch", "serve:qwen", "docs:check", "mac:metal", "win", "linux"} {
			if !names[name] {
				t.Errorf("%s: expected task or alias %q", label, name)
			}
		}
		if names["TARGET"] || names["vars"] {
			t.Errorf("%s: top-level variables must not be treated as tasks", label)
		}
	}
	// The merged view also covers tasks hidden from --list-all.
	if names := taskNames(t, root); !names["default"] || !names["try:serve"] {
		t.Errorf("merged task names miss hidden tasks: default=%v try:serve=%v", names["default"], names["try:serve"])
	}
}

// TestTaskfilePullModelOptional pins the pull task's optional --model flag.
// MODEL must stay unset unless the caller passes it; a Taskfile default would
// make `if .MODEL` always true and send a local weight path as a model ID.
func TestTaskfilePullModelOptional(t *testing.T) {
	if _, err := exec.LookPath("task"); err != nil {
		t.Skip("task binary is not installed")
	}
	root := repoRoot(t)
	dryPull := func(t *testing.T, extra ...string) string {
		t.Helper()
		args := append([]string{"--dry", "pull", "CONFIG=config/local.yaml"}, extra...)
		cmd := exec.Command("task", args...)
		cmd.Dir = root
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("task %v: %v\n%s", args, err, out)
		}
		return string(out)
	}
	if out := dryPull(t); strings.Contains(out, "--model") {
		t.Fatalf("pull without MODEL forwarded --model:\n%s", out)
	}
	if out := dryPull(t, "MODEL=qwen"); !strings.Contains(out, `--model "qwen"`) {
		t.Fatalf("pull with MODEL=qwen did not forward --model:\n%s", out)
	}
}

func TestTaskReferenceHeuristic(t *testing.T) {
	names := map[string]bool{"start": true}
	if got := undefinedTaskRefs("the task runner restarts workers", names); len(got) != 0 {
		t.Errorf("English prose flagged: %v", got)
	}
	if got := undefinedTaskRefs("```sh\ntask missing\n```", names); len(got) != 1 {
		t.Errorf("code example not flagged: %v", got)
	}
	if got := undefinedTaskRefs("run task image:fetch next", names); len(got) != 1 {
		t.Errorf("namespaced prose not flagged: %v", got)
	}
	if got := undefinedTaskRefs("`task start` is supported", names); len(got) != 0 {
		t.Errorf("known inline task flagged: %v", got)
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
	for _, target := range links(stripCode(string(data))) {
		filePart, _, _ := strings.Cut(strings.TrimSpace(target), "#")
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
