// Package docs keeps the project documentation honest: every relative link
// and anchor must resolve, every `task NAME` in code (and every namespaced
// task anywhere) must exist in the Taskfile, and every topic document must be
// listed in the design index. It is pure Go so `CGO_ENABLED=0 go test ./...`
// covers it; task names come from Taskfile.yml itself, so the check needs no
// external task binary.
package docs

import (
	"bytes"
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

	"go.yaml.in/yaml/v3"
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
	listRE     = regexp.MustCompile(`^\* (\S+):\s`)
	listAlias  = regexp.MustCompile(`\(aliases: ([^)]*)\)`)
	closingRE  = regexp.MustCompile(`\s+#+\s*$`)
	inlineRE   = regexp.MustCompile("`[^`]*`")
	// ansiRE matches SGR escape sequences. Task forces colour when CI=true,
	// even with stdout piped, so `task --list-all` output is not plain text on
	// GitHub runners.
	ansiRE = regexp.MustCompile("\x1b\\[[0-9;]*[A-Za-z]")
)

// requiredTasks must exist by task name or alias in Taskfile.yml. The aliases
// are included so the platform shortcuts in the guides stay runnable.
var requiredTasks = []string{"eval", "eval:record", "eval:report", "bench:mlx", "mlx:fetch", "serve:qwen", "docs:check", "mac:metal", "win", "linux"}

// requiredListedTasks are the real task names the task binary must show. It
// does not include aliases: Task controls how those are rendered, while the
// YAML parse above is authoritative for them.
var requiredListedTasks = []string{"eval", "eval:record", "eval:report", "bench:mlx", "mlx:fetch", "serve:qwen", "docs:check"}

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

// taskfileDoc is the part of Taskfile.yml this check needs. Top-level
// variables live outside "tasks", so unmarshalling into this shape keeps them
// from being mistaken for tasks. Values stay as raw nodes because Task also
// accepts a shorthand task body (a command string or a list of commands).
type taskfileDoc struct {
	Tasks map[string]yaml.Node `yaml:"tasks"`
}

// taskNames is primarily the Taskfile.yml parse: it keeps desc-less and
// internal tasks and needs no external binary. When the task binary's listing
// is in a format we understand, its names are merged in so included Taskfiles
// (which the YAML parse does not follow) keep working.
func taskNames(t *testing.T, root string) map[string]bool {
	t.Helper()
	names := taskFileNames(t, root)
	if list := taskList(root); list.trusted() {
		for name := range list.names {
			names[name] = true
		}
	}
	return names
}

// taskBinary is the result of asking the task binary about the Taskfile. The
// binary is only a cross-check: a missing binary or an output format we do not
// recognise degrades to "untrusted" instead of failing the docs check.
type taskBinary struct {
	version   string
	raw       string
	names     map[string]bool
	taskLines int
	err       error
}

// trusted reports whether the listing looked like Task's documented format.
// Alias fragments alone are not enough: colour escapes can leave the anchored
// task-line pattern unmatched while the unanchored alias pattern still hits.
func (b taskBinary) trusted() bool {
	return b.err == nil && b.taskLines > 0 && len(b.names) > 0
}

func taskCommand(root string, args ...string) *exec.Cmd {
	cmd := exec.Command("task", args...)
	cmd.Dir = root
	// Belt and braces for Task versions that force colour in CI even without
	// a terminal; taskList also strips escapes from whatever comes back.
	cmd.Env = append(os.Environ(), "NO_COLOR=1")
	return cmd
}

func taskList(root string) taskBinary {
	var b taskBinary
	var stderr bytes.Buffer
	cmd := taskCommand(root, "--list-all")
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		b.err = fmt.Errorf("task --list-all: %w: %s", err, strings.TrimSpace(stderr.String()))
		return b
	}
	if v, err := taskCommand(root, "--version").Output(); err == nil {
		b.version = strings.TrimSpace(string(v))
	} else {
		b.version = "unknown"
	}
	// Strip SGR escapes before parsing and for diagnostics: raw escape soup
	// is unreadable in CI logs.
	b.raw = ansiRE.ReplaceAllString(string(out), "")
	b.names = map[string]bool{}
	for _, line := range strings.Split(b.raw, "\n") {
		if m := listRE.FindStringSubmatch(line); m != nil {
			b.names[m[1]] = true
			b.taskLines++
		}
		if m := listAlias.FindStringSubmatch(line); m != nil {
			for _, alias := range strings.Split(m[1], ",") {
				alias = strings.Trim(strings.TrimSpace(alias), `'"`)
				if alias != "" {
					b.names[alias] = true
				}
			}
		}
	}
	return b
}

func taskFileNames(t *testing.T, root string) map[string]bool {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, "Taskfile.yml"))
	if err != nil {
		t.Fatal(err)
	}
	var doc taskfileDoc
	if err := yaml.Unmarshal(data, &doc); err != nil {
		t.Fatalf("Taskfile.yml: %v", err)
	}
	names := map[string]bool{}
	for name, node := range doc.Tasks {
		names[name] = true
		if node.Kind != yaml.MappingNode {
			continue // shorthand body: `task: command` or a list of commands
		}
		var meta struct {
			Aliases []string `yaml:"aliases"`
		}
		if err := node.Decode(&meta); err != nil {
			t.Fatalf("Taskfile.yml: task %q: %v", name, err)
		}
		for _, alias := range meta.Aliases {
			if alias != "" {
				names[alias] = true
			}
		}
	}
	if len(names) == 0 {
		t.Fatal("no tasks parsed from Taskfile.yml")
	}
	return names
}

func sortedNames(names map[string]bool) []string {
	out := make([]string, 0, len(names))
	for name := range names {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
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
	yamlNames := taskFileNames(t, root)
	for _, name := range requiredTasks {
		if !yamlNames[name] {
			t.Errorf("Taskfile.yml: expected task or alias %q", name)
		}
	}
	if yamlNames["TARGET"] || yamlNames["vars"] {
		t.Errorf("Taskfile.yml: top-level variables must not be treated as tasks")
	}

	// The task binary is a cross-check, not the source of truth. It resolves
	// includes and proves the Taskfile is loadable by the real runner, but its
	// output format is not ours to depend on.
	list := taskList(root)
	switch {
	case list.err != nil:
		t.Logf("skipping task --list-all cross-check: %v", list.err)
	case !list.trusted():
		t.Logf("skipping task --list-all cross-check: unrecognised output from task version %q\nraw output:\n%s",
			list.version, list.raw)
	default:
		for _, name := range requiredListedTasks {
			if !list.names[name] {
				t.Errorf("task %s --list-all: expected task %q\nparsed %d names from the listing: %s\nraw output:\n%s",
					list.version, name, len(list.names), strings.Join(sortedNames(list.names), ", "), list.raw)
			}
		}
		// Names the binary knows but the root Taskfile does not come from
		// includes or a local override. Note them instead of failing: the
		// listing supplements the YAML parse, it does not define it.
		var extra []string
		for _, name := range sortedNames(list.names) {
			if !yamlNames[name] {
				extra = append(extra, name)
			}
		}
		if len(extra) > 0 {
			t.Logf("task %s --list-all names outside the Taskfile.yml parse (includes or overrides): %s",
				list.version, strings.Join(extra, ", "))
		}
	}

	// The merged view also covers tasks hidden from --list-all.
	if names := taskNames(t, root); !names["default"] || !names["try:serve"] {
		t.Errorf("merged task names miss hidden tasks: default=%v try:serve=%v", names["default"], names["try:serve"])
	}
}

// TestTaskfileNamesYAML pins the YAML parser: desc-less, internal and aliased
// tasks must all be found, and top-level variables (anchors included) must not
// leak in as tasks.
func TestTaskfileNamesYAML(t *testing.T) {
	root := t.TempDir()
	const taskfile = `version: '3'
vars:
  TARGET: linux
  LIB: '{{.LIB | default "auto"}}'
tasks:
  default:
    cmds: [task --list]
  bench:mlx:
    desc: bench
  try:serve:
    internal: true
  mac:
    aliases: ['mac:metal']
    desc: macOS
  win:cpu:
    aliases: [win]
    desc: Windows
  quick: echo hi
  steps:
    - echo one
`
	if err := os.WriteFile(filepath.Join(root, "Taskfile.yml"), []byte(taskfile), 0o644); err != nil {
		t.Fatal(err)
	}
	names := taskFileNames(t, root)
	for _, want := range []string{"default", "bench:mlx", "try:serve", "mac", "mac:metal", "win:cpu", "win", "quick", "steps"} {
		if !names[want] {
			t.Errorf("Taskfile.yml parse misses %q (got %v)", want, sortedNames(names))
		}
	}
	for _, unwanted := range []string{"TARGET", "LIB", "vars"} {
		if names[unwanted] {
			t.Errorf("Taskfile.yml parse treated top-level variable %q as a task", unwanted)
		}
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
		out, err := taskCommand(root, args...).CombinedOutput()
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

// TestReadmeLanguageParity keeps README.md and README.zh-CN.md in step: they
// are translated copies of one document, so a documentation link added to one
// language must also appear in the other. Language-switch links between the two
// files and same-page anchors are ignored; anchors on shared targets are
// compared by file only because heading text differs by language.
func TestReadmeLanguageParity(t *testing.T) {
	root := repoRoot(t)
	files := []string{"README.md", "README.zh-CN.md"}
	targets := make(map[string]map[string]bool, len(files))
	for _, rel := range files {
		data, err := os.ReadFile(filepath.Join(root, rel))
		if err != nil {
			t.Fatal(err)
		}
		seen := map[string]bool{}
		for _, target := range links(stripCode(string(data))) {
			target = strings.TrimSpace(target)
			if target == "" || strings.HasPrefix(target, "#") ||
				strings.HasPrefix(target, "http://") || strings.HasPrefix(target, "https://") ||
				strings.HasPrefix(target, "mailto:") || strings.HasPrefix(target, "/") {
				continue
			}
			filePart, _, _ := strings.Cut(target, "#")
			filePart = filepath.ToSlash(filepath.Clean(filePart))
			if filePart == "README.md" || filePart == "README.zh-CN.md" {
				continue
			}
			seen[filePart] = true
		}
		targets[rel] = seen
	}
	for i, rel := range files {
		other := files[1-i]
		for _, target := range sortedNames(targets[other]) {
			if !targets[rel][target] {
				t.Errorf("%s: missing link to %s (present in %s)", rel, target, other)
			}
		}
	}
}
