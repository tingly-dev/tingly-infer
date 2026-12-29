package main

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// defaultBaseRefs are tried in order when `changed` has no --base flag. The
// candidate whose merge-base with HEAD is newest wins, so a stale local main
// does not drag unrelated history into the scope and a freshly fetched
// FETCH_HEAD works in worktrees where `git fetch origin` is unavailable.
var defaultBaseRefs = []string{"origin/main", "main", "master", "FETCH_HEAD"}

// fullFallbackFiles change the module graph or the build setup for every
// package, so the scoped mode cannot narrow them safely.
var fullFallbackFiles = map[string]bool{
	"go.mod":      true,
	"go.sum":      true,
	"go.work":     true,
	"go.work.sum": true,
}

// scope is the set of checks and packages a scoped run must cover.
type scope struct {
	packages   []string // Go package patterns such as ./internal/runtime
	fmtTargets []string // files or directories passed to gofmt -l
	docs       bool     // a Markdown or Taskfile input changed
	generated  bool     // a generator input or artifact changed
	tidy       bool     // at least one Go package changed
	full       bool     // fall back to the full fast set
	reason     string   // why the full fallback was chosen
}

func fullScope(reason string) scope {
	return scope{full: true, reason: reason}
}

func (s *scope) finalize() {
	s.packages = uniqSorted(s.packages)
	s.fmtTargets = uniqSorted(s.fmtTargets)
	s.tidy = len(s.packages) > 0
}

func uniqSorted(items []string) []string {
	if len(items) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(items))
	out := make([]string, 0, len(items))
	for _, item := range items {
		if !seen[item] {
			seen[item] = true
			out = append(out, item)
		}
	}
	sort.Strings(out)
	return out
}

func addPackage(s *scope, dir string) {
	dir = filepath.ToSlash(filepath.Clean(dir))
	if dir == "." || dir == "" {
		s.packages = append(s.packages, ".")
		return
	}
	s.packages = append(s.packages, "./"+strings.TrimPrefix(dir, "./"))
}

func addFmtTarget(s *scope, target string) {
	target = filepath.ToSlash(filepath.Clean(target))
	if target == "" || target == "." || hasDirComponent(target, "testdata") {
		return
	}
	s.fmtTargets = append(s.fmtTargets, target)
}

// affectsGenerated reports whether a path feeds a generated artifact that
// `script/check generated` verifies.
func affectsGenerated(p string) bool {
	switch p {
	case "Taskfile.yml", "THIRD_PARTY_LICENSES.txt", "THIRD_PARTY_NOTICES.md",
		"README.md", "README.zh-CN.md", "llama/surface.yaml", "llama/bindings_gen.go":
		return true
	}
	for _, prefix := range []string{
		"internal/notices", "internal/licenses",
		"script/notices", "script/licenses", "script/llamagen",
		"llama/headers",
	} {
		if p == prefix || strings.HasPrefix(p, prefix+"/") {
			return true
		}
	}
	return false
}

// docOwnedPackages maps documentation files that are also test fixtures for a
// Go package to that package directory. Such a change keeps the docs check
// and also runs the owning package's tests.
var docOwnedPackages = map[string]string{
	"eval/README.md": "internal/eval",
}

// extraPathPackages maps changed paths whose tests live in another package to
// the packages that consume them as fixtures or generated-style inputs.
var extraPathPackages = []struct {
	prefix string
	dirs   []string
}{
	{prefix: "internal/evalreport/testdata", dirs: []string{"cmd/tingly-infer"}},
	{prefix: "internal/llamapack", dirs: []string{"script/llamaupgrade"}},
}

func addExtraPackages(p string, s *scope) {
	for _, rule := range extraPathPackages {
		if p == rule.prefix || strings.HasPrefix(p, rule.prefix+"/") {
			for _, dir := range rule.dirs {
				addPackage(s, dir)
			}
		}
	}
}

// applyPath classifies one repo-relative changed path into s. It returns a
// non-empty reason when the change cannot be scoped and needs the full set.
func applyPath(root, p string, s *scope) string {
	p = filepath.ToSlash(filepath.Clean(p))
	if p == ".." || strings.HasPrefix(p, "../") || filepath.IsAbs(p) {
		return fmt.Sprintf("path %q is outside the repository", p)
	}
	if fullFallbackFiles[p] {
		return fmt.Sprintf("%s changed (affects every package)", p)
	}
	// A deleted or renamed-away path can break a relative Markdown link, which
	// the docs check validates; include docs for anything that no longer exists.
	if !fileExists(filepath.Join(root, filepath.FromSlash(p))) {
		s.docs = true
	}
	gen := affectsGenerated(p)
	if gen {
		s.generated = true
	}
	if p == "Taskfile.yml" {
		s.docs = true
		return ""
	}
	// testdata is never a package itself: Go and resource fixtures belong to
	// the nearest owning package's tests, while Markdown fixtures are also
	// scanned by the docs link check.
	if hasDirComponent(p, "testdata") {
		if strings.HasSuffix(strings.ToLower(p), ".md") {
			s.docs = true
		}
		if dir := nearestPackageDir(root, p); dir != "" {
			addPackage(s, dir)
			return ""
		}
		if gen {
			return ""
		}
		return fmt.Sprintf("no scoped check matches changed path %q", p)
	}
	if strings.HasSuffix(strings.ToLower(p), ".md") {
		s.docs = true
		if dir, ok := docOwnedPackages[p]; ok {
			addPackage(s, dir)
		}
		return ""
	}
	if strings.HasSuffix(p, ".go") {
		dir := path.Dir(p)
		dirPath := root
		if dir != "." {
			dirPath = filepath.Join(root, filepath.FromSlash(dir))
		}
		if !dirExists(dirPath) {
			return fmt.Sprintf("changed package %q was removed; run the full check", dir)
		}
		if !dirHasGoFiles(dirPath) {
			return fmt.Sprintf("changed package %q has no Go files left; run the full check", dir)
		}
		addPackage(s, dir)
		// A deleted Go file still affects its package but cannot be passed to
		// gofmt, which exits non-zero on a missing path.
		if fileExists(filepath.Join(root, filepath.FromSlash(p))) {
			addFmtTarget(s, p)
		}
		return ""
	}
	if gen {
		return ""
	}
	// A non-Go file inside a package subtree (embedded assets, testdata)
	// affects the nearest package that owns it, never the root package.
	if dir := nearestPackageDir(root, p); dir != "" {
		addPackage(s, dir)
		return ""
	}
	return fmt.Sprintf("no scoped check matches changed path %q", p)
}

// classifyOne runs applyPath and adds the explicit cross-package consumers
// for a path.
func classifyOne(root, p string, s *scope) string {
	p = filepath.ToSlash(filepath.Clean(p))
	if reason := applyPath(root, p, s); reason != "" {
		return reason
	}
	addExtraPackages(p, s)
	return ""
}

// classifyPaths maps changed paths to a scoped plan. Any path that cannot be
// narrowed returns a full fallback.
func classifyPaths(root string, paths []string) scope {
	var s scope
	for _, p := range paths {
		if reason := classifyOne(root, p, &s); reason != "" {
			return fullScope(reason)
		}
	}
	s.finalize()
	return s
}

// scopeFromPaths builds a scope from explicit package directories or files,
// resolved relative to cwd. It never needs git.
func scopeFromPaths(root, cwd string, args []string) (scope, error) {
	var s scope
	for _, arg := range args {
		p := arg
		if !filepath.IsAbs(p) {
			p = filepath.Join(cwd, p)
		}
		rel, err := filepath.Rel(root, p)
		if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return s, usagef("changed: path %q is outside the repository", arg)
		}
		p = filepath.ToSlash(filepath.Clean(rel))
		full := filepath.Join(root, filepath.FromSlash(p))
		info, err := os.Stat(full)
		if err != nil {
			return s, usagef("changed: no such path %q", arg)
		}
		if info.IsDir() {
			if hasDirComponent(p, "testdata") {
				if dir := nearestPackageDirFrom(root, p); dir != "" {
					s.docs = true
					if affectsGenerated(p) {
						s.generated = true
					}
					addPackage(&s, dir)
					addExtraPackages(p, &s)
					continue
				}
				return s, usagef("changed: %q is a testdata directory with no owning package", arg)
			}
			if !dirHasGoFiles(full) {
				return s, usagef("changed: %q is not a Go package directory (pass a package directory or a file)", arg)
			}
			if affectsGenerated(p) {
				s.generated = true
			}
			addPackage(&s, p)
			addExtraPackages(p, &s)
			targets, err := dirGoFiles(root, p)
			if err != nil {
				return s, err
			}
			for _, target := range targets {
				addFmtTarget(&s, target)
			}
			continue
		}
		if reason := classifyOne(root, p, &s); reason != "" {
			return fullScope(reason), nil
		}
	}
	s.finalize()
	return s, nil
}

func dirGoFiles(root, relDir string) ([]string, error) {
	dir := filepath.Join(root, filepath.FromSlash(relDir))
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, entry := range entries {
		if entry.IsDir() || !isGoFileName(entry.Name()) {
			continue
		}
		if relDir == "." || relDir == "" {
			out = append(out, entry.Name())
			continue
		}
		out = append(out, path.Join(relDir, entry.Name()))
	}
	return out, nil
}

// isGoFileName reports whether the go command considers name a Go source file.
// Names starting with "_" or "." are ignored by the go tool.
func isGoFileName(name string) bool {
	return strings.HasSuffix(name, ".go") && !strings.HasPrefix(name, "_") && !strings.HasPrefix(name, ".")
}

func dirExists(dir string) bool {
	info, err := os.Stat(dir)
	return err == nil && info.IsDir()
}

func dirHasGoFiles(dir string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if !entry.IsDir() && isGoFileName(entry.Name()) {
			return true
		}
	}
	return false
}

// nearestPackageDir walks up from a file's directory to the closest directory
// below the repository root that directly holds Go files. testdata directories
// are skipped because go tooling ignores them.
func nearestPackageDir(root, p string) string {
	return nearestPackageDirFrom(root, path.Dir(p))
}

func nearestPackageDirFrom(root, dir string) string {
	for dir != "." && dir != "/" && dir != "" {
		if !hasDirComponent(dir, "testdata") && dirHasGoFiles(filepath.Join(root, filepath.FromSlash(dir))) {
			return dir
		}
		parent := path.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return ""
}

// scopeFromGit derives the scope from the working tree, including committed
// branch changes since the merge-base. Detection failures fall back to the
// full set; only an explicit --base that cannot be resolved is an error.
func scopeFromGit(root, baseFlag string) (scope, string, error) {
	if _, err := runGit(root, "rev-parse", "--is-inside-work-tree"); err != nil {
		return fullScope("not a git work tree"), "", nil
	}
	var baseRef, mergeBase string
	if baseFlag != "" {
		if _, err := runGit(root, "rev-parse", "--verify", "--quiet", baseFlag+"^{commit}"); err != nil {
			return scope{}, "", usagef("changed: cannot resolve --base %q", baseFlag)
		}
		out, err := runGit(root, "merge-base", baseFlag, "HEAD")
		if err != nil {
			return fullScope(fmt.Sprintf("cannot compute a merge-base with %s", baseFlag)), baseFlag, nil
		}
		baseRef = baseFlag
		mergeBase = strings.TrimSpace(out)
	} else {
		ref, mb, ok := defaultMergeBase(root)
		if !ok {
			return fullScope("no base ref found (tried " + strings.Join(defaultBaseRefs, ", ") + "); pass --base <ref> or explicit paths"), "", nil
		}
		baseRef, mergeBase = ref, mb
	}
	paths, err := gitChangedPaths(root, mergeBase)
	if err != nil {
		return fullScope(fmt.Sprintf("cannot list changes against %s: %v", mergeBase, err)), baseRef, nil
	}
	if len(paths) == 0 {
		return fullScope(fmt.Sprintf("no changes detected against %s", shortSHA(mergeBase))), baseRef, nil
	}
	sc := classifyPaths(root, paths)
	label := fmt.Sprintf("%s (merge-base %s)", baseRef, shortSHA(mergeBase))
	return sc, label, nil
}

func runGit(root string, args ...string) (string, error) {
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return "", fmt.Errorf("git %s: %s", strings.Join(args, " "), msg)
	}
	return stdout.String(), nil
}

// defaultMergeBase resolves the candidate refs and returns the one whose
// merge-base with HEAD has the newest commit time.
func defaultMergeBase(root string) (ref, mb string, ok bool) {
	var bestTime int64 = -1
	for _, candidate := range defaultBaseRefs {
		if _, err := runGit(root, "rev-parse", "--verify", "--quiet", candidate+"^{commit}"); err != nil {
			continue
		}
		out, err := runGit(root, "merge-base", candidate, "HEAD")
		if err != nil {
			continue
		}
		base := strings.TrimSpace(out)
		if base == "" {
			continue
		}
		var ts int64
		if t, err := runGit(root, "show", "-s", "--format=%ct", base); err == nil {
			ts, _ = strconv.ParseInt(strings.TrimSpace(t), 10, 64)
		}
		if !ok || ts > bestTime {
			ref, mb, bestTime, ok = candidate, base, ts, true
		}
	}
	return ref, mb, ok
}

func shortSHA(sha string) string {
	if len(sha) > 7 {
		return sha[:7]
	}
	return sha
}

// gitChangedPaths lists tracked changes (committed since base, staged and
// unstaged) plus untracked non-ignored files. --no-renames makes a move show
// up as both a deletion and an addition, so the source package is in scope too.
func gitChangedPaths(root, base string) ([]string, error) {
	diff, err := runGit(root, "diff", "--name-only", "--no-renames", "-z", base, "--")
	if err != nil {
		return nil, err
	}
	untracked, err := runGit(root, "ls-files", "--others", "--exclude-standard", "-z")
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	var paths []string
	add := func(text string) {
		for _, item := range strings.Split(text, "\x00") {
			if item == "" {
				continue
			}
			clean := filepath.ToSlash(filepath.Clean(item))
			if seen[clean] {
				continue
			}
			seen[clean] = true
			paths = append(paths, clean)
		}
	}
	add(diff)
	add(untracked)
	sort.Strings(paths)
	return paths, nil
}

// parseChangedArgs accepts --base anywhere, including after explicit paths
// (the standard flag package stops parsing at the first positional argument).
func parseChangedArgs(args []string) (base string, paths []string, err error) {
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			paths = append(paths, args[i+1:]...)
			break
		}
		switch {
		case arg == "--base" || arg == "-base":
			if i+1 >= len(args) {
				return "", nil, errors.New("flag needs an argument: --base")
			}
			i++
			base = args[i]
			if base == "" {
				return "", nil, errors.New("--base must not be empty")
			}
		case strings.HasPrefix(arg, "--base="):
			base = strings.TrimPrefix(arg, "--base=")
			if base == "" {
				return "", nil, errors.New("--base must not be empty")
			}
		case strings.HasPrefix(arg, "-base="):
			base = strings.TrimPrefix(arg, "-base=")
			if base == "" {
				return "", nil, errors.New("--base must not be empty")
			}
		case strings.HasPrefix(arg, "-") && arg != "-":
			if arg == "-h" || arg == "--help" {
				return "", nil, errors.New("flag: help requested")
			}
			return "", nil, fmt.Errorf("flag provided but not defined: %s", strings.TrimLeft(arg, "-"))
		default:
			paths = append(paths, arg)
		}
	}
	return base, paths, nil
}

// runChanged is the scoped inner-loop mode: it derives the affected packages
// (from git or explicit paths), runs only the relevant checks, and runs the
// full fast set when the scope cannot be determined.
func runChanged(c *context, registry []*check) int {
	base, paths, err := parseChangedArgs(c.args)
	if err != nil {
		fmt.Fprintf(c.errOut, "check: changed: %v\n", err)
		return codeUsage
	}
	if base != "" && len(paths) > 0 {
		fmt.Fprintln(c.errOut, "check: changed: cannot combine --base with explicit paths")
		return codeUsage
	}

	var sc scope
	label := ""
	if len(paths) > 0 {
		cwd, err := os.Getwd()
		if err != nil {
			fmt.Fprintf(c.errOut, "check: changed: %v\n", err)
			return codeFail
		}
		sc, err = scopeFromPaths(c.root, cwd, paths)
		if err != nil {
			var usage *usageError
			if errors.As(err, &usage) {
				fmt.Fprintf(c.errOut, "check: %s\n", usage.msg)
				return codeUsage
			}
			fmt.Fprintf(c.errOut, "check: changed: %v\n", err)
			return codeFail
		}
		label = "explicit paths (" + strings.Join(paths, " ") + ")"
	} else {
		var err error
		sc, label, err = scopeFromGit(c.root, base)
		if err != nil {
			var usage *usageError
			if errors.As(err, &usage) {
				fmt.Fprintf(c.errOut, "check: %s\n", usage.msg)
				return codeUsage
			}
			fmt.Fprintf(c.errOut, "check: changed: %v\n", err)
			return codeFail
		}
	}

	// Changed-check arguments must not leak into the checks it runs.
	c.args = nil
	if sc.full {
		fmt.Fprintf(c.out, "changed: full fallback: %s\n", sc.reason)
		checks := fastChecks(registry)
		if len(checks) == 0 {
			fmt.Fprintln(c.errOut, "check: changed: no fast checks registered")
			return codeUsage
		}
		return runChecks(c, "changed", checks, false)
	}
	checks := scopedChecks(registry, sc)
	if len(checks) == 0 {
		fmt.Fprintf(c.out, "changed: full fallback: no scoped check applies (%s)\n", label)
		checks = fastChecks(registry)
		if len(checks) == 0 {
			fmt.Fprintln(c.errOut, "check: changed: no fast checks registered")
			return codeUsage
		}
		return runChecks(c, "changed", checks, false)
	}
	fmt.Fprintf(c.out, "changed: scope from %s\n", label)
	if len(sc.packages) > 0 {
		fmt.Fprintf(c.out, "changed: packages: %s\n", strings.Join(sc.packages, " "))
	}
	return runChecks(c, "changed", checks, true)
}

// scopedChecks assembles the checks for sc in the same order as `all`.
// generated/tidy/docs reuse the registry entries; fmt/vet/cross/test are
// scoped wrappers over the same commands with restricted targets.
func scopedChecks(registry []*check, sc scope) []*check {
	var checks []*check
	if len(sc.fmtTargets) > 0 {
		targets := append([]string(nil), sc.fmtTargets...)
		checks = append(checks, &check{
			name:        "fmt",
			description: "gofmt -l over the changed Go files",
			fast:        true,
			run: func(c *context) error {
				if err := c.noArgs(); err != nil {
					return err
				}
				return runGofmt(c, targets)
			},
		})
	}
	if sc.generated {
		if ch := findCheck(registry, "generated"); ch != nil {
			checks = append(checks, ch)
		}
	}
	if sc.tidy {
		if ch := findCheck(registry, "tidy"); ch != nil {
			checks = append(checks, ch)
		}
	}
	if sc.docs {
		if ch := findCheck(registry, "docs"); ch != nil {
			checks = append(checks, ch)
		}
	}
	if len(sc.packages) > 0 {
		packages := append([]string(nil), sc.packages...)
		checks = append(checks,
			&check{
				name:        "vet",
				description: "go vet (and -tags mlxspike) on the affected packages",
				fast:        true,
				run: func(c *context) error {
					if err := c.noArgs(); err != nil {
						return err
					}
					if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", append([]string{"vet"}, packages...)...); err != nil {
						return err
					}
					if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", append([]string{"vet", "-tags", "mlxspike"}, packages...)...); err != nil {
						return err
					}
					return nil
				},
			},
			&check{
				name:        "cross",
				description: "windows/amd64 vet (and -tags mlxspike) and darwin/arm64 vet on the affected packages",
				fast:        true,
				run: func(c *context) error {
					if err := c.noArgs(); err != nil {
						return err
					}
					env := []string{"CGO_ENABLED=0", "GOOS=windows", "GOARCH=amd64"}
					if _, err := c.exec(env, "go", append([]string{"vet"}, packages...)...); err != nil {
						return fmt.Errorf("windows/amd64 vet: %w", err)
					}
					if _, err := c.exec(env, "go", append([]string{"vet", "-tags", "mlxspike"}, packages...)...); err != nil {
						return fmt.Errorf("windows/amd64 mlxspike vet: %w", err)
					}
					darwin := []string{"CGO_ENABLED=0", "GOOS=darwin", "GOARCH=arm64"}
					if _, err := c.exec(darwin, "go", append([]string{"vet"}, packages...)...); err != nil {
						return fmt.Errorf("darwin/arm64 vet: %w", err)
					}
					return nil
				},
			},
			&check{
				name:        "test",
				description: "go test -count=1 on the affected packages",
				fast:        true,
				run: func(c *context) error {
					if err := c.noArgs(); err != nil {
						return err
					}
					_, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", append([]string{"test", "-count=1"}, packages...)...)
					return err
				},
			},
		)
	}
	return checks
}
