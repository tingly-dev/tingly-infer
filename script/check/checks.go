package main

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// defaultTargets is the matrix the release workflow ships and platforms.sh
// used to check: the four combinations a user can install an archive for.
var defaultTargets = []string{"linux/amd64", "linux/arm64", "darwin/arm64", "windows/amd64"}

// defaultRacePackages are the concurrency-heavy packages AGENTS.md asks for
// under -race. Keeping the list short keeps the check usable on demand.
var defaultRacePackages = []string{"./internal/runtime", "./internal/observe", "./internal/cache"}

// hostEnv clears GOOS/GOARCH (the go command treats an empty value as unset)
// and applies the given overrides. Host commands must not inherit a
// cross-compilation environment: `GOOS=windows task check:test` would otherwise
// build test binaries that cannot run here.
//
// TINGLY_TEST_ASSETS=env keeps the fast checks hermetic: live tests then run
// only for assets named by explicit environment variables, not for whatever
// models and runtimes this machine has cached (see internal/testassets and
// `task live:test`).
func hostEnv(overrides ...string) []string {
	return append([]string{"GOOS=", "GOARCH=", "TINGLY_TEST_ASSETS=env"}, overrides...)
}

// checkFmt runs gofmt in check mode. It formats no files: gofmt -l lists the
// files that differ, and the error tells the reader to run `gofmt -w`.
func checkFmt(c *context) error {
	if err := c.noArgs(); err != nil {
		return err
	}
	args, err := gofmtTargets(c.root)
	if err != nil {
		return err
	}
	return runGofmt(c, args)
}

// runGofmt runs gofmt -l over targets. gofmt would also walk hidden trees such
// as .claude/worktrees when invoked on the root, so the targets come from
// gofmtTargets or the scoped changed-file list; testdata is filtered from the
// result because it holds golden files that deliberately keep the generator's
// raw output.
func runGofmt(c *context, targets []string) error {
	gofmt, err := gofmtPath()
	if err != nil {
		return err
	}
	out, err := c.exec(nil, gofmt, append([]string{"-l"}, targets...)...)
	if err != nil {
		return fmt.Errorf("gofmt: %w", err)
	}
	var unformatted []string
	for _, file := range uniqLines(out) {
		if hasDirComponent(file, "testdata") {
			continue
		}
		if filepath.IsAbs(file) {
			if rel, err := filepath.Rel(c.root, file); err == nil {
				file = filepath.ToSlash(rel)
			}
		}
		unformatted = append(unformatted, file)
	}
	if len(unformatted) > 0 {
		return fmt.Errorf("%d file(s) are not gofmt'd; run `gofmt -w <file>` on:\n%s",
			len(unformatted), strings.Join(unformatted, "\n"))
	}
	return nil
}

func checkVet(c *context) error {
	if err := c.noArgs(); err != nil {
		return err
	}
	if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "vet", "./..."); err != nil {
		return err
	}
	if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "vet", "-tags", "mlxspike", "./..."); err != nil {
		return err
	}
	return nil
}

// checkCross is the cheap cross-platform compile guard in the fast set. Files
// tagged `!unix` (such as script/limit/signal_other.go) or `darwin` are
// invisible to the host vet and test steps, so windows/amd64 is compiled and
// vetted and darwin/arm64 is vetted here, while the full four-target matrix
// stays in `build`.
func checkCross(c *context) error {
	if err := c.noArgs(); err != nil {
		return err
	}
	env := []string{"CGO_ENABLED=0", "GOOS=windows", "GOARCH=amd64"}
	if _, err := c.exec(env, "go", "build", "./cmd/...", "./script/..."); err != nil {
		return fmt.Errorf("windows/amd64 build: %w", err)
	}
	if _, err := c.exec(env, "go", "vet", "./..."); err != nil {
		return fmt.Errorf("windows/amd64 vet: %w", err)
	}
	if _, err := c.exec(env, "go", "vet", "-tags", "mlxspike", "./..."); err != nil {
		return fmt.Errorf("windows/amd64 mlxspike vet: %w", err)
	}
	// darwin/arm64 vet type-checks the darwin-only files (mlx, apple, Metal
	// loaders) together with their tests, which catches import cycles that
	// exist only in darwin test builds.
	darwin := []string{"CGO_ENABLED=0", "GOOS=darwin", "GOARCH=arm64"}
	if _, err := c.exec(darwin, "go", "vet", "./..."); err != nil {
		return fmt.Errorf("darwin/arm64 vet: %w", err)
	}
	return nil
}

func checkTest(c *context) error {
	if err := c.noArgs(); err != nil {
		return err
	}
	_, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "test", "-count=1", "./...")
	return err
}

func checkDocs(c *context) error {
	if err := c.noArgs(); err != nil {
		return err
	}
	_, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "test", "-count=1", "./script/docs")
	return err
}

// checkEval runs the tiny smoke eval suite against the local model. It is part
// of `all` because it takes about 7 seconds with cached weights; when no local
// model is available it reports SKIP (eval exit status 3), which `all` reports
// as a skip with exit code 3 instead of a failure.
func checkEval(c *context) error {
	if err := c.noArgs(); err != nil {
		return err
	}
	model := strings.TrimSpace(os.Getenv("TINGLY_EVAL_MODEL"))
	if model == "" {
		model = strings.TrimSpace(os.Getenv("TINGLY_QWEN"))
	}
	if model == "" {
		model = "qwen2.5-0.5b"
	}
	args := []string{"run", "./cmd/tingly-infer", "eval", "--suite", "smoke", "--model", model}
	fmt.Fprintf(c.out, "  $ %s\n", formatCommand([]string{"CGO_ENABLED=0"}, "go", args))
	cmd := exec.Command("go", args...)
	cmd.Dir = c.root
	cmd.Env = mergeEnv(os.Environ(), hostEnv("CGO_ENABLED=0"))
	var stdout, stderr bytes.Buffer
	if c.verbose {
		cmd.Stdout = io.MultiWriter(c.out, &stdout)
		cmd.Stderr = io.MultiWriter(c.errOut, &stderr)
	} else {
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
	}
	err := cmd.Run()
	text := stdout.String() + stderr.String()
	if err == nil {
		if !c.verbose {
			// The runtime logs request lines to stderr; keep a passing check output to the table.
			fmt.Fprint(c.out, stdout.String())
		}
		return nil
	}
	// `go run` collapses the child's exit code to 1 but prints a final
	// "exit status N" line on stderr. Only a model-resolution failure (status
	// 3, empty stdout) is a SKIP; anything else is a failure.
	if strings.TrimSpace(stdout.String()) == "" && goRunExitStatus(stderr.String()) == 3 {
		reason := ""
		for _, line := range strings.Split(text, "\n") {
			if rest, ok := strings.CutPrefix(strings.TrimSpace(line), "eval: "); ok {
				reason = strings.TrimSpace(rest)
				break
			}
		}
		if reason == "" {
			reason = "no local eval model is available (set TINGLY_EVAL_MODEL or TINGLY_QWEN, or install qwen2.5-0.5b)"
		}
		return skipf("%s", reason)
	}
	if !c.verbose {
		if out := strings.TrimRight(text, "\n"); out != "" {
			fmt.Fprintf(c.out, "%s\n", indent(out))
		}
	}
	return fmt.Errorf("eval smoke suite failed: %w", err)
}

// goRunExitStatus extracts the child exit code from `go run`'s final
// "exit status N" line, or 0 when it is absent.
func goRunExitStatus(stderr string) int {
	lines := strings.Split(strings.TrimSpace(stderr), "\n")
	if len(lines) == 0 {
		return 0
	}
	var code int
	if _, err := fmt.Sscanf(strings.TrimSpace(lines[len(lines)-1]), "exit status %d", &code); err != nil {
		return 0
	}
	return code
}

func checkTidy(c *context) error {
	if err := c.noArgs(); err != nil {
		return err
	}
	if _, err := c.exec(nil, "go", "mod", "tidy", "-diff"); err != nil {
		return fmt.Errorf("%w\nrun `go mod tidy` and commit go.mod/go.sum", err)
	}
	return nil
}

// checkRace runs the targeted -race packages. -race needs cgo, so a host
// without a C toolchain is a skip in `all` (and a failure when asked for
// directly) rather than a silent pass.
func checkRace(c *context) error {
	fs := flag.NewFlagSet("race", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	packages := fs.String("packages", strings.Join(defaultRacePackages, " "),
		"space- or comma-separated package patterns")
	if err := fs.Parse(c.args); err != nil {
		return usagef("race: %v", err)
	}
	if fs.NArg() > 0 {
		return usagef("race: unexpected argument %q", fs.Arg(0))
	}
	list := splitList(*packages)
	if len(list) == 0 {
		return usagef("race: -packages is empty")
	}
	if _, err := cCompiler(); err != nil {
		return skipf("%s", err)
	}
	args := append([]string{"test", "-race", "-count=1"}, list...)
	if _, err := c.exec(hostEnv("CGO_ENABLED=1"), "go", args...); err != nil {
		return err
	}
	return nil
}

// checkBuild is the cross-platform matrix platforms.sh used to run. Each
// target builds every main package and vets the tree with cgo disabled.
func checkBuild(c *context) error {
	defaultSpec := strings.Join(defaultTargets, ",")
	if env := strings.TrimSpace(os.Getenv("TARGETS")); env != "" {
		defaultSpec = env
	}
	fs := flag.NewFlagSet("build", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	targets := fs.String("targets", defaultSpec, "space- or comma-separated os/arch targets")
	tests := fs.Bool("tests", false, "also run the host test suite and the compile-only mlxspike test")
	if err := fs.Parse(c.args); err != nil {
		return usagef("build: %v", err)
	}
	if fs.NArg() > 0 {
		return usagef("build: unexpected argument %q", fs.Arg(0))
	}
	list, err := parseTargets(*targets)
	if err != nil {
		return usagef("build: %v", err)
	}
	for _, target := range list {
		osName, arch, _ := strings.Cut(target, "/")
		env := []string{"CGO_ENABLED=0", "GOOS=" + osName, "GOARCH=" + arch}
		if _, err := c.exec(env, "go", "build", "./cmd/...", "./script/..."); err != nil {
			return fmt.Errorf("%s: %w", target, err)
		}
		if _, err := c.exec(env, "go", "vet", "./..."); err != nil {
			return fmt.Errorf("%s: %w", target, err)
		}
		if _, err := c.exec(env, "go", "vet", "-tags", "mlxspike", "./..."); err != nil {
			return fmt.Errorf("%s: %w", target, err)
		}
	}
	if *tests {
		if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "test", "./..."); err != nil {
			return fmt.Errorf("host tests: %w", err)
		}
		if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "test", "-run", "XXX", "-tags", "mlxspike", "./..."); err != nil {
			return fmt.Errorf("mlxspike compile test: %w", err)
		}
	}
	return nil
}

// checkRelease builds the real archives into a temporary directory and runs
// script/release's verification (extract, re-hash, --version). Nothing is
// published and the checked-in tree is untouched.
func checkRelease(c *context) error {
	if err := c.noArgs(); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp("", "infer-check-release-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	outDir := filepath.Join(tmp, "dist")
	if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "run", "./script/release",
		"-out", outDir, "-version", "0.0.0-check"); err != nil {
		return err
	}
	return nil
}

// checkGenerated proves every generated artifact matches its source of truth:
// the notices, the licence record, the llama surface manifest, the regenerated
// bindings and the Taskfile. Each failure names the command that regenerates it.
func checkGenerated(c *context) error {
	if err := c.noArgs(); err != nil {
		return err
	}
	if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "run", "./script/notices"); err != nil {
		return fmt.Errorf("%w\nrun `go run ./script/notices -write` to regenerate the notices", err)
	}
	// -check is the whole interface: exit 0 means current, non-zero means stale
	// or that the record cannot be generated. The check consumes only that
	// status and relays the generator's diagnostics, so a wording change in
	// script/licenses cannot break it and a failed generation is not reported
	// as mere drift.
	if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "run", "./script/licenses", "-check"); err != nil {
		return fmt.Errorf("%w\nif THIRD_PARTY_LICENSES.txt is stale, regenerate it with `go run ./script/licenses -write`", err)
	}
	if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "run", "./script/llamagen",
		"-check", "-manifest", "llama/surface.yaml"); err != nil {
		return fmt.Errorf("%w\nrun `go run ./script/llamagen -update` to refresh llama/surface.yaml", err)
	}

	tmp, err := os.MkdirTemp("", "infer-check-bindings-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	generatedPath := filepath.Join(tmp, "bindings_gen.go")
	if _, err := c.exec(hostEnv("CGO_ENABLED=0"), "go", "run", "./script/llamagen",
		"-manifest", "llama/surface.yaml", "-out", generatedPath); err != nil {
		return err
	}
	want, err := os.ReadFile(generatedPath)
	if err != nil {
		return err
	}
	got, err := os.ReadFile(filepath.Join(c.root, "llama", "bindings_gen.go"))
	if err != nil {
		return err
	}
	if !bytes.Equal(want, got) {
		return errors.New("llama/bindings_gen.go is stale; run `go run ./script/llamagen` to regenerate it")
	}

	// The docs check parses Taskfile.yml without the binary; this proves the
	// real runner can load it too. Machines without Task skip rather than
	// pretend the Taskfile was verified.
	task, err := exec.LookPath("task")
	if err != nil {
		return skipf("the task binary is not in PATH; install Task v3 to check Taskfile.yml")
	}
	if _, err := c.exec([]string{"NO_COLOR=1"}, task, "--list-all"); err != nil {
		return fmt.Errorf("Taskfile.yml does not load: %w", err)
	}
	return nil
}

func gofmtPath() (string, error) {
	if out, err := exec.Command("go", "env", "GOROOT").Output(); err == nil {
		path := filepath.Join(strings.TrimSpace(string(out)), "bin", "gofmt")
		if fileExists(path) {
			return path, nil
		}
	}
	if path, err := exec.LookPath("gofmt"); err == nil {
		return path, nil
	}
	return "", errors.New("gofmt not found (looked in GOROOT/bin and PATH)")
}

// cCompiler reports the C toolchain cgo would use, or why there is none.
func cCompiler() (string, error) {
	out, err := exec.Command("go", "env", "CC").Output()
	if err != nil {
		return "", fmt.Errorf("cannot query the C compiler: %v", err)
	}
	fields := strings.Fields(strings.TrimSpace(string(out)))
	if len(fields) == 0 {
		return "", errors.New("`go env CC` is empty; -race needs CGO_ENABLED=1 with a C compiler")
	}
	if _, err := exec.LookPath(fields[0]); err != nil {
		return "", fmt.Errorf("no C toolchain: %q (from `go env CC`) is not in PATH; -race needs CGO_ENABLED=1 with a C compiler", fields[0])
	}
	return strings.Join(fields, " "), nil
}

// splitList splits a comma- or space-separated list, dropping empties and
// duplicates while preserving order.
func splitList(spec string) []string {
	seen := map[string]bool{}
	var out []string
	for _, field := range strings.FieldsFunc(spec, func(r rune) bool {
		return r == ',' || r == ' ' || r == '\t' || r == '\n'
	}) {
		if field == "" || seen[field] {
			continue
		}
		seen[field] = true
		out = append(out, field)
	}
	return out
}

// gofmtTargets lists the top-level entries gofmt should check. Hidden
// directories are skipped explicitly because gofmt descends into them (which
// would pull in .claude/worktrees and .local), as are directories that never
// hold first-party Go source.
func gofmtTargets(root string) ([]string, error) {
	entries, err := os.ReadDir(root)
	if err != nil {
		return nil, err
	}
	skip := map[string]bool{"lib": true, "dist": true, "vendor": true, "node_modules": true, "library": true}
	var args []string
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() {
			if strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_") || skip[name] {
				continue
			}
			args = append(args, name)
			continue
		}
		if strings.HasSuffix(name, ".go") {
			args = append(args, name)
		}
	}
	if len(args) == 0 {
		return nil, errors.New("no Go source entries found")
	}
	return args, nil
}

// hasDirComponent reports whether any path element equals component.
func hasDirComponent(path, component string) bool {
	for _, part := range strings.Split(filepath.ToSlash(path), "/") {
		if part == component {
			return true
		}
	}
	return false
}

func parseTargets(spec string) ([]string, error) {
	list := splitList(spec)
	if len(list) == 0 {
		return nil, errors.New("-targets is empty")
	}
	for _, target := range list {
		osName, arch, ok := strings.Cut(target, "/")
		if !ok || osName == "" || arch == "" || strings.Contains(arch, "/") {
			return nil, fmt.Errorf("target %q is not os/arch", target)
		}
	}
	return list, nil
}
