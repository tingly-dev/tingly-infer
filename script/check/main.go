// Command check is the one place that knows how this repository is verified.
//
// CI and developers run the same subcommands, so a check that passes locally
// cannot be skipped or quietly rewritten by the workflow. Every subcommand is
// atomic and can be run on its own:
//
//	go run ./script/check fmt        # gofmt check, no rewrite
//	go run ./script/check vet        # go vet ./... and -tags mlxspike
//	go run ./script/check cross      # windows/amd64 build and vet guard
//	go run ./script/check test       # go test -count=1 ./...
//	go run ./script/check race       # targeted -race packages (slower)
//	go run ./script/check docs       # Markdown links, task names, design index
//	go run ./script/check generated  # notices, licences, bindings, surface manifest, Taskfile
//	go run ./script/check tidy       # go mod tidy leaves no diff
//	go run ./script/check build      # cross-platform build and vet matrix
//	go run ./script/check release    # build release archives into a temp dir and verify
//	go run ./script/check all        # the fast set, with a per-check summary
//	go run ./script/check changed    # scoped inner loop: fmt/vet/cross/test on changed packages
//
// `changed` accepts --base <ref> or explicit package paths and falls back to
// the full fast set when nothing changed or the scope cannot be determined.
//
// `--list` prints every check and what it runs. `--verbose` streams the output
// of each command instead of only showing it on failure.
//
// Exit codes: 0 pass, 1 failure, 2 usage or unknown check, 3 `all` completed
// with skipped checks and no failures (a direct invocation of a check whose
// prerequisite is missing fails instead of skipping).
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
	"time"
)

const (
	codePass  = 0
	codeFail  = 1
	codeUsage = 2
	// codeSkip is returned by `all` and by a full-fallback `changed` run: at
	// least one check was skipped and none failed. A direct invocation (and a
	// scoped `changed` run) treats the same skip as a failure (code 1), so a
	// missing prerequisite never looks green when a person or script asked for
	// that check explicitly.
	codeSkip = 3
)

// check is one atomic verification step.
type check struct {
	name string
	// description says what the check runs, including the exact commands. It
	// is printed by --list so a reader knows what `script/check X` will do.
	description string
	// fast marks the checks `all` runs. Slow or environment-dependent checks
	// (race, build, release) stay out and are invoked on demand.
	fast bool
	run  func(*context) error
}

// defaultChecks is the registry in the order `all` and --list present it.
var defaultChecks = []*check{
	{
		name:        "fmt",
		description: "gofmt -l over every package directory (no rewrite; lists files to fix)",
		fast:        true,
		run:         checkFmt,
	},
	{
		name:        "generated",
		description: "script/notices, script/licenses -check, llamagen -check, regenerated bindings and `task --list-all` are current",
		fast:        true,
		run:         checkGenerated,
	},
	{
		name:        "tidy",
		description: "go mod tidy -diff is empty",
		fast:        true,
		run:         checkTidy,
	},
	{
		name:        "docs",
		description: "CGO_ENABLED=0 go test -count=1 ./script/docs (links, task names, design index)",
		fast:        true,
		run:         checkDocs,
	},
	{
		name:        "vet",
		description: "CGO_ENABLED=0 go vet ./... and go vet -tags mlxspike ./...",
		fast:        true,
		run:         checkVet,
	},
	{
		name:        "cross",
		description: "CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build ./cmd/... ./script/... and go vet ./... (+ -tags mlxspike) (non-Unix build tags compile; windows-only guard, full matrix in build)",
		fast:        true,
		run:         checkCross,
	},
	{
		name:        "test",
		description: "CGO_ENABLED=0 go test -count=1 ./...",
		fast:        true,
		run:         checkTest,
	},
	{
		name:        "eval",
		description: "evaluation smoke suite (eval/suites/smoke.yaml) on the local model (TINGLY_EVAL_MODEL, TINGLY_QWEN or qwen2.5-0.5b; ~7s with local weights, SKIP without)",
		fast:        true,
		run:         checkEval,
	},
	{
		name:        "race",
		description: "CGO_ENABLED=1 go test -race on runtime, observe and cache (slower; needs a C toolchain; --packages overrides)",
		fast:        false,
		run:         checkRace,
	},
	{
		name:        "build",
		description: "cross-build and vet linux/amd64, linux/arm64, darwin/arm64 and windows/amd64 (--targets, --tests)",
		fast:        false,
		run:         checkBuild,
	},
	{
		name:        "release",
		description: "go run ./script/release into a temp directory and verify the archives (no publish)",
		fast:        false,
		run:         checkRelease,
	},
}

// context carries what every check needs. args are the check-specific
// arguments after the subcommand name.
type context struct {
	root    string
	verbose bool
	name    string // check being run, used for argument errors
	args    []string
	out     io.Writer
	errOut  io.Writer
}

// skipError reports that a prerequisite is missing. `all` prints it as SKIP;
// a direct invocation turns it into FAIL.
type skipError struct{ reason string }

func (e *skipError) Error() string { return e.reason }

func skipf(format string, args ...any) error {
	return &skipError{reason: fmt.Sprintf(format, args...)}
}

// usageError is a bad invocation of one check; it exits with codeUsage.
type usageError struct{ msg string }

func (e *usageError) Error() string { return e.msg }

func usagef(format string, args ...any) error {
	return &usageError{msg: fmt.Sprintf(format, args...)}
}

type status int

const (
	statusPass status = iota
	statusFail
	statusSkip
)

type result struct {
	check    string
	status   status
	duration time.Duration
	reason   string
	err      error
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	return runWith(args, stdout, stderr, defaultChecks)
}

// runWith is run with an injectable registry so tests can supply fake checks.
func runWith(args []string, stdout, stderr io.Writer, registry []*check) int {
	root, err := repoRoot()
	if err != nil {
		fmt.Fprintf(stderr, "check: %v\n", err)
		return codeUsage
	}
	opts, rest, err := parseGlobal(args)
	if err != nil {
		fmt.Fprintf(stderr, "check: %v\n\n", err)
		printUsage(stderr, registry)
		return codeUsage
	}
	if opts.help {
		printUsage(stdout, registry)
		return codePass
	}
	if opts.list {
		listChecks(stdout, registry)
		return codePass
	}
	if len(rest) == 0 {
		printUsage(stderr, registry)
		return codeUsage
	}

	checkArgs := splitGlobal(rest[1:], &opts)
	if opts.list {
		listChecks(stdout, registry)
		return codePass
	}
	c := &context{root: root, verbose: opts.verbose, args: checkArgs, out: stdout, errOut: stderr}
	if rest[0] == "all" {
		return runAll(c, registry)
	}
	if rest[0] == "changed" {
		return runChanged(c, registry)
	}

	ch := findCheck(registry, rest[0])
	if ch == nil {
		fmt.Fprintf(stderr, "check: unknown check %q\n\n", rest[0])
		listChecks(stderr, registry)
		return codeUsage
	}

	res := execute(c, ch)
	var usage *usageError
	if errors.As(res.err, &usage) {
		fmt.Fprintf(stderr, "check: %s\n", usage.msg)
		return codeUsage
	}
	if res.status == statusSkip {
		// A direct invocation must not look green when its prerequisite is
		// missing; only `all` downgrades this to a SKIP.
		res.status = statusFail
		res.err = fmt.Errorf("cannot run: %s", res.reason)
	}
	printResult(stdout, res)
	if res.status == statusPass {
		return codePass
	}
	return codeFail
}

type globalOptions struct {
	verbose bool
	list    bool
	help    bool
}

// parseGlobal reads the flags that apply to every invocation and returns the
// remaining arguments (the check name and its flags).
func parseGlobal(args []string) (globalOptions, []string, error) {
	var opts globalOptions
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "-v", "--verbose":
			opts.verbose = true
		case "--list":
			opts.list = true
		case "-h", "--help":
			opts.help = true
			return opts, nil, nil
		case "--":
			return opts, args[i+1:], nil
		default:
			if strings.HasPrefix(args[i], "-") {
				return opts, nil, fmt.Errorf("unknown global flag %q", args[i])
			}
			return opts, args[i:], nil
		}
	}
	return opts, nil, nil
}

// splitGlobal removes global flags that appear after the check name, so
// `task check:test -- --verbose` behaves like `script/check --verbose test`.
// No check defines a flag that collides with these names.
func splitGlobal(args []string, opts *globalOptions) []string {
	out := make([]string, 0, len(args))
	for _, arg := range args {
		switch arg {
		case "-v", "--verbose":
			opts.verbose = true
		case "--list":
			opts.list = true
		default:
			out = append(out, arg)
		}
	}
	return out
}

func findCheck(registry []*check, name string) *check {
	for _, ch := range registry {
		if ch.name == name {
			return ch
		}
	}
	return nil
}

func fastNames(registry []*check) []string {
	var names []string
	for _, ch := range registry {
		if ch.fast {
			names = append(names, ch.name)
		}
	}
	return names
}

func listChecks(w io.Writer, registry []*check) {
	fmt.Fprintln(w, "checks:")
	for _, ch := range registry {
		kind := "slow"
		if ch.fast {
			kind = "fast"
		}
		fmt.Fprintf(w, "  %-10s [%s] %s\n", ch.name, kind, ch.description)
	}
	fmt.Fprintf(w, "\nall runs the fast set in this order: %s\n", strings.Join(fastNames(registry), ", "))
	fmt.Fprintln(w, "`all` exits 3 when it skipped a check and nothing failed; a direct invocation fails instead.")
	fmt.Fprintln(w, "`changed` runs a scoped inner-loop subset (fmt, tidy, vet, cross, test; plus generated/docs when")
	fmt.Fprintln(w, "affected packages need them) for changes against a base ref or explicit paths, falling back to `all`")
	fmt.Fprintln(w, "when nothing changed or the scope cannot be determined. A scoped run does not include eval; the")
	fmt.Fprintln(w, "full fallback runs the same fast set as `all`.")
}

func printUsage(w io.Writer, registry []*check) {
	fmt.Fprintln(w, "usage: go run ./script/check [--verbose] [--list] <check> [flags]")
	fmt.Fprintln(w, "       go run ./script/check all [--list]")
	fmt.Fprintln(w, "       go run ./script/check changed [--base <ref>] [path ...]")
	fmt.Fprintln(w)
	listChecks(w, registry)
}

// noArgs rejects leftover arguments for checks that take none.
func (c *context) noArgs() error {
	if len(c.args) == 0 {
		return nil
	}
	return usagef("%s: unexpected argument %q", c.checkName(), c.args[0])
}

// checkName is recorded by execute before run is called.
func (c *context) checkName() string { return c.name }

// exec runs one command, printing it first so a log shows exactly what ran.
// Output is captured and only printed on failure, unless --verbose streams it.
func (c *context) exec(env []string, name string, args ...string) (string, error) {
	fmt.Fprintf(c.out, "  $ %s\n", formatCommand(env, name, args))
	cmd := exec.Command(name, args...)
	cmd.Dir = c.root
	cmd.Env = mergeEnv(os.Environ(), env)
	var buf bytes.Buffer
	if c.verbose {
		cmd.Stdout = io.MultiWriter(c.out, &buf)
		cmd.Stderr = io.MultiWriter(c.errOut, &buf)
	} else {
		cmd.Stdout = &buf
		cmd.Stderr = &buf
	}
	err := cmd.Run()
	out := buf.String()
	if err != nil && !c.verbose {
		if text := strings.TrimRight(out, "\n"); text != "" {
			fmt.Fprintf(c.out, "%s\n", indent(text))
		}
		return out, fmt.Errorf("%s: %w", formatCommand(nil, name, args), err)
	}
	return out, err
}

// mergeEnv applies overrides on top of base, replacing duplicate keys in place
// so the child sees exactly one value per variable.
func mergeEnv(base, overrides []string) []string {
	if len(overrides) == 0 {
		return base
	}
	out := append([]string(nil), base...)
	index := make(map[string]int, len(out))
	for i, kv := range out {
		if key, _, ok := strings.Cut(kv, "="); ok {
			index[key] = i
		}
	}
	for _, kv := range overrides {
		key, _, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if i, found := index[key]; found {
			out[i] = kv
			continue
		}
		index[key] = len(out)
		out = append(out, kv)
	}
	return out
}

func formatCommand(env []string, name string, args []string) string {
	parts := make([]string, 0, len(env)+1+len(args))
	parts = append(parts, env...)
	parts = append(parts, name)
	for _, arg := range args {
		parts = append(parts, quoteArg(arg))
	}
	return strings.Join(parts, " ")
}

func quoteArg(arg string) string {
	if arg == "" {
		return `""`
	}
	if strings.ContainsAny(arg, " \t\n'\"$`\\|&;<>()*?[]{}!") {
		return fmt.Sprintf("%q", arg)
	}
	return arg
}

func indent(text string) string {
	lines := strings.Split(text, "\n")
	for i, line := range lines {
		if line == "" {
			continue
		}
		lines[i] = "    " + line
	}
	return strings.Join(lines, "\n")
}

func uniqLines(text string) []string {
	seen := map[string]bool{}
	var out []string
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || seen[line] {
			continue
		}
		seen[line] = true
		out = append(out, line)
	}
	return out
}

func execute(c *context, ch *check) result {
	c.name = ch.name
	start := time.Now()
	err := ch.run(c)
	res := result{check: ch.name, duration: time.Since(start).Round(time.Millisecond)}
	var skip *skipError
	switch {
	case err == nil:
		res.status = statusPass
	case errors.As(err, &skip):
		res.status = statusSkip
		res.reason = skip.reason
	default:
		res.status = statusFail
		res.err = err
	}
	return res
}

func printResult(w io.Writer, r result) {
	switch r.status {
	case statusPass:
		fmt.Fprintf(w, "%s: PASS (%s)\n", r.check, r.duration)
	case statusSkip:
		fmt.Fprintf(w, "%s: SKIP (%s): %s\n", r.check, r.duration, r.reason)
	case statusFail:
		fmt.Fprintf(w, "%s: FAIL (%s)\n", r.check, r.duration)
		if r.err != nil {
			fmt.Fprintf(w, "%s\n", indent(r.err.Error()))
		}
	}
}

// runAll runs the fast checks in registry order and summarises them.
func runAll(c *context, registry []*check) int {
	list := false
	fs := flag.NewFlagSet("all", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.BoolVar(&list, "list", false, "print checks and exit")
	if err := fs.Parse(c.args); err != nil {
		fmt.Fprintf(c.errOut, "check: all: %v\n", err)
		return codeUsage
	}
	if fs.NArg() > 0 {
		fmt.Fprintf(c.errOut, "check: all: unexpected argument %q\n", fs.Arg(0))
		return codeUsage
	}
	if list {
		listChecks(c.out, registry)
		return codePass
	}

	checks := fastChecks(registry)
	if len(checks) == 0 {
		fmt.Fprintln(c.errOut, "check: all: no fast checks registered")
		return codeUsage
	}
	return runChecks(c, "all", checks, false)
}

func fastChecks(registry []*check) []*check {
	var checks []*check
	for _, ch := range registry {
		if ch.fast {
			checks = append(checks, ch)
		}
	}
	return checks
}

// runChecks runs the given checks in order and prints a per-check summary.
// label is the subcommand name ("all" or "changed") used in the output. When
// strict is true, a skipped check is reported as a failure (like a direct
// invocation) instead of the aggregate SKIP exit code 3.
func runChecks(c *context, label string, checks []*check, strict bool) int {
	names := make([]string, len(checks))
	for i, ch := range checks {
		names[i] = ch.name
	}
	start := time.Now()
	fmt.Fprintf(c.out, "%s: running %s\n", label, strings.Join(names, ", "))

	results := make([]result, 0, len(checks))
	for _, ch := range checks {
		res := execute(c, ch)
		if strict && res.status == statusSkip {
			res.status = statusFail
			res.err = fmt.Errorf("cannot run: %s", res.reason)
		}
		printResult(c.out, res)
		results = append(results, res)
	}

	passed, failed, skipped := 0, 0, 0
	fmt.Fprintf(c.out, "%s: summary\n", label)
	for _, r := range results {
		switch r.status {
		case statusPass:
			passed++
		case statusFail:
			failed++
		case statusSkip:
			skipped++
		}
		line := fmt.Sprintf("  %-4s %-10s %s", statusLabel(r.status), r.check, r.duration)
		if r.status == statusSkip {
			line += ": " + r.reason
		}
		fmt.Fprintln(c.out, line)
	}
	total := time.Since(start).Round(time.Millisecond)
	fmt.Fprintf(c.out, "%s: %d passed, %d failed, %d skipped (%s)\n", label, passed, failed, skipped, total)
	switch {
	case failed > 0:
		fmt.Fprintf(c.out, "%s: FAIL\n", label)
		return codeFail
	case skipped > 0:
		fmt.Fprintf(c.out, "%s: PASS with skips\n", label)
		return codeSkip
	default:
		fmt.Fprintf(c.out, "%s: PASS\n", label)
		return codePass
	}
}

func statusLabel(s status) string {
	switch s {
	case statusPass:
		return "PASS"
	case statusSkip:
		return "SKIP"
	default:
		return "FAIL"
	}
}

// repoRoot walks up from the working directory until it finds the module and
// its Taskfile. Running from a subdirectory therefore still checks the whole
// repository.
func repoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if fileExists(filepath.Join(dir, "go.mod")) && fileExists(filepath.Join(dir, "Taskfile.yml")) {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", errors.New("cannot locate the repository root (go.mod and Taskfile.yml)")
		}
		dir = parent
	}
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
