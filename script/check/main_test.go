package main

import (
	"bytes"
	"errors"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

// fakeCheck builds a registry entry whose behavior the test controls.
func fakeCheck(name string, fast bool, run func(*context) error) *check {
	return &check{name: name, description: "fake check " + name, fast: fast, run: run}
}

func invoke(args ...string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := runWith(args, &stdout, &stderr, defaultChecks)
	return code, stdout.String(), stderr.String()
}

func invokeRegistry(registry []*check, args ...string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := runWith(args, &stdout, &stderr, registry)
	return code, stdout.String(), stderr.String()
}

func TestListNamesEveryCheck(t *testing.T) {
	for _, args := range [][]string{{"--list"}, {"all", "--list"}} {
		code, stdout, _ := invoke(args...)
		if code != codePass {
			t.Fatalf("%v: exit = %d, want %d", args, code, codePass)
		}
		for _, name := range []string{"fmt", "vet", "cross", "test", "race", "docs", "generated", "tidy", "build", "release", "eval"} {
			if !strings.Contains(stdout, name) {
				t.Errorf("%v: listing does not mention %q:\n%s", args, name, stdout)
			}
		}
		if !strings.Contains(stdout, "all runs the fast set in this order: fmt, generated, tidy, docs, vet, cross, test, eval") {
			t.Errorf("%v: listing does not describe the all order:\n%s", args, stdout)
		}
	}
}

func TestUnknownCheckFailsWithUsage(t *testing.T) {
	code, _, stderr := invoke("nope")
	if code != codeUsage {
		t.Fatalf("exit = %d, want %d", code, codeUsage)
	}
	if !strings.Contains(stderr, `unknown check "nope"`) {
		t.Errorf("stderr does not name the unknown check:\n%s", stderr)
	}
	if !strings.Contains(stderr, "fmt") {
		t.Errorf("stderr does not list the known checks:\n%s", stderr)
	}
}

func TestUnknownGlobalFlagFailsWithUsage(t *testing.T) {
	code, _, stderr := invoke("--bogus")
	if code != codeUsage {
		t.Fatalf("exit = %d, want %d", code, codeUsage)
	}
	if !strings.Contains(stderr, "unknown global flag") {
		t.Errorf("stderr does not explain the flag:\n%s", stderr)
	}
}

// TestAllOrderAndSummary pins the order `all` runs checks in and the per-check
// summary it prints afterwards.
func TestAllOrderAndSummary(t *testing.T) {
	var order []string
	registry := []*check{
		fakeCheck("first", true, func(*context) error { order = append(order, "first"); return nil }),
		fakeCheck("slow", false, func(*context) error {
			t.Error("all must not run slow checks")
			return nil
		}),
		fakeCheck("second", true, func(*context) error { order = append(order, "second"); return nil }),
	}
	code, stdout, _ := invokeRegistry(registry, "all")
	if code != codePass {
		t.Fatalf("exit = %d, want %d\n%s", code, codePass, stdout)
	}
	if want := []string{"first", "second"}; !reflect.DeepEqual(order, want) {
		t.Fatalf("order = %v, want %v", order, want)
	}
	first := strings.Index(stdout, "first: PASS")
	second := strings.Index(stdout, "second: PASS")
	if first < 0 || second < 0 || first > second {
		t.Errorf("summary is not in registry order:\n%s", stdout)
	}
	if !strings.Contains(stdout, "all: 2 passed, 0 failed, 0 skipped") {
		t.Errorf("missing summary counts:\n%s", stdout)
	}
	if !strings.Contains(stdout, "all: PASS") {
		t.Errorf("missing overall verdict:\n%s", stdout)
	}
}

// TestSkipVersusFailSemantics pins the difference between `all`, where a
// missing prerequisite is a SKIP with exit 3, and a direct invocation, where
// the same check fails.
func TestSkipVersusFailSemantics(t *testing.T) {
	skip := fakeCheck("needs-cc", true, func(*context) error { return skipf("no C toolchain") })
	pass := fakeCheck("fine", true, func(*context) error { return nil })
	fail := fakeCheck("broken", true, func(*context) error { return errors.New("boom") })

	t.Run("all skip only exits 3", func(t *testing.T) {
		code, stdout, _ := invokeRegistry([]*check{skip}, "all")
		if code != codeSkip {
			t.Fatalf("exit = %d, want %d\n%s", code, codeSkip, stdout)
		}
		if !strings.Contains(stdout, "needs-cc: SKIP") || !strings.Contains(stdout, "no C toolchain") {
			t.Errorf("skip reason is not reported:\n%s", stdout)
		}
		if !strings.Contains(stdout, "all: PASS with skips") {
			t.Errorf("missing skip verdict:\n%s", stdout)
		}
	})

	t.Run("all skip plus pass exits 3", func(t *testing.T) {
		code, _, _ := invokeRegistry([]*check{skip, pass}, "all")
		if code != codeSkip {
			t.Fatalf("exit = %d, want %d", code, codeSkip)
		}
	})

	t.Run("all failure wins over skip", func(t *testing.T) {
		code, stdout, _ := invokeRegistry([]*check{skip, fail}, "all")
		if code != codeFail {
			t.Fatalf("exit = %d, want %d\n%s", code, codeFail, stdout)
		}
		if !strings.Contains(stdout, "all: 0 passed, 1 failed, 1 skipped") {
			t.Errorf("counts do not report both outcomes:\n%s", stdout)
		}
	})

	t.Run("direct invocation fails", func(t *testing.T) {
		code, stdout, _ := invokeRegistry([]*check{skip}, "needs-cc")
		if code != codeFail {
			t.Fatalf("exit = %d, want %d\n%s", code, codeFail, stdout)
		}
		if strings.Contains(stdout, "SKIP") {
			t.Errorf("direct invocation reported SKIP:\n%s", stdout)
		}
		if !strings.Contains(stdout, "FAIL") || !strings.Contains(stdout, "cannot run: no C toolchain") {
			t.Errorf("failure does not explain the missing prerequisite:\n%s", stdout)
		}
	})
}

// TestExitCodePropagation proves a failing command inside a check becomes a
// failed check and a non-zero exit, and that the exact command is logged.
func TestExitCodePropagation(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses /bin/sh")
	}
	ok := fakeCheck("ok", true, func(c *context) error {
		_, err := c.exec(nil, "sh", "-c", "echo hello")
		return err
	})
	failing := fakeCheck("failing", true, func(c *context) error {
		_, err := c.exec(nil, "sh", "-c", "exit 7")
		return err
	})

	code, stdout, _ := invokeRegistry([]*check{ok}, "ok")
	if code != codePass {
		t.Fatalf("passing command: exit = %d, want %d\n%s", code, codePass, stdout)
	}
	if !strings.Contains(stdout, `$ sh -c "echo hello"`) {
		t.Errorf("command was not logged verbatim:\n%s", stdout)
	}
	if strings.Contains(stdout, "    hello") {
		t.Errorf("non-verbose run echoed successful output:\n%s", stdout)
	}

	code, stdout, _ = invokeRegistry([]*check{failing}, "failing")
	if code != codeFail {
		t.Fatalf("failing command: exit = %d, want %d\n%s", code, codeFail, stdout)
	}
	if !strings.Contains(stdout, "exit status 7") {
		t.Errorf("child exit status was not surfaced:\n%s", stdout)
	}
}

func TestVerboseStreamsOutput(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses /bin/sh")
	}
	echo := fakeCheck("echo", true, func(c *context) error {
		_, err := c.exec(nil, "sh", "-c", "echo streamed")
		return err
	})
	for _, args := range [][]string{
		{"--verbose", "echo"},
		{"echo", "--verbose"}, // Task aliases append CLI_ARGS after the check
	} {
		code, stdout, _ := invokeRegistry([]*check{echo}, args...)
		if code != codePass {
			t.Fatalf("%v: exit = %d, want %d\n%s", args, code, codePass, stdout)
		}
		if !strings.Contains(stdout, "streamed") {
			t.Errorf("%v: --verbose did not stream command output:\n%s", args, stdout)
		}
	}
}

// TestGofmtTargetsSkipsHiddenDirectories pins the walk that keeps gofmt out of
// .claude/worktrees and other hidden trees (gofmt itself descends into them).
func TestGofmtTargetsSkipsHiddenDirectories(t *testing.T) {
	root := t.TempDir()
	for _, dir := range []string{".hidden", "internal", "lib", "_ignore"} {
		if err := os.MkdirAll(filepath.Join(root, dir), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "root.go"), []byte("package x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	args, err := gofmtTargets(root)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"internal", "root.go"}; !reflect.DeepEqual(args, want) {
		t.Fatalf("gofmtTargets = %v, want %v", args, want)
	}
}

func TestCrossRejectsUnexpectedArgument(t *testing.T) {
	code, _, stderr := invoke("cross", "extra")
	if code != codeUsage {
		t.Fatalf("exit = %d, want %d", code, codeUsage)
	}
	if !strings.Contains(stderr, `unexpected argument "extra"`) {
		t.Errorf("stderr does not explain the argument error:\n%s", stderr)
	}
}

func TestCheckArgumentErrorsUseUsageExit(t *testing.T) {
	noArgs := fakeCheck("quiet", true, func(c *context) error { return c.noArgs() })
	code, _, stderr := invokeRegistry([]*check{noArgs}, "quiet", "extra")
	if code != codeUsage {
		t.Fatalf("exit = %d, want %d", code, codeUsage)
	}
	if !strings.Contains(stderr, `unexpected argument "extra"`) {
		t.Errorf("stderr does not explain the argument error:\n%s", stderr)
	}
}

// TestGeneratedDetectsStaleLicenseRecord proves the licence record is part of
// `generated`: a clean tree passes, and one byte of drift fails with the
// stale file and the command that regenerates it. The test runs on a copy so
// the checkout is never modified.
func TestGeneratedDetectsStaleLicenseRecord(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the real generators")
	}
	if _, err := exec.LookPath("task"); err != nil {
		t.Skip("the task binary is not in PATH")
	}
	src, err := repoRoot()
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	copyTree(t, src, root)
	c := &context{root: root, out: io.Discard, errOut: io.Discard}
	// Any drift fails here, not just the licence record; that is `generated`
	// working as intended, but on a dirty checkout it is not this test's
	// subject, so name the tree in the message.
	if err := checkGenerated(c); err != nil {
		t.Fatalf("generated on the copied working tree: %v", err)
	}

	path := filepath.Join(root, "THIRD_PARTY_LICENSES.txt")
	current, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, append(current, "deliberately stale\n"...), 0o644); err != nil {
		t.Fatal(err)
	}
	err = checkGenerated(c)
	if err == nil {
		t.Fatal("generated accepted a stale THIRD_PARTY_LICENSES.txt")
	}
	for _, want := range []string{"THIRD_PARTY_LICENSES.txt", "go run ./script/licenses -write"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
}

// copyTree copies the repository's working tree into dst. git lists the tree so
// ignored local artifacts (model weights, archives, caches) stay behind; the
// copy only needs what the generators read. Tracked files deleted locally are
// skipped, and untracked files are included so the test sees work in progress.
func copyTree(t *testing.T, src, dst string) {
	t.Helper()
	listing, err := exec.Command("git", "-C", src,
		"ls-files", "-z", "--cached", "--others", "--exclude-standard").Output()
	if err != nil {
		t.Skipf("cannot list the working tree with git: %v", err)
	}
	for _, rel := range strings.Split(string(listing), "\x00") {
		if rel == "" {
			continue
		}
		source := filepath.Join(src, rel)
		// Never copy the destination into itself when TMPDIR sits inside the
		// repository.
		if source == dst || strings.HasPrefix(source, dst+string(filepath.Separator)) {
			continue
		}
		info, err := os.Stat(source)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		if !info.Mode().IsRegular() {
			continue
		}
		target := filepath.Join(dst, rel)
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(source)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(target, data, info.Mode().Perm()); err != nil {
			t.Fatal(err)
		}
	}
}

func TestSplitListAndTargets(t *testing.T) {
	got := splitList(" linux/amd64,linux/arm64  darwin/arm64,linux/amd64 ")
	want := []string{"linux/amd64", "linux/arm64", "darwin/arm64"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("splitList = %v, want %v", got, want)
	}
	if _, err := parseTargets("linux"); err == nil {
		t.Error("parseTargets accepted a target without an arch")
	}
	if _, err := parseTargets(""); err == nil {
		t.Error("parseTargets accepted an empty list")
	}
}

func TestGoRunExitStatus(t *testing.T) {
	cases := []struct {
		stderr string
		want   int
	}{
		{"eval: missing model\nexit status 3\n", 3},
		{"eval: missing model\nexit status 3", 3},
		{"eval: failed\nexit status 1\n", 1},
		{"some output mentioning exit status 3 in the middle\nexit status 1\n", 1},
		{"", 0},
	}
	for _, tc := range cases {
		if got := goRunExitStatus(tc.stderr); got != tc.want {
			t.Errorf("goRunExitStatus(%q) = %d, want %d", tc.stderr, got, tc.want)
		}
	}
}
