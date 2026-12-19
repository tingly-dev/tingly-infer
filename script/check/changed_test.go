package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func writeRepoFile(t *testing.T, root, rel, body string) {
	t.Helper()
	full := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func seedClassifyTree(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	for rel, body := range map[string]string{
		"go.mod":                                    "module example.com/tmp\n\ngo 1.27.0\n",
		"GUIDE.md":                                  "# guide\n",
		"infer.go":                                  "package infer\n",
		"internal/foo/foo.go":                       "package foo\n",
		"internal/foo/templates/x.tmpl":             "template\n",
		"internal/foo/testdata/case.go":             "package foo\n",
		"internal/foo/testdata/golden.txt":          "gold\n",
		"internal/foo/testdata/golden.md":           "# golden\n",
		"internal/bar/bar.go":                       "package bar\n",
		"internal/empty/readme.txt":                 "no go files here\n",
		"internal/ignored/_only.go":                 "package ignored\n",
		"internal/evalreport/report.go":             "package evalreport\n",
		"internal/evalreport/testdata/quality.json": "{\"ok\":true}\n",
		"internal/llamapack/assets.go":              "package llamapack\n",
		"script/notices/main.go":                    "package main\n",
		"script/llamagen/main.go":                   "package main\n",
		"script/llamagen/testdata/tiny.yaml":        "version: 1\n",
		"script/llamagen/testdata/tiny.golden.go":   "package main\n",
		"internal/notices/components.json":          "{}\n",
		"internal/eval/eval.go":                     "package eval\n",
		"llama/surface.yaml":                        "surface: {}\n",
		"llama/headers/llama.h":                     "int x;\n",
	} {
		writeRepoFile(t, root, rel, body)
	}
	return root
}

func TestListMentionsChanged(t *testing.T) {
	code, stdout, _ := invoke("--list")
	if code != codePass {
		t.Fatalf("exit = %d, want %d", code, codePass)
	}
	if !strings.Contains(stdout, "`changed`") {
		t.Errorf("listing does not describe the scoped mode:\n%s", stdout)
	}
}

func TestClassifyChangedPaths(t *testing.T) {
	root := seedClassifyTree(t)
	cases := []struct {
		name     string
		paths    []string
		want     scope
		fullText string
	}{
		{
			name:  "single go file",
			paths: []string{"internal/foo/foo.go"},
			want:  scope{packages: []string{"./internal/foo"}, fmtTargets: []string{"internal/foo/foo.go"}, tidy: true},
		},
		{
			name:  "duplicate go files are deduped and packages sorted",
			paths: []string{"internal/foo/foo.go", "internal/foo/foo.go", "internal/bar/bar.go"},
			want: scope{
				packages:   []string{"./internal/bar", "./internal/foo"},
				fmtTargets: []string{"internal/bar/bar.go", "internal/foo/foo.go"},
				tidy:       true,
			},
		},
		{
			name:  "root package go file",
			paths: []string{"infer.go"},
			want:  scope{packages: []string{"."}, fmtTargets: []string{"infer.go"}, tidy: true},
		},
		{
			name:  "plain markdown only",
			paths: []string{"GUIDE.md"},
			want:  scope{docs: true},
		},
		{
			name:  "readme markdown also triggers generated notices",
			paths: []string{"README.md"},
			want:  scope{docs: true, generated: true},
		},
		{
			name:  "taskfile triggers docs and generated",
			paths: []string{"Taskfile.yml"},
			want:  scope{docs: true, generated: true},
		},
		{
			name:     "go.mod requires full fallback",
			paths:    []string{"go.mod"},
			fullText: "go.mod",
		},
		{
			name:     "go.sum requires full fallback",
			paths:    []string{"go.sum"},
			fullText: "go.sum",
		},
		{
			name:  "generator input without go files",
			paths: []string{"internal/notices/components.json"},
			want:  scope{generated: true},
		},
		{
			name:  "generator go file also updates its package",
			paths: []string{"script/notices/main.go"},
			want: scope{
				packages:   []string{"./script/notices"},
				fmtTargets: []string{"script/notices/main.go"},
				generated:  true,
				tidy:       true,
			},
		},
		{
			name:  "generator testdata fixture runs generated and owning package",
			paths: []string{"script/llamagen/testdata/tiny.yaml"},
			want: scope{
				packages:  []string{"./script/llamagen"},
				generated: true,
				tidy:      true,
			},
		},
		{
			name:  "llama surface manifest",
			paths: []string{"llama/surface.yaml"},
			want:  scope{generated: true},
		},
		{
			name:  "vendored llama headers are generated-check inputs",
			paths: []string{"llama/headers/llama.h"},
			want:  scope{generated: true},
		},
		{
			name:  "eval README also maps to the internal/eval readme test",
			paths: []string{"eval/README.md"},
			want:  scope{packages: []string{"./internal/eval"}, docs: true, tidy: true},
		},
		{
			name:  "resource inside a package maps to the package",
			paths: []string{"internal/foo/templates/x.tmpl"},
			want:  scope{packages: []string{"./internal/foo"}, tidy: true},
		},
		{
			name:  "testdata go file maps to owning package but is not gofmt'd",
			paths: []string{"internal/foo/testdata/case.go"},
			want:  scope{packages: []string{"./internal/foo"}, tidy: true},
		},
		{
			name:  "testdata resource maps to owning package",
			paths: []string{"internal/foo/testdata/golden.txt"},
			want:  scope{packages: []string{"./internal/foo"}, tidy: true},
		},
		{
			name:  "testdata markdown maps to owning package and docs",
			paths: []string{"internal/foo/testdata/golden.md"},
			want:  scope{packages: []string{"./internal/foo"}, docs: true, tidy: true},
		},
		{
			name:  "deleted go file keeps package, runs docs, has no fmt target",
			paths: []string{"internal/foo/deleted.go"},
			want:  scope{packages: []string{"./internal/foo"}, docs: true, tidy: true},
		},
		{
			name:  "cross-package fixture adds its consumer package",
			paths: []string{"internal/evalreport/testdata/quality.json"},
			want: scope{
				packages: []string{"./cmd/tingly-infer", "./internal/evalreport"},
				tidy:     true,
			},
		},
		{
			name:  "llamapack source also runs the llamaupgrade consumer",
			paths: []string{"internal/llamapack/assets.go"},
			want: scope{
				packages:   []string{"./internal/llamapack", "./script/llamaupgrade"},
				fmtTargets: []string{"internal/llamapack/assets.go"},
				tidy:       true,
			},
		},
		{
			name:     "directory with only ignored go files falls back",
			paths:    []string{"internal/ignored/_only.go"},
			fullText: "no Go files left",
		},
		{
			name:     "directory with no go files left falls back",
			paths:    []string{"internal/empty/gone.go"},
			fullText: "no Go files left",
		},
		{
			name:     "unknown top-level file falls back",
			paths:    []string{"Dockerfile"},
			fullText: "no scoped check matches",
		},
		{
			name:     "removed package falls back",
			paths:    []string{"internal/gone/gone.go"},
			fullText: "was removed",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := classifyPaths(root, tc.paths)
			if tc.fullText != "" {
				if !got.full {
					t.Fatalf("classifyPaths(%v) = %+v, want full fallback", tc.paths, got)
				}
				if !strings.Contains(got.reason, tc.fullText) {
					t.Errorf("fallback reason = %q, want it to mention %q", got.reason, tc.fullText)
				}
				return
			}
			if got.full {
				t.Fatalf("classifyPaths(%v) fell back: %s", tc.paths, got.reason)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("classifyPaths(%v)\n got = %+v\nwant = %+v", tc.paths, got, tc.want)
			}
		})
	}
}

func TestScopedChecksSelection(t *testing.T) {
	registry := []*check{
		fakeCheck("fmt", true, nil),
		fakeCheck("generated", true, nil),
		fakeCheck("tidy", true, nil),
		fakeCheck("docs", true, nil),
		fakeCheck("vet", true, nil),
		fakeCheck("cross", true, nil),
		fakeCheck("test", true, nil),
		fakeCheck("eval", true, nil),
		fakeCheck("race", false, nil),
	}
	cases := []struct {
		name  string
		scope scope
		want  []string
	}{
		{
			name:  "go package only",
			scope: scope{packages: []string{"./internal/foo"}, fmtTargets: []string{"internal/foo/foo.go"}, tidy: true},
			want:  []string{"fmt", "tidy", "vet", "cross", "test"},
		},
		{
			name:  "resource only package has no fmt",
			scope: scope{packages: []string{"./internal/foo"}, tidy: true},
			want:  []string{"tidy", "vet", "cross", "test"},
		},
		{
			name:  "docs only",
			scope: scope{docs: true},
			want:  []string{"docs"},
		},
		{
			name:  "readme generated and docs",
			scope: scope{docs: true, generated: true},
			want:  []string{"generated", "docs"},
		},
		{
			name:  "generated only",
			scope: scope{generated: true},
			want:  []string{"generated"},
		},
		{
			name:  "eval README runs docs and internal/eval package checks",
			scope: scope{packages: []string{"./internal/eval"}, docs: true, tidy: true},
			want:  []string{"tidy", "docs", "vet", "cross", "test"},
		},
		{
			name:  "everything stays in all order and never runs eval",
			scope: scope{packages: []string{"./internal/foo"}, fmtTargets: []string{"internal/foo/foo.go"}, docs: true, generated: true, tidy: true},
			want:  []string{"fmt", "generated", "tidy", "docs", "vet", "cross", "test"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got []string
			for _, ch := range scopedChecks(registry, tc.scope) {
				got = append(got, ch.name)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("scopedChecks = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestScopeFromExplicitPaths(t *testing.T) {
	root := seedClassifyTree(t)
	writeRepoFile(t, root, "internal/foo/foo_test.go", "package foo\n")
	writeRepoFile(t, root, "docs/readme.txt", "not a package\n")

	t.Run("package directory", func(t *testing.T) {
		sc, err := scopeFromPaths(root, root, []string{"internal/foo"})
		if err != nil {
			t.Fatal(err)
		}
		want := scope{
			packages:   []string{"./internal/foo"},
			fmtTargets: []string{"internal/foo/foo.go", "internal/foo/foo_test.go"},
			tidy:       true,
		}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("scope = %+v, want %+v", sc, want)
		}
	})

	t.Run("single go file via absolute path", func(t *testing.T) {
		sc, err := scopeFromPaths(root, root, []string{filepath.Join(root, "internal/foo/foo.go")})
		if err != nil {
			t.Fatal(err)
		}
		want := scope{
			packages:   []string{"./internal/foo"},
			fmtTargets: []string{"internal/foo/foo.go"},
			tidy:       true,
		}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("scope = %+v, want %+v", sc, want)
		}
	})

	t.Run("relative paths resolve against cwd", func(t *testing.T) {
		cwd := filepath.Join(root, "internal")
		sc, err := scopeFromPaths(root, cwd, []string{"foo"})
		if err != nil {
			t.Fatal(err)
		}
		want := scope{
			packages:   []string{"./internal/foo"},
			fmtTargets: []string{"internal/foo/foo.go", "internal/foo/foo_test.go"},
			tidy:       true,
		}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("scope = %+v, want %+v", sc, want)
		}
		sc, err = scopeFromPaths(root, filepath.Join(root, "internal/foo"), []string{"."})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("dot from subdirectory = %+v, want %+v", sc, want)
		}
	})

	t.Run("duplicate paths dedupe", func(t *testing.T) {
		sc, err := scopeFromPaths(root, root, []string{"internal/foo", "internal/foo/foo.go"})
		if err != nil {
			t.Fatal(err)
		}
		want := scope{
			packages:   []string{"./internal/foo"},
			fmtTargets: []string{"internal/foo/foo.go", "internal/foo/foo_test.go"},
			tidy:       true,
		}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("scope = %+v, want %+v", sc, want)
		}
	})

	t.Run("generator directory sets generated and package", func(t *testing.T) {
		sc, err := scopeFromPaths(root, root, []string{"script/notices"})
		if err != nil {
			t.Fatal(err)
		}
		want := scope{
			packages:   []string{"./script/notices"},
			fmtTargets: []string{"script/notices/main.go"},
			generated:  true,
			tidy:       true,
		}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("scope = %+v, want %+v", sc, want)
		}
	})

	t.Run("markdown file", func(t *testing.T) {
		sc, err := scopeFromPaths(root, root, []string{"GUIDE.md"})
		if err != nil {
			t.Fatal(err)
		}
		if !sc.docs || sc.generated || len(sc.packages) != 0 {
			t.Errorf("scope = %+v, want docs only", sc)
		}
	})

	t.Run("testdata directory maps to owning package and docs", func(t *testing.T) {
		sc, err := scopeFromPaths(root, root, []string{"internal/foo/testdata"})
		if err != nil {
			t.Fatal(err)
		}
		want := scope{packages: []string{"./internal/foo"}, docs: true, tidy: true}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("scope = %+v, want %+v", sc, want)
		}
	})

	t.Run("cross package fixture file adds consumer package", func(t *testing.T) {
		sc, err := scopeFromPaths(root, root, []string{"internal/evalreport/testdata/quality.json"})
		if err != nil {
			t.Fatal(err)
		}
		want := scope{packages: []string{"./cmd/tingly-infer", "./internal/evalreport"}, tidy: true}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("scope = %+v, want %+v", sc, want)
		}
	})

	t.Run("directory with only ignored go files is a usage error", func(t *testing.T) {
		_, err := scopeFromPaths(root, root, []string{"internal/ignored"})
		var usage *usageError
		if !errors.As(err, &usage) {
			t.Fatalf("err = %v, want usage error", err)
		}
	})

	t.Run("non package directory is a usage error", func(t *testing.T) {
		_, err := scopeFromPaths(root, root, []string{"docs"})
		var usage *usageError
		if !errors.As(err, &usage) {
			t.Fatalf("err = %v, want usage error", err)
		}
	})

	t.Run("missing path is a usage error", func(t *testing.T) {
		_, err := scopeFromPaths(root, root, []string{"internal/nope"})
		var usage *usageError
		if !errors.As(err, &usage) {
			t.Fatalf("err = %v, want usage error", err)
		}
	})

	t.Run("path outside repository is a usage error", func(t *testing.T) {
		for _, arg := range []string{"../elsewhere", filepath.Join(root, "..", "elsewhere")} {
			_, err := scopeFromPaths(root, root, []string{arg})
			var usage *usageError
			if !errors.As(err, &usage) {
				t.Fatalf("%s: err = %v, want usage error", arg, err)
			}
		}
	})

	t.Run("global file falls back", func(t *testing.T) {
		sc, err := scopeFromPaths(root, root, []string{"go.mod"})
		if err != nil {
			t.Fatal(err)
		}
		if !sc.full {
			t.Errorf("scope = %+v, want full fallback", sc)
		}
	})
}

func git(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, out)
	}
	return string(out)
}

func initGitRepo(t *testing.T, branch string) string {
	t.Helper()
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git is not installed")
	}
	root := t.TempDir()
	git(t, root, "init", "--quiet")
	git(t, root, "symbolic-ref", "HEAD", "refs/heads/"+branch)
	git(t, root, "config", "user.email", "check@example.com")
	git(t, root, "config", "user.name", "Check Test")
	git(t, root, "config", "commit.gpgsign", "false")
	writeRepoFile(t, root, "go.mod", "module example.com/tmp\n\ngo 1.27.0\n")
	writeRepoFile(t, root, "internal/foo/foo.go", "package foo\n")
	writeRepoFile(t, root, "GUIDE.md", "# guide\n")
	git(t, root, "add", "-A")
	git(t, root, "commit", "--quiet", "-m", "initial")
	return root
}

func TestScopeFromGit(t *testing.T) {
	root := initGitRepo(t, "main")
	git(t, root, "checkout", "--quiet", "-b", "feature")
	writeRepoFile(t, root, "internal/foo/foo.go", "package foo\n\nconst V = 1\n")
	git(t, root, "add", "-A")
	git(t, root, "commit", "--quiet", "-m", "feature change")
	writeRepoFile(t, root, "internal/bar/bar.go", "package bar\n")
	writeRepoFile(t, root, "GUIDE.md", "# guide\n\nchanged\n")

	t.Run("default base includes committed, staged, unstaged and untracked", func(t *testing.T) {
		sc, label, err := scopeFromGit(root, "")
		if err != nil {
			t.Fatal(err)
		}
		if sc.full {
			t.Fatalf("unexpected fallback: %s", sc.reason)
		}
		want := scope{
			packages:   []string{"./internal/bar", "./internal/foo"},
			fmtTargets: []string{"internal/bar/bar.go", "internal/foo/foo.go"},
			docs:       true,
			tidy:       true,
		}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("scope = %+v, want %+v", sc, want)
		}
		if !strings.Contains(label, "main") {
			t.Errorf("label = %q, want base ref name", label)
		}
	})

	t.Run("explicit base HEAD scopes to the working tree", func(t *testing.T) {
		sc, _, err := scopeFromGit(root, "HEAD")
		if err != nil {
			t.Fatal(err)
		}
		want := scope{
			packages:   []string{"./internal/bar"},
			fmtTargets: []string{"internal/bar/bar.go"},
			docs:       true,
			tidy:       true,
		}
		if !reflect.DeepEqual(sc, want) {
			t.Errorf("scope = %+v, want %+v", sc, want)
		}
	})

	t.Run("unknown explicit base is a usage error", func(t *testing.T) {
		_, _, err := scopeFromGit(root, "no-such-ref")
		var usage *usageError
		if !errors.As(err, &usage) {
			t.Fatalf("err = %v, want usage error", err)
		}
	})

	t.Run("global file change falls back", func(t *testing.T) {
		writeRepoFile(t, root, "go.mod", "module example.com/tmp\n\ngo 1.27.0\n\n// changed\n")
		sc, _, err := scopeFromGit(root, "")
		if err != nil {
			t.Fatal(err)
		}
		if !sc.full || !strings.Contains(sc.reason, "go.mod") {
			t.Errorf("scope = %+v, want full fallback mentioning go.mod", sc)
		}
		writeRepoFile(t, root, "go.mod", "module example.com/tmp\n\ngo 1.27.0\n")
	})

	t.Run("clean branch with no changes falls back", func(t *testing.T) {
		clean := initGitRepo(t, "main")
		git(t, clean, "checkout", "--quiet", "-b", "feature")
		sc, _, err := scopeFromGit(clean, "")
		if err != nil {
			t.Fatal(err)
		}
		if !sc.full || !strings.Contains(sc.reason, "no changes detected") {
			t.Errorf("scope = %+v, want no-changes fallback", sc)
		}
	})

	t.Run("no base ref falls back", func(t *testing.T) {
		other := initGitRepo(t, "dev")
		sc, _, err := scopeFromGit(other, "")
		if err != nil {
			t.Fatal(err)
		}
		if !sc.full || !strings.Contains(sc.reason, "no base ref found") {
			t.Errorf("scope = %+v, want no-base fallback", sc)
		}
	})

	t.Run("non git directory falls back", func(t *testing.T) {
		sc, _, err := scopeFromGit(t.TempDir(), "")
		if err != nil {
			t.Fatal(err)
		}
		if !sc.full || !strings.Contains(sc.reason, "not a git work tree") {
			t.Errorf("scope = %+v, want non-git fallback", sc)
		}
	})
}

func TestScopeFromGitRenameIncludesSourcePackage(t *testing.T) {
	root := initGitRepo(t, "main")
	writeRepoFile(t, root, "internal/foo/other.go", "package foo\n")
	writeRepoFile(t, root, "internal/bar/bar.go", "package bar\n")
	git(t, root, "add", "-A")
	git(t, root, "commit", "--quiet", "-m", "setup")
	git(t, root, "checkout", "--quiet", "-b", "feature")
	git(t, root, "mv", "internal/foo/foo.go", "internal/bar/foo.go")
	git(t, root, "commit", "--quiet", "-m", "move")

	sc, _, err := scopeFromGit(root, "")
	if err != nil {
		t.Fatal(err)
	}
	want := scope{
		packages:   []string{"./internal/bar", "./internal/foo"},
		fmtTargets: []string{"internal/bar/foo.go"},
		docs:       true,
		tidy:       true,
	}
	if sc.full {
		t.Fatalf("unexpected fallback: %s", sc.reason)
	}
	if !reflect.DeepEqual(sc, want) {
		t.Errorf("scope = %+v, want %+v", sc, want)
	}
}

func TestParseChangedArgs(t *testing.T) {
	cases := []struct {
		name       string
		args       []string
		wantBase   string
		wantPaths  []string
		wantErrSub string
	}{
		{name: "no args"},
		{name: "base before paths", args: []string{"--base", "main"}, wantBase: "main"},
		{name: "base after path", args: []string{"./pkg", "--base", "main"}, wantBase: "main", wantPaths: []string{"./pkg"}},
		{name: "base equals form", args: []string{"--base=HEAD", "a", "b"}, wantBase: "HEAD", wantPaths: []string{"a", "b"}},
		{name: "double dash ends flags", args: []string{"--", "--base", "x"}, wantPaths: []string{"--base", "x"}},
		{name: "missing base value", args: []string{"--base"}, wantErrSub: "flag needs an argument"},
		{name: "empty base value", args: []string{"--base", ""}, wantErrSub: "--base must not be empty"},
		{name: "empty base equals form", args: []string{"--base=", "pkg"}, wantErrSub: "--base must not be empty"},
		{name: "unknown flag", args: []string{"--bogus"}, wantErrSub: "flag provided but not defined"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			base, paths, err := parseChangedArgs(tc.args)
			if tc.wantErrSub != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErrSub) {
					t.Fatalf("err = %v, want it to contain %q", err, tc.wantErrSub)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if base != tc.wantBase || !reflect.DeepEqual(paths, tc.wantPaths) {
				t.Errorf("parseChangedArgs(%v) = (%q, %v), want (%q, %v)", tc.args, base, paths, tc.wantBase, tc.wantPaths)
			}
		})
	}
}

func TestRunChecksScopedSkipFails(t *testing.T) {
	skip := fakeCheck("needs-task", true, func(*context) error { return skipf("no task binary") })
	var out bytes.Buffer
	c := &context{root: t.TempDir(), out: &out, errOut: &out}
	if code := runChecks(c, "changed", []*check{skip}, true); code != codeFail {
		t.Fatalf("strict changed exit = %d, want %d\n%s", code, codeFail, out.String())
	}
	if !strings.Contains(out.String(), "cannot run: no task binary") || !strings.Contains(out.String(), "changed: FAIL") {
		t.Errorf("strict skip was not reported as failure:\n%s", out.String())
	}
	out.Reset()
	if code := runChecks(c, "all", []*check{skip}, false); code != codeSkip {
		t.Fatalf("non-strict all exit = %d, want %d\n%s", code, codeSkip, out.String())
	}
}

func TestRunChangedFallbackRunsFastChecks(t *testing.T) {
	root := initGitRepo(t, "main")
	var ran []string
	registry := []*check{
		fakeCheck("fmt", true, func(*context) error { ran = append(ran, "fmt"); return nil }),
		fakeCheck("slow", false, func(*context) error { t.Error("slow check must not run"); return nil }),
		fakeCheck("test", true, func(*context) error { ran = append(ran, "test"); return nil }),
	}
	var stdout, stderr bytes.Buffer
	c := &context{root: root, args: []string{"--base", "HEAD"}, out: &stdout, errOut: &stderr}
	code := runChanged(c, registry)
	if code != codePass {
		t.Fatalf("exit = %d, want %d\nstdout:\n%s\nstderr:\n%s", code, codePass, stdout.String(), stderr.String())
	}
	if want := []string{"fmt", "test"}; !reflect.DeepEqual(ran, want) {
		t.Errorf("ran = %v, want %v", ran, want)
	}
	for _, want := range []string{
		"changed: full fallback: no changes detected",
		"changed: running fmt, test",
		"changed: 2 passed, 0 failed, 0 skipped",
		"changed: PASS",
	} {
		if !strings.Contains(stdout.String(), want) {
			t.Errorf("stdout does not contain %q:\n%s", want, stdout.String())
		}
	}
}

func TestRunChangedRejectsConflictingFlags(t *testing.T) {
	var stdout, stderr bytes.Buffer
	c := &context{root: t.TempDir(), args: []string{"--base", "HEAD", "./pkg"}, out: &stdout, errOut: &stderr}
	if code := runChanged(c, defaultChecks); code != codeUsage {
		t.Fatalf("exit = %d, want %d", code, codeUsage)
	}
	if !strings.Contains(stderr.String(), "cannot combine --base with explicit paths") {
		t.Errorf("stderr does not explain the conflict:\n%s", stderr.String())
	}
}

// TestChangedExplicitIntegration runs the real scoped checks against a tiny
// throwaway module so the closure wiring (gofmt, vet, cross-vet, test, tidy)
// is exercised end to end.
func TestChangedExplicitIntegration(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the go toolchain")
	}
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("go is not in PATH")
	}
	root := t.TempDir()
	writeRepoFile(t, root, "go.mod", "module example.com/scoped\n\ngo 1.27.0\n")
	writeRepoFile(t, root, "p/p.go", "package p\n\nfunc Add(a, b int) int { return a + b }\n")
	writeRepoFile(t, root, "p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestAdd(t *testing.T) {\n\tif Add(1, 2) != 3 {\n\t\tt.Fatal(\"bad sum\")\n\t}\n}\n")
	t.Chdir(root)
	var stdout, stderr bytes.Buffer
	c := &context{root: root, args: []string{"p"}, out: &stdout, errOut: &stderr}
	code := runChanged(c, defaultChecks)
	if code != codePass {
		t.Fatalf("exit = %d, want %d\nstdout:\n%s\nstderr:\n%s", code, codePass, stdout.String(), stderr.String())
	}
	for _, want := range []string{
		"changed: packages: ./p",
		"changed: running fmt, tidy, vet, cross, test",
		"changed: 5 passed, 0 failed, 0 skipped",
		"changed: PASS",
	} {
		if !strings.Contains(stdout.String(), want) {
			t.Errorf("stdout does not contain %q:\n%s", want, stdout.String())
		}
	}
}
