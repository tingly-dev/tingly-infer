# `script/check`

One dispatcher for every repository check. CI calls these subcommands and
developers run the same ones locally, so a green local run and a green CI run
exercise the same code with the same flags.

```sh
go run ./script/check --list      # what every check runs
go run ./script/check all         # the full fast set, with a per-check summary
go run ./script/check changed     # scoped inner loop: affected packages only
go run ./script/check test        # one atomic check on demand
task check:changed                # the same scoped mode through Task
task check:test                   # one atomic check through Task
```

The program uses only the Go standard library and must be run from anywhere
inside the repository (it walks up to the directory holding `go.mod` and
`Taskfile.yml`).

## Checks

| Check | What it runs | In `all` | Needs |
|---|---|---|---|
| `fmt` | `gofmt -l` over the visible top-level entries (never rewrites; lists files and the `gofmt -w` fix). Hidden directories such as `.claude/worktrees` and `.local` are skipped, and `testdata` golden files are excluded because they keep raw generator output. | yes | `gofmt` (found through `go env GOROOT`) |
| `generated` | `go run ./script/notices`, `go run ./script/licenses -check`, `go run ./script/llamagen -check`, a temporary regeneration of `llama/bindings_gen.go` compared byte for byte, and `task --list-all` | yes | `task` v3 |
| `tidy` | `go mod tidy -diff` (must print nothing) | yes | — |
| `docs` | `CGO_ENABLED=0 go test -count=1 ./script/docs` — links, task names, design index | yes | — |
| `vet` | `CGO_ENABLED=0 go vet ./...` and `go vet -tags mlxspike ./...` | yes | — |
| `cross` | `CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build ./cmd/... ./script/...` and `go vet ./...` (plus `-tags mlxspike`). Then `CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go vet ./...`, which type-checks darwin-only files with their tests (an mlx test import cycle once passed Linux CI this way). Cheap cross-platform compile guard: files tagged `!unix` or `darwin` are invisible to the host `vet`/`test` steps. The full four-target matrix stays in `build` (js/plan9/wasip1 are not supported by the purego dependency). | yes | — |
| `test` | `CGO_ENABLED=0 go test -count=1 ./...` | yes | — |
| `eval` | `go run ./cmd/tingly-infer eval --suite smoke --model <default>` against the local model (`TINGLY_EVAL_MODEL`, `TINGLY_QWEN`, or `qwen2.5-0.5b`). Takes about 7 s with cached weights; reports SKIP when no local model is available. | yes (SKIP without weights) | local model weights |
| `race` | `CGO_ENABLED=1 go test -race -count=1 ./internal/runtime ./internal/observe ./internal/cache` | no (slow) | a C toolchain (`go env CC` must exist) |
| `build` | for each target: `go build ./cmd/... ./script/...`, `go vet ./...`, `go vet -tags mlxspike ./...` with `CGO_ENABLED=0`; `--tests` also runs the host suite and a compile-only mlxspike test | no (slow) | — |
| `release` | `go run ./script/release -out <temp dir> -version 0.0.0-check`, including archive extraction, re-hashing and `--version` checks | no (slow) | — |

`all` runs the fast set in this order: `fmt`, `generated`, `tidy`, `docs`,
`vet`, `cross`, `test`, `eval`. It keeps going after a failure and ends with a
per-check summary.

Every `go` command runs with `TINGLY_TEST_ASSETS=env`, so live tests only see
assets named by explicit environment variables (`TINGLY_QWEN`, `YZMA_LIB`, ...)
and not the models and runtimes this machine has cached. Run the live tests
with `task live:test` instead (see `.design/setup.md`, "真实模型测试").

Flags:

- `--verbose` (or `-v`) streams each command's output instead of showing it
  only on failure. Without it, every check still prints the exact command it
  runs.
- `--list` prints the checks and what they run; `all --list` is equivalent.
- `race --packages "./internal/... ./internal/observe"` overrides the targeted
  packages.
- `build --targets linux/amd64,darwin/arm64` overrides the matrix;
  `build --tests` adds the host suite. The `TARGETS` environment variable is
  the default when `--targets` is absent.
- `release` takes no flags; it never publishes and leaves the tree untouched.
- `changed --base <ref>` sets the git base ref; `changed <path ...>` scopes by
  explicit package directories or files instead of git (see below). `--` ends
  flag parsing, and `--base` cannot be combined with explicit paths.

## Scoped inner-loop mode (`changed`)

`all` stays the full local mirror of CI (eight fast checks). For the
edit/test loop use `changed`, which narrows the same checks to the affected
packages:

```sh
go run ./script/check changed                  # committed branch + working tree vs newest merge-base
go run ./script/check changed --base HEAD      # only uncommitted changes
go run ./script/check changed --base main      # committed branch + working tree vs main
go run ./script/check changed ./internal/runtime ./script/docs
go run ./script/check changed internal/runtime/foo.go
task check:changed
```

Without explicit paths, `changed` resolves the base ref (`--base`, or the
candidate among `origin/main`, `main`, `master` and `FETCH_HEAD` whose
merge-base with `HEAD` is newest), then takes `git diff --name-only` against
that merge-base (committed, staged and unstaged changes) plus untracked
non-ignored files. With explicit paths it skips git and uses the given package
directories or files directly.

Path-to-check mapping:

- Go files map to their package; other files under a package subtree
  (embedded assets, `testdata`) map to the nearest owning package (never the
  root package). Those packages get `fmt` (changed files only), `tidy`, `vet`
  (host and `-tags mlxspike`), `cross` (windows/amd64 vet, both tags, and darwin/arm64 vet) and
  `test`. Shared fixtures/source-as-fixture also add their consumer packages:
  `internal/evalreport/testdata` adds `./cmd/tingly-infer`, and
  `internal/llamapack` adds `./script/llamaupgrade`. Reverse dependencies are
  not added transitively; `all` (or `build --tests`) covers cross-package
  breakage before you push.
- Markdown changes run `docs`; `eval/README.md` also maps to `./internal/eval`
  (its suite-table test asserts the README against `eval/suites` and
  `eval/baselines`). Markdown fixtures under `testdata` also get `docs` (the
  docs check scans every Markdown file), and any deleted or renamed-away path
  runs `docs` so broken relative links are caught.
- Generator inputs and artifacts (`internal/notices`, `internal/licenses`,
  `script/notices`, `script/licenses`, `script/llamagen`, `llama/headers`,
  `llama/surface.yaml`, `llama/bindings_gen.go`, `THIRD_PARTY_LICENSES.txt`,
  `THIRD_PARTY_NOTICES.md`, `README.md`, `README.zh-CN.md`) run `generated`;
  Markdown ones also run `docs`.
- `Taskfile.yml` runs `generated` and `docs`.
- `changed` never runs `race`, `build` or `release`; a scoped run also skips
  `eval`, which only runs when `changed` falls back to the full `all` fast
  set. Run `all` (or the specific subcommand) before opening a PR or when
  those matter.

Scoped runs print the base/merge-base, affected packages and the checks they
will run. The mode falls back to the full `all` fast set (with the same
summary, exit codes and exit 3 on skip) when it cannot narrow safely: not a
git work tree, no base ref found, no changes detected against the base,
`go.mod`/`go.sum`/`go.work`/`go.work.sum` changed, a changed package directory
was removed, or a changed path matches no scoped category. Bad explicit
arguments (missing path, non-package directory, path outside the repository,
unresolvable `--base`) are usage errors (exit 2).

Measured on the development host (Go 1.27.3, linux/amd64; single runs, so
indicative only; warm build cache except where noted):

| Scenario | Wall time |
|---|---|
| `all` (full fast set, 8/8 PASS) — first run, cooler cache | 41.8 s |
| `all` (full fast set, 8/8 PASS) — warm cache | 24.2 s |
| `changed ./internal/observe` (one package) | 1.3 s |
| `changed GUIDE.md` (docs only) | 2.7 s |
| `changed README.md` (`generated` + `docs`) | 4.1 s |
| `changed` for this change set (`script/check` + docs + `Taskfile.yml`) | 9.6 s |
| `changed` with no changes (full fallback) | same as `all` |

Recommended loop: use `task check:changed` (or `go run ./script/check
changed --base HEAD`) while editing, then `task check` / `go run ./script/check
all` before pushing. In CI, keep calling the atomic subcommands or `all`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | pass |
| 1 | a check failed; the failing output is printed above the verdict |
| 2 | usage error: unknown check, unknown flag, bad argument |
| 3 | `all` or `changed` (fallback): at least one check was skipped and none failed |

A missing prerequisite is reported as `SKIP` with the reason in `all` (exit 3).
A direct invocation of that same check fails (exit 1): asking for one check
explicitly must not look green when it did not run. A scoped `changed` run
follows the direct-invocation rule (a skip becomes FAIL); only a full-fallback
`changed` run reports SKIP with exit 3. Today `race` (no C
toolchain), `generated` (no `task` binary) and `eval` (no local model weights)
can skip. `eval` is included in `all` because it takes about 7 seconds on a
machine with cached weights; the release workflow's `test` job does not run it
because CI runners have no model weights.

`generated` never parses generator output: it propagates each step's exit
status, relays the diagnostics on failure, then names the stale file and the
command that regenerates it. The licences step is
`go run ./script/licenses -check`, which reports drift (notices and
`llamagen -check` work the same way); a `go run` wrapper collapses the
generator's 0/1/2 status to zero/non-zero, which is all this check needs.

## CI mapping

`.github/workflows/release.yml` runs no inline `go vet`/`go test` sequences in
its `test` job; each step calls a subcommand above:

| Workflow step | Command |
|---|---|
| Formatting | `go run ./script/check fmt` |
| Generated files | `go run ./script/check generated` |
| Module tidiness | `go run ./script/check tidy` |
| Documentation | `go run ./script/check docs` |
| Vet | `go run ./script/check vet` |
| Cross-build (windows/amd64, darwin/arm64 vet) | `go run ./script/check cross` |
| Tests | `go run ./script/check test` |

The release jobs keep their CI-only steps (artifact upload, GHCR login,
`gh release` publish and the published-asset verification); the `release`
check is the local equivalent of building and verifying the archives, not a
publisher.

## Task aliases

`task check` runs `all`; every check also has an alias with the `check:` prefix
that calls the same binary with the same arguments:

```sh
task check          # go run ./script/check all
task check:changed  # go run ./script/check changed (scoped inner loop)
task check:fmt
task check:generated
task check:tidy
task check:docs
task check:vet
task check:cross
task check:test
task check:eval
task check:race
task check:build
task check:release
```

`script/check/platforms.sh` remains as a compatibility wrapper around
`go run ./script/check build`; `task check:platforms` runs the matrix plus the
host test suite.

## Adding a check

Add a `*check` to `defaultChecks` in `main.go` with:

- a unique `name`,
- a `description` naming the exact commands (shown by `--list`),
- `fast: true` only if it is quick and environment-independent enough for
  `all`,
- a `run` function that returns `nil`, a `skipf(...)` for a missing
  prerequisite, or an error (use `usagef(...)` for bad arguments).

Use `context.exec` for every child process so the command is logged and the
exit status propagates. The dispatcher's own behaviour (`--list`, ordering,
SKIP vs FAIL, exit codes) is covered by `main_test.go`; the scoped `changed`
mode's path classification, git diffing and check selection are covered by
`changed_test.go`. If a new check should also run in scoped mode, add it to
`scopedChecks` in `changed.go` (and to the path classification that marks it
needed).
