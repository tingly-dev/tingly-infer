// Command validate runs the platform validation for one preset (mac-metal,
// linux-cpu, linux-cuda, linux-vulkan, windows-cpu, windows-cuda or vdevice)
// and writes a single self-describing report (Markdown and JSON) to send
// back:
//
//	go run ./script/validate                     # auto-detect the preset
//	go run ./script/validate --profile vdevice   # simulated hardware only
//	go run ./script/validate --quick             # skip check all and the evals
//	go run ./script/validate --steps serve,eval  # only these steps (prefixes match)
//	go run ./script/validate --list              # print the plan and exit
//
// Steps continue after a failure. Models come from the default Hugging Face
// cache and ~/.tingly-infer (internal/testassets); no environment variables
// are needed. The report goes to validate-out/validate-report.<host>.<preset>.<commit>.md
// and .json; full step logs go to validate-out/logs/<timestamp>/.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
	"github.com/tingly-dev/tingly-infer/setup"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	code, err := run(ctx, os.Args[1:], os.Stdout, defaultDeps())
	if err != nil {
		fmt.Fprintln(os.Stderr, "validate:", err)
	}
	os.Exit(code)
}

// Deps are the host probes and side effects; tests replace them.
type Deps struct {
	GOOS, GOARCH string
	// DetectHost returns the setup profile, whether it was detected, and
	// the accelerator names.
	DetectHost func() (profile string, detected bool, devices []string)
	Exec       ExecFunc
	Serve      ServeFunc
	Asset      func(string) string
	Root       func() (string, error)
	Commit     func(root string) (commit string, dirty bool)
	Hostname   func() string
	Now        func() time.Time
	Host       *artifact.Host
}

func defaultDeps() Deps {
	return Deps{
		GOOS: runtime.GOOS, GOARCH: runtime.GOARCH,
		DetectHost: func() (string, bool, []string) {
			h := setup.DetectHost()
			var names []string
			for _, d := range h.Devices {
				names = append(names, d.Name)
			}
			return h.Profile, h.ProfileDetected, names
		},
		Exec: RealExec, Serve: RealServe, Asset: testassets.Getenv,
		Root: func() (string, error) {
			if r := testassets.RepoRoot(); r != "" {
				return r, nil
			}
			return "", fmt.Errorf("run from inside the tingly-infer repository")
		},
		Commit: gitCommit,
		Hostname: func() string {
			h, _ := os.Hostname()
			return h
		},
		Now: time.Now,
	}
}

func run(ctx context.Context, args []string, stdout io.Writer, d Deps) (int, error) {
	fs := flag.NewFlagSet("validate", flag.ContinueOnError)
	fs.SetOutput(stdout)
	profile := fs.String("profile", "auto", "preset: auto, "+strings.Join(PresetNames(), ", "))
	quick := fs.Bool("quick", false, "skip script/check all and the evals")
	fetch := fs.Bool("fetch", true, "install the runtime and fetch the live-test models first (llama:fetch, live:fetch)")
	steps := fs.String("steps", "", "comma-separated step IDs or prefixes to run (default all); see --list")
	outDir := fs.String("out", "validate-out", "report directory (relative to the repository root)")
	runPat := fs.String("run", "", "run only the live tests matching this go test -run pattern (live-test step)")
	list := fs.Bool("list", false, "print the presets and the step plan, then exit")
	var verbose bool
	fs.BoolVar(&verbose, "v", false, "stream every child command's output to the terminal")
	fs.BoolVar(&verbose, "verbose", false, "same as -v")
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0, nil
		}
		return 2, err
	}
	root, err := d.Root()
	if err != nil {
		return 2, err
	}
	hostProfile, detected, devices := d.DetectHost()
	var preset Preset
	var notes []string
	presetDetected := false
	if *profile == "" || *profile == "auto" {
		var note string
		preset, note = DetectPreset(d.GOOS, d.GOARCH, hostProfile)
		if preset.Name == "" {
			return 2, fmt.Errorf("%s", note)
		}
		presetDetected = true
		if note != "" {
			notes = append(notes, note)
		}
	} else if preset, err = LookupPreset(*profile); err != nil {
		return 2, err
	}
	if preset.GOOS != "" && preset.GOOS != d.GOOS {
		notes = append(notes, fmt.Sprintf("preset %s targets %s but this host is %s; host-specific steps may fail", preset.Name, preset.GOOS, d.GOOS))
	}
	if preset.Simulated {
		devices = nil
	}
	selected := splitList(*steps)
	start := d.Now()
	stamp := start.UTC().Format("20060102-150405")
	out := filepath.Join(root, *outDir)
	if filepath.IsAbs(*outDir) {
		out = *outDir
	}
	bin := filepath.Join(out, "bin", preset.Name, "tingly-infer")
	if d.GOOS == "windows" {
		bin += ".exe"
	}
	e := &Env{
		Root: root, Out: out, LogDir: filepath.Join(out, "logs", stamp), Bin: bin,
		Preset: preset, GOOS: d.GOOS, GOARCH: d.GOARCH, Devices: devices,
		Quick: *quick, Fetch: *fetch, Run: *runPat, Exec: d.Exec, Serve: d.Serve, Asset: d.Asset,
		BaseEnv: childEnv(os.Environ()), files: map[string]string{},
	}
	plan := Plan(e, selected)
	if *list {
		fmt.Fprintf(stdout, "presets:\n")
		for _, n := range PresetNames() {
			fmt.Fprintf(stdout, "  %-13s %s\n", n, Presets[n].Description)
		}
		fmt.Fprintf(stdout, "\nplan for %s:\n", preset.Name)
		for _, p := range plan {
			state := "run"
			if p.reason != "" {
				state = "skip: " + p.reason
			} else if p.hint != "" {
				state = "skip (unless an earlier step installs it): " + p.hint
			}
			fmt.Fprintf(stdout, "  %-25s %s\n", p.def.ID, state)
		}
		return 0, nil
	}

	commit, dirty := d.Commit(root)
	rep := &Report{
		Schema: SchemaVersion, Preset: preset.Name, Detected: presetDetected, Quick: *quick,
		Started: start.UTC().Format(time.RFC3339), Notes: notes,
		Command: "go run ./script/validate " + strings.Join(args, " "),
		LogDir:  relTo(root, e.LogDir),
		Header: Header{
			Fingerprint: artifact.Build(artifact.BuildInput{
				Engine: "llama.cpp", EngineVersion: llamapack.Version, RuntimeVersion: llamapack.Version,
				GPU: strings.Join(devices, ","), Date: start, Host: d.Host,
				Config: map[string]any{"preset": preset.Name, "profile": preset.Profile},
			}),
			Hostname: d.Hostname(), Commit: commit, Dirty: dirty, GoVersion: runtime.Version(),
			Profile: hostProfile, ProfileAuto: detected, Devices: devices,
			Runtimes: map[string]string{
				"llama.cpp": llamapack.Version, "whisper.cpp": whisperpack.Version,
				"stable-diffusion.cpp": sdcpppack.Version, "mlx": mlxpack.Version,
			},
			Installed: map[string]string{},
		},
	}
	rep.Command = strings.TrimSpace(rep.Command)
	for _, k := range []string{"YZMA_LIB", "TINGLY_QWEN", "TINGLY_QWEN3", "MLX_LIB", "MLX_GO_MODELS"} {
		v := d.Asset(k)
		if v == "" {
			v = "(not found)"
		}
		rep.Header.Installed[k] = e.scrubLines([]string{v})[0]
	}
	con := newConsole(stdout, verbose)
	if verbose {
		streamTo = stdout
		defer func() { streamTo = nil }()
	}
	fmt.Fprintf(stdout, "validate: %s · %d steps · full logs in %s\n", preset.Name, len(plan), rep.LogDir)
	var na []string
	for _, p := range plan {
		s := &Step{ID: p.def.ID, Title: p.def.Title}
		rep.Steps = append(rep.Steps, s)
		reason, applicable := p.reason, p.reason == ""
		if reason == "" && e.buildFailed && p.def.NeedsBin {
			reason = "build failed; this step needs the tingly-infer binary"
		}
		if reason == "" && p.def.Skip != nil {
			reason = p.def.Skip(e) // after the fetch steps, not at plan time
			// A missing model is a problem; a step that does not apply to
			// this preset or host is not.
			applicable = reason != "" && reason == needQwen(e)
		}
		if reason == "" && p.def.Run == nil {
			reason = "not implemented"
		}
		if reason != "" {
			s.Status, s.Reason, s.NotApplicable = StatusSkip, reason, !applicable
			if s.NotApplicable {
				na = append(na, s.ID)
			} else {
				con.result(s)
			}
			continue
		}
		if ctx.Err() != nil {
			s.Status, s.Reason = StatusSkip, "interrupted"
			continue
		}
		con.running(s.ID)
		t0 := time.Now()
		p.def.Run(ctx, e, s)
		if s.Status == "" {
			s.Status = StatusPass
		}
		if s.ID == "build" && s.Status == StatusFail {
			e.buildFailed = true
		}
		s.Seconds = time.Since(t0).Seconds()
		s.Duration = shortDuration(time.Since(t0))
		con.result(s)
	}
	if len(na) > 0 {
		fmt.Fprintf(stdout, "  − %d not applicable to %s: %s\n", len(na), preset.Name, truncate(strings.Join(na, ", "), 200))
	}
	rep.finish(start)
	md, js, err := rep.Write(out)
	if err != nil {
		return 2, err
	}
	fmt.Fprintf(stdout, "\n%s · %s · %s\n", strings.ToUpper(rep.Verdict), rep.CountLine(), rep.Duration)
	if len(rep.Problems) > 0 {
		fmt.Fprintln(stdout, "problems:")
		for _, p := range rep.Problems {
			fmt.Fprintf(stdout, "  - %s\n", truncate(p, 160))
		}
	}
	if n := len(rep.Known); n > 0 {
		fmt.Fprintf(stdout, "known issues: %d (listed in the report, not failures)\n", n)
	}
	if n := len(rep.Warnings); n > 0 {
		fmt.Fprintf(stdout, "warnings: %d (listed in the report)\n", n)
	}
	fmt.Fprintf(stdout, "report: %s (details: %s)\n", relTo(root, md), filepath.Base(js))
	if rep.Verdict != StatusPass {
		return 1, nil
	}
	return 0, nil
}

type planned struct {
	def StepDef
	// reason is the static skip (selection, --quick, --fetch, preset).
	reason string
	// hint is the host-dependent Skip as seen before any step ran; it is
	// re-evaluated right before the step, after the fetch steps.
	hint string
}

// Plan decides, for every step, whether it runs or why it is skipped.
func Plan(e *Env, selected []string) []planned {
	var out []planned
	for _, d := range Steps() {
		reason := ""
		switch {
		case len(selected) > 0 && !matches(d.ID, selected) && d.ID != "build":
			continue // build always runs: later steps use its binary
		case d.Heavy && e.Quick:
			reason = "--quick"
		case d.Fetch && !e.Fetch:
			reason = "--fetch=false"
		}
		hint := ""
		if reason == "" && d.Skip != nil {
			hint = d.Skip(e)
		}
		if reason == "" && hint == "" && d.Run == nil {
			reason = "not implemented"
		}
		out = append(out, planned{def: d, reason: reason, hint: hint})
	}
	return out
}

func shortDuration(d time.Duration) string {
	if d < time.Minute {
		return d.Round(100 * time.Millisecond).String()
	}
	return d.Round(time.Second).String()
}

func matches(id string, selected []string) bool {
	return slices.ContainsFunc(selected, func(s string) bool { return id == s || strings.HasPrefix(id, s) })
}

func splitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// childEnv clears cross-compilation and test-asset overrides so children
// build for this host and resolve the default caches.
func childEnv(env []string) []string {
	var out []string
	for _, kv := range env {
		k, _, _ := strings.Cut(kv, "=")
		switch k {
		case "GOOS", "GOARCH", "CGO_ENABLED", testassets.ModeEnv:
			continue
		}
		out = append(out, kv)
	}
	return append(out, "CGO_ENABLED=0")
}

func gitCommit(root string) (string, bool) {
	git := func(args ...string) (string, error) {
		cmd := exec.Command("git", args...)
		cmd.Dir = root
		out, err := cmd.Output()
		return strings.TrimSpace(string(out)), err
	}
	if commit, err := git("rev-parse", "--short=12", "HEAD"); err == nil && commit != "" {
		st, _ := git("status", "--porcelain", "--untracked-files=no")
		return commit, st != ""
	}
	if bi, ok := debug.ReadBuildInfo(); ok {
		var rev string
		dirty := false
		for _, s := range bi.Settings {
			switch s.Key {
			case "vcs.revision":
				rev = s.Value
			case "vcs.modified":
				dirty = s.Value == "true"
			}
		}
		if len(rev) > 12 {
			rev = rev[:12]
		}
		if rev != "" {
			return rev, dirty
		}
	}
	return "unknown", false
}
