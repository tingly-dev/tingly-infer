package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	binding "github.com/tingly-dev/tingly-infer/llama"
)

const pinVersion = llamapack.Version

type options struct {
	version      string
	sha256       string
	target       string
	dir          string
	symbolsOnly  bool
	noProbe      bool
	full         bool
	soakDuration time.Duration
	model        string
	embed        string
	vlm          string
	mmproj       string
	qwen3        string
	lora         string
	manifest     string
	surface      string
	baseline     string
	pinLib       string
	out          string
	writeBase    bool
	forceBase    bool
	bindingCheck string
	suite        string
}

func main() {
	var o options
	flag.StringVar(&o.version, "version", "", "candidate llama.cpp release tag, e.g. b13358")
	flag.StringVar(&o.sha256, "sha256", "", "explicit SHA-256 when the release publishes no digest")
	flag.StringVar(&o.target, "target", hostTarget(), "release target triple, e.g. linux-amd64-cpu")
	flag.StringVar(&o.dir, "dir", "", "use an already extracted candidate library directory (skips download)")
	flag.BoolVar(&o.symbolsOnly, "symbols-only", false, "only fetch the release and diff symbols")
	flag.BoolVar(&o.noProbe, "no-probe", false, "skip the compiled struct-layout probe")
	flag.BoolVar(&o.full, "full", false, "run task e2e and a soak against the candidate")
	flag.DurationVar(&o.soakDuration, "soak-duration", time.Minute, "soak duration used by -full (>= 1m)")
	flag.StringVar(&o.model, "model", env("TINGLY_QWEN", ".local/qwen.gguf"), "chat GGUF for the behaviour baseline")
	flag.StringVar(&o.embed, "embed-model", os.Getenv("TINGLY_EMBED"), "optional embedding GGUF")
	flag.StringVar(&o.vlm, "vlm-model", os.Getenv("TINGLY_VLM"), "optional vision GGUF")
	flag.StringVar(&o.qwen3, "qwen3-model", os.Getenv("TINGLY_QWEN3"), "optional second chat GGUF used by the thinking cases")
	flag.StringVar(&o.lora, "lora-model", os.Getenv("TINGLY_LORA"), "optional LoRA GGUF used by the adapter case")
	flag.StringVar(&o.mmproj, "mmproj", os.Getenv("TINGLY_MMPROJ"), "optional multimodal projector")
	flag.StringVar(&o.manifest, "manifest", filepath.Join("script", "llamaupgrade", "manifest", "symbols.json"), "symbol manifest")
	flag.StringVar(&o.surface, "surface", filepath.Join("llama", "surface.yaml"), "self-owned binding surface contract")
	flag.StringVar(&o.baseline, "baseline", filepath.Join("benchmark", "baseline", "parity.json"), "recorded parity baseline")
	flag.StringVar(&o.suite, "suite", filepath.Join("benchmark", "parity.yaml"), "parity suite used by the behaviour gate")
	flag.StringVar(&o.pinLib, "pin-lib", pinLibDefault(), "installed pinned library directory")
	flag.StringVar(&o.out, "out", "", "report directory (default .local/upgrade/<version>)")
	flag.BoolVar(&o.writeBase, "write-baseline", false, "record the behaviour baseline from -pin-lib and exit")
	flag.BoolVar(&o.forceBase, "force-baseline", false, "with -write-baseline, allow dropping records whose assets are missing")
	flag.StringVar(&o.bindingCheck, "binding-check", "", "internal: load a directory with the self-owned binding and exit")
	flag.Parse()
	resolveModelPaths(&o)
	if o.full && o.soakDuration < time.Minute {
		fmt.Fprintln(os.Stderr, "llama:upgrade-check: -soak-duration must be at least 1m (script/soak needs a 10s interval, reload lead and 20s settle)")
		os.Exit(1)
	}

	if o.bindingCheck != "" {
		err := runBindingCheckSelf(o.bindingCheck)
		if errors.Is(err, errProbeUnsupported) {
			os.Exit(3)
		}
		if err != nil {
			fmt.Fprintln(os.Stderr, "llama:upgrade-check: binding check:", err)
			os.Exit(1)
		}
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var err error
	switch {
	case o.writeBase:
		err = recordBaseline(ctx, o)
	default:
		var rep *report
		rep, err = runCheck(ctx, o)
		if err == nil {
			md, _, werr := rep.write(reportDir(o))
			if werr != nil {
				err = werr
				break
			}
			fmt.Println(rep.verdictLine())
			fmt.Println("report:", md)
			if strings.HasPrefix(rep.Verdict, "NO-GO") {
				os.Exit(2)
			}
			return
		}
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "llama:upgrade-check:", err)
		os.Exit(1)
	}
}

// resolveModelPaths makes every model flag absolute before the parity suite
// resolves it relative to the suite directory.
func resolveModelPaths(o *options) {
	for _, path := range []*string{&o.model, &o.embed, &o.vlm, &o.mmproj, &o.qwen3, &o.lora} {
		if *path == "" {
			continue
		}
		if abs, err := filepath.Abs(*path); err == nil {
			*path = abs
		}
	}
}

func env(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func pinLibDefault() string {
	if v := os.Getenv("YZMA_LIB"); v != "" {
		return v
	}
	base := filepath.Join("lib", pinVersion)
	// task llama:fetch installs <GOOS>-<GOARCH>-<profile>, and the profile is
	// metal on a default macOS build and cuda/amd on GPU hosts. Prefer the CPU
	// profile (the behaviour baseline is recorded there) but accept any
	// installed profile for this OS/arch instead of inventing a path.
	entries, err := os.ReadDir(base)
	if err == nil {
		prefix := runtime.GOOS + "-" + runtime.GOARCH + "-"
		var candidates []string
		for _, e := range entries {
			name := e.Name()
			// Repaired installs leave <target>.invalid-<timestamp> siblings;
			// they are damaged copies and never a usable pin library.
			if e.IsDir() && strings.HasPrefix(name, prefix) && !strings.Contains(name, ".invalid-") {
				candidates = append(candidates, name)
			}
		}
		sort.Strings(candidates)
		for _, name := range candidates {
			if strings.HasSuffix(name, "-cpu") {
				return filepath.Join(base, name)
			}
		}
		if len(candidates) > 0 {
			return filepath.Join(base, candidates[0])
		}
	}
	return filepath.Join(base, hostTarget())
}

func reportDir(o options) string {
	if o.out != "" {
		return o.out
	}
	return filepath.Join(".local", "upgrade", o.version)
}

func (r *report) verdictLine() string {
	if len(r.Reasons) == 0 {
		return fmt.Sprintf("verdict: %s (%s)", r.Verdict, r.Version)
	}
	return fmt.Sprintf("verdict: %s (%s): %s", r.Verdict, r.Version, strings.Join(r.Reasons, "; "))
}

func runCheck(ctx context.Context, o options) (*report, error) {
	if o.version == "" {
		return nil, errors.New("-version is required")
	}
	rep := &report{
		Version:   o.version,
		Pin:       pinVersion,
		Target:    o.target,
		Generated: time.Now().UTC().Format(time.RFC3339),
		Source:    "release archive",
	}
	if o.dir != "" {
		rep.Source = "local directory " + o.dir
	}

	manifest, err := loadManifest(o.manifest)
	if err != nil {
		return nil, fmt.Errorf("manifest %s: %w (review or update the committed manifest)", o.manifest, err)
	}
	if manifest.Pin != pinVersion {
		rep.Notes = append(rep.Notes, fmt.Sprintf("manifest pin %s differs from internal/llamapack.Version %s", manifest.Pin, pinVersion))
	}
	var surface *surfaceDoc
	if o.surface != "" {
		surface, err = loadSurface(o.surface)
		if err != nil {
			if os.IsNotExist(err) {
				rep.Notes = append(rep.Notes, "binding surface not found; only the symbol manifest was checked")
			} else {
				return nil, err
			}
		}
	}
	if surface != nil {
		if surface.Version != pinVersion {
			rep.Notes = append(rep.Notes, fmt.Sprintf("binding surface version %s differs from internal/llamapack.Version %s", surface.Version, pinVersion))
		}
		applySurface(manifest, surface)
	}

	work := filepath.Join(".local", "upgrade", o.version)
	if err := os.MkdirAll(work, 0755); err != nil {
		return nil, err
	}
	candidateDir := o.dir
	var artifacts []artifactReport
	if candidateDir == "" {
		dir, arts, err := acquireCandidate(ctx, o, work)
		if err != nil {
			rep.Verdict = "NO-GO"
			rep.Reasons = append(rep.Reasons, err.Error())
			rep.FollowUps = append(rep.FollowUps, "update internal/llamapack/assets.go and the installer target names for this release, then rerun")
			return rep, nil
		}
		candidateDir = dir
		artifacts = arts
		rep.Artifacts = artifacts
	} else {
		if err := requireRuntime(candidateDir, o.target); err != nil {
			return nil, err
		}
		rep.Notes = append(rep.Notes, "candidate directory supplied; release digest verification was skipped")
	}

	// Symbols and signatures.
	symbols := diffSymbols(manifest, candidateDir, o.target)
	pinDir := o.pinLib
	if o.version == pinVersion && o.dir != "" {
		pinDir = candidateDir
	}
	if !filterOptionalRegressions(symbols, pinDir, o.target) {
		rep.Notes = append(rep.Notes, "pinned library not installed; optional-symbol regressions were not checked")
	}
	rep.Symbols = symbols
	blockers, caveats := symbolVerdict(symbols)
	if o.symbolsOnly {
		caveats = append(caveats, "symbols-only: header signatures, struct layouts and behaviour were not checked")
		rep.Verdict = decideVerdict(blockers, caveats)
		rep.Reasons = append(rep.Reasons, blockers...)
		rep.Reasons = append(rep.Reasons, caveats...)
		rep.FollowUps = append(rep.FollowUps, standardFollowUps(o.version)...)
		return rep, nil
	}

	// Headers: signatures plus the compiled layout probe.
	pinHdr := filepath.Join(work, "headers", pinVersion)
	nextHdr := filepath.Join(work, "headers", o.version)
	pinHeaders, pinProblems, err := fetchHeaders(ctx, pinVersion, pinHdr)
	if err != nil {
		return nil, err
	}
	var nextHeaders map[string][]byte
	var nextProblems []string
	if o.version == pinVersion {
		nextHeaders, nextProblems = pinHeaders, nil
	} else {
		nextHeaders, nextProblems, err = fetchHeaders(ctx, o.version, nextHdr)
		if err != nil {
			return nil, err
		}
	}
	if surface != nil {
		mismatch, missing := surfaceHeaderProblems(surface, pinHeaders)
		if len(mismatch) > 0 {
			blockers = append(blockers, "binding surface does not match the pinned headers: "+strings.Join(mismatch, "; "))
		}
		if len(missing) > 0 {
			caveats = append(caveats, "surface headers unavailable: "+strings.Join(missing, ", "))
		}
	}
	headerProblems := append(pinProblems, nextProblems...)
	rep.Headers = buildHeaderSection(manifest, pinHeaders, nextHeaders, headerProblems)
	if rep.Headers.Note != "" {
		caveats = append(caveats, "header signatures not fully verified: "+rep.Headers.Note)
	}
	if len(headerProblems) > 0 {
		caveats = append(caveats, "header fetch problems: "+strings.Join(headerProblems, "; "))
	}
	if len(rep.Headers.Changed) > 0 {
		blockers = append(blockers, fmt.Sprintf("%d declaration(s) changed", len(rep.Headers.Changed)))
		for _, c := range rep.Headers.Changed {
			caveats = append(caveats, "signature changed: "+c.Symbol)
		}
	}
	fields := layoutFields
	if surface != nil {
		fields = surfaceFields(surface)
	}
	runnable := targetRunnableHere(o.target)
	missingPin := missingHeaders(pinHeaders)
	missingNext := missingHeaders(nextHeaders)
	switch {
	case !runnable:
		rep.Layout = &layoutSection{Note: "cross-target: struct layout was not probed on the host"}
	case o.noProbe:
		rep.Layout = &layoutSection{Note: "layout probe disabled by -no-probe; manual review required"}
	case len(missingPin) > 0 || len(missingNext) > 0:
		rep.Layout = &layoutSection{Note: fmt.Sprintf("required headers unavailable (pin: %s; candidate: %s); manual review required", joinOrNone(missingPin), joinOrNone(missingNext))}
	default:
		rep.Layout = buildLayoutSection(pinHdr, nextHdr, work, o.version, fields)
		if len(rep.Layout.Changed) > 0 || len(rep.Layout.Broken) > 0 {
			blockers = append(blockers, fmt.Sprintf("struct layout changed (%d values, %d broken structs)", len(rep.Layout.Changed), len(rep.Layout.Broken)))
		}
		if surface != nil && len(rep.Layout.PinProbe) > 0 {
			if problems := surfaceLayoutProblems(surface, rep.Layout.PinProbe); len(problems) > 0 {
				blockers = append(blockers, "binding surface layout is stale: "+strings.Join(problems, "; "))
			}
		}
	}
	if rep.Layout.Note != "" {
		caveats = append(caveats, "struct layout not verified: "+rep.Layout.Note)
	}

	// The binding gate runs in a child process so a candidate that crashes
	// during backend initialization cannot take down the report.
	if !runnable {
		rep.Binding = &bindingSection{Status: "SKIP", Detail: fmt.Sprintf("cross-target %s: execution gates need the target host", o.target)}
		caveats = append(caveats, "self-owned binding check skipped: cross-target")
	} else {
		rep.Binding = runBindingGate(candidateDir)
		if rep.Binding.Status == "FAIL" {
			blockers = append(blockers, "self-owned binding rejected the candidate: "+rep.Binding.Detail)
		} else if rep.Binding.Status == "SKIP" {
			caveats = append(caveats, "self-owned binding check skipped: "+rep.Binding.Detail)
		}
	}

	// Behaviour baseline: the repository's recorded parity suite, run against
	// the candidate library. It is the same reference output the normal test
	// gate uses, so an upgrade cannot drift from the committed behaviour.
	rep.Behavior = &behaviorSection{Checks: map[string]behaviorCheck{}}
	switch {
	case !runnable:
		setBehaviorSkip(rep, "cross-target: behaviour must run on the target host")
		caveats = append(caveats, "behaviour probe skipped: cross-target")
	case removedRequired(symbols) > 0:
		setBehaviorSkip(rep, "required symbols are missing; the candidate cannot be loaded")
	case rep.Binding.Status == "SKIP":
		setBehaviorSkip(rep, "execution gates unavailable on this platform")
		caveats = append(caveats, "behaviour probe skipped: candidate cannot execute here")
	default:
		checks, skips, err := runParityCheck(ctx, candidateDir, o)
		if err != nil {
			return nil, err
		}
		rep.Behavior.Skips = skips
		if c := checks["chat"]; c.Status == "SKIP" && modelExists(o.model) {
			blockers = append(blockers, "chat behaviour did not run: "+c.Detail)
		}
		for key, c := range checks {
			switch c.Status {
			case "FAIL":
				blockers = append(blockers, key+" behaviour diverged: "+c.Detail)
			case "ERROR":
				blockers = append(blockers, key+" behaviour probe failed: "+c.Detail)
			case "SKIP":
				caveats = append(caveats, key+" probe skipped: "+c.Detail)
			}
		}
		rep.Behavior.Checks = checks
	}

	// Integration gate.
	rep.Integration = integrationPlan(o, candidateDir)
	if o.full && !runnable {
		caveats = append(caveats, "integration gate skipped: cross-target")
	} else if o.full {
		if err := runIntegration(ctx, rep.Integration, o, candidateDir); err != nil {
			blockers = append(blockers, err.Error())
		}
	} else if o.version != pinVersion {
		caveats = append(caveats, "integration gate not run (-full)")
	} else {
		rep.Notes = append(rep.Notes, "candidate equals the pin; this run only proves the pinned runtime still reproduces its recorded baseline")
	}

	rep.Verdict = decideVerdict(blockers, caveats)
	rep.Reasons = append(blockers, caveats...)
	rep.FollowUps = followUps(o, rep)
	return rep, nil
}

func joinOrNone(names []string) string {
	if len(names) == 0 {
		return "none"
	}
	return strings.Join(names, ", ")
}

func buildHeaderSection(m *symManifest, pin, next map[string][]byte, problems []string) *headerSection {
	h := &headerSection{Problems: problems}
	if len(pin) == 0 || len(next) == 0 {
		h.Note = "headers unavailable; signatures were not compared (manual review required)"
		return h
	}
	d := diffDeclarations(m, pin, next)
	h.Compared = d.Compared
	h.Missing = len(d.Missing)
	h.MissingSyms = d.Missing
	h.Changed = d.Changed
	if len(d.Changed) == 0 && len(problems) > 0 {
		h.Note = "some headers could not be fetched; the signature comparison is incomplete"
	}
	return h
}

func buildLayoutSection(pinDir, nextDir, work, version string, fields map[string][]string) *layoutSection {
	pinWork := filepath.Join(work, "probe-"+pinVersion)
	nextWork := filepath.Join(work, "probe-"+version)
	if err := os.MkdirAll(pinWork, 0755); err != nil {
		return &layoutSection{Note: "probe workdir: " + err.Error()}
	}
	if err := os.MkdirAll(nextWork, 0755); err != nil {
		return &layoutSection{Note: "probe workdir: " + err.Error()}
	}
	pin, brokenPin, err := runLayoutProbe(pinDir, pinWork, fields)
	if err != nil {
		return &layoutSection{Note: "layout probe unavailable: " + err.Error() + "; manual review required"}
	}
	if len(brokenPin) > 0 {
		return &layoutSection{Note: "the pinned headers no longer compile against the field list; update layoutFields", Broken: brokenPin}
	}
	next, broken, err := runLayoutProbe(nextDir, nextWork, fields)
	if err != nil {
		return &layoutSection{Note: "candidate layout probe unavailable: " + err.Error(), PinProbe: pin}
	}
	d := compareLayouts(pin, next, broken)
	return &layoutSection{Checked: d.Checked, Changed: d.Changed, Broken: d.Broken, PinProbe: pin}
}

func removedRequired(symbols []symbolDiff) int {
	n := 0
	for _, s := range symbols {
		n += len(s.Removed)
	}
	return n
}

func symbolVerdict(symbols []symbolDiff) (blockers, caveats []string) {
	for _, s := range symbols {
		if s.LoadError != "" {
			// An uninspected library cannot be proven compatible. Treat it as
			// a blocker instead of a caveat so a missing archive or a host
			// without nm never yields a GO verdict.
			blockers = append(blockers, s.Library+" could not be inspected: "+s.LoadError)
		}
		if len(s.Removed) > 0 {
			blockers = append(blockers, fmt.Sprintf("%s: %d required symbol(s) removed: %s", s.Library, len(s.Removed), strings.Join(s.Removed, ", ")))
		}
		if len(s.Optional) > 0 {
			caveats = append(caveats, fmt.Sprintf("%s: %d optional symbol(s) missing: %s", s.Library, len(s.Optional), strings.Join(s.Optional, ", ")))
		}
	}
	return blockers, caveats
}

func decideVerdict(blockers, caveats []string) string {
	if len(blockers) > 0 {
		return "NO-GO"
	}
	if len(caveats) > 0 {
		return "GO-WITH-CAVEATS"
	}
	return "GO"
}

func standardFollowUps(version string) []string {
	return []string{
		"review script/llamaupgrade/manifest/symbols.json against the candidate header before accepting a new pin",
		"after a GO update internal/llamapack.Version, internal/llamapack/assets.go sizes/SHA-256 and filenames, internal/llamapack/install_test.go target expectations, and LLAMA.md",
		"rerun the full gate: `task llama:upgrade-check VERSION=" + version + " -- -full`",
	}
}

func followUps(o options, rep *report) []string {
	out := standardFollowUps(o.version)
	if !o.full {
		out = append(out, "run the integration gate printed above before moving the pin")
	}
	if rep.Behavior != nil {
		for _, key := range []string{"chat", "embedding", "vision", "audio"} {
			if rep.Behavior.Checks[key].Status == "NO_BASELINE" {
				out = append(out, "record or refresh the baseline: `go run ./script/llamaupgrade -write-baseline`")
				break
			}
		}
	}
	if len(rep.Headers.Changed) > 0 {
		out = append(out, "review each changed declaration, update the Go binding and its tests, and regenerate the manifest")
	}
	if rep.Layout != nil && (len(rep.Layout.Changed) > 0 || len(rep.Layout.Broken) > 0) {
		out = append(out, "update the purego struct layouts in llama/bindings_gen.go by rerunning script/llamagen, then re-record the baseline")
	}
	if len(rep.Symbols) > 0 {
		for _, s := range rep.Symbols {
			if len(s.Removed) > 0 {
				out = append(out, "restore or replace the removed "+s.Library+" symbols in the binding, or stay on the pin")
			}
		}
	}
	return out
}

func requireRuntime(dir, target string) error {
	file, err := libraryFile(target, "llama")
	if err != nil {
		return err
	}
	if _, err := os.Stat(filepath.Join(dir, file)); err != nil {
		return fmt.Errorf("candidate directory lacks %s: %w", file, err)
	}
	return nil
}

// acquireCandidate fetches, verifies and extracts the release archives the
// installer would need for this target.
func acquireCandidate(ctx context.Context, o options, work string) (string, []artifactReport, error) {
	rel, err := fetchRelease(ctx, o.version)
	if err != nil {
		return "", nil, err
	}
	assets, err := resolveAssets(rel, o.target, o.version)
	if err != nil {
		return "", nil, err
	}
	if o.sha256 != "" && len(assets) > 1 {
		return "", nil, errors.New("--sha256 is ambiguous for a multi-archive target; rely on the release digests")
	}
	archiveDir := filepath.Join(work, ".archives")
	if err := os.MkdirAll(archiveDir, 0755); err != nil {
		return "", nil, err
	}
	runtimeDir := filepath.Join(work, o.target)
	if err := os.RemoveAll(runtimeDir); err != nil {
		return "", nil, err
	}
	if err := os.MkdirAll(runtimeDir, 0755); err != nil {
		return "", nil, err
	}
	var arts []artifactReport
	for i, a := range assets {
		published := publishedDigest(a)
		explicit := ""
		if i == 0 {
			explicit = o.sha256
		}
		digest, err := checkExplicitDigest(explicit, published)
		if err != nil {
			return "", nil, err
		}
		path, err := fetchArchive(ctx, a, digest, archiveDir)
		if err != nil {
			return "", nil, err
		}
		if err := llamapack.Extract(path, runtimeDir); err != nil {
			return "", nil, fmt.Errorf("%s: %w", a.Name, err)
		}
		src := "release digest"
		if published == "" {
			src = "--sha256"
		} else if explicit != "" {
			src = "release digest; --sha256 matched"
		}
		arts = append(arts, artifactReport{
			Version: o.version, Target: o.target, Name: a.Name, Size: a.Size,
			Digest: digest, DigestSrc: src, URL: a.URL, Local: path,
		})
	}
	if err := requireRuntime(runtimeDir, o.target); err != nil {
		return "", nil, err
	}
	return runtimeDir, arts, nil
}

func integrationPlan(o options, candidateDir string) *integrationSection {
	env := integrationEnv(o, candidateDir)
	e2e := strings.Join(append(env, "task e2e"), " ")
	soak := strings.Join(append(env, "task soak -- -duration "+o.soakDuration.String()), " ")
	return &integrationSection{
		Ran: false,
		Steps: []integrationStep{
			{Command: e2e, Status: "SKIP"},
			{Command: soak, Status: "SKIP"},
		},
	}
}

func integrationEnv(o options, candidateDir string) []string {
	env := []string{"YZMA_LIB=" + candidateDir}
	for _, kv := range [][2]string{
		{"TINGLY_QWEN", o.model},
		{"TINGLY_EMBED", o.embed},
		{"TINGLY_VLM", o.vlm},
		{"TINGLY_MMPROJ", o.mmproj},
		{"TINGLY_QWEN3", o.qwen3},
		{"TINGLY_LORA", o.lora},
	} {
		if kv[1] != "" {
			env = append(env, kv[0]+"="+kv[1])
		}
	}
	return env
}

func runIntegration(ctx context.Context, sec *integrationSection, o options, candidateDir string) error {
	task, err := exec.LookPath("task")
	if err != nil {
		return errors.New("task binary not found; run the printed commands manually")
	}
	sec.Ran = true
	baseEnv := append(os.Environ(), integrationEnv(o, candidateDir)...)
	steps := []struct {
		args    []string
		timeout time.Duration
	}{
		{[]string{"e2e"}, 20 * time.Minute},
		{[]string{"soak", "--", "-duration", o.soakDuration.String()}, o.soakDuration + 5*time.Minute},
	}
	for i, st := range steps {
		c, cancel := context.WithTimeout(ctx, st.timeout)
		cmd := exec.CommandContext(c, task, st.args...)
		cmd.Env = baseEnv
		out, runErr := cmd.CombinedOutput()
		cancel()
		status := "PASS"
		if runErr != nil {
			status = "FAIL"
		}
		sec.Steps[i].Status = status
		sec.Steps[i].Output = tail(string(out), 6000)
		if runErr != nil {
			return fmt.Errorf("integration %s: %w", strings.Join(st.args, " "), runErr)
		}
	}
	return nil
}

func tail(s string, n int) string {
	s = strings.TrimSpace(s)
	if len(s) <= n {
		return s
	}
	return "..." + s[len(s)-n:]
}

func writeManifest(path string, m *symManifest) error {
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0644)
}

func verifyManifestAgainstPin(m *symManifest, dir, target string) error {
	if _, err := os.Stat(dir); err != nil {
		fmt.Println("pin library not installed; skipped manifest verification")
		return nil
	}
	var bad []string
	for _, d := range diffSymbols(m, dir, target) {
		if d.LoadError != "" {
			return fmt.Errorf("cannot verify pinned library %s: %s", dir, d.LoadError)
		}
		for _, sym := range d.Removed {
			bad = append(bad, d.Library+"/"+sym)
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("pinned library %s is missing manifest symbols: %s", dir, strings.Join(bad, ", "))
	}
	fmt.Println("manifest verified against", dir)
	return nil
}

type bindingSection struct {
	Status string `json:"status"` // PASS, FAIL, SKIP
	Detail string `json:"detail"`
}

var errProbeUnsupported = errors.New("probe unsupported on this platform")

func targetRunnableHere(target string) bool {
	parts := strings.Split(target, "-")
	return len(parts) >= 2 && parts[0] == runtime.GOOS && parts[1] == runtime.GOARCH
}

func runBindingGate(dir string) *bindingSection {
	out, err := runBindingCheck(dir)
	if errors.Is(err, errProbeUnsupported) {
		return &bindingSection{Status: "SKIP", Detail: "self-owned binding does not support this platform"}
	}
	if err != nil {
		return &bindingSection{Status: "FAIL", Detail: truncate(err.Error(), 800)}
	}
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "binding ok:") {
			return &bindingSection{Status: "PASS", Detail: strings.TrimSpace(line)}
		}
	}
	return &bindingSection{Status: "PASS", Detail: "binding loaded"}
}

func runBindingCheck(dir string) (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	c, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(c, exe, "-binding-check", dir)
	out, err := cmd.CombinedOutput()
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && exitErr.ExitCode() == 3 {
			return "", errProbeUnsupported
		}
		if c.Err() != nil {
			return "", fmt.Errorf("binding check timed out after 2m")
		}
		return "", fmt.Errorf("%v: %s", err, strings.TrimSpace(string(out)))
	}
	return string(out), nil
}

// runBindingCheckSelf runs in the child process. It exercises the public
// binding exactly as a deployment would: resolve every required symbol, check
// llama_version() and load the backend plugins from the candidate directory.
func runBindingCheckSelf(dir string) error {
	info, err := binding.Check(binding.Options{LibraryPath: dir})
	if errors.Is(err, binding.ErrUnsupportedPlatform) {
		return errProbeUnsupported
	}
	if err != nil {
		return err
	}
	fmt.Printf("binding ok: llama_version=%s path=%s symbols=%d\n", info.ReportedVersion, info.Path, len(info.Symbols))
	return nil
}

// setBehaviorSkip marks every report surface as skipped for one reason.
func setBehaviorSkip(rep *report, detail string) {
	for _, key := range []string{"chat", "embedding", "vision", "audio"} {
		rep.Behavior.Checks[key] = behaviorCheck{Status: "SKIP", Detail: detail}
	}
}
