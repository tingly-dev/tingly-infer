package evalperf

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestMeasurementTimeoutCapsDefaultDerivedBudget(t *testing.T) {
	base := DefaultOptions()
	if err := base.normalize(); err != nil {
		t.Fatal(err)
	}
	// The default workload's worst-case sum is 176m36s: 58 measure windows x
	// 3m + 6s stability + one 2m cold-start probe + 30s slack. It must be
	// capped at 30m.
	const wantDerived = 176*time.Minute + 36*time.Second
	if got := derivedMeasurementTimeout(base); got != wantDerived {
		t.Fatalf("default derived budget = %s, want %s", got, wantDerived)
	}
	if got := measurementTimeout(base); got != maxMeasurementTimeout {
		t.Fatalf("default measurement timeout = %s, want cap %s", got, maxMeasurementTimeout)
	}
	if maxMeasurementTimeout > 30*time.Minute {
		t.Fatalf("maxMeasurementTimeout = %s, want at most 30m", maxMeasurementTimeout)
	}
}

func smallBudgetOptions(t *testing.T) Options {
	t.Helper()
	base := DefaultOptions()
	base.Timeout = 10 * time.Second
	base.Reps = 1
	base.LongReps = 1
	base.Concurrency = []int{1}
	base.ConcurrencyRounds = 1
	base.StabilityDuration = time.Millisecond
	base.SwitchColdReps = 1
	base.ColdStartReps = 1
	if err := base.normalize(); err != nil {
		t.Fatal(err)
	}
	return base
}

func TestMeasurementTimeoutDerivedFromOptions(t *testing.T) {
	// Stay under the cap so each knob's effect on the derived budget is visible.
	base := smallBudgetOptions(t)
	baseTimeout := measurementTimeout(base)
	if baseTimeout <= 0 || baseTimeout >= maxMeasurementTimeout {
		t.Fatalf("small workload timeout = %s, want positive and under the %s cap", baseTimeout, maxMeasurementTimeout)
	}
	if baseTimeout >= 10*time.Minute {
		t.Fatalf("small workload timeout = %s, want below the old fixed 10m cap", baseTimeout)
	}

	more := base
	more.Reps = base.Reps + 2
	if measurementTimeout(more) <= baseTimeout {
		t.Fatal("more repetitions must increase the measurement timeout")
	}
	slower := base
	slower.Timeout = base.Timeout + time.Second
	if measurementTimeout(slower) <= baseTimeout {
		t.Fatal("a longer per-request timeout must increase the measurement timeout")
	}
	longer := base
	longer.StabilityDuration = base.StabilityDuration + time.Second
	if measurementTimeout(longer) <= baseTimeout {
		t.Fatal("a longer stability run must increase the measurement timeout")
	}
	moreRounds := base
	moreRounds.ConcurrencyRounds = base.ConcurrencyRounds + 1
	if measurementTimeout(moreRounds) <= baseTimeout {
		t.Fatal("more concurrency rounds must increase the measurement timeout")
	}
	moreProbes := base
	moreProbes.ColdStartReps = base.ColdStartReps + 1
	if got, want := measurementTimeout(moreProbes)-baseTimeout, defaultProbeTimeout; got != want {
		t.Fatalf("one extra cold-start probe added %s to the budget, want %s", got, want)
	}
	if measurementTimeout(Options{}) <= 0 {
		t.Fatal("zero options must still produce a positive timeout")
	}
}

func TestMeasurementTimeoutSaturatesAndCapsOverflowProneOptions(t *testing.T) {
	cases := []struct {
		name string
		opts Options
	}{
		{
			name: "huge repetitions and max timeout",
			opts: Options{
				Reps:              math.MaxInt,
				LongReps:          math.MaxInt,
				ConcurrencyRounds: math.MaxInt,
				SwitchColdReps:    math.MaxInt,
				ColdStartReps:     math.MaxInt,
				Timeout:           time.Duration(math.MaxInt64),
			},
		},
		{
			name: "overflowing window product",
			opts: Options{
				Reps:        math.MaxInt / 2,
				Concurrency: []int{1, 2, 3, 4},
				Timeout:     time.Duration(math.MaxInt64) / 2,
			},
		},
		{
			name: "large valid-looking repetitions",
			opts: Options{Reps: 1_000_000_000, LongReps: 1_000_000_000, Timeout: 3 * time.Minute},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			derived := derivedMeasurementTimeout(tc.opts)
			if derived <= 0 {
				t.Fatalf("derivedMeasurementTimeout overflowed to %s", derived)
			}
			if got := measurementTimeout(tc.opts); got != maxMeasurementTimeout {
				t.Fatalf("measurementTimeout = %s, want cap %s", got, maxMeasurementTimeout)
			}
		})
	}
}

func TestMeasurementTimeoutExplicitOverride(t *testing.T) {
	opts := DefaultOptions()
	opts.MeasurementTimeout = 45 * time.Minute
	if err := opts.normalize(); err != nil {
		t.Fatal(err)
	}
	if got := measurementTimeout(opts); got != 45*time.Minute {
		t.Fatalf("explicit measurement timeout = %s, want 45m", got)
	}
	opts.Reps = 1000
	if got := measurementTimeout(opts); got != 45*time.Minute {
		t.Fatalf("explicit measurement timeout with large workload = %s, want 45m", got)
	}

	f, err := parseFlags([]string{"-measurement-timeout", "45m"}, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if f.opts.MeasurementTimeout != 45*time.Minute {
		t.Fatalf("parsed measurement timeout = %s, want 45m", f.opts.MeasurementTimeout)
	}
}

func TestMeasurementTimeoutFlagValidation(t *testing.T) {
	missingModel := filepath.Join(t.TempDir(), "missing.gguf")
	cases := []struct {
		name string
		flag string
		want string
	}{
		{name: "negative", flag: "-1s", want: "must not be negative"},
		{name: "below minimum", flag: "5s", want: "at least 10s"},
		{name: "above maximum", flag: "25h", want: "24h0m0s maximum"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code, err := runCLI([]string{"-engine", EngineCPU, "-model", missingModel, "-measurement-timeout", tc.flag}, &stdout, &stderr)
			if err == nil || code != 1 {
				t.Fatalf("runCLI(-measurement-timeout %s) = %d, %v; want validation failure", tc.flag, code, err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %q does not contain %q", err, tc.want)
			}
			if strings.Contains(err.Error(), missingModel) {
				t.Fatalf("measurement timeout validation should fail before model lookup, got %v", err)
			}
		})
	}
}

func TestProbeTimeoutIndependentOfRequestTimeout(t *testing.T) {
	// Probe children open the model only; a short per-request -timeout must not
	// shorten their 2m ceiling (the shared overall deadline still bounds them).
	base := smallBudgetOptions(t)
	withProbe := base
	withProbe.ColdStartReps = 2
	if err := withProbe.normalize(); err != nil {
		t.Fatal(err)
	}
	if base.Timeout != 10*time.Second || withProbe.Timeout != 10*time.Second {
		t.Fatalf("test setup timeout = %s / %s, want 10s", base.Timeout, withProbe.Timeout)
	}
	if got, want := derivedMeasurementTimeout(withProbe)-derivedMeasurementTimeout(base), defaultProbeTimeout; got != want {
		t.Fatalf("probe child budget = %s, want %s independent of -timeout", got, want)
	}
}

func TestRemainingBudgetSharesOverallDeadline(t *testing.T) {
	now := time.Unix(1000, 0)
	deadline := now.Add(10 * time.Second)
	if got, err := remainingBudgetAt(now, deadline, 0); err != nil || got != 10*time.Second {
		t.Fatalf("remainingBudgetAt(no nominal) = %s, %v; want 10s", got, err)
	}
	if got, err := remainingBudgetAt(now, deadline, 2*time.Second); err != nil || got != 2*time.Second {
		t.Fatalf("remainingBudgetAt(nominal under remaining) = %s, %v; want 2s", got, err)
	}
	if got, err := remainingBudgetAt(now, deadline, 2*time.Minute); err != nil || got != 10*time.Second {
		t.Fatalf("remainingBudgetAt(nominal over remaining) = %s, %v; want remaining 10s", got, err)
	}
	if _, err := remainingBudgetAt(deadline, deadline, time.Minute); err == nil || !strings.Contains(err.Error(), "overall measurement deadline exceeded") {
		t.Fatalf("remainingBudgetAt(exhausted) = %v, want deadline error", err)
	}
	if _, err := remainingBudgetAt(deadline.Add(time.Second), deadline, time.Minute); err == nil {
		t.Fatal("remainingBudgetAt(past deadline) should fail")
	}
}

func TestChildrenRejectExhaustedOverallDeadline(t *testing.T) {
	opts := DefaultOptions()
	if err := opts.normalize(); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	workDir := t.TempDir()
	past := time.Now().Add(-time.Second)
	if _, _, err := runProbeChild(opts, workDir, 1, past, false, &stderr); err == nil ||
		!strings.Contains(err.Error(), "probe-1 child") ||
		!strings.Contains(err.Error(), "overall measurement deadline exceeded") ||
		!strings.Contains(err.Error(), "-cold-start-reps") {
		t.Fatalf("runProbeChild with exhausted deadline = %v, want probe deadline error with hint", err)
	}
	if _, _, _, err := runMeasurementChild(opts, workDir, past, false, &stderr); err == nil ||
		!strings.Contains(err.Error(), "measure child") ||
		!strings.Contains(err.Error(), "overall measurement deadline exceeded") ||
		!strings.Contains(err.Error(), "-measurement-timeout") {
		t.Fatalf("runMeasurementChild with exhausted deadline = %v, want measure deadline error with hint", err)
	}
}

func TestChildTimeoutErrorMessage(t *testing.T) {
	empty := &childTimeoutError{name: "probe-1", timeout: defaultProbeTimeout, runErr: errors.New("signal: killed")}
	if got := empty.Error(); strings.Contains(got, ":  ") || strings.HasSuffix(got, ":") {
		t.Fatalf("timeout error with empty reason = %q, want no dangling separator", got)
	}
	withReason := &childTimeoutError{name: "measure", timeout: time.Minute, runErr: errors.New("exit status 1"), reason: "boom"}
	if got := withReason.Error(); !strings.Contains(got, "child exceeded 1m0s: boom") {
		t.Fatalf("timeout error with reason = %q, want reason included", got)
	}
}

func TestColdStartRepsValidation(t *testing.T) {
	o := DefaultOptions()
	o.Model = "model.gguf"
	o.Engine = EngineCPU
	o.ColdStartReps = maxColdStartReps
	if err := o.normalize(); err != nil {
		t.Fatalf("cold start reps %d should be accepted: %v", maxColdStartReps, err)
	}
	o.ColdStartReps = maxColdStartReps + 1
	if err := o.normalize(); err == nil || !strings.Contains(err.Error(), "cold start reps must be 1..") {
		t.Fatalf("cold start reps above cap: %v", err)
	}
	missingModel := filepath.Join(t.TempDir(), "missing.gguf")
	var stdout, stderr bytes.Buffer
	code, err := runCLI([]string{"-engine", EngineCPU, "-model", missingModel, "-cold-start-reps", strconv.Itoa(maxColdStartReps + 1)}, &stdout, &stderr)
	if err == nil || code != 1 || !strings.Contains(err.Error(), "cold start reps must be 1..") {
		t.Fatalf("runCLI(-cold-start-reps over cap) = %d, %v; want validation failure", code, err)
	}
	if strings.Contains(err.Error(), missingModel) {
		t.Fatalf("cold start reps validation should fail before model lookup, got %v", err)
	}
}

func TestResolveLibExplicitUnusableErrors(t *testing.T) {
	t.Setenv("YZMA_LIB", "")
	missing := filepath.Join(t.TempDir(), "missing-lib")
	if _, err := resolveLib(missing); err == nil || !strings.Contains(err.Error(), missing) {
		t.Fatalf("resolveLib(%q) = %v, want error naming path", missing, err)
	}
	if got, err := resolveLib("none"); err != nil || got != "" {
		t.Fatalf("resolveLib(none) = %q, %v", got, err)
	}
	dir := t.TempDir()
	if got, err := resolveLib(dir); err != nil || got != dir {
		t.Fatalf("resolveLib(%q) = %q, %v", dir, got, err)
	}
	// A regular file is not a usable directory either.
	file := filepath.Join(dir, "libllama.so")
	if err := os.WriteFile(file, []byte("lib"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := resolveLib(file); err == nil || !strings.Contains(err.Error(), file) {
		t.Fatalf("resolveLib(file) = %v, want error naming path", err)
	}
}

func TestRunCLIExplicitUnusableLibFailsInsteadOfFallingBack(t *testing.T) {
	t.Setenv("YZMA_LIB", "")
	missing := filepath.Join(t.TempDir(), "no-such-llama-lib")
	cases := []struct {
		name string
		args []string
		env  string
	}{
		{name: "auto flag", args: []string{"-engine", EngineAuto, "-lib", missing}},
		{name: "llama flag", args: []string{"-engine", EngineLlama, "-lib", missing}},
		{name: "infer lib env", args: []string{"-engine", EngineAuto}, env: missing},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.env != "" {
				t.Setenv("INFER_LIB", tc.env)
			} else {
				t.Setenv("INFER_LIB", "")
			}
			var stdout, stderr bytes.Buffer
			code, err := runCLI(tc.args, &stdout, &stderr)
			if err == nil || code != 1 {
				t.Fatalf("runCLI(%v) = %d, %v; want failure", tc.args, code, err)
			}
			if !strings.Contains(err.Error(), missing) {
				t.Fatalf("error %q does not name unusable path %q", err, missing)
			}
			if stdout.Len() != 0 {
				t.Fatalf("unexpected stdout before failure: %q", stdout.String())
			}
		})
	}
}

func TestRunCLICPUEngineIgnoresUnusableLib(t *testing.T) {
	t.Setenv("YZMA_LIB", "")
	missing := filepath.Join(t.TempDir(), "no-such-llama-lib")
	missingModel := filepath.Join(t.TempDir(), "missing-model.gguf")
	var stdout, stderr bytes.Buffer
	code, err := runCLI([]string{"-engine", EngineCPU, "-lib", missing, "-model", missingModel}, &stdout, &stderr)
	if err == nil || code != 1 {
		t.Fatalf("runCLI(cpu, unusable lib) = %d, %v; want model error", code, err)
	}
	if strings.Contains(err.Error(), missing) {
		t.Fatalf("cpu engine should ignore -lib, got library error: %v", err)
	}
	if !strings.Contains(err.Error(), missingModel) {
		t.Fatalf("expected model error, got: %v", err)
	}
}

func TestRunCLIRejectsPositionalArguments(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code, err := runCLI([]string{"stray.gguf"}, &stdout, &stderr)
	if err == nil || code != 1 {
		t.Fatalf("runCLI(positional) = %d, %v; want usage failure", code, err)
	}
	if !strings.Contains(err.Error(), "unexpected positional arguments") || !strings.Contains(err.Error(), "stray.gguf") {
		t.Fatalf("error %q does not reject positional argument", err)
	}
	if stdout.Len() != 0 {
		t.Fatalf("unexpected stdout before failure: %q", stdout.String())
	}
	if _, err := parseFlags([]string{"-threads", "4", "extra"}, &stderr); err == nil || !strings.Contains(err.Error(), "extra") {
		t.Fatalf("parseFlags(flags + positional) = %v; want error naming extra", err)
	}
}

// TestVDeviceEngine: -vdevice selects the sim engine, conflicts with an
// explicit native engine, and a simulated run refuses a real baseline.
func TestVDeviceEngine(t *testing.T) {
	o := Options{Model: "m.gguf", VDevice: "2x-rtx4090-pcie4", Library: "lib"}
	if err := o.normalize(); err != nil || o.Engine != EngineSim || o.Library != "" {
		t.Fatal(o.Engine, o.Library, err)
	}
	bad := Options{Model: "m.gguf", Engine: EngineSim}
	if err := bad.normalize(); err == nil {
		t.Fatal("sim without a vdevice accepted")
	}
	var stdout, stderr bytes.Buffer
	if _, err := runCLI([]string{"-engine", EngineCPU, "-vdevice", "2x-rtx4090-pcie4", "-model", "x"}, &stdout, &stderr); err == nil || !strings.Contains(err.Error(), "replaces -engine") {
		t.Fatal(err)
	}
	dir := t.TempDir()
	model := filepath.Join(dir, "m.gguf")
	if err := os.WriteFile(model, []byte("GGUF"), 0o600); err != nil {
		t.Fatal(err)
	}
	base := filepath.Join(dir, "real.json")
	real := sampleReport()
	real.Fingerprint.Engine = engineNameLlama
	data, _ := json.Marshal(real)
	if err := os.WriteFile(base, data, 0o600); err != nil {
		t.Fatal(err)
	}
	_, err := runCLI([]string{"-vdevice", "2x-rtx4090-pcie4", "-model", model, "-compare", base, "-out", "-"}, &stdout, &stderr)
	if err == nil || !strings.Contains(err.Error(), "simulated report with a real one") {
		t.Fatal(err)
	}
}
