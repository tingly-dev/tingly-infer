package evalperf

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestMeasurementTimeoutCapsDefaultDerivedBudget(t *testing.T) {
	base := DefaultOptions()
	if err := base.normalize(); err != nil {
		t.Fatal(err)
	}
	// The default workload's worst-case window sum is 174m36s (58 windows x
	// 3m + 6s stability + 30s slack); it must be capped at 30m.
	const wantDerived = 174*time.Minute + 36*time.Second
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

func TestMeasurementTimeoutDerivedFromOptions(t *testing.T) {
	// Stay under the cap so each knob's effect on the derived budget is visible.
	base := DefaultOptions()
	base.Timeout = 10 * time.Second
	base.Reps = 1
	base.LongReps = 1
	base.Concurrency = []int{1}
	base.ConcurrencyRounds = 1
	base.StabilityDuration = time.Millisecond
	base.SwitchColdReps = 1
	if err := base.normalize(); err != nil {
		t.Fatal(err)
	}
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
