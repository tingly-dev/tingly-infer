package evalperf

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestMeasurementTimeoutDerivedFromOptions(t *testing.T) {
	base := DefaultOptions()
	if err := base.normalize(); err != nil {
		t.Fatal(err)
	}
	baseTimeout := measurementTimeout(base)
	if baseTimeout <= 10*time.Minute {
		t.Fatalf("default measurement timeout = %s, want more than the old fixed 10m cap", baseTimeout)
	}

	// A small configured workload must not be held to the old hardcoded cap.
	small := base
	small.Timeout = 10 * time.Second
	small.Reps = 1
	small.LongReps = 1
	small.Concurrency = []int{1}
	small.ConcurrencyRounds = 1
	small.StabilityDuration = time.Millisecond
	small.SwitchColdReps = 1
	smallTimeout := measurementTimeout(small)
	if smallTimeout >= 10*time.Minute {
		t.Fatalf("small workload timeout = %s, still pinned to the old 10m cap", smallTimeout)
	}
	if smallTimeout >= baseTimeout {
		t.Fatalf("small workload timeout %s should be below default %s", smallTimeout, baseTimeout)
	}

	more := base
	more.Reps = base.Reps + 2
	if measurementTimeout(more) <= baseTimeout {
		t.Fatal("more repetitions must increase the measurement timeout")
	}
	slower := base
	slower.Timeout = base.Timeout + time.Minute
	if measurementTimeout(slower) <= baseTimeout {
		t.Fatal("a longer per-request timeout must increase the measurement timeout")
	}
	longer := base
	longer.StabilityDuration = base.StabilityDuration + time.Minute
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
