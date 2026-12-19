package bench

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/artifact"
)

func metadataHost() artifact.Host {
	return artifact.Host{
		OS:        "darwin",
		OSVersion: "macOS 15.5 (24F74)",
		Arch:      "arm64",
		CPUModel:  "Apple M2 Max",
		Cores:     12,
		RAMBytes:  68719476736,
		LoadAvg:   []float64{1.25, 2.5, 3.75},
		GPU:       "Apple M2 Max",
	}
}

func checkGoldenJSON(t *testing.T, name string, data []byte) {
	t.Helper()
	path := filepath.Join("testdata", "golden", name)
	if os.Getenv("UPDATE_GOLDEN") == "1" {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read golden %s: %v", name, err)
	}
	if string(data) != string(want) {
		t.Fatalf("golden %s mismatch:\ngot:\n%s\nwant:\n%s", name, data, want)
	}
}

func TestSuiteRecordGoldenWithFingerprint(t *testing.T) {
	host := metadataHost()
	model := artifact.Model{
		Name:         "qwen2.5-0.5b",
		ID:           "qwen2.5-0.5b-instruct",
		Architecture: "qwen2",
		Family:       "qwen2",
		SHA256:       strings.Repeat("a", 64),
		Quantization: "Q8_0",
	}
	at := time.Date(2026, 12, 19, 2, 21, 0, 0, time.UTC)
	fp := artifact.Build(artifact.BuildInput{
		Model:          model,
		Engine:         "goinfer-cpu",
		EngineVersion:  "v0.27.0",
		ModuleVersion:  "v0.27.0",
		RuntimeVersion: "go1.27.4 goinfer=v0.27.0",
		GoVersion:      "go1.27.4",
		Config: map[string]any{
			"threads":    8,
			"context":    2048,
			"parallel":   1,
			"max_tokens": 16,
			"rounds":     3,
			"backend":    "cpu",
			"quant":      "auto",
		},
		GPU:          "none",
		SharedHost:   true,
		Date:         at,
		LoadAvgStart: []float64{1.25, 2.5, 3.75},
		LoadAvgEnd:   []float64{1.5, 2.6, 3.8},
		Host:         &host,
	})
	r := record{
		Schema: artifact.BenchSuiteSchema, Label: "q8", Case: "chat", Phase: "uncached", Iteration: 1, Rounds: 3, Workloads: 1,
		OS: "darwin", Arch: "arm64", Go: "go1.27.4", Threads: 8, MaxTokens: 16, Finish: "length",
		Model:   infer.ModelInfo{ID: "qwen2.5-0.5b-instruct", Architecture: "qwen2", SHA256: strings.Repeat("a", 64), Quantization: "Q8_0"},
		CaseSHA: strings.Repeat("b", 64), TextSHA: strings.Repeat("c", 64),
		Status:      infer.Status{Backend: "cpu", Context: 2048, Parallel: 1, Quant: "auto"},
		Sample:      infer.Sample{Model: "qwen2.5-0.5b-instruct", Backend: "cpu", Outcome: "ok", Prompt: 32, Output: 16, TTFT: 100, Total: 1600, DecodeRate: 10, Prefill: 60},
		Fingerprint: &fp,
	}
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	data = append(data, '\n')
	checkGoldenJSON(t, "suite-record.json", data)
	// The row with a fingerprint still validates (and a tampered fingerprint
	// is rejected).
	if err := r.validate(); err != nil {
		t.Fatalf("record validate: %v", err)
	}
	var decoded record
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded.Fingerprint == nil || decoded.Fingerprint.Engine != "goinfer-cpu" || decoded.Fingerprint.OSVersion != "macOS 15.5 (24F74)" {
		t.Fatalf("decoded fingerprint = %+v", decoded.Fingerprint)
	}
	bad := decoded
	badFp := *decoded.Fingerprint
	badFp.Engine = ""
	bad.Fingerprint = &badFp
	if err := bad.validate(); err == nil || !strings.Contains(err.Error(), "fingerprint") {
		t.Fatalf("tampered fingerprint accepted: %v", err)
	}
}

func TestBackendsReportGoldenWithFingerprint(t *testing.T) {
	at := time.Date(2026, 12, 19, 2, 21, 0, 0, time.UTC)
	report := BackendsReport{
		Schema:      BackendsSchema,
		GeneratedAt: at.Format(time.RFC3339),
		Machine: Machine{
			Host: "m2max.local", OS: "darwin", OSVersion: "macOS 15.5 (24F74)", Arch: "arm64", Go: "go1.27.4",
			CPU: "Apple M2 Max", Cores: 12, RAMBytes: 68719476736, GPU: "Apple M2 Max",
			LoadAvgStart: []float64{1.25, 2.5, 3.75}, LoadAvgEnd: []float64{1.5, 2.6, 3.8},
		},
		Model:   infer.ModelInfo{ID: "qwen2.5-0.5b-instruct", Architecture: "qwen2", SHA256: strings.Repeat("a", 64), Quantization: "Q8_0"},
		Context: 2048, Tokens: 64, Repetitions: 3, Threads: 8,
		Engines: []EngineResult{
			{Engine: "llama", Kind: KindLlama, EngineVersion: "b13171", Status: StatusOK, LoadMS: 1500, PeakRSSMiB: 800, Reps: 3,
				Prompts: []PromptResult{{Name: "128", TargetTokens: 128, PromptTokens: 128, TTFT: StatOf([]float64{10, 20}), Prefill: StatOf([]float64{100, 200}), Decode: StatOf([]float64{50, 60}), Wall: StatOf([]float64{900, 1000})}}},
			{Engine: "cpu", Kind: KindCPU, EngineVersion: "v0.27.0", Status: StatusOK, LoadMS: 1400, PeakRSSMiB: 810, Reps: 3,
				Prompts: []PromptResult{{Name: "128", TargetTokens: 128, PromptTokens: 128, TTFT: StatOf([]float64{9, 11}), Prefill: StatOf([]float64{110, 120}), Decode: StatOf([]float64{61, 63}), Wall: StatOf([]float64{880, 900})}}},
		},
	}
	report.Fingerprint = BuildBackendsFingerprint(report, nil, nil, at)
	if err := report.Fingerprint.Validate(); err != nil {
		t.Fatalf("backends fingerprint invalid: %v", err)
	}
	if report.Fingerprint.Engine != "llama+goinfer-cpu" || report.Fingerprint.EngineVersion != "b13171+v0.27.0" {
		t.Fatalf("engine summary = %q / %q", report.Fingerprint.Engine, report.Fingerprint.EngineVersion)
	}
	if report.Fingerprint.ModelName != "qwen2.5-0.5b-instruct" || report.Fingerprint.Quant != "Q8_0" {
		t.Fatalf("model identity = %+v", report.Fingerprint)
	}
	if report.Fingerprint.OSVersion != "macOS 15.5 (24F74)" || report.Fingerprint.Arch != "arm64" || report.Fingerprint.Hardware.GPU != "Apple M2 Max" {
		t.Fatalf("machine identity = %+v", report.Fingerprint)
	}
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	data = append(data, '\n')
	checkGoldenJSON(t, "backends-report.json", data)
}

func TestSuiteRowsWithFingerprintsAcrossCases(t *testing.T) {
	fp := func(maxTokens int) *artifact.Fingerprint {
		f := artifact.Build(artifact.BuildInput{
			Model:          artifact.Model{Name: "chat", ID: "chat", SHA256: strings.Repeat("a", 64), Quantization: "Q8_0"},
			Engine:         "llama",
			EngineVersion:  "b13171",
			RuntimeVersion: "go1.27.4 goinfer=v0.27.0 llama.cpp=b13171",
			Config:         map[string]any{"max_tokens": maxTokens, "threads": 4, "context": 512, "rounds": 1},
			GPU:            "none",
			Date:           time.Date(2026, 12, 19, 2, 21, 0, 0, time.UTC),
		})
		return &f
	}
	first := example()
	first.Workloads = 2
	first.Model.Quantization = "Q8_0"
	first.Fingerprint = fp(16)
	second := first
	second.Case = "other"
	second.Fingerprint = fp(32)
	if _, err := rows(t, first, second); err != nil {
		t.Fatalf("rows for different cases with per-case config rejected: %v", err)
	}
	conflict := second
	conflict.Case = first.Case
	bad := *fp(32)
	bad.Quant = "Q4_K_M"
	conflict.Fingerprint = &bad
	if _, err := rows(t, first, conflict); err == nil || !strings.Contains(err.Error(), "inconsistent sample") {
		t.Fatalf("conflicting fingerprint in same group accepted: %v", err)
	}
}

func TestCompareRejectsDifferentHardwareFingerprint(t *testing.T) {
	buildFP := func(host artifact.Host, engineVersion string) *artifact.Fingerprint {
		fp := artifact.Build(artifact.BuildInput{
			Model:          artifact.Model{Name: "chat", ID: "chat", SHA256: strings.Repeat("a", 64), Quantization: "Q8_0"},
			Engine:         "goinfer-cpu",
			EngineVersion:  engineVersion,
			RuntimeVersion: "go1.27.4 goinfer=" + engineVersion,
			Config:         map[string]any{"max_tokens": 16, "threads": 4, "context": 512, "rounds": 1},
			GPU:            "none",
			Date:           time.Date(2026, 12, 19, 2, 21, 0, 0, time.UTC),
			Host:           &host,
		})
		return &fp
	}
	host := metadataHost()
	base := example()
	base.Model.Quantization = "Q8_0"
	base.Fingerprint = buildFP(host, "v0.27.0")
	baseDS, err := rows(t, base)
	if err != nil {
		t.Fatal(err)
	}
	same := base
	same.Fingerprint = buildFP(host, "v0.28.0") // different build, same hardware: comparable
	curDS, err := rows(t, same)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := compare(&buf, curDS, baseDS, 10); err != nil {
		t.Fatalf("same hardware but different engine version rejected: %v", err)
	}
	otherHost := metadataHost()
	otherHost.CPUModel = "Other CPU"
	otherHost.RAMBytes = 1 << 34
	other := base
	other.Fingerprint = buildFP(otherHost, "v0.27.0")
	curDS, err = rows(t, other)
	if err != nil {
		t.Fatal(err)
	}
	buf.Reset()
	if err := compare(&buf, curDS, baseDS, 10); err == nil || !strings.Contains(err.Error(), "incompatible") {
		t.Fatalf("cross-hardware comparison accepted: %v", err)
	}
}
