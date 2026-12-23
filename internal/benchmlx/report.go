// Package benchmlx defines the unified JSON report written by the MLX graph
// benchmark (`task bench:mlx` / TestPerformance). It carries the shared
// internal/artifact fingerprint and model block plus the per-prompt
// measurements, and parses the older ad-hoc JSON shape for compatibility.
package benchmlx

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/atomicfile"
)

// Schema identifies the unified MLX benchmark report format.
const Schema = artifact.BenchMLXSchema

// Case is one measured prompt size: prefill and decode timing, time to first
// token and memory peaks.
type Case struct {
	PromptTokens           int     `json:"prompt_tokens"`
	Load1                  float64 `json:"load1"`
	PrefillSeconds         float64 `json:"prefill_seconds"`
	PrefillTokensPerSecond float64 `json:"prefill_tokens_per_second"`
	TTFTSeconds            float64 `json:"ttft_seconds"`
	DecodeSteps            int     `json:"decode_steps"`
	DecodeSeconds          float64 `json:"decode_seconds"`
	DecodeTokensPerSecond  float64 `json:"decode_tokens_per_second"`
	MLXPeakBytes           uint64  `json:"mlx_peak_bytes"`
	RSSBytes               uint64  `json:"rss_bytes"`
	RSSPeakBytes           uint64  `json:"rss_peak_bytes"`
}

// Report is the self-describing MLX benchmark artifact: schema/date, the
// shared fingerprint (machine, model, engine and config), the detailed model
// block and the measured cases.
type Report struct {
	Schema                  string               `json:"schema"`
	GeneratedAt             string               `json:"generated_at"`
	Fingerprint             artifact.Fingerprint `json:"fingerprint"`
	Model                   artifact.Model       `json:"model"`
	LoadSeconds             float64              `json:"load_seconds"`
	WarmupSeconds           float64              `json:"warmup_seconds"`
	MLXActiveBytesAfterLoad uint64               `json:"mlx_active_bytes_after_load"`
	Cases                   []Case               `json:"cases"`
	Notes                   []string             `json:"notes,omitempty"`
	// Legacy marks a report converted from the pre-unification bench-mlx JSON
	// (no schema, sparse machine block). It is never serialized.
	Legacy bool `json:"-"`
}

// Validate checks the report schema and its shared fingerprint metadata.
func (r Report) Validate() error {
	if r.Schema != Schema {
		return fmt.Errorf("unsupported MLX benchmark schema %q (want %q)", r.Schema, Schema)
	}
	if err := r.Fingerprint.Validate(); err != nil {
		return fmt.Errorf("MLX benchmark report: %w", err)
	}
	if r.Model.Name == "" && r.Model.Repo == "" && r.Model.ID == "" {
		return errors.New("MLX benchmark report: missing model description")
	}
	if r.GeneratedAt == "" {
		return errors.New("MLX benchmark report: missing generated_at")
	}
	return nil
}

// MarshalReport returns the indented JSON document with a trailing newline.
func MarshalReport(r Report) ([]byte, error) {
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

// WriteReport validates and writes the report, creating parent directories.
// Legacy-converted reports are read-only: writing them would mislabel an
// incomplete legacy file as a valid unified report.
func WriteReport(path string, r Report) error {
	if r.Legacy {
		return errors.New("refusing to write legacy-converted MLX benchmark report; re-record it with the unified format")
	}
	if err := r.Validate(); err != nil {
		return err
	}
	data, err := MarshalReport(r)
	if err != nil {
		return err
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return atomicfile.WriteFile(path, data, 0o644)
}

type legacyMachine struct {
	OS              string  `json:"os"`
	Arch            string  `json:"arch"`
	CPU             string  `json:"cpu"`
	LogicalCPUs     int     `json:"logical_cpus"`
	GOMAXPROCS      int     `json:"gomaxprocs"`
	ExecutorThreads int     `json:"executor_threads"`
	BlasThreads     string  `json:"blas_threads"`
	MemTotal        uint64  `json:"mem_total_bytes"`
	Load1Start      float64 `json:"load1_start"`
	Load1End        float64 `json:"load1_end"`
	MLX             string  `json:"mlx"`
}

type legacyReport struct {
	Model        string        `json:"model"`
	Revision     string        `json:"revision"`
	Family       string        `json:"family"`
	Quantization string        `json:"quantization"`
	Device       string        `json:"device"`
	LoadSeconds  float64       `json:"load_seconds"`
	WarmupSec    float64       `json:"warmup_seconds"`
	MLXActive    uint64        `json:"mlx_active_bytes_after_load"`
	Machine      legacyMachine `json:"machine"`
	Cases        []Case        `json:"cases"`
}

// ParseReport decodes a unified bench-mlx report or converts a legacy
// (pre-unification) bench-mlx JSON document. Legacy files lack the schema and
// some machine fields; their converted report sets Legacy=true and leaves
// fields they never recorded empty rather than inventing values.
func ParseReport(data []byte) (Report, error) {
	var probe struct {
		Schema  string          `json:"schema"`
		Model   json.RawMessage `json:"model"`
		Cases   json.RawMessage `json:"cases"`
		Machine json.RawMessage `json:"machine"`
	}
	if err := json.Unmarshal(data, &probe); err != nil {
		return Report{}, fmt.Errorf("parse MLX benchmark report: %w", err)
	}
	switch probe.Schema {
	case Schema:
		var r Report
		if err := json.Unmarshal(data, &r); err != nil {
			return Report{}, fmt.Errorf("parse MLX benchmark report: %w", err)
		}
		if err := r.Validate(); err != nil {
			return Report{}, err
		}
		return r, nil
	case "":
		// Only accept files that actually look like the old bench-mlx shape:
		// a string model, a cases array and a machine block with at least one
		// measurement. This keeps other schema-less baselines rejected.
		if len(probe.Model) == 0 || len(probe.Cases) == 0 || len(probe.Machine) == 0 {
			return Report{}, errors.New("missing schema field")
		}
		var l legacyReport
		if err := json.Unmarshal(data, &l); err != nil {
			return Report{}, fmt.Errorf("parse legacy MLX benchmark report: %w", err)
		}
		if l.Model == "" || l.Machine == (legacyMachine{}) {
			return Report{}, errors.New("missing schema field")
		}
		legacyCase := false
		for _, c := range l.Cases {
			if c.PromptTokens > 0 || c.DecodeSteps > 0 || c.PrefillSeconds > 0 {
				legacyCase = true
				break
			}
		}
		if !legacyCase {
			return Report{}, errors.New("missing schema field")
		}
		return convertLegacy(l), nil
	default:
		return Report{}, fmt.Errorf("unsupported MLX benchmark schema %q (want %q)", probe.Schema, Schema)
	}
}

func convertLegacy(l legacyReport) Report {
	name := l.Model
	device := strings.ToLower(strings.TrimSpace(l.Device))
	if device == "" {
		device = "cpu"
	}
	gpu := "none"
	if device != "cpu" {
		if l.Machine.CPU != "" {
			gpu = l.Machine.CPU
		} else {
			gpu = "metal"
		}
	}
	cores := l.Machine.LogicalCPUs
	if cores == 0 {
		cores = l.Machine.GOMAXPROCS
	}
	var start, end []float64
	if l.Machine.Load1Start > 0 {
		start = []float64{l.Machine.Load1Start}
	}
	if l.Machine.Load1End > 0 {
		end = []float64{l.Machine.Load1End}
	}
	var prompts []int
	steps := 0
	for _, c := range l.Cases {
		prompts = append(prompts, c.PromptTokens)
		if steps == 0 {
			steps = c.DecodeSteps
		}
	}
	cfg := map[string]any{"device": device}
	if l.Machine.GOMAXPROCS > 0 {
		cfg["threads"] = l.Machine.GOMAXPROCS
	}
	if l.Machine.ExecutorThreads > 0 {
		cfg["executor_threads"] = l.Machine.ExecutorThreads
	}
	if l.Machine.BlasThreads != "" {
		cfg["blas_threads"] = l.Machine.BlasThreads
	}
	if len(prompts) > 0 {
		cfg["prompts"] = prompts
	}
	if steps > 0 {
		cfg["steps"] = steps
	}
	osName := l.Machine.OS
	if l.Machine.Arch != "" {
		if osName == "" {
			osName = l.Machine.Arch
		} else {
			osName += "/" + l.Machine.Arch
		}
	}
	model := artifact.Model{
		Name:         name,
		ID:           name,
		Revision:     l.Revision,
		Architecture: l.Family,
		Family:       l.Family,
		Quantization: l.Quantization,
	}
	fp := artifact.Fingerprint{
		ModelName:     name,
		ModelRevision: l.Revision,
		ModelFamily:   l.Family,
		Quant:         l.Quantization,
		Engine:        "mlx",
		EngineVersion: l.Machine.MLX,
		Config:        cfg,
		Hardware: artifact.Hardware{
			CPUModel:     l.Machine.CPU,
			Cores:        cores,
			RAMBytes:     l.Machine.MemTotal,
			GPU:          gpu,
			LoadAvgStart: start,
			LoadAvgEnd:   end,
		},
		OS:   osName,
		Arch: l.Machine.Arch,
	}
	if strings.Contains(l.Machine.OS, "/") {
		// Some hand-written legacy files already combined os/arch.
		fp.OS = l.Machine.OS
	}
	return Report{
		Schema:                  Schema,
		Fingerprint:             fp,
		Model:                   model,
		LoadSeconds:             l.LoadSeconds,
		WarmupSeconds:           l.WarmupSec,
		MLXActiveBytesAfterLoad: l.MLXActive,
		Cases:                   l.Cases,
		Legacy:                  true,
	}
}

// DirBytes sums the size of regular files in dir, following symlinks so a
// Hugging Face snapshot reports the real blob sizes.
func DirBytes(dir string) int64 {
	if target, err := filepath.EvalSymlinks(dir); err == nil {
		dir = target
	}
	var total int64
	_ = filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		info, err := os.Stat(path)
		if err != nil || !info.Mode().IsRegular() {
			return nil
		}
		total += info.Size()
		return nil
	})
	return total
}

// FindRepoRoot walks up from start until it finds the tingly-infer go.mod.
func FindRepoRoot(start string) string {
	dir, err := filepath.Abs(start)
	if err != nil {
		dir = start
	}
	for {
		data, err := os.ReadFile(filepath.Join(dir, "go.mod"))
		if err == nil && strings.Contains(string(data), "module github.com/tingly-dev/tingly-infer") {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

// DefaultOutputPath returns eval/perf/<model>.<hardware>-mlx-<version>-<threads>t.json
// using the shared artifact naming convention.
func DefaultOutputPath(modelName string, fp artifact.Fingerprint, threads int) string {
	return artifact.PerfOutputPath(modelName, fp, threads)
}

// Stamp updates the volatile end-of-run provenance fields (end load average
// and the UTC timestamp shared with generated_at).
func (r *Report) Stamp(now time.Time) {
	if now.IsZero() {
		now = time.Now()
	}
	r.GeneratedAt = now.UTC().Format(time.RFC3339)
	r.Fingerprint.Date = r.GeneratedAt
	if load := artifact.LoadAvg(); len(load) > 0 {
		r.Fingerprint.Hardware.LoadAvgEnd = load
	}
}
