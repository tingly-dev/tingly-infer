package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// Schema identifies the JSON report shape.
const Schema = "tingly-infer/limit-v1"

// Check is one pass/fail/info assertion inside a scenario.
type Check struct {
	Name   string `json:"name"`
	Status string `json:"status"` // pass, fail, info
	Detail string `json:"detail"`
	// Knob and Hint are set on failures so the offending limit and the
	// configuration field to change are printed next to the measurement.
	Knob string `json:"knob,omitempty"`
	Hint string `json:"hint,omitempty"`
}

// Failure flattens a failed check with its scenario for the report tail.
type Failure struct {
	Scenario string `json:"scenario"`
	Check    string `json:"check"`
	Detail   string `json:"detail"`
	Knob     string `json:"knob"`
	Hint     string `json:"hint"`
}

// Metrics holds the measured numbers for one scenario.
type Metrics struct {
	Requests           int64            `json:"requests"`
	OK                 int64            `json:"ok"`
	Errors             int64            `json:"errors"`
	Busy429            int64            `json:"busy_429"`
	Canceled           int64            `json:"canceled"`
	Stale409           int64            `json:"stale_409,omitempty"`
	PromptTokens       int64            `json:"prompt_tokens"`
	CompletionTokens   int64            `json:"completion_tokens"`
	TTFTP50Ms          float64          `json:"ttft_ms_p50"`
	TTFTP95Ms          float64          `json:"ttft_ms_p95"`
	TotalP50Ms         float64          `json:"total_ms_p50"`
	TotalP95Ms         float64          `json:"total_ms_p95"`
	PrefillMs          float64          `json:"prefill_ms,omitempty"`
	PrefillTokensPerS  float64          `json:"prefill_tokens_per_second,omitempty"`
	DecodeTokensPerS   float64          `json:"decode_tokens_per_second,omitempty"`
	QueueWaitP50Ms     float64          `json:"queue_wait_ms_p50"`
	QueueWaitP95Ms     float64          `json:"queue_wait_ms_p95"`
	QueueWaitMaxMs     float64          `json:"queue_wait_ms_max"`
	PeakRSSMiB         float64          `json:"peak_rss_mib"`
	BaselineRSSMiB     float64          `json:"baseline_rss_mib"`
	FinalRSSMiB        float64          `json:"final_rss_mib"`
	PeakHeapMiB        float64          `json:"peak_heap_mib"`
	BaselineGoroutines float64          `json:"baseline_goroutines"`
	PeakGoroutines     float64          `json:"peak_goroutines"`
	FinalGoroutines    float64          `json:"final_goroutines"`
	BaselineFDs        float64          `json:"baseline_open_fds"`
	FinalFDs           float64          `json:"final_open_fds"`
	PeakActive         float64          `json:"peak_active"`
	PeakQueued         float64          `json:"peak_queued"`
	PeakSessions       float64          `json:"peak_sessions,omitempty"`
	AdmissionRejected  uint64           `json:"admission_rejected"`
	AdmissionTimedOut  uint64           `json:"admission_timed_out"`
	ServerOutcomes     map[string]int64 `json:"server_outcomes,omitempty"`
	KVOffloads         uint64           `json:"kv_offloads,omitempty"`
	KVOffloadRestores  uint64           `json:"kv_offload_restores,omitempty"`
	KVOffloadSpills    uint64           `json:"kv_offload_spills,omitempty"`
	KVOffloadEvictions uint64           `json:"kv_offload_evictions,omitempty"`
	KVOffloadRejected  uint64           `json:"kv_offload_rejected,omitempty"`
	PeakOffloadRAMMiB  float64          `json:"peak_offload_ram_mib,omitempty"`
	PeakOffloadDiskMiB float64          `json:"peak_offload_disk_mib,omitempty"`
	BatchWallMs        float64          `json:"batch_wall_ms,omitempty"`
	StreamWallMs       float64          `json:"stream_wall_ms,omitempty"`
	CanceledAfterMs    float64          `json:"canceled_after_ms,omitempty"`
}

// ScenarioReport is the full result of one scenario.
type ScenarioReport struct {
	Name       string         `json:"name"`
	Status     string         `json:"status"` // PASS or FAIL
	DurationMS float64        `json:"duration_ms"`
	Config     scenarioConfig `json:"config"`
	Metrics    Metrics        `json:"metrics"`
	Checks     []Check        `json:"checks"`
	Failures   []Failure      `json:"failures"`
	Notes      []string       `json:"notes,omitempty"`
}

// HostFingerprint captures the machine and load context needed to interpret
// timing numbers. Shared hosts drift by more than 10% with other load.
type HostFingerprint struct {
	OS                string    `json:"os"`
	Arch              string    `json:"arch"`
	GoVersion         string    `json:"go_version"`
	CPUs              int       `json:"cpus"`
	CPUModel          string    `json:"cpu_model,omitempty"`
	RAMTotalBytes     uint64    `json:"ram_total_bytes"`
	RAMAvailableBytes uint64    `json:"ram_available_bytes"`
	LoadAvgStart      []float64 `json:"loadavg_start,omitempty"`
	LoadAvgEnd        []float64 `json:"loadavg_end,omitempty"`
	GPU               string    `json:"gpu"`
	SharedHostNote    string    `json:"shared_host_note,omitempty"`
}

// OptionsSummary records the effective command-line sizing in the report.
type OptionsSummary struct {
	Model              string `json:"model"`
	Lib                string `json:"lib,omitempty"`
	Engine             string `json:"engine"`
	Profile            string `json:"profile"`
	Scenarios          string `json:"scenarios"`
	ContextPrompt      int    `json:"context_prompt_tokens"`
	LongTokens         int    `json:"long_tokens"`
	ConcurrencyClients int    `json:"concurrency_clients"`
	BatchItems         int    `json:"batch_items"`
	MixedDurationMS    int64  `json:"mixed_duration_ms"`
	Seed               uint64 `json:"seed"`
	ModelSHA256        string `json:"model_sha256,omitempty"`
	MemoryGuardSkipped bool   `json:"memory_guard_skipped,omitempty"`
}

// Report is the top-level JSON document written to report.json.
type Report struct {
	Schema     string           `json:"schema"`
	StartedAt  time.Time        `json:"started_at"`
	FinishedAt time.Time        `json:"finished_at"`
	DurationMS float64          `json:"duration_ms"`
	Model      string           `json:"model"`
	ModelBytes int64            `json:"model_bytes"`
	Host       HostFingerprint  `json:"host"`
	Options    OptionsSummary   `json:"options"`
	Scenarios  []ScenarioReport `json:"scenarios"`
	Failures   []Failure        `json:"failures"`
	Passed     bool             `json:"passed"`
}

func percentile(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if p <= 0 {
		return sorted[0]
	}
	if p >= 1 {
		return sorted[n-1]
	}
	idx := int(math.Ceil(p*float64(n))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= n {
		idx = n - 1
	}
	return sorted[idx]
}

func round(v float64, places int) float64 {
	pow := math.Pow10(places)
	return math.Round(v*pow) / pow
}

func stats(values []float64) (p50, p95, maxV float64) {
	if len(values) == 0 {
		return 0, 0, 0
	}
	sorted := append([]float64(nil), values...)
	sort.Float64s(sorted)
	return round(percentile(sorted, 0.50), 3), round(percentile(sorted, 0.95), 3), round(sorted[len(sorted)-1], 3)
}

// finishScenario fills Status/Failures from Checks and derives the flattened
// failure list.
func (s *ScenarioReport) finish() []Failure {
	var out []Failure
	failed := false
	for _, c := range s.Checks {
		if c.Status == "fail" {
			failed = true
			out = append(out, Failure{Scenario: s.Name, Check: c.Name, Detail: c.Detail, Knob: c.Knob, Hint: c.Hint})
		}
	}
	if failed {
		s.Status = "FAIL"
	} else {
		s.Status = "PASS"
	}
	s.Failures = out
	if s.Failures == nil {
		s.Failures = []Failure{}
	}
	if s.Checks == nil {
		s.Checks = []Check{}
	}
	return out
}

func (r *Report) finish() {
	r.Failures = []Failure{}
	passed := true
	for i := range r.Scenarios {
		f := r.Scenarios[i].finish()
		if len(f) > 0 {
			passed = false
			r.Failures = append(r.Failures, f...)
			r.Scenarios[i].Status = "FAIL"
		} else {
			r.Scenarios[i].Status = "PASS"
		}
	}
	if r.Failures == nil {
		r.Failures = []Failure{}
	}
	r.Passed = passed
}

// FormatReport renders the human table, fingerprint and actionable failures.
func FormatReport(r *Report) string {
	var b strings.Builder
	fmt.Fprintf(&b, "LIMIT SUMMARY  schema=%s  model=%s  engine=%s  profile=%s  duration=%.1fs\n",
		r.Schema, r.Model, r.Options.Engine, r.Options.Profile, r.DurationMS/1000)
	fmt.Fprintf(&b, "host: %s/%s cpus=%d cpu=%q ram_total=%.1fGiB ram_available=%.1fGiB gpu=%s\n",
		r.Host.OS, r.Host.Arch, r.Host.CPUs, r.Host.CPUModel, float64(r.Host.RAMTotalBytes)/(1<<30),
		float64(r.Host.RAMAvailableBytes)/(1<<30), r.Host.GPU)
	fmt.Fprintf(&b, "loadavg start=%s end=%s\n", formatLoad(r.Host.LoadAvgStart), formatLoad(r.Host.LoadAvgEnd))
	fmt.Fprintf(&b, "scenarios: %d  failures: %d\n\n", len(r.Scenarios), len(r.Failures))
	fmt.Fprintf(&b, "%-12s %-4s %6s %5s %5s %5s %5s %8s %8s %8s %8s %8s %9s %9s %8s %7s\n",
		"SCENARIO", "STAT", "REQS", "OK", "ERR", "429", "CANC", "PROMPT", "COMP", "TTFT50", "TTFT95", "TOK/S", "QUEUE95", "PEAK_RSS", "ACT/Q", "TIME")
	for _, s := range r.Scenarios {
		m := s.Metrics
		actq := fmt.Sprintf("%.0f/%.0f", m.PeakActive, m.PeakQueued)
		fmt.Fprintf(&b, "%-12s %-4s %6d %5d %5d %5d %5d %8d %8d %8.1f %8.1f %8.1f %9.1f %9.1f %8s %6.1fs\n",
			s.Name, s.Status, m.Requests, m.OK, m.Errors, m.Busy429, m.Canceled,
			m.PromptTokens, m.CompletionTokens, m.TTFTP50Ms, m.TTFTP95Ms, m.DecodeTokensPerS,
			m.QueueWaitP95Ms, m.PeakRSSMiB, actq, s.DurationMS/1000)
	}
	for _, s := range r.Scenarios {
		fmt.Fprintf(&b, "\n[%s] %s  config: context=%d parallel=%d queue=%d queue_timeout=%dms sessions=%d",
			s.Name, s.Status, s.Config.Context, s.Config.Parallel, s.Config.Queue, s.Config.QueueTimeoutMS, s.Config.Sessions)
		if s.Config.PromptTargetTokens > 0 {
			fmt.Fprintf(&b, " prompt_target=%d", s.Config.PromptTargetTokens)
		}
		if s.Config.MaxTokens > 0 {
			fmt.Fprintf(&b, " max_tokens=%d", s.Config.MaxTokens)
		}
		if s.Config.Clients > 0 {
			fmt.Fprintf(&b, " clients=%d", s.Config.Clients)
		}
		if s.Config.BatchItems > 0 {
			fmt.Fprintf(&b, " batch_items=%d", s.Config.BatchItems)
		}
		if s.Config.DurationMS > 0 {
			fmt.Fprintf(&b, " duration=%dms", s.Config.DurationMS)
		}
		if s.Config.OffloadMiB > 0 {
			fmt.Fprintf(&b, " offload=%dMiB/%dMiB host_limit=%dMiB", s.Config.OffloadMiB, s.Config.OffloadDiskMiB, s.Config.OffloadHostLimitMiB)
		}
		fmt.Fprintln(&b)
		for _, c := range s.Checks {
			mark := strings.ToUpper(c.Status)
			fmt.Fprintf(&b, "  %-4s %-20s %s", mark, c.Name, c.Detail)
			if c.Status == "fail" {
				fmt.Fprintf(&b, " [knob: %s]", c.Knob)
				if c.Hint != "" {
					fmt.Fprintf(&b, " hint: %s", c.Hint)
				}
			}
			fmt.Fprintln(&b)
		}
		for _, note := range s.Notes {
			fmt.Fprintf(&b, "  note %s\n", note)
		}
	}
	fmt.Fprintln(&b)
	if len(r.Failures) > 0 {
		fmt.Fprintf(&b, "FAILURES (%d)\n", len(r.Failures))
		for _, f := range r.Failures {
			fmt.Fprintf(&b, "  - %s/%s: %s [knob: %s] hint: %s\n", f.Scenario, f.Check, f.Detail, f.Knob, f.Hint)
		}
		fmt.Fprintln(&b, "VERDICT: FAIL")
	} else {
		fmt.Fprintln(&b, "VERDICT: PASS")
	}
	return b.String()
}

func formatLoad(v []float64) string {
	if len(v) == 0 {
		return "n/a"
	}
	parts := make([]string, len(v))
	for i, x := range v {
		parts[i] = fmt.Sprintf("%.2f", x)
	}
	return strings.Join(parts, ",")
}

// writeReport saves report.json and summary.txt under dir.
func writeReport(dir string, r *Report, table string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "report.json"), append(data, '\n'), 0o644); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "summary.txt"), []byte(table), 0o644)
}
