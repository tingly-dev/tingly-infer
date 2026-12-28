package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
)

// Status of one step.
const (
	StatusPass = "pass"
	StatusFail = "fail"
	StatusSkip = "skip"
)

// SchemaVersion names the report format.
const SchemaVersion = "tingly-infer/validate-report-v1"

// Report is the single self-describing validation artifact.
type Report struct {
	Schema   string     `json:"schema"`
	Verdict  string     `json:"verdict"` // pass, fail
	Preset   string     `json:"preset"`
	Detected bool       `json:"preset_detected"`
	Quick    bool       `json:"quick,omitempty"`
	Started  string     `json:"started"`
	Duration string     `json:"duration"`
	Header   Header     `json:"host"`
	Steps    []*Step    `json:"steps"`
	Summary  Summary    `json:"summary"`
	Notes    []string   `json:"notes,omitempty"`
	Command  string     `json:"command"`
	LogDir   string     `json:"log_dir,omitempty"`
	Counts   StepCounts `json:"counts"`
}

// Header is the host block, built on the unified artifact fingerprint.
type Header struct {
	Fingerprint artifact.Fingerprint `json:"fingerprint"`
	Hostname    string               `json:"hostname"`
	Commit      string               `json:"commit"`
	Dirty       bool                 `json:"dirty,omitempty"`
	GoVersion   string               `json:"go_version"`
	Profile     string               `json:"setup_profile"`
	ProfileAuto bool                 `json:"setup_profile_detected"`
	Devices     []string             `json:"devices,omitempty"`
	Runtimes    map[string]string    `json:"runtimes"`
	Installed   map[string]string    `json:"installed,omitempty"`
}

// Step is one validation step and its outcome.
type Step struct {
	ID       string            `json:"id"`
	Title    string            `json:"title"`
	Command  string            `json:"command,omitempty"`
	Status   string            `json:"status"`
	ExitCode int               `json:"exit_code"`
	Duration string            `json:"duration"`
	Seconds  float64           `json:"seconds"`
	Reason   string            `json:"reason,omitempty"`
	Key      []string          `json:"key_lines,omitempty"`
	Tail     []string          `json:"failure_tail,omitempty"`
	Metrics  map[string]string `json:"metrics,omitempty"`
	Log      string            `json:"log,omitempty"`
}

// Summary holds the headline numbers for the top table.
type Summary struct {
	EvalPassRates map[string]string `json:"eval_pass_rates,omitempty"`
	TokensPerSec  map[string]string `json:"tokens_per_second,omitempty"`
	Placement     map[string]string `json:"placement,omitempty"`
}

// StepCounts tallies the step statuses.
type StepCounts struct {
	Pass int `json:"pass"`
	Fail int `json:"fail"`
	Skip int `json:"skip"`
}

func (r *Report) finish(start time.Time) {
	r.Duration = time.Since(start).Round(time.Second).String()
	r.Counts = StepCounts{}
	r.Summary = Summary{EvalPassRates: map[string]string{}, TokensPerSec: map[string]string{}, Placement: map[string]string{}}
	for _, s := range r.Steps {
		switch s.Status {
		case StatusPass:
			r.Counts.Pass++
		case StatusFail:
			r.Counts.Fail++
		default:
			r.Counts.Skip++
		}
		for k, v := range s.Metrics {
			switch {
			case strings.HasPrefix(k, "pass_rate."):
				r.Summary.EvalPassRates[strings.TrimPrefix(k, "pass_rate.")] = v
			case strings.HasPrefix(k, "tok_s."):
				r.Summary.TokensPerSec[strings.TrimPrefix(k, "tok_s.")] = v
			case strings.HasPrefix(k, "placement"):
				r.Summary.Placement[s.ID] = v
			}
		}
	}
	r.Verdict = StatusPass
	if r.Counts.Fail > 0 {
		r.Verdict = StatusFail
	}
}

// Markdown renders the report for humans.
func (r *Report) Markdown() string {
	var b strings.Builder
	h := r.Header
	fmt.Fprintf(&b, "# tingly-infer validation report\n\n")
	fmt.Fprintf(&b, "**Verdict: %s** — %d pass, %d fail, %d skip · preset `%s`", strings.ToUpper(r.Verdict), r.Counts.Pass, r.Counts.Fail, r.Counts.Skip, r.Preset)
	if r.Detected {
		b.WriteString(" (auto-detected)")
	}
	if r.Quick {
		b.WriteString(" · quick")
	}
	fmt.Fprintf(&b, " · %s · started %s\n\n", r.Duration, r.Started)

	b.WriteString("| Host | |\n|---|---|\n")
	fp := h.Fingerprint
	row := func(k, v string) {
		if v != "" {
			fmt.Fprintf(&b, "| %s | %s |\n", k, mdCell(v))
		}
	}
	row("commit", h.Commit+map[bool]string{true: " (dirty)", false: ""}[h.Dirty])
	osName := fp.OS
	if !strings.Contains(osName, "/") && fp.Arch != "" {
		osName += "/" + fp.Arch
	}
	row("os", strings.TrimSpace(osName+" "+fp.OSVersion))
	row("cpu", fmt.Sprintf("%s (%d cores)", fp.Hardware.CPUModel, fp.Hardware.Cores))
	if fp.Hardware.RAMBytes > 0 {
		row("ram", fmt.Sprintf("%.1f GiB", float64(fp.Hardware.RAMBytes)/(1<<30)))
	}
	row("gpu", fp.Hardware.GPU)
	row("setup profile", h.Profile+map[bool]string{true: " (detected)", false: ""}[h.ProfileAuto])
	row("devices", strings.Join(h.Devices, "; "))
	row("go", h.GoVersion)
	for _, k := range sortedKeys(h.Runtimes) {
		row("runtime "+k, h.Runtimes[k])
	}
	for _, k := range sortedKeys(h.Installed) {
		row("asset "+k, h.Installed[k])
	}
	b.WriteString("\n## Summary\n\n| Step | Status | Time | Detail |\n|---|---|---|---|\n")
	for _, s := range r.Steps {
		detail := s.Reason
		if detail == "" {
			var parts []string
			for _, k := range sortedKeys(s.Metrics) {
				parts = append(parts, k+"="+s.Metrics[k])
			}
			detail = strings.Join(parts, ", ")
		}
		fmt.Fprintf(&b, "| %s | %s | %s | %s |\n", s.ID, statusIcon(s.Status), s.Duration, mdCell(truncate(detail, 240)))
	}
	if len(r.Summary.EvalPassRates) > 0 {
		b.WriteString("\n**Eval pass rates:** ")
		b.WriteString(joinMap(r.Summary.EvalPassRates))
		b.WriteString("\n")
	}
	if len(r.Summary.TokensPerSec) > 0 {
		b.WriteString("\n**Decode tok/s:** ")
		b.WriteString(joinMap(r.Summary.TokensPerSec))
		b.WriteString("\n")
	}
	if len(r.Summary.Placement) > 0 {
		b.WriteString("\n**Placement:**\n\n")
		for _, k := range sortedKeys(r.Summary.Placement) {
			fmt.Fprintf(&b, "- %s: `%s`\n", k, truncate(r.Summary.Placement[k], 400))
		}
	}
	if len(r.Notes) > 0 {
		b.WriteString("\n**Notes:**\n\n")
		for _, n := range r.Notes {
			fmt.Fprintf(&b, "- %s\n", n)
		}
	}
	b.WriteString("\n## Steps\n")
	for _, s := range r.Steps {
		fmt.Fprintf(&b, "\n### %s — %s (%s)\n\n", s.ID, s.Title, s.Status)
		if s.Command != "" {
			fmt.Fprintf(&b, "`%s` · exit %d · %s\n", s.Command, s.ExitCode, s.Duration)
		}
		if s.Reason != "" {
			fmt.Fprintf(&b, "\n%s\n", s.Reason)
		}
		if len(s.Key) > 0 {
			b.WriteString("\n```text\n" + strings.Join(s.Key, "\n") + "\n```\n")
		}
		if len(s.Tail) > 0 {
			b.WriteString("\nFailure tail:\n\n```text\n" + strings.Join(s.Tail, "\n") + "\n```\n")
		}
	}
	fmt.Fprintf(&b, "\n---\nGenerated by `%s` (%s). Full step logs: `%s`.\n", r.Command, r.Schema, r.LogDir)
	return b.String()
}

// Write stores the Markdown and JSON reports in dir and returns their paths.
func (r *Report) Write(dir string) (md, js string, err error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", "", err
	}
	base := fmt.Sprintf("validate-report.%s.%s", artifact.SafeName(r.Header.Hostname), artifact.SafeName(r.Header.Commit))
	md = filepath.Join(dir, base+".md")
	js = filepath.Join(dir, base+".json")
	if err := os.WriteFile(md, []byte(r.Markdown()), 0o644); err != nil {
		return "", "", err
	}
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return "", "", err
	}
	return md, js, os.WriteFile(js, append(data, '\n'), 0o644)
}

func statusIcon(s string) string {
	switch s {
	case StatusPass:
		return "✅ pass"
	case StatusFail:
		return "❌ fail"
	}
	return "⏭ skip"
}

func mdCell(s string) string {
	s = strings.ReplaceAll(s, "|", "\\|")
	return strings.ReplaceAll(s, "\n", " ")
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func joinMap(m map[string]string) string {
	var parts []string
	for _, k := range sortedKeys(m) {
		parts = append(parts, k+" "+m[k])
	}
	return strings.Join(parts, " · ")
}
