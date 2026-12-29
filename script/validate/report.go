package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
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
	// StatusKnown is a step whose only problems are documented, expected
	// ones (KnownCaseMisses, cross-host drift); it does not fail the run.
	StatusKnown = "known"
)

// SchemaVersion names the report format.
const SchemaVersion = "tingly-infer/validate-report-v2"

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
	Problems []string   `json:"problems,omitempty"`
	Known    []string   `json:"known,omitempty"`
	Warnings []string   `json:"warnings,omitempty"`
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
	ID       string  `json:"id"`
	Title    string  `json:"title"`
	Command  string  `json:"command,omitempty"`
	Status   string  `json:"status"`
	ExitCode int     `json:"exit_code"`
	Duration string  `json:"duration"`
	Seconds  float64 `json:"seconds"`
	Reason   string  `json:"reason,omitempty"`
	// NotApplicable marks skips that follow from the preset or the flags
	// (--quick, --steps, --fetch); other skips need attention.
	NotApplicable bool              `json:"not_applicable,omitempty"`
	Excerpt       []string          `json:"excerpt,omitempty"`
	Known         []string          `json:"known,omitempty"`
	Warnings      []string          `json:"warnings,omitempty"`
	Key           []string          `json:"key_lines,omitempty"`
	Tail          []string          `json:"failure_tail,omitempty"`
	Metrics       map[string]string `json:"metrics,omitempty"`
	Log           string            `json:"log,omitempty"`

	tests *testCounts
}

// Summary holds the headline numbers.
type Summary struct {
	EvalPassRates map[string]string `json:"eval_pass_rates,omitempty"`
	TokensPerSec  map[string]string `json:"tokens_per_second,omitempty"`
	Placement     map[string]string `json:"placement,omitempty"`
}

// StepCounts tallies the step statuses.
type StepCounts struct {
	Pass          int `json:"pass"`
	Fail          int `json:"fail"`
	Known         int `json:"known"`
	Skip          int `json:"skip"`
	NotApplicable int `json:"not_applicable"`
}

func (r *Report) finish(start time.Time) {
	r.Duration = time.Since(start).Round(time.Second).String()
	r.Counts = StepCounts{}
	r.Problems, r.Known, r.Warnings = nil, nil, nil
	r.Summary = Summary{EvalPassRates: map[string]string{}, TokensPerSec: map[string]string{}, Placement: map[string]string{}}
	seenKnown, seenWarn := map[string]bool{}, map[string]bool{}
	// Cross-host baseline notes from every eval step fold into one line.
	var crossPairs []string
	crossAt := -1
	for _, s := range r.Steps {
		switch {
		case s.Status == StatusPass:
			r.Counts.Pass++
		case s.Status == StatusFail:
			r.Counts.Fail++
			r.Problems = append(r.Problems, s.ID+": "+firstNonEmpty(s.Reason, firstOf(s.Excerpt), "failed"))
		case s.Status == StatusKnown:
			r.Counts.Known++
		case s.NotApplicable:
			r.Counts.NotApplicable++
		default:
			r.Counts.Skip++
			r.Problems = append(r.Problems, s.ID+" skipped: "+s.Reason)
		}
		for _, k := range s.Known {
			if pair, ok := strings.CutPrefix(k, CrossHostKnownPrefix); ok {
				pair = strings.TrimSuffix(pair, crossHostSuffix)
				if !slices.Contains(crossPairs, pair) {
					crossPairs = append(crossPairs, pair)
				}
				if crossAt < 0 {
					crossAt = len(r.Known)
					r.Known = append(r.Known, "")
				}
				continue
			}
			if !seenKnown[k] {
				seenKnown[k] = true
				r.Known = append(r.Known, k)
			}
		}
		for _, w := range s.Warnings {
			if !seenWarn[w] {
				seenWarn[w] = true
				r.Warnings = append(r.Warnings, w)
			}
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
	if crossAt >= 0 {
		r.Known[crossAt] = CrossHostKnownPrefix + strings.Join(crossPairs, "; ") + crossHostSuffix
	}
	r.Verdict = StatusPass
	if r.Counts.Fail > 0 {
		r.Verdict = StatusFail
	}
}

// CountLine is the one-line tally used by the terminal and the report.
func (r *Report) CountLine() string {
	parts := []string{fmt.Sprintf("%d passed", r.Counts.Pass), fmt.Sprintf("%d failed", r.Counts.Fail)}
	if r.Counts.Known > 0 {
		parts = append(parts, fmt.Sprintf("%d known", r.Counts.Known))
	}
	if r.Counts.Skip > 0 {
		parts = append(parts, fmt.Sprintf("%d skipped unexpectedly", r.Counts.Skip))
	}
	parts = append(parts, fmt.Sprintf("%d not applicable", r.Counts.NotApplicable))
	return strings.Join(parts, " · ")
}

// Markdown renders the report: what needs attention first, then one compact
// results table, the host, and a pointer to the JSON and logs for details.
func (r *Report) Markdown() string {
	var b strings.Builder
	h := r.Header
	fp := h.Fingerprint
	dirty := ""
	if h.Dirty {
		dirty = " (dirty)"
	}
	fmt.Fprintf(&b, "# tingly-infer validation: %s\n\n", strings.ToUpper(r.Verdict))
	preset := r.Preset
	if r.Detected {
		preset += " (auto)"
	}
	if r.Quick {
		preset += ", quick"
	}
	fmt.Fprintf(&b, "%s · preset %s · commit `%s`%s · %s · %s · started %s\n\n", r.CountLine(), preset, h.Commit, dirty, osLine(fp), r.Duration, r.Started)

	b.WriteString("## Needs attention\n\n")
	attention := 0
	for _, s := range r.Steps {
		if s.Status != StatusFail && (s.Status != StatusSkip || s.NotApplicable) {
			continue
		}
		attention++
		if s.Status == StatusSkip {
			fmt.Fprintf(&b, "- **%s** skipped: %s\n", s.ID, s.Reason)
			continue
		}
		fmt.Fprintf(&b, "### ✗ %s — %s\n\n", s.ID, s.Title)
		if s.Reason != "" {
			fmt.Fprintf(&b, "%s\n\n", s.Reason)
		}
		if s.Command != "" {
			fmt.Fprintf(&b, "`%s` (exit %d, %s)\n\n", truncate(s.Command, 200), s.ExitCode, s.Duration)
		}
		if len(s.Excerpt) > 0 {
			b.WriteString("```text\n" + strings.Join(s.Excerpt, "\n") + "\n```\n\n")
		}
		if s.Log != "" {
			fmt.Fprintf(&b, "Full log: `%s`\n\n", s.Log)
		}
	}
	for _, w := range r.Warnings {
		attention++
		fmt.Fprintf(&b, "- warning: %s\n", w)
	}
	if attention == 0 {
		b.WriteString("Nothing. Every step that applies to this preset passed.\n")
	}
	b.WriteString("\n")

	if len(r.Known) > 0 {
		b.WriteString("## Known issues (not failures)\n\n")
		for _, k := range r.Known {
			fmt.Fprintf(&b, "- %s\n", k)
		}
		b.WriteString("\n")
	}

	b.WriteString("## Results\n\n| Step | Status | Time | Result |\n|---|---|---|---|\n")
	var na []string
	for _, s := range r.Steps {
		if s.Status == StatusSkip && s.NotApplicable {
			na = append(na, s.ID)
			continue
		}
		detail := s.Headline()
		if s.Status != StatusPass && s.Reason != "" {
			detail = s.Reason
		}
		fmt.Fprintf(&b, "| %s | %s | %s | %s |\n", s.ID, statusIcon(s.Status), s.Duration, mdCell(truncate(detail, 160)))
	}
	if len(na) > 0 {
		fmt.Fprintf(&b, "\nNot applicable (%d): %s. Reasons are in the JSON report.\n", len(na), strings.Join(na, ", "))
	}

	b.WriteString("\n## Host\n\n")
	fmt.Fprintf(&b, "- %s · %s (%d cores) · %.0f GiB RAM · gpu %s\n", firstNonEmpty(h.Hostname, "host"), fp.Hardware.CPUModel, fp.Hardware.Cores, float64(fp.Hardware.RAMBytes)/(1<<30), firstNonEmpty(fp.Hardware.GPU, "none"))
	auto := ""
	if h.ProfileAuto {
		auto = " (detected)"
	}
	fmt.Fprintf(&b, "- setup profile %s%s", h.Profile, auto)
	if len(h.Devices) > 0 {
		fmt.Fprintf(&b, " · devices %s", strings.Join(h.Devices, ", "))
	}
	fmt.Fprintf(&b, " · %s\n", h.GoVersion)
	var rts []string
	for _, k := range sortedKeys(h.Runtimes) {
		rts = append(rts, k+" "+h.Runtimes[k])
	}
	fmt.Fprintf(&b, "- runtimes: %s\n", strings.Join(rts, ", "))
	for _, n := range r.Notes {
		fmt.Fprintf(&b, "- note: %s\n", n)
	}
	fmt.Fprintf(&b, "\nPer-step commands, key lines and tails are in the `.json` report; full logs are in `%s`.\n", r.LogDir)
	return b.String()
}

func osLine(fp artifact.Fingerprint) string {
	osName := fp.OS
	if !strings.Contains(osName, "/") && fp.Arch != "" {
		osName += "/" + fp.Arch
	}
	return strings.TrimSpace(osName + " " + fp.OSVersion)
}

// Write stores the Markdown and JSON reports in dir and returns their paths.
func (r *Report) Write(dir string) (md, js string, err error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", "", err
	}
	base := fmt.Sprintf("validate-report.%s.%s.%s", artifact.SafeName(r.Header.Hostname), artifact.SafeName(r.Preset), artifact.SafeName(r.Header.Commit))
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
	case StatusKnown:
		return "🟡 known"
	}
	return "⚠️ skip"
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

func firstNonEmpty(v ...string) string {
	for _, s := range v {
		if s != "" {
			return s
		}
	}
	return ""
}

func firstOf(v []string) string {
	if len(v) > 0 {
		return v[0]
	}
	return ""
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
