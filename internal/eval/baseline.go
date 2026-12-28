package eval

import (
	"encoding/json"
	"fmt"
	"sort"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
)

const (
	// ReportSchema identifies the JSON report envelope.
	ReportSchema = artifact.EvalReportSchema
	// BaselineSchema identifies a committed baseline file.
	BaselineSchema = artifact.EvalBaselineSchema
)

// Fingerprint records what produced a report. It is the shared
// internal/artifact fingerprint so quality baselines, eval-perf reports and
// benchmark artifacts all use the same self-describing schema. Mismatches warn
// and never block.
type Fingerprint = artifact.Fingerprint

// BuildFingerprint assembles the fingerprint for one run through the shared
// artifact builder, which fills the host/OS/Go-version fields consistently.
func BuildFingerprint(info EngineInfo, config map[string]any, runtimeVersion string, now time.Time) Fingerprint {
	cfg := make(map[string]any, len(config)+2)
	for k, v := range config {
		cfg[k] = v
	}
	if _, ok := cfg["mode"]; !ok {
		cfg["mode"] = info.Mode
	}
	if _, ok := cfg["engine"]; !ok {
		cfg["engine"] = info.Engine
	}
	gpu := "none"
	if g, ok := cfg["devices"].(string); ok && g != "" {
		gpu = g
	}
	model := artifact.Model{
		Name:            info.ModelID,
		ID:              info.ModelID,
		Architecture:    info.ModelArchitecture,
		Family:          info.ModelArchitecture,
		SHA256:          info.ModelSHA256,
		Quantization:    info.Quant,
		ProjectorSHA256: info.ProjectorSHA256,
		AdapterSHA256:   info.AdapterSHA256,
	}
	return artifact.Build(artifact.BuildInput{
		Model:          model,
		Engine:         info.Engine,
		EngineVersion:  info.EngineVersion,
		RuntimeVersion: runtimeVersion,
		Config:         cfg,
		GPU:            gpu,
		Date:           now,
	})
}

// TagSummary counts passed and total cases for one tag.
type TagSummary struct {
	Passed int `json:"passed"`
	Total  int `json:"total"`
}

// HardChecks counts json_schema and tool_call check outcomes.
type HardChecks struct {
	Passed int `json:"passed"`
	Total  int `json:"total"`
}

// Summary is the score summary stored in baselines.
type Summary struct {
	Passed     int                   `json:"passed"`
	Failed     int                   `json:"failed"`
	Total      int                   `json:"total"`
	PassRate   float64               `json:"pass_rate"`
	Tags       map[string]TagSummary `json:"tags"`
	HardChecks HardChecks            `json:"hard_checks"`
}

// CaseReport is one case result in a report or baseline.
type CaseReport struct {
	ID               string        `json:"id"`
	Tags             []string      `json:"tags"`
	Status           string        `json:"status"` // pass or fail
	Error            string        `json:"error,omitempty"`
	Checks           []CheckResult `json:"checks,omitempty"`
	Output           string        `json:"output,omitempty"`
	OutputSHA256     string        `json:"output_sha256,omitempty"`
	FinishReason     string        `json:"finish_reason,omitempty"`
	PromptTokens     int           `json:"prompt_tokens,omitempty"`
	CompletionTokens int           `json:"completion_tokens,omitempty"`
	DurationMS       int64         `json:"duration_ms,omitempty"`
	Runs             int           `json:"runs,omitempty"`
}

// SuiteReport is the result of running one suite.
type SuiteReport struct {
	Suite               string                `json:"suite"`
	Passed              int                   `json:"passed"`
	Failed              int                   `json:"failed"`
	Total               int                   `json:"total"`
	PassRate            float64               `json:"pass_rate"`
	Tags                map[string]TagSummary `json:"tags"`
	HardChecks          HardChecks            `json:"hard_checks"`
	Cases               []CaseReport          `json:"cases"`
	Skipped             bool                  `json:"skipped,omitempty"`
	SkipReason          string                `json:"skip_reason,omitempty"`
	FingerprintWarnings []string              `json:"fingerprint_warnings,omitempty"`
	Comparison          *Comparison           `json:"comparison,omitempty"`
}

// Report is the JSON envelope written by --json.
type Report struct {
	Schema      string        `json:"schema"`
	Model       string        `json:"model"`
	Date        string        `json:"date"`
	Fingerprint Fingerprint   `json:"fingerprint"`
	Suites      []SuiteReport `json:"suites"`
}

// Baseline is a committed reference result for one suite and model.
type Baseline struct {
	Schema      string       `json:"schema"`
	Suite       string       `json:"suite"`
	Model       string       `json:"model"`
	Date        string       `json:"date"`
	Summary     Summary      `json:"summary"`
	Cases       []CaseReport `json:"cases"`
	Fingerprint Fingerprint  `json:"fingerprint"`
}

// BaselineFromReport builds the baseline document for one suite result.
func BaselineFromReport(sr SuiteReport, model string, fp Fingerprint) Baseline {
	date := fp.Date
	if date == "" {
		date = time.Now().UTC().Format(time.RFC3339)
	}
	return Baseline{
		Schema:      BaselineSchema,
		Suite:       sr.Suite,
		Model:       model,
		Date:        date,
		Summary:     Summary{Passed: sr.Passed, Failed: sr.Failed, Total: sr.Total, PassRate: sr.PassRate, Tags: sr.Tags, HardChecks: sr.HardChecks},
		Cases:       sr.Cases,
		Fingerprint: fp,
	}
}

// Thresholds records the comparison gates applied to a baseline.
type Thresholds struct {
	HardCheckTypes      []string `json:"hard_check_types"`
	HardCheckRate       float64  `json:"hard_check_rate"`
	FailOnPassCountDrop bool     `json:"fail_on_pass_count_drop"`
}

// HardCheckDelta compares hard-check outcomes between baseline and current.
type HardCheckDelta struct {
	BaselinePassed int      `json:"baseline_passed"`
	BaselineTotal  int      `json:"baseline_total"`
	Passed         int      `json:"passed"`
	Total          int      `json:"total"`
	Regressed      []string `json:"regressed,omitempty"`
}

// CaseDelta is the per-case difference against the baseline.
type CaseDelta struct {
	ID             string   `json:"id"`
	BaselineStatus string   `json:"baseline_status,omitempty"`
	Status         string   `json:"status"`
	Delta          string   `json:"delta"` // same, improved, regressed, new, missing
	OutputChanged  bool     `json:"output_changed,omitempty"`
	ChecksChanged  []string `json:"checks_changed,omitempty"`
}

// Comparison is the threshold result against one baseline file.
type Comparison struct {
	BaselineFile   string         `json:"baseline_file"`
	OK             bool           `json:"ok"`
	Thresholds     Thresholds     `json:"thresholds"`
	Breaches       []string       `json:"breaches"`
	PassedBaseline int            `json:"passed_baseline"`
	PassedCurrent  int            `json:"passed_current"`
	PassedDelta    int            `json:"passed_delta"`
	HardChecks     HardCheckDelta `json:"hard_checks"`
	Cases          []CaseDelta    `json:"cases"`
	OutputChanges  int            `json:"output_changes"`
	// PassRateOnly is set when the baseline ran on a different host or
	// device profile: output changes are expected and not counted.
	PassRateOnly bool `json:"pass_rate_only,omitempty"`
}

// HardChecksOf counts hard checks across cases.
func HardChecksOf(cases []CaseReport) HardChecks {
	var h HardChecks
	for _, c := range cases {
		for _, ch := range c.Checks {
			if isHardCheck(ch.Type) {
				h.Total++
				if ch.Passed {
					h.Passed++
				}
			}
		}
	}
	return h
}

func isHardCheck(typ string) bool {
	for _, h := range HardCheckTypes {
		if typ == h {
			return true
		}
	}
	return false
}

// CompareReports applies the comparison thresholds: every hard check
// (json_schema, tool_call) must stay at its baseline pass state and at 100%
// when the baseline was 100%; other suites fail only if the pass count drops.
// Output changes are reported but do not fail the comparison.
func CompareReports(base Baseline, cur SuiteReport, baselineFile string) Comparison {
	cmp := Comparison{
		BaselineFile: baselineFile,
		Thresholds: Thresholds{
			HardCheckTypes:      append([]string(nil), HardCheckTypes...),
			HardCheckRate:       1.0,
			FailOnPassCountDrop: true,
		},
		Cases: []CaseDelta{},
	}
	baseCases := make(map[string]CaseReport, len(base.Cases))
	basePassed := 0
	for _, c := range base.Cases {
		baseCases[c.ID] = c
		if c.Status == "pass" {
			basePassed++
		}
	}
	curCases := make(map[string]CaseReport, len(cur.Cases))
	curPassed := 0
	for _, c := range cur.Cases {
		curCases[c.ID] = c
		if c.Status == "pass" {
			curPassed++
		}
	}
	cmp.PassedBaseline = basePassed
	cmp.PassedCurrent = curPassed
	cmp.PassedDelta = curPassed - basePassed

	baseHard := hardChecksFromCases(base.Cases)
	curHard := hardChecksFromCases(cur.Cases)
	cmp.HardChecks = HardCheckDelta{
		BaselinePassed: baseHard.Passed, BaselineTotal: baseHard.Total,
		Passed: curHard.Passed, Total: curHard.Total,
	}

	// Per-check hard rules, walked in baseline order for stable messages.
	type key struct{ caseID, name string }
	curChecks := map[key]CheckResult{}
	for _, c := range cur.Cases {
		for _, ch := range c.Checks {
			curChecks[key{c.ID, ch.Name}] = ch
		}
	}
	seenBreach := map[string]bool{}
	addBreach := func(msg string) {
		if !seenBreach[msg] {
			seenBreach[msg] = true
			cmp.Breaches = append(cmp.Breaches, msg)
		}
	}
	for _, bc := range base.Cases {
		for _, bch := range bc.Checks {
			if !isHardCheck(bch.Type) {
				continue
			}
			label := fmt.Sprintf("%s/%s (%s)", bc.ID, bch.Name, bch.Type)
			cch, ok := curChecks[key{bc.ID, bch.Name}]
			switch {
			case !ok:
				// Only a regression if the case ran without that check; a
				// missing case is reported as missing in the case delta.
				if _, ran := curCases[bc.ID]; ran {
					addBreach("hard check " + label + " is missing from the current run")
					if bch.Passed {
						cmp.HardChecks.Regressed = append(cmp.HardChecks.Regressed, label)
					}
				} else if bch.Passed {
					addBreach("hard check " + label + " was not run (case missing from current run)")
					cmp.HardChecks.Regressed = append(cmp.HardChecks.Regressed, label)
				}
			case cch.Type != bch.Type:
				addBreach(fmt.Sprintf("hard check %s changed type from %s to %s", bc.ID+"/"+bch.Name, bch.Type, cch.Type))
				cmp.HardChecks.Regressed = append(cmp.HardChecks.Regressed, label)
			case bch.Passed && !cch.Passed:
				addBreach("hard check " + label + " regressed from pass to fail")
				cmp.HardChecks.Regressed = append(cmp.HardChecks.Regressed, label)
			}
		}
	}
	if curHard.Passed < baseHard.Passed {
		addBreach(fmt.Sprintf("hard check pass count dropped: baseline %d/%d, current %d/%d", baseHard.Passed, baseHard.Total, curHard.Passed, curHard.Total))
	}
	if baseHard.Total == 0 && curHard.Total > 0 && curHard.Passed < curHard.Total {
		// A baseline without hard checks cannot be used to bypass the gate:
		// newly introduced hard checks must pass 100%.
		addBreach(fmt.Sprintf("baseline has no hard checks; current hard checks must be 100%%: %d/%d", curHard.Passed, curHard.Total))
	}
	if baseHard.Total > 0 && baseHard.Passed == baseHard.Total && curHard.Passed < curHard.Total {
		addBreach(fmt.Sprintf("hard checks must stay 100%%: current %d/%d", curHard.Passed, curHard.Total))
	}
	if curPassed < basePassed {
		addBreach(fmt.Sprintf("pass count dropped: baseline %d, current %d", basePassed, curPassed))
	}

	// Per-case deltas.
	for _, cc := range cur.Cases {
		bc, ok := baseCases[cc.ID]
		delta := CaseDelta{ID: cc.ID, Status: cc.Status}
		if !ok {
			delta.Delta = "new"
			cmp.Cases = append(cmp.Cases, delta)
			continue
		}
		delta.BaselineStatus = bc.Status
		switch {
		case bc.Status != "pass" && cc.Status == "pass":
			delta.Delta = "improved"
		case bc.Status == "pass" && cc.Status != "pass":
			delta.Delta = "regressed"
		default:
			delta.Delta = "same"
		}
		if bc.OutputSHA256 != cc.OutputSHA256 && (bc.OutputSHA256 != "" || cc.OutputSHA256 != "") {
			delta.OutputChanged = true
			cmp.OutputChanges++
		}
		delta.ChecksChanged = compareCaseChecks(bc.Checks, cc.Checks)
		cmp.Cases = append(cmp.Cases, delta)
	}
	for _, bc := range base.Cases {
		if _, ok := curCases[bc.ID]; ok {
			continue
		}
		cmp.Cases = append(cmp.Cases, CaseDelta{ID: bc.ID, BaselineStatus: bc.Status, Status: "missing", Delta: "missing"})
	}
	cmp.OK = len(cmp.Breaches) == 0
	return cmp
}

func hardChecksFromCases(cases []CaseReport) HardChecks {
	return HardChecksOf(cases)
}

func compareCaseChecks(base, cur []CheckResult) []string {
	baseByName := make(map[string]CheckResult, len(base))
	for _, c := range base {
		baseByName[c.Name] = c
	}
	curByName := make(map[string]CheckResult, len(cur))
	var out []string
	for _, c := range cur {
		curByName[c.Name] = c
		b, ok := baseByName[c.Name]
		if !ok {
			state := "pass"
			if !c.Passed {
				state = "fail"
			}
			out = append(out, fmt.Sprintf("%s (%s): added (%s)", c.Name, c.Type, state))
			continue
		}
		if b.Type != c.Type {
			out = append(out, fmt.Sprintf("%s: type %s -> %s", c.Name, b.Type, c.Type))
			continue
		}
		if b.Passed != c.Passed {
			out = append(out, fmt.Sprintf("%s (%s): %s -> %s", c.Name, c.Type, passWord(b.Passed), passWord(c.Passed)))
		}
	}
	for _, b := range base {
		if _, ok := curByName[b.Name]; !ok {
			out = append(out, fmt.Sprintf("%s (%s): removed", b.Name, b.Type))
		}
	}
	return out
}

func passWord(ok bool) string {
	if ok {
		return "pass"
	}
	return "fail"
}

// CompareFingerprint returns human-readable warnings for missing or mismatched
// fingerprint fields. Warnings never block a comparison. When the baseline ran
// on a different host or device profile (see CrossHost), the machine fields
// (os, arch, Go version, hardware, library and profile) collapse into one
// note, since they are expected to differ.
func CompareFingerprint(base, cur Fingerprint) []string {
	if base.IsZero() {
		return []string{"baseline has no fingerprint; comparison continues"}
	}
	cross := CrossHost(base, cur)
	var warn []string
	if cross {
		warn = append(warn, crossHostNote(base, cur))
	}
	add := func(field, msg string) {
		if cross && hostField(field) {
			return
		}
		warn = append(warn, msg)
	}
	scalar := func(name, b, c string, skipBothEmpty bool) {
		if skipBothEmpty && b == "" && c == "" {
			return
		}
		if b == "" {
			add(name, fmt.Sprintf("baseline fingerprint is missing %s", name))
			return
		}
		if b != c {
			add(name, fmt.Sprintf("fingerprint %s mismatch: baseline %s, current %s", name, quoteFingerprint(b), quoteFingerprint(c)))
		}
	}
	// Missing-field warnings only apply to fields that are meaningful for the
	// run kind: image (sdcpp) runs have no weight quantization, and HTTP worker
	// runs treat the model digest, quant and projector/adapter digests as
	// optional local enrichment (compared only when both sides recorded one).
	quantApplies := cur.Engine == "llama"
	optional := func(name, b, c string) {
		if b != "" && c != "" && b != c {
			add(name, fmt.Sprintf("fingerprint %s mismatch: baseline %s, current %s", name, quoteFingerprint(b), quoteFingerprint(c)))
		}
	}
	if cur.Engine == "http" {
		optional("model_sha256", base.ModelSHA256, cur.ModelSHA256)
		optional("projector_sha256", base.ProjectorSHA256, cur.ProjectorSHA256)
		optional("adapter_sha256", base.AdapterSHA256, cur.AdapterSHA256)
		optional("quant", base.Quant, cur.Quant)
	} else {
		scalar("model_sha256", base.ModelSHA256, cur.ModelSHA256, true)
		scalar("projector_sha256", base.ProjectorSHA256, cur.ProjectorSHA256, true)
		scalar("adapter_sha256", base.AdapterSHA256, cur.AdapterSHA256, true)
		if quantApplies {
			scalar("quant", base.Quant, cur.Quant, true)
		} else if base.Quant != cur.Quant {
			add("quant", fmt.Sprintf("fingerprint quant mismatch: baseline %s, current %s", quoteFingerprint(base.Quant), quoteFingerprint(cur.Quant)))
		}
	}
	scalar("engine", base.Engine, cur.Engine, false)
	// Warn when only one side recorded an engine version (for example a legacy
	// baseline or an HTTP worker); two unknown/empty versions carry nothing to
	// compare and must not claim the baseline is incomplete.
	scalar("engine_version", base.EngineVersion, cur.EngineVersion, true)
	scalar("runtime_version", base.RuntimeVersion, cur.RuntimeVersion, false)
	scalar("os", base.OS, cur.OS, false)
	optional("os_version", base.OSVersion, cur.OSVersion)
	optional("arch", base.Arch, cur.Arch)
	optional("model_revision", base.ModelRevision, cur.ModelRevision)
	optional("model_family", base.ModelFamily, cur.ModelFamily)
	optional("go_version", base.GoVersion, cur.GoVersion)
	optional("module_version", base.ModuleVersion, cur.ModuleVersion)
	scalar("hardware.cpu_model", base.Hardware.CPUModel, cur.Hardware.CPUModel, false)
	if base.Hardware.Cores == 0 {
		add("hardware.cores", "baseline fingerprint is missing hardware.cores")
	} else if base.Hardware.Cores != cur.Hardware.Cores {
		add("hardware.cores", fmt.Sprintf("fingerprint hardware.cores mismatch: baseline %d, current %d", base.Hardware.Cores, cur.Hardware.Cores))
	}
	if base.Hardware.RAMBytes == 0 {
		add("hardware.ram_bytes", "baseline fingerprint is missing hardware.ram_bytes")
	} else if base.Hardware.RAMBytes != cur.Hardware.RAMBytes {
		add("hardware.ram_bytes", fmt.Sprintf("fingerprint hardware.ram_bytes mismatch: baseline %d, current %d", base.Hardware.RAMBytes, cur.Hardware.RAMBytes))
	}
	scalar("hardware.gpu", base.Hardware.GPU, cur.Hardware.GPU, false)
	if len(base.Config) == 0 {
		add("config", "baseline fingerprint is missing config")
	} else {
		keys := map[string]bool{}
		for k := range base.Config {
			keys[k] = true
		}
		for k := range cur.Config {
			keys[k] = true
		}
		sorted := make([]string, 0, len(keys))
		for k := range keys {
			sorted = append(sorted, k)
		}
		sort.Strings(sorted)
		for _, k := range sorted {
			bv, okBase := base.Config[k]
			if !okBase {
				add("config."+k, fmt.Sprintf("baseline fingerprint config is missing %q", k))
				continue
			}
			cv, okCur := cur.Config[k]
			if !okCur {
				add("config."+k, fmt.Sprintf("fingerprint config.%s mismatch: baseline %s, current <missing>", k, compactJSON(bv)))
				continue
			}
			if compactJSON(bv) != compactJSON(cv) {
				add("config."+k, fmt.Sprintf("fingerprint config.%s mismatch: baseline %s, current %s", k, compactJSON(bv), compactJSON(cv)))
			}
		}
	}
	return warn
}

func quoteFingerprint(s string) string {
	if s == "" {
		return "<empty>"
	}
	return s
}

func compactJSON(v any) string {
	raw, err := json.Marshal(v)
	if err != nil {
		return fmt.Sprintf("%v", v)
	}
	return string(raw)
}
