package eval

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func checkResult(name, typ string, passed bool) CheckResult {
	return CheckResult{Name: name, Type: typ, Passed: passed}
}

func caseReport(id, status string, checks ...CheckResult) CaseReport {
	return CaseReport{ID: id, Tags: []string{"t"}, Status: status, Checks: checks, OutputSHA256: "hash-" + id}
}

func TestCompareIdentical(t *testing.T) {
	base := Baseline{
		Schema: BaselineSchema,
		Suite:  "text",
		Cases: []CaseReport{
			caseReport("c1", "pass", checkResult("a", CheckContains, true), checkResult("schema", CheckJSONSchema, true)),
			caseReport("c2", "fail", checkResult("b", CheckContains, false), checkResult("tool", CheckToolCall, false)),
		},
	}
	cur := SuiteReport{
		Suite: "text",
		Cases: []CaseReport{
			caseReport("c1", "pass", checkResult("a", CheckContains, true), checkResult("schema", CheckJSONSchema, true)),
			caseReport("c2", "fail", checkResult("b", CheckContains, false), checkResult("tool", CheckToolCall, false)),
		},
	}
	cmp := CompareReports(base, cur, "base.json")
	if !cmp.OK || len(cmp.Breaches) != 0 {
		t.Fatalf("identical comparison should pass: %+v", cmp)
	}
	if cmp.PassedBaseline != 1 || cmp.PassedCurrent != 1 || cmp.PassedDelta != 0 {
		t.Fatalf("pass counts: %+v", cmp)
	}
	if cmp.HardChecks.BaselinePassed != 1 || cmp.HardChecks.BaselineTotal != 2 || cmp.HardChecks.Passed != 1 || cmp.HardChecks.Total != 2 {
		t.Fatalf("hard checks: %+v", cmp.HardChecks)
	}
	if cmp.OutputChanges != 0 || len(cmp.Cases) != 2 || cmp.Cases[0].Delta != "same" {
		t.Fatalf("case deltas: %+v", cmp.Cases)
	}
	if cmp.Thresholds.HardCheckRate != 1.0 || !cmp.Thresholds.FailOnPassCountDrop {
		t.Fatalf("thresholds: %+v", cmp.Thresholds)
	}
}

func TestComparePassCountDrop(t *testing.T) {
	base := Baseline{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
		caseReport("c2", "pass", checkResult("b", CheckContains, true)),
	}}
	cur := SuiteReport{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
		caseReport("c2", "fail", checkResult("b", CheckContains, false)),
	}}
	cmp := CompareReports(base, cur, "base.json")
	if cmp.OK {
		t.Fatal("pass count drop should breach")
	}
	if cmp.PassedDelta != -1 {
		t.Fatalf("delta = %d", cmp.PassedDelta)
	}
	if !containsSubstring(cmp.Breaches, "pass count dropped: baseline 2, current 1") {
		t.Fatalf("breaches: %v", cmp.Breaches)
	}
	if cmp.Cases[1].Delta != "regressed" || len(cmp.Cases[1].ChecksChanged) != 1 || !strings.Contains(cmp.Cases[1].ChecksChanged[0], "pass -> fail") {
		t.Fatalf("case delta: %+v", cmp.Cases[1])
	}
}

func TestCompareImprovementAndNewCase(t *testing.T) {
	base := Baseline{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
		caseReport("c2", "fail", checkResult("b", CheckContains, false)),
	}}
	cur := SuiteReport{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
		caseReport("c2", "pass", checkResult("b", CheckContains, true)),
		caseReport("c3", "pass", checkResult("c", CheckContains, true)),
	}}
	cmp := CompareReports(base, cur, "base.json")
	if !cmp.OK {
		t.Fatalf("improvement should pass: %+v", cmp.Breaches)
	}
	if cmp.PassedDelta != 2 {
		t.Fatalf("delta = %d", cmp.PassedDelta)
	}
	if cmp.Cases[1].Delta != "improved" {
		t.Fatalf("c2 delta = %q", cmp.Cases[1].Delta)
	}
	if cmp.Cases[2].Delta != "new" || cmp.Cases[2].BaselineStatus != "" {
		t.Fatalf("c3 delta = %+v", cmp.Cases[2])
	}
}

func TestCompareHardCheckRegression(t *testing.T) {
	base := Baseline{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("contains", CheckContains, true), checkResult("tool", CheckToolCall, true)),
		caseReport("c2", "fail", checkResult("contains", CheckContains, false)),
	}}
	// Same pass count (c2 now passes) but the hard tool_call check regressed.
	cur := SuiteReport{Cases: []CaseReport{
		caseReport("c1", "fail", checkResult("contains", CheckContains, true), checkResult("tool", CheckToolCall, false)),
		caseReport("c2", "pass", checkResult("contains", CheckContains, true)),
	}}
	cmp := CompareReports(base, cur, "base.json")
	if cmp.OK {
		t.Fatal("hard check regression should breach")
	}
	if !containsSubstring(cmp.Breaches, "hard check c1/tool (tool_call) regressed") {
		t.Fatalf("breaches: %v", cmp.Breaches)
	}
	if !containsSubstring(cmp.Breaches, "hard checks must stay 100%") {
		t.Fatalf("100%% rule missing: %v", cmp.Breaches)
	}
	if len(cmp.HardChecks.Regressed) != 1 || cmp.HardChecks.Regressed[0] != "c1/tool (tool_call)" {
		t.Fatalf("regressed list: %+v", cmp.HardChecks)
	}
}

func TestCompareHardCheckMustStayHundred(t *testing.T) {
	base := Baseline{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("schema", CheckJSONSchema, true)),
	}}
	cur := SuiteReport{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("schema", CheckJSONSchema, true)),
		caseReport("new", "fail", checkResult("schema", CheckJSONSchema, false)),
	}}
	cmp := CompareReports(base, cur, "base.json")
	if cmp.OK {
		t.Fatal("new failing hard check should breach the 100% rule")
	}
	if !containsSubstring(cmp.Breaches, "hard checks must stay 100%: current 1/2") {
		t.Fatalf("breaches: %v", cmp.Breaches)
	}
	if containsSubstring(cmp.Breaches, "pass count dropped") {
		t.Fatalf("pass count did not drop: %v", cmp.Breaches)
	}
}

func TestCompareHardCheckMissingOrChangedType(t *testing.T) {
	base := Baseline{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("schema", CheckJSONSchema, true)),
		caseReport("c2", "pass", checkResult("call", CheckToolCall, true)),
	}}
	cur := SuiteReport{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("schema", CheckContains, true)),
		caseReport("c2", "pass", checkResult("other", CheckToolCall, true)),
	}}
	cmp := CompareReports(base, cur, "base.json")
	if cmp.OK {
		t.Fatal("hard check type change/missing should breach")
	}
	if !containsSubstring(cmp.Breaches, "hard check c1/schema changed type from json_schema to contains") {
		t.Fatalf("breaches: %v", cmp.Breaches)
	}
	if !containsSubstring(cmp.Breaches, "hard check c2/call (tool_call) is missing") {
		t.Fatalf("breaches: %v", cmp.Breaches)
	}
}

func TestCompareMissingBaselineCase(t *testing.T) {
	base := Baseline{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
		caseReport("c2", "pass", checkResult("b", CheckContains, true)),
	}}
	cur := SuiteReport{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
	}}
	cmp := CompareReports(base, cur, "base.json")
	if cmp.OK || !containsSubstring(cmp.Breaches, "pass count dropped") {
		t.Fatalf("missing case breach: %+v", cmp)
	}
	found := false
	for _, d := range cmp.Cases {
		if d.ID == "c2" && d.Delta == "missing" && d.Status == "missing" {
			found = true
		}
	}
	if !found {
		t.Fatalf("missing case delta absent: %+v", cmp.Cases)
	}
}

func TestCompareZeroBaselineHardChecksGate(t *testing.T) {
	base := Baseline{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
	}}
	// Current adds one passing and one failing hard check while keeping the
	// baseline pass count. The zero-hard-check baseline must not bypass the gate.
	cur := SuiteReport{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true), checkResult("schema", CheckJSONSchema, true)),
		caseReport("new", "fail", checkResult("schema", CheckJSONSchema, false)),
	}}
	cmp := CompareReports(base, cur, "base.json")
	if cmp.OK {
		t.Fatal("failing new hard check should breach when baseline had none")
	}
	if !containsSubstring(cmp.Breaches, "baseline has no hard checks; current hard checks must be 100%: 1/2") {
		t.Fatalf("breaches: %v", cmp.Breaches)
	}
	if containsSubstring(cmp.Breaches, "pass count dropped") || containsSubstring(cmp.Breaches, "hard check pass count dropped") {
		t.Fatalf("unexpected extra breach: %v", cmp.Breaches)
	}

	// New hard checks that all pass are accepted.
	curPassing := SuiteReport{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true), checkResult("schema", CheckJSONSchema, true)),
		caseReport("new", "pass", checkResult("schema", CheckJSONSchema, true)),
	}}
	if cmp := CompareReports(base, curPassing, "base.json"); !cmp.OK {
		t.Fatalf("passing new hard checks should pass: %v", cmp.Breaches)
	}
}

func TestCompareFingerprintKindApplicability(t *testing.T) {
	image := Fingerprint{
		ModelSHA256:    strings.Repeat("a", 64),
		Quant:          "", // image (sdcpp) models have no GGUF weight quantization
		Engine:         "sdcpp",
		EngineVersion:  "master-1247-bb5af6a",
		RuntimeVersion: "v1",
		Config:         map[string]any{"mode": "in-process", "engine": "sdcpp"},
		Hardware:       Hardware{CPUModel: "Test CPU", Cores: 8, RAMBytes: 1 << 30, GPU: "none"},
		OS:             "linux/amd64",
		Date:           "2026-01-01T00:00:00Z",
	}
	if w := CompareFingerprint(image, image); len(w) != 0 {
		t.Fatalf("image empty quant warned: %v", w)
	}
	legacy := image
	legacy.Quant = "Q8_0"
	if w := CompareFingerprint(legacy, image); len(w) != 1 || !strings.Contains(w[0], "quant mismatch") {
		t.Fatalf("image quant mismatch warnings: %v", w)
	}

	http := Fingerprint{
		ModelSHA256:    "",
		Quant:          "",
		Engine:         "http",
		RuntimeVersion: "v1",
		Config:         map[string]any{"mode": "http", "engine": "http", "served_model": "served"},
		Hardware:       Hardware{CPUModel: "Test CPU", Cores: 8, RAMBytes: 1 << 30, GPU: "none"},
		OS:             "linux/amd64",
		Date:           "2026-01-01T00:00:00Z",
	}
	if w := CompareFingerprint(http, http); len(w) != 0 {
		t.Fatalf("http empty digest/quant warned: %v", w)
	}
	// HTTP model digest/quant are optional local enrichment, not required fields.
	withLocal := http
	withLocal.ModelSHA256 = strings.Repeat("b", 64)
	withLocal.Quant = "Q8_0"
	withLocal.ProjectorSHA256 = strings.Repeat("c", 64)
	withLocal.AdapterSHA256 = strings.Repeat("d", 64)
	if w := CompareFingerprint(http, withLocal); len(w) != 0 {
		t.Fatalf("optional http fields warned: %v", w)
	}
	// When both HTTP sides recorded a digest they are compared.
	withLocal2 := withLocal
	withLocal2.ModelSHA256 = strings.Repeat("e", 64)
	if w := CompareFingerprint(withLocal, withLocal2); len(w) != 1 || !strings.Contains(w[0], "model_sha256 mismatch") {
		t.Fatalf("http digest mismatch warnings: %v", w)
	}
	// In-process runs still require quant when the current run has one.
	textBase := fullFingerprint()
	textBase.Quant = ""
	textCur := fullFingerprint()
	textCur.Quant = "Q8_0"
	found := false
	for _, w := range CompareFingerprint(textBase, textCur) {
		if strings.Contains(w, "baseline fingerprint is missing quant") {
			found = true
		}
	}
	if !found {
		t.Fatalf("in-process missing quant warning absent: %v", CompareFingerprint(textBase, textCur))
	}
}

func TestCompareOutputChangeIsReportedNotBreach(t *testing.T) {
	base := Baseline{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
	}}
	cur := SuiteReport{Cases: []CaseReport{
		func() CaseReport {
			c := caseReport("c1", "pass", checkResult("a", CheckContains, true))
			c.OutputSHA256 = "different"
			return c
		}(),
	}}
	cmp := CompareReports(base, cur, "base.json")
	if !cmp.OK {
		t.Fatalf("output change must not breach: %v", cmp.Breaches)
	}
	if cmp.OutputChanges != 1 || !cmp.Cases[0].OutputChanged || cmp.Cases[0].Delta != "same" {
		t.Fatalf("output delta: %+v", cmp.Cases[0])
	}
}

func TestNonHardFailureDoesNotBreachWhenPassCountHolds(t *testing.T) {
	base := Baseline{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
	}}
	cur := SuiteReport{Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
		caseReport("c2", "fail", checkResult("b", CheckContains, false)),
	}}
	cmp := CompareReports(base, cur, "base.json")
	if !cmp.OK {
		t.Fatalf("pass count held and no hard checks: %v", cmp.Breaches)
	}
	if cmp.PassedDelta != 0 || cmp.Cases[1].Delta != "new" {
		t.Fatalf("unexpected delta: %+v", cmp)
	}
}

func fullFingerprint() Fingerprint {
	return Fingerprint{
		ModelSHA256:    strings.Repeat("a", 64),
		Quant:          "Q8_0",
		Engine:         "llama",
		EngineVersion:  "b13368",
		RuntimeVersion: "version-1",
		Config:         map[string]any{"mode": "in-process", "count": 1, "context": 2048},
		Hardware:       Hardware{CPUModel: "Test CPU", Cores: 8, RAMBytes: 1 << 30, GPU: "none"},
		OS:             "linux/amd64",
		Date:           "2026-01-01T00:00:00Z",
	}
}

func TestCompareFingerprintWarnings(t *testing.T) {
	base := fullFingerprint()
	cur := fullFingerprint()
	// Date is ignored.
	cur.Date = "2026-12-31T00:00:00Z"
	cur.ProjectorSHA256 = ""
	cur.AdapterSHA256 = ""
	if w := CompareFingerprint(base, cur); len(w) != 0 {
		t.Fatalf("identical fingerprints warned: %v", w)
	}

	// Zero baseline fingerprint.
	if w := CompareFingerprint(Fingerprint{}, cur); len(w) != 1 || !strings.Contains(w[0], "no fingerprint") {
		t.Fatalf("zero fingerprint warnings: %v", w)
	}

	// Mismatches across fields.
	changed := cur
	changed.ModelSHA256 = strings.Repeat("b", 64)
	changed.Quant = "Q4_K_M"
	changed.Engine = "sdcpp"
	changed.EngineVersion = "b13171"
	changed.RuntimeVersion = "version-2"
	changed.Hardware.CPUModel = "Other CPU"
	changed.Hardware.Cores = 16
	changed.Hardware.RAMBytes = 2 << 30
	changed.Hardware.GPU = "cuda"
	changed.Config = map[string]any{"mode": "http", "count": 2, "context": 4096, "extra": true}
	changed.ProjectorSHA256 = strings.Repeat("c", 64)
	changed.AdapterSHA256 = strings.Repeat("d", 64)
	warnings := CompareFingerprint(base, changed)
	joined := strings.Join(warnings, "\n")
	for _, want := range []string{
		"fingerprint model_sha256 mismatch",
		"fingerprint quant mismatch",
		"fingerprint engine mismatch",
		"fingerprint engine_version mismatch",
		"fingerprint runtime_version mismatch",
		"fingerprint hardware.cpu_model mismatch",
		"fingerprint hardware.cores mismatch",
		"fingerprint hardware.ram_bytes mismatch",
		"fingerprint hardware.gpu mismatch",
		"fingerprint config.mode mismatch",
		"fingerprint config.count mismatch",
		"fingerprint config.context mismatch",
		`baseline fingerprint config is missing "extra"`,
		"baseline fingerprint is missing projector_sha256",
		"baseline fingerprint is missing adapter_sha256",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("warnings missing %q:\n%s", want, joined)
		}
	}

	// Empty digest/quant on both sides is legitimate (for example an HTTP run
	// whose model cannot be resolved locally) and must not warn.
	bothEmpty := base
	bothEmpty.ModelSHA256, bothEmpty.Quant = "", ""
	bothEmptyCur := bothEmpty
	if w := CompareFingerprint(bothEmpty, bothEmptyCur); len(w) != 0 {
		t.Fatalf("both-empty digest warned: %v", w)
	}

	// Two runs with unknown engine versions (workspace/local-replace builds)
	// carry nothing to compare and must not warn about a missing field.
	unknownVersion := base
	unknownVersion.EngineVersion = ""
	if w := CompareFingerprint(unknownVersion, unknownVersion); len(w) != 0 {
		t.Fatalf("both-empty engine_version warned: %v", w)
	}

	// Missing fields in baseline warn too.
	sparse := base
	sparse.Quant = ""
	sparse.EngineVersion = ""
	sparse.Hardware.Cores = 0
	sparse.Config = nil
	sparseWarning := strings.Join(CompareFingerprint(sparse, cur), "\n")
	for _, want := range []string{
		"baseline fingerprint is missing quant",
		"baseline fingerprint is missing engine_version",
		"baseline fingerprint is missing hardware.cores",
		"baseline fingerprint is missing config",
	} {
		if !strings.Contains(sparseWarning, want) {
			t.Errorf("sparse warnings missing %q:\n%s", want, sparseWarning)
		}
	}

	// Fingerprint warnings never make a comparison fail.
	baseCase := Baseline{Schema: BaselineSchema, Suite: "s", Fingerprint: base, Cases: []CaseReport{caseReport("c", "pass")}}
	curCase := SuiteReport{Suite: "s", Cases: []CaseReport{caseReport("c", "pass")}}
	cmp := CompareReports(baseCase, curCase, "b.json")
	if !cmp.OK {
		t.Fatalf("comparison failed due to fingerprint: %+v", cmp)
	}
}

func TestBaselineRoundTrip(t *testing.T) {
	fp := fullFingerprint()
	cur := SuiteReport{
		Suite:      "text",
		Passed:     1,
		Failed:     1,
		Total:      2,
		PassRate:   0.5,
		Tags:       map[string]TagSummary{"en": {Passed: 1, Total: 2}},
		HardChecks: HardChecks{Passed: 1, Total: 1},
		Cases: []CaseReport{
			caseReport("c1", "pass", checkResult("s", CheckJSONSchema, true)),
			caseReport("c2", "fail", checkResult("c", CheckContains, false)),
		},
	}
	b := BaselineFromReport(cur, "qwen2.5-0.5b", fp)
	if b.Schema != BaselineSchema || b.Suite != "text" || b.Model != "qwen2.5-0.5b" || b.Summary.Passed != 1 || b.Summary.HardChecks.Passed != 1 {
		t.Fatalf("baseline: %+v", b)
	}
	path := filepath.Join(t.TempDir(), "eval", "baselines", "text.qwen2.5-0.5b.json")
	if err := SaveBaseline(path, b); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadBaseline(path)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Suite != "text" || loaded.Model != "qwen2.5-0.5b" || len(loaded.Cases) != 2 || loaded.Fingerprint.ModelSHA256 != fp.ModelSHA256 {
		t.Fatalf("loaded: %+v", loaded)
	}
	if loaded.Summary.Tags["en"].Passed != 1 || loaded.Cases[0].Checks[0].Type != CheckJSONSchema {
		t.Fatalf("loaded detail: %+v", loaded)
	}

	bad := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(bad, []byte(`{"schema":"other","suite":"x"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadBaseline(bad); err == nil || !strings.Contains(err.Error(), "unsupported schema") {
		t.Fatalf("bad schema: %v", err)
	}
	if _, err := LoadBaseline(filepath.Join(t.TempDir(), "missing.json")); err == nil {
		t.Fatal("missing baseline should fail")
	}
}

func TestBuildFingerprint(t *testing.T) {
	now := time.Date(2026, 12, 17, 12, 0, 0, 0, time.UTC)
	info := EngineInfo{Mode: "in-process", Engine: "llama", EngineVersion: "b13368", ModelSHA256: "abc", Quant: "Q8_0", AdapterSHA256: "def"}
	fp := BuildFingerprint(info, map[string]any{"context": 2048}, "v1", now)
	if fp.ModelSHA256 != "abc" || fp.Quant != "Q8_0" || fp.Engine != "llama" || fp.EngineVersion != "b13368" || fp.AdapterSHA256 != "def" {
		t.Fatalf("fingerprint: %+v", fp)
	}
	if fp.RuntimeVersion != "v1" || fp.OS != OSName() || fp.Date != "2026-12-17T12:00:00Z" {
		t.Fatalf("meta: %+v", fp)
	}
	if fp.Config["mode"] != "in-process" || fp.Config["engine"] != "llama" || fp.Config["context"] != 2048 {
		t.Fatalf("config: %+v", fp.Config)
	}
	if fp.Hardware.GPU != "none" || fp.Hardware.Cores < 1 {
		t.Fatalf("hardware: %+v", fp.Hardware)
	}
}

func containsSubstring(list []string, sub string) bool {
	for _, s := range list {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}

func testNow() time.Time {
	return time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
}

func TestCompareFingerprintCrossHost(t *testing.T) {
	base := fullFingerprint()
	base.Config["library"] = "lib/b13368/linux-amd64-cpu"
	base.GoVersion = "go1.26.12"
	cur := fullFingerprint()
	cur.OS, cur.Arch, cur.GoVersion = "darwin/arm64", "arm64", "go1.27.5"
	cur.Hardware = Hardware{CPUModel: "Apple M2 Max", Cores: 12, RAMBytes: 32 << 30, GPU: "none"}
	cur.Config["library"] = "lib/b13368/darwin-arm64-metal"
	cur.Config["profile"] = "metal"
	cur.Config["context"] = 4096
	w := CompareFingerprint(base, cur)
	want := []string{
		"baseline from a different host/engine (linux/amd64 cpu vs darwin/arm64 metal); output diffs expected, pass rate compared only",
		"fingerprint config.context mismatch: baseline 2048, current 4096",
	}
	if strings.Join(w, "\n") != strings.Join(want, "\n") {
		t.Fatalf("warnings:\n%s\nwant:\n%s", strings.Join(w, "\n"), strings.Join(want, "\n"))
	}

	cmp := CompareReports(Baseline{Cases: []CaseReport{{ID: "a", Status: "pass", OutputSHA256: "x"}, {ID: "b", Status: "pass", OutputSHA256: "y"}}},
		SuiteReport{Cases: []CaseReport{{ID: "a", Status: "pass", OutputSHA256: "z"}, {ID: "b", Status: "fail", OutputSHA256: "y"}}}, "f")
	cmp.IgnoreOutputs()
	if cmp.OK || cmp.OutputChanges != 0 || cmp.Cases[0].OutputChanged || !cmp.PassRateOnly {
		t.Fatalf("pass-rate-only comparison = %+v", cmp)
	}
}
