package evalperf

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/internal/engineversion"

	"github.com/tingly-dev/tingly-infer"
)

func stat(v float64) bench.Stat {
	return bench.Stat{Median: v, Min: v, Max: v, N: 1}
}

func sampleReport() Report {
	return Report{
		Schema:      Schema,
		GeneratedAt: "2026-12-17T12:00:00Z",
		Fingerprint: Fingerprint{
			ModelSHA256:    strings.Repeat("a", 64),
			Quant:          "Q8_0",
			Engine:         engineNameCPU,
			EngineVersion:  "v0.27.0",
			RuntimeVersion: "go1.27.3 goinfer=v0.27.0",
			Config: map[string]any{
				"threads": 8, "context": 2048, "parallel": 4,
				"cache_parallel": 1, "prefix_slots": 2,
				"concurrency": []int{1, 2, 4},
			},
			Hardware: Hardware{
				CPUModel: "Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz", Cores: 80,
				RAMBytes: 265764175872, GPU: "none",
				LoadAvgStart: []float64{10, 9, 8}, LoadAvgEnd: []float64{12, 10, 9}, SharedHost: true,
			},
			OS:   "linux/amd64",
			Date: "2026-12-17T12:00:00Z",
		},
		Model: ModelInfo{
			Name: "qwen2.5-0.5b", ID: "qwen2.5-0.5b-instruct", Architecture: "qwen2",
			SHA256: strings.Repeat("a", 64), Quantization: "Q8_0",
			FileBytes: 675710816, FileMiB: 644.4,
		},
		Dimensions: Dimensions{
			ColdStart: ColdStart{
				Reps: []float64{4000, 4100}, OrderToReadyMS: bench.StatOf([]float64{4000, 4100}),
				OpenReps: []float64{3900, 4000}, OpenMS: bench.StatOf([]float64{3900, 4000}),
			},
			TTFT: []TTFTResult{
				{TargetTokens: 16, PromptTokens: 21, MaxTokens: 16, Reps: []RequestSample{{TTFTMS: 130, TotalMS: 600, DecodeTPS: 40}}, TTFTMS: stat(130), PrefillTPS: stat(160), DecodeTPS: stat(40), TotalMS: stat(600)},
				{TargetTokens: 128, PromptTokens: 129, MaxTokens: 16, Reps: []RequestSample{{TTFTMS: 740, TotalMS: 1200, DecodeTPS: 40}}, TTFTMS: stat(740), PrefillTPS: stat(170), DecodeTPS: stat(40), TotalMS: stat(1200)},
				{TargetTokens: 1024, PromptTokens: 1024, MaxTokens: 16, Reps: []RequestSample{{TTFTMS: 6100, TotalMS: 6600, DecodeTPS: 40}}, TTFTMS: stat(6100), PrefillTPS: stat(168), DecodeTPS: stat(40), TotalMS: stat(6600)},
			},
			Decode: DecodeResult{
				PromptTokens: 21, MaxTokens: 32, Reps: []RequestSample{{TTFTMS: 130, TotalMS: 900, DecodeTPS: 42}},
				TTFTMS: stat(130), DecodeTPS: stat(42), TotalMS: stat(900),
			},
			Memory: MemoryResult{
				RSSSamplesMiB: []float64{1000, 1010}, RSSMiB: bench.StatOf([]float64{1000, 1010}),
				PeakRSSMiB: 1315, Context: 2048, Parallel: 4, CacheParallel: 1, PrefixSlots: 2,
				EngineMemorySource: "vmhwm",
			},
			ModelSwitch: SwitchResult{
				RequestMaxTokens: 1,
				ColdReps:         []SwitchSample{{OpenMS: 3900, FirstTokenMS: 130, ToFirstTokenMS: 4100}},
				ColdOpenMS:       stat(3900), ColdToFirstTokenMS: stat(4100),
				ResidentTTFTReps: []float64{125, 130, 135}, ResidentFirstTokenMS: bench.StatOf([]float64{125, 130, 135}),
			},
			Concurrency: ConcurrencyResult{
				PromptTokens: 65, MaxTokens: 16, Rounds: 2,
				Levels: []ConcurrencyLevel{
					{Concurrency: 1, Reps: []RequestSample{{TTFTMS: 350, TotalMS: 430, DecodeTPS: 40}}, RoundWallMS: []float64{450}, TTFTMS: stat(350), TotalMS: stat(430), DecodeTPS: stat(40)},
					{Concurrency: 2, Reps: []RequestSample{{TTFTMS: 640, TotalMS: 780, DecodeTPS: 38}}, RoundWallMS: []float64{800}, TTFTMS: stat(640), TotalMS: stat(780), DecodeTPS: stat(38), TTFTDegradationPercent: DegradationPercent(350, 640), TotalDegradationPercent: DegradationPercent(430, 780)},
					{Concurrency: 4, Reps: []RequestSample{{TTFTMS: 1300, TotalMS: 1500, DecodeTPS: 35}}, RoundWallMS: []float64{1600}, TTFTMS: stat(1300), TotalMS: stat(1500), DecodeTPS: stat(35), TTFTDegradationPercent: DegradationPercent(350, 1300), TotalDegradationPercent: DegradationPercent(430, 1500)},
				},
			},
			CacheHit: CacheHitResult{
				SamePrompt: CacheCase{
					PromptTokens: 129, MaxTokens: 8,
					ColdReps: []RequestSample{{TTFTMS: 800, CachedTokens: 0}}, WarmReps: []RequestSample{{TTFTMS: 24, CachedTokens: 128}},
					ColdTTFTMS: stat(800), WarmTTFTMS: stat(24), WarmCachedTokens: 128,
					TTFTReductionPercent: ReductionPercent(800, 24),
				},
				SystemPrompt: CacheCase{
					PromptTokens: 126, MaxTokens: 8,
					ColdReps: []RequestSample{{TTFTMS: 760, CachedTokens: 0}}, WarmReps: []RequestSample{{TTFTMS: 100, CachedTokens: 114}},
					ColdTTFTMS: stat(760), WarmTTFTMS: stat(100), WarmCachedTokens: 114,
					TTFTReductionPercent: ReductionPercent(760, 100),
				},
			},
			Disk: DiskResult{ModelBytes: 675710816, ModelMiB: 644.4, Files: 1},
			Stability: StabilityResult{
				DurationMS: 6000, Iterations: 12, PromptTokens: 21, MaxTokens: 8,
				Reps: []RequestSample{{TTFTMS: 130, TotalMS: 350, DecodeTPS: 40}}, TTFTMS: stat(130), TotalMS: stat(350), DecodeTPS: stat(40),
				RSSStartMiB: 1000, RSSEndMiB: 1010, RSSGrowthMiB: 10, PeakRSSMiB: 1315,
			},
		},
		Notes: []string{"host is shared"},
	}
}

func TestVerdictThresholds(t *testing.T) {
	cases := []struct {
		name      string
		baseline  float64
		current   float64
		dir       Direction
		tolerance float64
		want      string
	}{
		{"latency within pass", 100, 114.9, Lower, 15, VerdictPass},
		{"latency at boundary pass", 100, 115, Lower, 15, VerdictPass},
		{"latency worse regresses", 100, 116, Lower, 15, VerdictRegress},
		{"latency better improves", 100, 80, Lower, 15, VerdictImprove},
		{"throughput better improves", 40, 46, Higher, 10, VerdictImprove},
		{"throughput equal at boundary pass", 40, 44, Higher, 10, VerdictPass},
		{"throughput worse regresses", 40, 35, Higher, 10, VerdictRegress},
		{"zero tolerance identical passes", 10, 10, Lower, 0, VerdictPass},
		{"zero tolerance any increase regresses", 10, 10.01, Lower, 0, VerdictRegress},
		{"zero baseline and current pass", 0, 0, Lower, 10, VerdictPass},
		{"zero baseline new error regresses", 0, 1, Lower, 10, VerdictRegress},
		{"zero baseline shrink improves lower-is-better", 0, -5, Lower, 10, VerdictImprove},
		{"zero baseline shrink improves lower-is-better regardless of tolerance", 0, -0.001, Lower, 10, VerdictImprove},
		{"zero baseline negative regresses higher-is-better", 0, -5, Higher, 10, VerdictRegress},
		{"zero baseline new throughput improves", 0, 5, Higher, 10, VerdictImprove},
		{"zero baseline positive regresses lower-is-better", 0, 5, Lower, 10, VerdictRegress},
		{"nan is n/a", math.NaN(), 1, Lower, 10, VerdictNA},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Verdict(tc.baseline, tc.current, tc.dir, tc.tolerance); got != tc.want {
				t.Fatalf("Verdict(%v, %v, %s, %v) = %q, want %q", tc.baseline, tc.current, tc.dir, tc.tolerance, got, tc.want)
			}
		})
	}
}

func TestTimingMaths(t *testing.T) {
	if got := DegradationPercent(200, 300); math.Abs(got-50) > 1e-9 {
		t.Fatalf("DegradationPercent = %v, want 50", got)
	}
	if got := DegradationPercent(0, 300); got != 0 {
		t.Fatalf("DegradationPercent with zero baseline = %v, want 0", got)
	}
	if got := ReductionPercent(800, 200); math.Abs(got-75) > 1e-9 {
		t.Fatalf("ReductionPercent = %v, want 75", got)
	}
	if got := ReductionPercent(0, 200); got != 0 {
		t.Fatalf("ReductionPercent with zero cold = %v, want 0", got)
	}
	if v, ok := PercentChange(100, 125); !ok || math.Abs(v-25) > 1e-9 {
		t.Fatalf("PercentChange = %v, %v; want 25, true", v, ok)
	}
	if _, ok := PercentChange(0, 125); ok {
		t.Fatal("PercentChange with zero baseline should not be valid")
	}
	s := bench.StatOf([]float64{30, 10, 20})
	if s.Median != 20 || s.Min != 10 || s.Max != 30 || s.N != 3 {
		t.Fatalf("StatOf odd = %+v", s)
	}
	even := bench.StatOf([]float64{40, 10, 30, 20})
	if even.Median != 25 || even.Min != 10 || even.Max != 40 || even.N != 4 {
		t.Fatalf("StatOf even = %+v", even)
	}
	if empty := bench.StatOf(nil); empty.N != 0 {
		t.Fatalf("StatOf empty = %+v", empty)
	}
}

func TestFingerprintMatchesQualityShape(t *testing.T) {
	r := sampleReport()
	data, err := MarshalReport(r)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	var fp map[string]json.RawMessage
	if err := json.Unmarshal(doc["fingerprint"], &fp); err != nil {
		t.Fatal(err)
	}
	want := []string{"model_sha256", "quant", "engine", "engine_version", "runtime_version", "config", "hardware", "os", "date"}
	if len(fp) != len(want) {
		t.Fatalf("fingerprint has %d keys, want %d: %v", len(fp), len(want), fp)
	}
	for _, key := range want {
		if _, ok := fp[key]; !ok {
			t.Errorf("fingerprint missing %q", key)
		}
	}
	var hw map[string]json.RawMessage
	if err := json.Unmarshal(fp["hardware"], &hw); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"cpu_model", "cores", "ram_bytes", "gpu", "loadavg_start", "loadavg_end", "shared_host"} {
		if _, ok := hw[key]; !ok {
			t.Errorf("hardware missing %q", key)
		}
	}
}

func TestReportSerialiseParseRoundTrip(t *testing.T) {
	in := sampleReport()
	data, err := MarshalReport(in)
	if err != nil {
		t.Fatal(err)
	}
	out, err := ParseReport(data)
	if err != nil {
		t.Fatal(err)
	}
	if out.Fingerprint.ModelSHA256 != in.Fingerprint.ModelSHA256 ||
		out.Fingerprint.Hardware.CPUModel != in.Fingerprint.Hardware.CPUModel ||
		len(out.Dimensions.TTFT) != len(in.Dimensions.TTFT) ||
		out.Dimensions.CacheHit.SamePrompt.WarmCachedTokens != in.Dimensions.CacheHit.SamePrompt.WarmCachedTokens ||
		out.Dimensions.Stability.Iterations != in.Dimensions.Stability.Iterations ||
		out.Model.Name != in.Model.Name {
		t.Fatalf("round trip lost data:\n in=%+v\nout=%+v", in, out)
	}
	if len(out.Metrics()) != len(in.Metrics()) {
		t.Fatalf("metrics count changed across round trip: %d vs %d", len(out.Metrics()), len(in.Metrics()))
	}
	// The fingerprint config survives as JSON values.
	var doc struct {
		Fingerprint struct {
			Config map[string]any `json:"config"`
		} `json:"fingerprint"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	if got := doc.Fingerprint.Config["threads"]; got != float64(8) {
		t.Fatalf("config.threads after round trip = %#v", got)
	}
}

func TestParseReportRejectsBadSchemaAndMissingFingerprint(t *testing.T) {
	bad := sampleReport()
	bad.Schema = "other/v1"
	if _, err := ParseReport([]byte(mustJSON(t, bad))); err == nil || !strings.Contains(err.Error(), "schema") {
		t.Fatalf("expected schema error, got %v", err)
	}
	missing := sampleReport()
	missing.Fingerprint.Quant = ""
	if _, err := ParseReport([]byte(mustJSON(t, missing))); err == nil || !strings.Contains(err.Error(), "quant") {
		t.Fatalf("expected missing quant error, got %v", err)
	}
	// Older perf reports without engine_version remain readable; the
	// mismatch check reports the missing version when comparing.
	legacy := sampleReport()
	legacy.Fingerprint.EngineVersion = ""
	if _, err := ParseReport([]byte(mustJSON(t, legacy))); err != nil {
		t.Fatalf("legacy report without engine_version should parse: %v", err)
	}
	if _, err := ParseReport([]byte("{not json")); err == nil {
		t.Fatal("expected parse error")
	}
}

func mustJSON(t *testing.T, v any) []byte {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestFingerprintMismatches(t *testing.T) {
	a := sampleReport().Fingerprint
	b := a
	b.Date = "2027-01-01T00:00:00Z"
	b.Hardware.LoadAvgStart = []float64{99, 99, 99}
	b.Hardware.LoadAvgEnd = []float64{88, 88, 88}
	b.Hardware.SharedHost = false
	if got := a.Mismatches(b); len(got) != 0 {
		t.Fatalf("provenance fields should not mismatch: %v", got)
	}
	b.ModelSHA256 = strings.Repeat("b", 64)
	b.Quant = "Q4_K_M"
	b.Engine = engineNameLlama
	b.EngineVersion = "b99999"
	b.RuntimeVersion = "other"
	b.OS = "darwin/arm64"
	b.Hardware.CPUModel = "Other CPU"
	b.Hardware.Cores = 8
	b.Config = map[string]any{"threads": 4, "context": 2048, "parallel": 4, "cache_parallel": 1, "prefix_slots": 2, "concurrency": []int{1, 2}}
	got := a.Mismatches(b)
	joined := strings.Join(got, "\n")
	for _, want := range []string{"model_sha256", "quant", "engine", "engine_version", "runtime_version", "os", "hardware.cpu_model", "hardware.cores", "config.threads", "config.concurrency"} {
		if !strings.Contains(joined, want) {
			t.Errorf("mismatch list missing %q:\n%s", want, joined)
		}
	}
	if strings.Contains(joined, "date") || strings.Contains(joined, "loadavg") {
		t.Errorf("volatile fields leaked into mismatches:\n%s", joined)
	}
}

func TestCompareReportsZeroBaselineSignedDirection(t *testing.T) {
	base := sampleReport()
	base.Dimensions.Stability.RSSGrowthMiB = 0
	cur := sampleReport()
	rowFor := func(r Report) ComparisonRow {
		t.Helper()
		for _, row := range CompareReports(r, base).Rows {
			if row.Name == "stability.rss_growth_mib" {
				return row
			}
		}
		t.Fatal("stability.rss_growth_mib row missing")
		return ComparisonRow{}
	}
	cur.Dimensions.Stability.RSSGrowthMiB = -5
	if row := rowFor(cur); row.Verdict != VerdictImprove || row.ChangeValid {
		t.Fatalf("negative RSS drift against zero baseline = %+v, want improve with invalid change", row)
	}
	cur.Dimensions.Stability.RSSGrowthMiB = 5
	if row := rowFor(cur); row.Verdict != VerdictRegress || row.ChangeValid {
		t.Fatalf("positive RSS drift against zero baseline = %+v, want regress with invalid change", row)
	}
}

func TestCompareReportsWarnsButCompares(t *testing.T) {
	base := sampleReport()
	cur := sampleReport()
	cur.Fingerprint.Date = "2026-12-18T00:00:00Z"
	cur.Fingerprint.Hardware.LoadAvgStart = []float64{50, 40, 30}
	cur.Dimensions.Decode.DecodeTPS = stat(35) // 42 -> 35 is -16.7%, worse than 10% tolerance
	cur.Dimensions.TTFT[0].TTFTMS = stat(100)  // 130 -> 100 is -23%, better
	cur.Dimensions.CacheHit.SamePrompt.TTFTReductionPercent = 90
	cur.Fingerprint.Quant = "Q4_K_M" // mismatch warning

	comp := CompareReports(cur, base)
	if len(comp.Warnings) == 0 || !strings.Contains(strings.Join(comp.Warnings, ";"), "quant") {
		t.Fatalf("expected quant mismatch warning, got %v", comp.Warnings)
	}
	byName := map[string]ComparisonRow{}
	for _, row := range comp.Rows {
		byName[row.Name] = row
	}
	if got := byName["decode.tokens_per_second"].Verdict; got != VerdictRegress {
		t.Fatalf("decode verdict = %q, want regress", got)
	}
	if got := byName["ttft.16.ttft_ms"].Verdict; got != VerdictImprove {
		t.Fatalf("ttft verdict = %q, want improve", got)
	}
	if got := byName["ttft.128.ttft_ms"].Verdict; got != VerdictPass {
		t.Fatalf("unchanged metric verdict = %q, want pass", got)
	}
	out := FormatComparison(comp)
	if !strings.Contains(out, "warning: fingerprint mismatch") || !strings.Contains(out, "quant") {
		t.Fatalf("comparison output lacks warning:\n%s", out)
	}
	if !strings.Contains(out, "regress") || !strings.Contains(out, "improve") || !strings.Contains(out, "pass") {
		t.Fatalf("comparison output lacks verdict labels:\n%s", out)
	}
}

func TestCompareReportsMissingMetrics(t *testing.T) {
	base := sampleReport()
	cur := sampleReport()
	cur.Dimensions.Disk = DiskResult{}
	cur.Metrics() // ensure no panic
	comp := CompareReports(cur, base)
	var sawMissingInCurrent bool
	for _, row := range comp.Rows {
		if row.Name == "disk.model_mib" {
			if row.Verdict != VerdictNA || !strings.Contains(row.Note, "not in current") {
				t.Fatalf("disk row = %+v", row)
			}
			sawMissingInCurrent = true
		}
	}
	if !sawMissingInCurrent {
		t.Fatal("expected disk.model_mib row marked n/a")
	}
}

func TestFormatTable(t *testing.T) {
	out := FormatTable(sampleReport())
	for _, want := range []string{
		"local performance eval", "qwen2.5-0.5b", "goinfer-cpu", "engine_version=v0.27.0", "Q8_0",
		"cold_start.order_to_ready_ms", "ttft.1024.ttft_ms", "concurrency.4.ttft_degradation_percent",
		"cache_hit.same_prompt.ttft_reduction_percent", "disk.model_mib", "stability.errors",
		"note: host is shared",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("table missing %q:\n%s", want, out)
		}
	}
}

func TestOptionsNormalizeAndLevels(t *testing.T) {
	levels, err := parseLevels("1,2,4")
	if err != nil || len(levels) != 3 {
		t.Fatalf("parseLevels = %v, %v", levels, err)
	}
	if _, err := parseLevels("2,4"); err == nil {
		t.Fatal("levels without 1 should fail")
	}
	if _, err := parseLevels("1,1"); err == nil {
		t.Fatal("duplicate level should fail")
	}
	if _, err := parseLevels("1,9"); err == nil {
		t.Fatal("out-of-range level should fail")
	}
	o := DefaultOptions()
	o.Model = "model.gguf"
	o.Engine = EngineCPU
	if err := o.normalize(); err != nil {
		t.Fatalf("default options normalize: %v", err)
	}
	if o.Threads != 8 || o.Parallel != 4 || o.CacheParallel != 1 || o.PrefixSlots != 2 {
		t.Fatalf("unexpected normalized defaults: %+v", o)
	}
	bad := o
	bad.Parallel = 4
	bad.Context = 4096
	if err := bad.normalize(); err == nil || !strings.Contains(err.Error(), "token-position") {
		t.Fatalf("expected position-budget error, got %v", err)
	}
	bad = o
	bad.Engine = EngineLlama
	bad.Library = ""
	if err := bad.normalize(); err == nil {
		t.Fatal("llama without library should fail")
	}
}

func TestBuildFingerprintRecordsEngineVersion(t *testing.T) {
	cpu := buildFingerprint(infer.ModelInfo{SHA256: strings.Repeat("a", 64), Quantization: "Q8_0"}, infer.Status{}, Options{Engine: EngineCPU, Threads: 8, Context: 2048, Parallel: 4, CacheParallel: 1, PrefixSlots: 2, Reps: 1, LongReps: 1, Concurrency: []int{1}, ConcurrencyRounds: 1, StabilityDuration: time.Second, SwitchColdReps: 1, ColdStartReps: 1}, nil, nil, "2026-01-01T00:00:00Z")
	if cpu.Engine != engineNameCPU || cpu.EngineVersion != engineversion.GoInfer() {
		t.Fatalf("cpu fingerprint engine version = %q (%s), want %q", cpu.EngineVersion, cpu.Engine, engineversion.GoInfer())
	}
	llama := buildFingerprint(infer.ModelInfo{SHA256: strings.Repeat("a", 64), Quantization: "Q4_K_M"}, infer.Status{}, Options{Engine: EngineLlama, Library: "/opt/lib/b13171/linux-amd64-cpu", Threads: 8, Context: 2048, Parallel: 4, CacheParallel: 1, PrefixSlots: 2, Reps: 1, LongReps: 1, Concurrency: []int{1}, ConcurrencyRounds: 1, StabilityDuration: time.Second, SwitchColdReps: 1, ColdStartReps: 1}, nil, nil, "2026-01-01T00:00:00Z")
	if llama.Engine != engineNameLlama || llama.EngineVersion != "b13171" || llama.Config["library_version"] != "b13171" {
		t.Fatalf("llama fingerprint = %+v", llama)
	}
}

func TestHardwareSlugAndOutputPath(t *testing.T) {
	slug := HardwareSlug("Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz", EngineCPU, "v0.27.0", 8)
	if slug != "xeon-e5-2698-v4-goinfer-cpu-v0.27.0-8t" {
		t.Fatalf("slug = %q", slug)
	}
	if got := HardwareSlug("Apple M4", EngineLlama, "b13171", 4); got != "apple-m4-llama-b13171-4t" {
		t.Fatalf("llama slug = %q", got)
	}
	if got := HardwareSlug("Apple M4", EngineLlama, "", 4); got != "apple-m4-llama-unknown-4t" {
		t.Fatalf("unknown version slug = %q", got)
	}
	path := DefaultOutputPath(sampleReport())
	if path != "eval/perf/qwen2.5-0.5b.xeon-e5-2698-v4-goinfer-cpu-v0.27.0-8t.json" {
		t.Fatalf("output path = %q", path)
	}
	llama := sampleReport()
	llama.Fingerprint.Engine = engineNameLlama
	llama.Fingerprint.EngineVersion = "b13171"
	if got := DefaultOutputPath(llama); got != "eval/perf/qwen2.5-0.5b.xeon-e5-2698-v4-llama-b13171-8t.json" {
		t.Fatalf("llama output path = %q", got)
	}
}

func TestSampleReportMetricsTolerances(t *testing.T) {
	metrics := sampleReport().Metrics()
	byName := map[string]Metric{}
	for _, m := range metrics {
		byName[m.Name] = m
	}
	if m := byName["ttft.128.ttft_ms"]; m.Direction != Lower || m.Tolerance != ToleranceLatency {
		t.Fatalf("ttft metric = %+v", m)
	}
	if m := byName["decode.tokens_per_second"]; m.Direction != Higher || m.Tolerance != ToleranceThroughput {
		t.Fatalf("decode metric = %+v", m)
	}
	if m := byName["disk.model_mib"]; m.Direction != Lower || m.Tolerance != ToleranceDisk {
		t.Fatalf("disk metric = %+v", m)
	}
	if m := byName["cache_hit.same_prompt.ttft_reduction_percent"]; m.Direction != Higher {
		t.Fatalf("cache reduction direction = %+v", m)
	}
	if m := byName["concurrency.2.ttft_ms"]; m.Tolerance != ToleranceConcurrency {
		t.Fatalf("concurrency tolerance = %+v", m)
	}
}

func TestMissingSectionsEmitNoScalarMetrics(t *testing.T) {
	empty := Report{Schema: Schema}
	if metrics := empty.Metrics(); len(metrics) != 0 {
		t.Fatalf("empty report metrics = %+v, want none", metrics)
	}
	noStability := sampleReport()
	noStability.Dimensions.Stability = StabilityResult{}
	noCache := sampleReport()
	noCache.Dimensions.CacheHit = CacheHitResult{}
	base := sampleReport()
	for _, cur := range []Report{noStability, noCache} {
		comp := CompareReports(cur, base)
		for _, row := range comp.Rows {
			if row.Current.N == 0 && row.Verdict == VerdictPass {
				t.Fatalf("missing metric %s was reported as pass instead of n/a: %+v", row.Name, row)
			}
		}
	}
	for _, m := range noCache.Metrics() {
		if strings.HasPrefix(m.Name, "cache_hit.") {
			t.Fatalf("cache metric emitted without cache section: %+v", m)
		}
	}
	for _, m := range noStability.Metrics() {
		if strings.HasPrefix(m.Name, "stability.") {
			t.Fatalf("stability metric emitted without stability section: %+v", m)
		}
	}
}

func TestOutputPathNeverOverwritesCompareBaseline(t *testing.T) {
	r := sampleReport()
	auto := DefaultOutputPath(r)
	got, err := chooseOutputPath("", auto, "", r)
	if err != nil {
		t.Fatal(err)
	}
	if got == auto || !strings.HasPrefix(got, ".local/eval-perf/") {
		t.Fatalf("colliding auto path should redirect to .local/eval-perf, got %q", got)
	}
	if _, err := chooseOutputPath(auto, auto, "", r); err == nil || !strings.Contains(err.Error(), "refusing to overwrite") {
		t.Fatalf("explicit collision must be refused, got %v", err)
	}
	other := ".local/other.json"
	if got, err := chooseOutputPath(other, auto, "", r); err != nil || got != other {
		t.Fatalf("non-colliding explicit path = %q, %v", got, err)
	}
}

func TestNormalizeConcurrencyAndRepsValidation(t *testing.T) {
	o := DefaultOptions()
	o.Model = "model.gguf"
	o.Engine = EngineCPU
	o.Concurrency = []int{2, 1, 4}
	if err := o.normalize(); err != nil {
		t.Fatal(err)
	}
	if len(o.Concurrency) != 3 || o.Concurrency[0] != 1 || o.Concurrency[1] != 2 || o.Concurrency[2] != 4 {
		t.Fatalf("concurrency not sorted: %v", o.Concurrency)
	}
	bad := o
	bad.Concurrency = []int{2, 4}
	if err := bad.normalize(); err == nil {
		t.Fatal("levels without 1 should be rejected")
	}
	bad = o
	bad.Concurrency = []int{1, 1}
	if err := bad.normalize(); err == nil {
		t.Fatal("duplicate levels should be rejected")
	}
	bad = o
	bad.SwitchColdReps = -1
	if err := bad.normalize(); err == nil {
		t.Fatal("negative switch cold reps should be rejected")
	}
	bad = o
	bad.ColdStartReps = -2
	if err := bad.normalize(); err == nil {
		t.Fatal("negative cold start reps should be rejected")
	}
}

func TestOptionsNormalizeBoundsDecodeTokensAgainstContext(t *testing.T) {
	o := DefaultOptions()
	o.Model = "model.gguf"
	o.Engine = EngineCPU
	o.Context = 2048
	o.DecodeTokens = 2048
	if err := o.normalize(); err == nil || !strings.Contains(err.Error(), "decode tokens") || !strings.Contains(err.Error(), "2048") {
		t.Fatalf("decode tokens exceeding context: %v", err)
	}
	o.DecodeTokens = 2048 - 16 - 64
	if err := o.normalize(); err != nil {
		t.Fatalf("decode tokens fitting the context budget rejected: %v", err)
	}
	o.DecodeTokens++
	if err := o.normalize(); err == nil || !strings.Contains(err.Error(), "decode tokens") {
		t.Fatalf("decode tokens one over the context budget accepted: %v", err)
	}
	// Extreme values must not wrap the budget comparison.
	o = DefaultOptions()
	o.Model = "model.gguf"
	o.Engine = EngineCPU
	o.DecodeTokens = int(^uint(0) >> 1)
	if err := o.normalize(); err == nil || !strings.Contains(err.Error(), "decode tokens") {
		t.Fatalf("max-int decode tokens accepted: %v", err)
	}
	o = DefaultOptions()
	o.Model = "model.gguf"
	o.Engine = EngineCPU
	o.TTFTMaxTokens = int(^uint(0) >> 1)
	if err := o.normalize(); err == nil || !strings.Contains(err.Error(), "too small") {
		t.Fatalf("max-int ttft tokens accepted: %v", err)
	}
}

func TestComputeDegradationUsesConcurrencyOne(t *testing.T) {
	levels := []ConcurrencyLevel{
		{Concurrency: 4, TTFTMS: stat(1300), TotalMS: stat(2100)},
		{Concurrency: 1, TTFTMS: stat(400), TotalMS: stat(700)},
		{Concurrency: 2, TTFTMS: stat(600), TotalMS: stat(1100)},
	}
	computeDegradation(levels)
	if levels[1].TTFTDegradationPercent != 0 || levels[1].TotalDegradationPercent != 0 {
		t.Fatalf("concurrency 1 degradation = %+v", levels[1])
	}
	if math.Abs(levels[2].TTFTDegradationPercent-50) > 1e-9 {
		t.Fatalf("concurrency 2 TTFT degradation = %v, want 50", levels[2].TTFTDegradationPercent)
	}
	if math.Abs(levels[0].TTFTDegradationPercent-225) > 1e-9 {
		t.Fatalf("concurrency 4 TTFT degradation = %v, want 225", levels[0].TTFTDegradationPercent)
	}
}

func TestReportDateParses(t *testing.T) {
	if _, err := time.Parse(time.RFC3339, sampleReport().GeneratedAt); err != nil {
		t.Fatal(err)
	}
}

func TestSampleReportGolden(t *testing.T) {
	data, err := MarshalReport(sampleReport())
	if err != nil {
		t.Fatal(err)
	}
	goldenPath := filepath.Join("testdata", "golden", "sample-report.json")
	if os.Getenv("UPDATE_GOLDEN") == "1" {
		if err := os.MkdirAll(filepath.Dir(goldenPath), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(goldenPath, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if string(data) != string(want) {
		t.Fatalf("golden mismatch:\ngot:\n%s\nwant:\n%s", data, want)
	}
	if _, err := ParseReport(data); err != nil {
		t.Fatalf("golden report rejected: %v", err)
	}
}
