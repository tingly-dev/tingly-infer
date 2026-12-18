// Package evalperf measures the local-inference performance dimensions that
// matter for small, on-device deployments: cold start, short-prompt TTFT,
// decode speed, resident memory, model switching, low-concurrency response
// degradation, prefix-cache reuse, disk footprint and short-run stability.
//
// It reuses the timing and statistics helpers from internal/bench, keeps the
// measurements in their own package so the quality evaluation track under
// internal/eval stays independent, and writes one self-describing JSON report
// per model and hardware configuration under eval/perf/.
package evalperf

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/bench"
)

// Schema identifies the local performance report format.
const Schema = "tingly-infer/eval-perf-v1"

// Direction says whether a smaller or a larger metric is better.
type Direction string

const (
	Lower  Direction = "lower"
	Higher Direction = "higher"
)

// Comparison verdicts.
const (
	VerdictPass    = "pass"
	VerdictImprove = "improve"
	VerdictRegress = "regress"
	VerdictNA      = "n/a"
)

// Default per-metric tolerances, in percent change of the median against the
// baseline. They are documented in .design/benchmarks.md: timing tolerances are
// wider than throughput and memory because the evaluation host is shared and
// short runs vary with other load; disk footprint is nearly deterministic.
const (
	ToleranceLatency     = 15.0
	ToleranceConcurrency = 20.0
	ToleranceThroughput  = 10.0
	ToleranceMemory      = 10.0
	ToleranceDisk        = 5.0
	ToleranceZero        = 0.0
)

// Report is the committed baseline document: a fingerprint plus every raw
// measurement, its repetitions and median/min/max spread.
type Report struct {
	Schema      string      `json:"schema"`
	GeneratedAt string      `json:"generated_at"`
	Fingerprint Fingerprint `json:"fingerprint"`
	Model       ModelInfo   `json:"model"`
	Dimensions  Dimensions  `json:"dimensions"`
	Notes       []string    `json:"notes,omitempty"`
}

// Fingerprint identifies the measurement configuration. Its top-level fields
// mirror the quality evaluation baseline so both tracks can be filtered and
// diffed the same way. Date and load average are recorded for provenance but
// ignored when checking whether two runs are comparable.
type Fingerprint struct {
	ModelSHA256     string         `json:"model_sha256"`
	ProjectorSHA256 string         `json:"projector_sha256,omitempty"`
	AdapterSHA256   string         `json:"adapter_sha256,omitempty"`
	Quant           string         `json:"quant"`
	Engine          string         `json:"engine"`
	EngineVersion   string         `json:"engine_version"`
	RuntimeVersion  string         `json:"runtime_version"`
	Config          map[string]any `json:"config"`
	Hardware        Hardware       `json:"hardware"`
	OS              string         `json:"os"`
	Date            string         `json:"date"`
}

// Hardware records the host. Load average is sampled before and after the run
// because a shared host's other work swings it; the values are provenance, not
// comparability keys.
type Hardware struct {
	CPUModel     string    `json:"cpu_model"`
	Cores        int       `json:"cores"`
	RAMBytes     uint64    `json:"ram_bytes"`
	GPU          string    `json:"gpu"`
	LoadAvgStart []float64 `json:"loadavg_start,omitempty"`
	LoadAvgEnd   []float64 `json:"loadavg_end,omitempty"`
	SharedHost   bool      `json:"shared_host"`
}

// ModelInfo is the human-readable model description; the digest and
// quantization are repeated in the fingerprint.
type ModelInfo struct {
	Name         string  `json:"name"`
	ID           string  `json:"id"`
	Architecture string  `json:"architecture"`
	SHA256       string  `json:"sha256"`
	Quantization string  `json:"quantization"`
	FileBytes    int64   `json:"file_bytes"`
	FileMiB      float64 `json:"file_mib"`
}

// RequestSample is one recorded generation. Timing fields follow the observer
// sample used by internal/bench.
type RequestSample struct {
	TTFTMS       float64 `json:"ttft_ms"`
	TotalMS      float64 `json:"total_ms"`
	PromptTokens int     `json:"prompt_tokens"`
	OutputTokens int     `json:"output_tokens"`
	CachedTokens int     `json:"cached_tokens"`
	DecodeTPS    float64 `json:"decode_tokens_per_second"`
	PrefillTPS   float64 `json:"prefill_tokens_per_second,omitempty"`
	Round        int     `json:"round,omitempty"`
}

// Dimensions groups every measured dimension.
type Dimensions struct {
	ColdStart   ColdStart         `json:"cold_start"`
	TTFT        []TTFTResult      `json:"ttft"`
	Decode      DecodeResult      `json:"decode"`
	Memory      MemoryResult      `json:"memory"`
	ModelSwitch SwitchResult      `json:"model_switch"`
	Concurrency ConcurrencyResult `json:"concurrency"`
	CacheHit    CacheHitResult    `json:"cache_hit"`
	Disk        DiskResult        `json:"disk"`
	Stability   StabilityResult   `json:"stability"`
}

// ColdStart measures order-to-ready from a fresh process: spawn, Go runtime
// startup, model fingerprinting and engine load. Reps come from the parent
// process clock; OpenMS is the child's time inside Open.
type ColdStart struct {
	Reps           []float64  `json:"order_to_ready_ms_reps"`
	OrderToReadyMS bench.Stat `json:"order_to_ready_ms"`
	OpenReps       []float64  `json:"load_ms_reps"`
	OpenMS         bench.Stat `json:"load_ms"`
}

// TTFTResult aggregates TTFT repetitions for one prompt size.
type TTFTResult struct {
	TargetTokens int             `json:"target_tokens"`
	PromptTokens int             `json:"prompt_tokens"`
	PromptSHA256 string          `json:"prompt_sha256"`
	MaxTokens    int             `json:"max_tokens"`
	Reps         []RequestSample `json:"reps"`
	TTFTMS       bench.Stat      `json:"ttft_ms"`
	PrefillTPS   bench.Stat      `json:"prefill_tokens_per_second"`
	DecodeTPS    bench.Stat      `json:"decode_tokens_per_second"`
	TotalMS      bench.Stat      `json:"total_ms"`
}

// DecodeResult measures steady-state greedy decode throughput on a short
// prompt that leaves almost all of the request in the decode loop.
type DecodeResult struct {
	PromptTokens int             `json:"prompt_tokens"`
	MaxTokens    int             `json:"max_tokens"`
	Reps         []RequestSample `json:"reps"`
	TTFTMS       bench.Stat      `json:"ttft_ms"`
	DecodeTPS    bench.Stat      `json:"decode_tokens_per_second"`
	TotalMS      bench.Stat      `json:"total_ms"`
}

// MemoryResult records sampled RSS, the process high-water mark (VmHWM, which
// includes native engine allocations) and any engine-reported memory figures
// exposed by the runtime status.
type MemoryResult struct {
	RSSSamplesMiB      []float64  `json:"rss_samples_mib,omitempty"`
	RSSMiB             bench.Stat `json:"rss_mib"`
	PeakRSSMiB         float64    `json:"peak_rss_mib"`
	EngineKVCacheBytes uint64     `json:"engine_kv_cache_bytes,omitempty"`
	EnginePlacementMiB float64    `json:"engine_placement_mib,omitempty"`
	EngineMemorySource string     `json:"engine_memory_source,omitempty"`
	Context            int        `json:"context"`
	Parallel           int        `json:"parallel"`
	CacheParallel      int        `json:"cache_parallel"`
	PrefixSlots        int        `json:"prefix_slots"`
}

// SwitchSample is one cold model switch: close/unloaded state, open the model,
// then send the first request and time the first token.
type SwitchSample struct {
	OpenMS         float64 `json:"open_ms"`
	FirstTokenMS   float64 `json:"first_token_ms"`
	ToFirstTokenMS float64 `json:"to_first_token_ms"`
}

// SwitchResult compares switching to a model that is not loaded (cold) with
// serving the first token from an already-resident model.
type SwitchResult struct {
	RequestMaxTokens     int            `json:"request_max_tokens"`
	ColdReps             []SwitchSample `json:"cold_reps"`
	ColdOpenMS           bench.Stat     `json:"cold_open_ms"`
	ColdToFirstTokenMS   bench.Stat     `json:"cold_to_first_token_ms"`
	ResidentTTFTReps     []float64      `json:"resident_first_token_ms_reps"`
	ResidentFirstTokenMS bench.Stat     `json:"resident_first_token_ms"`
}

// ConcurrencyLevel is one concurrency point. Reps holds every request across
// all rounds (Round is set); degradation is relative to concurrency 1.
type ConcurrencyLevel struct {
	Concurrency             int             `json:"concurrency"`
	Reps                    []RequestSample `json:"reps"`
	RoundWallMS             []float64       `json:"round_wall_ms"`
	TTFTMS                  bench.Stat      `json:"ttft_ms"`
	TotalMS                 bench.Stat      `json:"total_ms"`
	DecodeTPS               bench.Stat      `json:"decode_tokens_per_second"`
	AggregateOutputTPS      float64         `json:"aggregate_output_tokens_per_second"`
	TTFTDegradationPercent  float64         `json:"ttft_degradation_percent"`
	TotalDegradationPercent float64         `json:"total_degradation_percent"`
}

// ConcurrencyResult records response degradation at concurrency 1, 2 and 4.
type ConcurrencyResult struct {
	PromptTokens int                `json:"prompt_tokens"`
	MaxTokens    int                `json:"max_tokens"`
	Rounds       int                `json:"rounds"`
	Levels       []ConcurrencyLevel `json:"levels"`
}

// CacheCase holds the cold (cache cleared) and warm (prefix reused) requests
// for one reuse pattern.
type CacheCase struct {
	PromptTokens         int             `json:"prompt_tokens"`
	MaxTokens            int             `json:"max_tokens"`
	ColdReps             []RequestSample `json:"cold_reps"`
	WarmReps             []RequestSample `json:"warm_reps"`
	ColdTTFTMS           bench.Stat      `json:"cold_ttft_ms"`
	WarmTTFTMS           bench.Stat      `json:"warm_ttft_ms"`
	WarmCachedTokens     int             `json:"warm_cached_tokens"`
	TTFTReductionPercent float64         `json:"ttft_reduction_percent"`
}

// CacheHitResult measures prefix-cache benefit for an identical prompt and
// for a shared system prompt with a different short user message.
type CacheHitResult struct {
	SamePrompt   CacheCase `json:"same_prompt"`
	SystemPrompt CacheCase `json:"system_prompt"`
}

// DiskResult is the model's disk footprint.
type DiskResult struct {
	ModelBytes int64   `json:"model_bytes"`
	ModelMiB   float64 `json:"model_mib"`
	Files      int     `json:"files"`
}

// StabilityResult is a short steady run: repeated small requests with RSS
// samples and timing spread.
type StabilityResult struct {
	DurationMS   float64         `json:"duration_ms"`
	Iterations   int             `json:"iterations"`
	PromptTokens int             `json:"prompt_tokens"`
	MaxTokens    int             `json:"max_tokens"`
	Errors       int             `json:"errors"`
	Reps         []RequestSample `json:"reps"`
	TTFTMS       bench.Stat      `json:"ttft_ms"`
	TotalMS      bench.Stat      `json:"total_ms"`
	DecodeTPS    bench.Stat      `json:"decode_tokens_per_second"`
	RSSStartMiB  float64         `json:"rss_start_mib"`
	RSSEndMiB    float64         `json:"rss_end_mib"`
	RSSGrowthMiB float64         `json:"rss_growth_mib"`
	PeakRSSMiB   float64         `json:"peak_rss_mib"`
}

// Metric is one comparable scalar summary of a report. Value carries the
// median and observed range from the repetitions.
type Metric struct {
	Name      string
	Unit      string
	Direction Direction
	Tolerance float64
	Value     bench.Stat
}

// Metrics flattens the report into the ordered metrics shown in the table and
// compared against a baseline. Optional engine-reported memory metrics appear
// only when the engine supplied them.
func (r Report) Metrics() []Metric {
	var out []Metric
	add := func(name, unit string, dir Direction, tol float64, st bench.Stat) {
		if st.N == 0 {
			return
		}
		out = append(out, Metric{Name: name, Unit: unit, Direction: dir, Tolerance: tol, Value: st})
	}
	scalar := func(v float64) bench.Stat { return bench.Stat{Median: v, Min: v, Max: v, N: 1} }

	d := r.Dimensions
	add("cold_start.order_to_ready_ms", "ms", Lower, ToleranceLatency, d.ColdStart.OrderToReadyMS)
	add("cold_start.load_ms", "ms", Lower, ToleranceLatency, d.ColdStart.OpenMS)

	add("model_switch.cold_to_first_token_ms", "ms", Lower, ToleranceLatency, d.ModelSwitch.ColdToFirstTokenMS)
	add("model_switch.cold_open_ms", "ms", Lower, ToleranceLatency, d.ModelSwitch.ColdOpenMS)
	add("model_switch.resident_first_token_ms", "ms", Lower, ToleranceLatency, d.ModelSwitch.ResidentFirstTokenMS)

	for _, t := range d.TTFT {
		add(fmt.Sprintf("ttft.%d.ttft_ms", t.TargetTokens), "ms", Lower, ToleranceLatency, t.TTFTMS)
	}
	add("decode.tokens_per_second", "tok/s", Higher, ToleranceThroughput, d.Decode.DecodeTPS)

	add("memory.rss_mib", "MiB", Lower, ToleranceMemory, d.Memory.RSSMiB)
	if d.Memory.PeakRSSMiB > 0 {
		add("memory.peak_rss_mib", "MiB", Lower, ToleranceMemory, scalar(d.Memory.PeakRSSMiB))
	}
	if d.Memory.EngineKVCacheBytes > 0 {
		add("memory.engine_kv_cache_mib", "MiB", Lower, ToleranceMemory, scalar(float64(d.Memory.EngineKVCacheBytes)/(1<<20)))
	}
	if d.Memory.EnginePlacementMiB > 0 {
		add("memory.engine_placement_mib", "MiB", Lower, ToleranceMemory, scalar(d.Memory.EnginePlacementMiB))
	}

	for _, l := range d.Concurrency.Levels {
		tol := ToleranceLatency
		if l.Concurrency > 1 {
			tol = ToleranceConcurrency
		}
		add(fmt.Sprintf("concurrency.%d.ttft_ms", l.Concurrency), "ms", Lower, tol, l.TTFTMS)
		add(fmt.Sprintf("concurrency.%d.total_ms", l.Concurrency), "ms", Lower, tol, l.TotalMS)
		if l.Concurrency > 1 && l.TTFTMS.N > 0 {
			add(fmt.Sprintf("concurrency.%d.ttft_degradation_percent", l.Concurrency), "%", Lower, ToleranceConcurrency, scalar(l.TTFTDegradationPercent))
		}
		if l.Concurrency > 1 && l.TotalMS.N > 0 {
			add(fmt.Sprintf("concurrency.%d.total_degradation_percent", l.Concurrency), "%", Lower, ToleranceConcurrency, scalar(l.TotalDegradationPercent))
		}
	}

	addCacheCase := func(prefix string, c CacheCase) {
		add(prefix+".cold_ttft_ms", "ms", Lower, ToleranceLatency, c.ColdTTFTMS)
		add(prefix+".warm_ttft_ms", "ms", Lower, ToleranceLatency, c.WarmTTFTMS)
		if c.ColdTTFTMS.N > 0 && c.WarmTTFTMS.N > 0 {
			add(prefix+".ttft_reduction_percent", "%", Higher, ToleranceLatency, scalar(c.TTFTReductionPercent))
		}
	}
	addCacheCase("cache_hit.same_prompt", d.CacheHit.SamePrompt)
	addCacheCase("cache_hit.system_prompt", d.CacheHit.SystemPrompt)

	if d.Disk.ModelBytes > 0 {
		add("disk.model_mib", "MiB", Lower, ToleranceDisk, scalar(d.Disk.ModelMiB))
	}

	add("stability.ttft_ms", "ms", Lower, ToleranceLatency, d.Stability.TTFTMS)
	add("stability.decode_tokens_per_second", "tok/s", Higher, ToleranceThroughput, d.Stability.DecodeTPS)
	if d.Stability.Iterations > 0 || d.Stability.DurationMS > 0 {
		add("stability.rss_growth_mib", "MiB", Lower, ToleranceMemory, scalar(d.Stability.RSSGrowthMiB))
		add("stability.errors", "count", Lower, ToleranceZero, scalar(float64(d.Stability.Errors)))
	}
	return out
}

// ComparisonRow is one baseline/current delta with its verdict.
type ComparisonRow struct {
	Name          string
	Unit          string
	Direction     Direction
	Tolerance     float64
	Baseline      bench.Stat
	Current       bench.Stat
	ChangePercent float64
	ChangeValid   bool
	Verdict       string
	Note          string
}

// Comparison is the result of comparing a current report to a baseline. A
// fingerprint mismatch is reported in Warnings but comparison still proceeds.
type Comparison struct {
	Warnings []string
	Rows     []ComparisonRow
}

// CompareReports compares current against baseline metric by metric. Warnings
// list fingerprint differences; a mismatching fingerprint never blocks the
// comparison.
func CompareReports(current, baseline Report) Comparison {
	out := Comparison{Warnings: current.Fingerprint.Mismatches(baseline.Fingerprint)}
	baseByName := map[string]Metric{}
	for _, m := range baseline.Metrics() {
		baseByName[m.Name] = m
	}
	curMetrics := current.Metrics()
	seen := map[string]bool{}
	for _, cur := range curMetrics {
		seen[cur.Name] = true
		row := ComparisonRow{
			Name: cur.Name, Unit: cur.Unit, Direction: cur.Direction, Tolerance: cur.Tolerance,
			Current: cur.Value,
		}
		base, ok := baseByName[cur.Name]
		if !ok {
			row.Verdict = VerdictNA
			row.Note = "not in baseline"
			out.Rows = append(out.Rows, row)
			continue
		}
		row.Baseline = base.Value
		row.ChangePercent, row.ChangeValid = PercentChange(base.Value.Median, cur.Value.Median)
		row.Verdict = Verdict(base.Value.Median, cur.Value.Median, cur.Direction, cur.Tolerance)
		out.Rows = append(out.Rows, row)
	}
	for _, base := range baseline.Metrics() {
		if seen[base.Name] {
			continue
		}
		out.Rows = append(out.Rows, ComparisonRow{
			Name: base.Name, Unit: base.Unit, Direction: base.Direction, Tolerance: base.Tolerance,
			Baseline: base.Value, Verdict: VerdictNA, Note: "not in current run",
		})
	}
	return out
}

// Verdict classifies current against baseline for one metric.
//
// With a non-zero baseline, a relative change within tolerancePercent of the
// baseline passes; a larger change is improve or regress according to dir.
//
// A zero baseline has no scale for a percentage tolerance, so tolerancePercent
// is ignored there: zero against zero passes, and a non-zero current is judged
// only by its signed direction along dir. For a lower-is-better metric a
// negative current against a zero baseline is an improvement (e.g. RSS drift
// shrinking), while a positive current is a regression; for a higher-is-better
// metric the reverse holds.
func Verdict(baseline, current float64, dir Direction, tolerancePercent float64) string {
	if math.IsNaN(baseline) || math.IsNaN(current) {
		return VerdictNA
	}
	if baseline == 0 {
		if current == 0 {
			return VerdictPass
		}
		if dir == Higher {
			if current > 0 {
				return VerdictImprove
			}
			return VerdictRegress
		}
		if current < 0 {
			return VerdictImprove
		}
		return VerdictRegress
	}
	change := (current - baseline) / math.Abs(baseline) * 100
	if math.Abs(change) <= tolerancePercent+1e-9 {
		return VerdictPass
	}
	if dir == Higher {
		if change > 0 {
			return VerdictImprove
		}
		return VerdictRegress
	}
	if change < 0 {
		return VerdictImprove
	}
	return VerdictRegress
}

// PercentChange returns the relative change of current against baseline and
// whether baseline allowed a finite relative change.
func PercentChange(baseline, current float64) (float64, bool) {
	if baseline == 0 {
		return 0, false
	}
	return (current - baseline) / math.Abs(baseline) * 100, true
}

// DegradationPercent is the relative increase of degraded against baseline.
// It returns 0 when baseline is not positive.
func DegradationPercent(baseline, degraded float64) float64 {
	if baseline <= 0 {
		return 0
	}
	return (degraded - baseline) / baseline * 100
}

// ReductionPercent is the relative decrease from cold to warm. It returns 0
// when cold is not positive.
func ReductionPercent(cold, warm float64) float64 {
	if cold <= 0 {
		return 0
	}
	return (cold - warm) / cold * 100
}

// Mismatches lists fingerprint differences that make two runs less comparable.
// Date, load average and the shared-host note are provenance and are ignored.
func (f Fingerprint) Mismatches(o Fingerprint) []string {
	var out []string
	cmp := func(name, a, b string) {
		if a != b {
			out = append(out, fmt.Sprintf("%s: %q != %q", name, a, b))
		}
	}
	cmp("model_sha256", f.ModelSHA256, o.ModelSHA256)
	cmp("quant", f.Quant, o.Quant)
	cmp("engine", f.Engine, o.Engine)
	cmp("engine_version", f.EngineVersion, o.EngineVersion)
	cmp("runtime_version", f.RuntimeVersion, o.RuntimeVersion)
	cmp("os", f.OS, o.OS)
	if f.ProjectorSHA256 != o.ProjectorSHA256 {
		out = append(out, fmt.Sprintf("projector_sha256: %q != %q", f.ProjectorSHA256, o.ProjectorSHA256))
	}
	if f.AdapterSHA256 != o.AdapterSHA256 {
		out = append(out, fmt.Sprintf("adapter_sha256: %q != %q", f.AdapterSHA256, o.AdapterSHA256))
	}
	if f.Hardware.CPUModel != o.Hardware.CPUModel {
		out = append(out, fmt.Sprintf("hardware.cpu_model: %q != %q", f.Hardware.CPUModel, o.Hardware.CPUModel))
	}
	if f.Hardware.Cores != o.Hardware.Cores {
		out = append(out, fmt.Sprintf("hardware.cores: %d != %d", f.Hardware.Cores, o.Hardware.Cores))
	}
	if f.Hardware.RAMBytes != o.Hardware.RAMBytes {
		out = append(out, fmt.Sprintf("hardware.ram_bytes: %d != %d", f.Hardware.RAMBytes, o.Hardware.RAMBytes))
	}
	if f.Hardware.GPU != o.Hardware.GPU {
		out = append(out, fmt.Sprintf("hardware.gpu: %q != %q", f.Hardware.GPU, o.Hardware.GPU))
	}
	out = append(out, configMismatches(f.Config, o.Config)...)
	return out
}

func configMismatches(a, b map[string]any) []string {
	keys := map[string]bool{}
	for k := range a {
		keys[k] = true
	}
	for k := range b {
		keys[k] = true
	}
	names := make([]string, 0, len(keys))
	for k := range keys {
		names = append(names, k)
	}
	sort.Strings(names)
	var out []string
	for _, k := range names {
		av, aok := a[k]
		bv, bok := b[k]
		if aok == bok && canonical(av) == canonical(bv) {
			continue
		}
		if !aok {
			out = append(out, fmt.Sprintf("config.%s: <absent> != %s", k, canonical(bv)))
		} else if !bok {
			out = append(out, fmt.Sprintf("config.%s: %s != <absent>", k, canonical(av)))
		} else {
			out = append(out, fmt.Sprintf("config.%s: %s != %s", k, canonical(av), canonical(bv)))
		}
	}
	return out
}

func canonical(v any) string {
	data, err := json.Marshal(v)
	if err != nil {
		return fmt.Sprint(v)
	}
	return string(data)
}

// MarshalReport returns the indented JSON document with a trailing newline.
func MarshalReport(r Report) ([]byte, error) {
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

// ParseReport decodes and validates a baseline report.
func ParseReport(data []byte) (Report, error) {
	var r Report
	if err := json.Unmarshal(data, &r); err != nil {
		return Report{}, fmt.Errorf("parse performance report: %w", err)
	}
	if r.Schema != Schema {
		return Report{}, fmt.Errorf("unsupported performance report schema %q (want %q)", r.Schema, Schema)
	}
	if err := r.Fingerprint.Validate(); err != nil {
		return Report{}, err
	}
	return r, nil
}

// ReadReport reads and parses one report file.
func ReadReport(path string) (Report, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Report{}, err
	}
	return ParseReport(data)
}

// WriteReport writes the report JSON, creating parent directories.
func WriteReport(path string, r Report) error {
	data, err := MarshalReport(r)
	if err != nil {
		return err
	}
	return writeFile(path, data)
}

// Validate checks the required fingerprint fields.
func (f Fingerprint) Validate() error {
	var missing []string
	if len(f.ModelSHA256) != 64 {
		missing = append(missing, "model_sha256")
	}
	if f.Quant == "" {
		missing = append(missing, "quant")
	}
	if f.Engine == "" {
		missing = append(missing, "engine")
	}
	if f.RuntimeVersion == "" {
		missing = append(missing, "runtime_version")
	}
	if f.Config == nil {
		missing = append(missing, "config")
	}
	if f.Hardware.CPUModel == "" && f.Hardware.Cores == 0 {
		missing = append(missing, "hardware")
	}
	if f.OS == "" {
		missing = append(missing, "os")
	}
	if f.Date == "" {
		missing = append(missing, "date")
	}
	if len(missing) > 0 {
		return fmt.Errorf("performance report fingerprint is missing %s", strings.Join(missing, ", "))
	}
	return nil
}

func writeFile(path string, data []byte) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return os.WriteFile(path, data, 0o644)
}

// tail returns the last max bytes of s, used for child error messages.
func tail(s string, max int) string {
	s = strings.TrimSpace(s)
	if len(s) <= max {
		return s
	}
	return "..." + s[len(s)-max:]
}
