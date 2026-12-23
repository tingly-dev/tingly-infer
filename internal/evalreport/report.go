// Package evalreport builds read-only comparison tables from committed
// quality evaluation baselines (tingly-infer/eval-baseline-v1) and local
// performance reports (tingly-infer/eval-perf-v1). It never writes or modifies
// the baseline files; input order is normalized by label, suite and model so
// Markdown, CSV and JSON output are deterministic.
package evalreport

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/asrbench"
	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/internal/benchmlx"
	"github.com/tingly-dev/tingly-infer/internal/eval"
	"github.com/tingly-dev/tingly-infer/internal/evalperf"
	"github.com/tingly-dev/tingly-infer/internal/tokenizerbench"
	"github.com/tingly-dev/tingly-infer/limitread"
)

const (
	// ReportSchema identifies the combined JSON comparison document.
	ReportSchema = artifact.EvalComparisonSchema

	FormatTable    = "table"
	FormatMarkdown = "md"
	FormatCSV      = "csv"
	FormatJSON     = "json"
)

// DefaultPatterns are the committed baseline locations used when --files is
// omitted.
var DefaultPatterns = []string{
	filepath.Join("eval", "baselines", "*.json"),
	filepath.Join("eval", "perf", "*.json"),
}

// LabeledFile is one resolved baseline file and its display label.
type LabeledFile struct {
	Label string
	Path  string
}

// QualityBaseline is one loaded quality evaluation baseline.
type QualityBaseline struct {
	Label    string
	Column   string
	File     string
	Baseline eval.Baseline
}

// PerfBaseline is one loaded performance report.
type PerfBaseline struct {
	Label  string
	Column string
	File   string
	Report evalperf.Report
}

// BenchBaseline is one loaded MLX benchmark report (including legacy
// pre-unification bench-mlx JSON converted on read).
type BenchBaseline struct {
	Label  string
	Column string
	File   string
	Report benchmlx.Report
}

// TokenizerBaseline is one loaded tokenizer benchmark report
// (tingly-infer/tokenizer-bench-v1).
type TokenizerBaseline struct {
	Label  string
	Column string
	File   string
	Report tokenizerbench.Report
}

// ASRBaseline is one loaded Whisper transcription benchmark report
// (tingly-infer/asr-bench-v1).
type ASRBaseline struct {
	Label  string
	Column string
	File   string
	Report asrbench.Report
}

// Collection is the set of loaded baselines split by kind.
type Collection struct {
	Quality   []QualityBaseline
	Perf      []PerfBaseline
	Bench     []BenchBaseline
	Tokenizer []TokenizerBaseline
	ASR       []ASRBaseline
}

// RenderOptions selects the output format and quality case-matrix mode.
type RenderOptions struct {
	Format string
	Cases  bool
}

// Expand resolves baseline paths or globs. Literal paths must exist. When
// requireEach is true every pattern must match at least one file; when false
// unmatched patterns (used for the default locations) are skipped. Duplicates
// are removed while preserving discovery order.
func Expand(patterns []string, requireEach bool) ([]string, error) {
	seen := map[string]bool{}
	var out []string
	for _, raw := range patterns {
		p := strings.TrimSpace(raw)
		if p == "" {
			continue
		}
		var matches []string
		if strings.ContainsAny(p, "*?[") {
			m, err := filepath.Glob(p)
			if err != nil {
				return nil, fmt.Errorf("invalid file pattern %q: %v", p, err)
			}
			matches = m
		} else {
			matches = []string{p}
		}
		if len(matches) == 0 {
			if requireEach {
				return nil, fmt.Errorf("--files pattern %q matched no files", p)
			}
			continue
		}
		for _, m := range matches {
			info, err := os.Stat(m)
			if err != nil {
				if requireEach {
					return nil, fmt.Errorf("baseline file %s: %v", m, err)
				}
				continue
			}
			if info.IsDir() {
				return nil, fmt.Errorf("baseline path %s is a directory, want a JSON file", m)
			}
			key := filepath.Clean(m)
			if abs, err := filepath.Abs(m); err == nil {
				key = filepath.Clean(abs)
			}
			if seen[key] {
				continue
			}
			seen[key] = true
			out = append(out, m)
		}
	}
	return out, nil
}

// AssignLabels pairs resolved files with display labels. Label specs are
// either "NAME=FILE_OR_GLOB" (explicit mapping to selected files) or plain
// "NAME" values assigned positionally to unlabelled files in input order.
// Files without a label use their filename stem.
func AssignLabels(files, specs []string) ([]LabeledFile, error) {
	absOf := func(p string) string {
		if a, err := filepath.Abs(p); err == nil {
			return filepath.Clean(a)
		}
		return filepath.Clean(p)
	}
	selected := map[string]int{}
	for i, f := range files {
		selected[absOf(f)] = i
	}
	assigned := make([]string, len(files))
	var plain []string
	for _, spec := range specs {
		s := strings.TrimSpace(spec)
		if s == "" {
			continue
		}
		if strings.Contains(s, "=") {
			parts := strings.SplitN(s, "=", 2)
			name := strings.TrimSpace(parts[0])
			pattern := strings.TrimSpace(parts[1])
			if name == "" || pattern == "" {
				return nil, fmt.Errorf("--label %q must be NAME=PATH_OR_GLOB with both parts non-empty", s)
			}
			matches, err := Expand([]string{pattern}, true)
			if err != nil {
				return nil, fmt.Errorf("--label %s: %v", s, err)
			}
			hit := false
			for _, m := range matches {
				idx, ok := selected[absOf(m)]
				if !ok {
					continue
				}
				assigned[idx] = name
				hit = true
			}
			if !hit {
				return nil, fmt.Errorf("--label %s: pattern %q does not match any selected --files entry", s, pattern)
			}
			continue
		}
		plain = append(plain, s)
	}
	next := 0
	for i := range assigned {
		if assigned[i] != "" {
			continue
		}
		if next < len(plain) {
			assigned[i] = plain[next]
			next++
		}
	}
	if next < len(plain) {
		return nil, fmt.Errorf("--label: got %d positional labels for %d unlabelled file(s)", len(plain), next)
	}
	out := make([]LabeledFile, len(files))
	for i, f := range files {
		label := assigned[i]
		if label == "" {
			base := filepath.Base(f)
			label = strings.TrimSuffix(base, filepath.Ext(base))
			if label == "" {
				label = f
			}
		}
		out[i] = LabeledFile{Label: label, Path: f}
	}
	return out, nil
}

// Load reads every labeled file, detects its baseline kind from the top-level
// schema, validates it and returns a deterministically sorted collection.
// Malformed or unknown files fail with an error naming the file.
func Load(files []LabeledFile) (Collection, error) {
	var c Collection
	for _, f := range files {
		data, err := limitread.File(f.Path, 64<<20)
		if err != nil {
			return Collection{}, fmt.Errorf("%s: %w", f.Path, err)
		}
		var probe struct {
			Schema string `json:"schema"`
		}
		if err := json.Unmarshal(data, &probe); err != nil {
			return Collection{}, fmt.Errorf("%s: invalid JSON: %v", f.Path, err)
		}
		switch probe.Schema {
		case eval.BaselineSchema:
			b, err := eval.LoadBaseline(f.Path)
			if err != nil {
				return Collection{}, err
			}
			c.Quality = append(c.Quality, QualityBaseline{Label: f.Label, File: f.Path, Baseline: *b})
		case evalperf.Schema:
			r, err := evalperf.ParseReport(data)
			if err != nil {
				return Collection{}, fmt.Errorf("%s: %v", f.Path, err)
			}
			c.Perf = append(c.Perf, PerfBaseline{Label: f.Label, File: f.Path, Report: r})
		case artifact.BenchMLXSchema:
			r, err := benchmlx.ParseReport(data)
			if err != nil {
				return Collection{}, fmt.Errorf("%s: %v", f.Path, err)
			}
			c.Bench = append(c.Bench, BenchBaseline{Label: f.Label, File: f.Path, Report: r})
		case tokenizerbench.Schema:
			r, err := tokenizerbench.ParseReport(data)
			if err != nil {
				return Collection{}, fmt.Errorf("%s: %v", f.Path, err)
			}
			c.Tokenizer = append(c.Tokenizer, TokenizerBaseline{Label: f.Label, File: f.Path, Report: r})
		case asrbench.Schema:
			r, err := asrbench.ParseReport(data)
			if err != nil {
				return Collection{}, fmt.Errorf("%s: %v", f.Path, err)
			}
			c.ASR = append(c.ASR, ASRBaseline{Label: f.Label, File: f.Path, Report: r})
		case "":
			// Legacy bench-mlx files predate the unified schema; accept them
			// only when they decode as the old bench-mlx shape.
			if r, err := benchmlx.ParseReport(data); err == nil {
				c.Bench = append(c.Bench, BenchBaseline{Label: f.Label, File: f.Path, Report: r})
				continue
			}
			return Collection{}, fmt.Errorf("%s: missing schema field (want %q, %q, %q, %q or %q)", f.Path, eval.BaselineSchema, evalperf.Schema, benchmlx.Schema, tokenizerbench.Schema, asrbench.Schema)
		default:
			return Collection{}, fmt.Errorf("%s: unknown baseline schema %q (want %q, %q, %q, %q or %q)", f.Path, probe.Schema, eval.BaselineSchema, evalperf.Schema, benchmlx.Schema, tokenizerbench.Schema, asrbench.Schema)
		}
	}
	sortQuality(c.Quality)
	sortPerf(c.Perf)
	sortBench(c.Bench)
	sortTokenizer(c.Tokenizer)
	sortASR(c.ASR)
	assignColumns(&c)
	return c, nil
}

func sortBench(b []BenchBaseline) {
	sort.SliceStable(b, func(i, j int) bool {
		a, c := b[i], b[j]
		if a.Label != c.Label {
			return a.Label < c.Label
		}
		if a.Report.Model.Name != c.Report.Model.Name {
			return a.Report.Model.Name < c.Report.Model.Name
		}
		if a.Report.Fingerprint.OS != c.Report.Fingerprint.OS {
			return a.Report.Fingerprint.OS < c.Report.Fingerprint.OS
		}
		return a.File < c.File
	})
}

func sortQuality(q []QualityBaseline) {
	sort.SliceStable(q, func(i, j int) bool {
		a, b := q[i], q[j]
		if a.Label != b.Label {
			return a.Label < b.Label
		}
		if a.Baseline.Suite != b.Baseline.Suite {
			return a.Baseline.Suite < b.Baseline.Suite
		}
		if a.Baseline.Model != b.Baseline.Model {
			return a.Baseline.Model < b.Baseline.Model
		}
		return a.File < b.File
	})
}

func sortTokenizer(t []TokenizerBaseline) {
	sort.SliceStable(t, func(i, j int) bool {
		a, b := t[i], t[j]
		if a.Label != b.Label {
			return a.Label < b.Label
		}
		if a.Report.Model.Name != b.Report.Model.Name {
			return a.Report.Model.Name < b.Report.Model.Name
		}
		if a.Report.Fingerprint.OS != b.Report.Fingerprint.OS {
			return a.Report.Fingerprint.OS < b.Report.Fingerprint.OS
		}
		return a.File < b.File
	})
}

func sortASR(a []ASRBaseline) {
	sort.SliceStable(a, func(i, j int) bool {
		x, y := a[i], a[j]
		if x.Label != y.Label {
			return x.Label < y.Label
		}
		if x.Report.Model.Name != y.Report.Model.Name {
			return x.Report.Model.Name < y.Report.Model.Name
		}
		if x.Report.Fingerprint.OS != y.Report.Fingerprint.OS {
			return x.Report.Fingerprint.OS < y.Report.Fingerprint.OS
		}
		return x.File < y.File
	})
}

func sortPerf(p []PerfBaseline) {
	sort.SliceStable(p, func(i, j int) bool {
		a, b := p[i], p[j]
		if a.Label != b.Label {
			return a.Label < b.Label
		}
		if a.Report.Model.Name != b.Report.Model.Name {
			return a.Report.Model.Name < b.Report.Model.Name
		}
		if a.Report.Fingerprint.OS != b.Report.Fingerprint.OS {
			return a.Report.Fingerprint.OS < b.Report.Fingerprint.OS
		}
		return a.File < b.File
	})
}

// assignColumns gives every baseline a unique column name for column-oriented
// tables. Duplicate labels get a deterministic #2, #3 suffix.
func assignColumns(c *Collection) {
	unique := func(label string, used map[string]bool) string {
		name := label
		for n := 2; used[name]; n++ {
			name = fmt.Sprintf("%s#%d", label, n)
		}
		used[name] = true
		return name
	}
	used := map[string]bool{}
	for i := range c.Quality {
		c.Quality[i].Column = unique(c.Quality[i].Label, used)
	}
	used = map[string]bool{}
	for i := range c.Perf {
		c.Perf[i].Column = unique(c.Perf[i].Label, used)
	}
	used = map[string]bool{}
	for i := range c.Bench {
		c.Bench[i].Column = unique(c.Bench[i].Label, used)
	}
	used = map[string]bool{}
	for i := range c.Tokenizer {
		c.Tokenizer[i].Column = unique(c.Tokenizer[i].Label, used)
	}
	used = map[string]bool{}
	for i := range c.ASR {
		c.ASR[i].Column = unique(c.ASR[i].Label, used)
	}
}

// Render formats the collection as a terminal table, Markdown, CSV or JSON.
func Render(c Collection, opts RenderOptions) ([]byte, error) {
	switch opts.Format {
	case FormatMarkdown, "":
		return sanitizeControl(renderMarkdown(c, opts.Cases)), nil
	case FormatTable:
		return sanitizeControl(renderTable(c, opts.Cases)), nil
	case FormatCSV:
		b, err := renderCSV(c, opts.Cases)
		if err != nil {
			return nil, err
		}
		return sanitizeControl(b), nil
	case FormatJSON:
		return renderJSON(c, opts.Cases)
	default:
		return nil, fmt.Errorf("unknown format %q: use table, md, csv or json", opts.Format)
	}
}

// sanitizeControl strips terminal control characters (C0 except newline, tab
// and carriage return, plus DEL) from rendered text. Untrusted report fields
// such as model names or notes could otherwise emit ANSI/OSC escape sequences
// to the operator's terminal.
func sanitizeControl(b []byte) []byte {
	out := make([]byte, 0, len(b))
	for _, c := range b {
		if c == '\n' || c == '\r' || c == '\t' {
			out = append(out, c)
			continue
		}
		if c < 0x20 || c == 0x7f {
			continue
		}
		out = append(out, c)
	}
	return out
}

// ---- derived quality values ----

func configString(cfg map[string]any, key string) string {
	v, ok := cfg[key]
	if !ok || v == nil {
		return ""
	}
	if s, ok := v.(string); ok {
		return s
	}
	return fmt.Sprint(v)
}

func configInt(cfg map[string]any, key string) *int {
	v, ok := cfg[key]
	if !ok || v == nil {
		return nil
	}
	switch t := v.(type) {
	case float64:
		if math.Trunc(t) != t {
			return nil
		}
		n := int(t)
		return &n
	case int:
		n := t
		return &n
	case json.Number:
		n, err := t.Int64()
		if err != nil {
			return nil
		}
		iv := int(n)
		return &iv
	case string:
		if n, err := strconv.Atoi(strings.TrimSpace(t)); err == nil {
			return &n
		}
	}
	return nil
}

func hardwareSummary(hw eval.Hardware) string {
	parts := make([]string, 0, 4)
	cpu := strings.TrimSpace(hw.CPUModel)
	if cpu == "" {
		cpu = "unknown"
	}
	parts = append(parts, cpu)
	if hw.Cores > 0 {
		parts = append(parts, fmt.Sprintf("%d cores", hw.Cores))
	}
	if hw.RAMBytes > 0 {
		parts = append(parts, fmt.Sprintf("%.1f GiB", float64(hw.RAMBytes)/(1<<30)))
	}
	gpu := strings.TrimSpace(hw.GPU)
	if gpu == "" {
		gpu = "-"
	}
	parts = append(parts, "gpu="+gpu)
	return strings.Join(parts, ", ")
}

func perfHardwareSummary(hw evalperf.Hardware) string {
	return hardwareSummary(eval.Hardware{CPUModel: hw.CPUModel, Cores: hw.Cores, RAMBytes: hw.RAMBytes, GPU: hw.GPU})
}

func loadString(load []float64) string {
	if len(load) < 3 {
		return "-"
	}
	return fmt.Sprintf("%.2f/%.2f/%.2f", load[0], load[1], load[2])
}

func defaultString(s string) string {
	if strings.TrimSpace(s) == "" {
		return "-"
	}
	return s
}

func contextString(p *int) string {
	if p == nil {
		return "-"
	}
	return strconv.Itoa(*p)
}

func tagsString(tags map[string]eval.TagSummary) string {
	if len(tags) == 0 {
		return "-"
	}
	names := make([]string, 0, len(tags))
	for name := range tags {
		names = append(names, name)
	}
	sort.Strings(names)
	parts := make([]string, 0, len(names))
	for _, name := range names {
		ts := tags[name]
		parts = append(parts, fmt.Sprintf("%s=%d/%d", name, ts.Passed, ts.Total))
	}
	return strings.Join(parts, "; ")
}

type qualityRow struct {
	Label, Column, File, Suite, Model, Date string
	OS, Hardware, Engine, EngineVersion     string
	Quant, Backend                          string
	Context                                 string
	Passed, Failed, Total                   int
	PassPct                                 float64
	HardPassed, HardTotal                   int
	Tags                                    string
	Baseline                                eval.Baseline
}

func qualityRows(c Collection) []qualityRow {
	rows := make([]qualityRow, 0, len(c.Quality))
	for _, q := range c.Quality {
		b := q.Baseline
		fp := b.Fingerprint
		backend := configString(fp.Config, "backend")
		if backend == "" {
			backend = configString(fp.Config, "mode")
		}
		pct := 0.0
		if b.Summary.Total > 0 {
			pct = float64(b.Summary.Passed) / float64(b.Summary.Total) * 100
		} else if b.Summary.PassRate != 0 {
			pct = b.Summary.PassRate * 100
		}
		rows = append(rows, qualityRow{
			Label:         q.Label,
			Column:        q.Column,
			File:          q.File,
			Suite:         b.Suite,
			Model:         b.Model,
			Date:          b.Date,
			OS:            defaultString(fp.OS),
			Hardware:      hardwareSummary(fp.Hardware),
			Engine:        defaultString(fp.Engine),
			EngineVersion: defaultString(fp.EngineVersion),
			Quant:         defaultString(fp.Quant),
			Backend:       defaultString(backend),
			Context:       contextString(configInt(fp.Config, "context")),
			Passed:        b.Summary.Passed,
			Failed:        b.Summary.Failed,
			Total:         b.Summary.Total,
			PassPct:       pct,
			HardPassed:    b.Summary.HardChecks.Passed,
			HardTotal:     b.Summary.HardChecks.Total,
			Tags:          tagsString(b.Summary.Tags),
			Baseline:      b,
		})
	}
	return rows
}

// ---- case matrix ----

type caseMatrix struct {
	Suite   string
	Columns []string
	Rows    []caseMatrixRow
}

type caseMatrixRow struct {
	Case   string
	Status map[string]string
}

func buildCaseMatrices(c Collection) []caseMatrix {
	suiteSet := map[string]bool{}
	for _, q := range c.Quality {
		suiteSet[q.Baseline.Suite] = true
	}
	suites := make([]string, 0, len(suiteSet))
	for s := range suiteSet {
		suites = append(suites, s)
	}
	sort.Strings(suites)

	var out []caseMatrix
	for _, suite := range suites {
		m := caseMatrix{Suite: suite}
		caseSet := map[string]bool{}
		statusByCol := map[string]map[string]string{}
		for _, q := range c.Quality {
			if q.Baseline.Suite != suite {
				continue
			}
			m.Columns = append(m.Columns, q.Column)
			byCase := map[string]string{}
			for _, cs := range q.Baseline.Cases {
				status := cs.Status
				if status == "" {
					status = "-"
				}
				byCase[cs.ID] = status
				caseSet[cs.ID] = true
			}
			statusByCol[q.Column] = byCase
		}
		ids := make([]string, 0, len(caseSet))
		for id := range caseSet {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		for _, id := range ids {
			row := caseMatrixRow{Case: id, Status: map[string]string{}}
			for _, col := range m.Columns {
				if st, ok := statusByCol[col][id]; ok {
					row.Status[col] = st
				} else {
					row.Status[col] = "-"
				}
			}
			m.Rows = append(m.Rows, row)
		}
		out = append(out, m)
	}
	return out
}

// ---- perf metrics ----

type perfMetric struct {
	Name      string
	Unit      string
	Direction string
	Tolerance float64
	Median    float64
	Min       float64
	Max       float64
	N         int
	Stat      bench.Stat
}

func perfMetrics(r evalperf.Report) []perfMetric {
	ms := r.Metrics()
	out := make([]perfMetric, 0, len(ms))
	for _, m := range ms {
		out = append(out, perfMetric{
			Name:      m.Name,
			Unit:      m.Unit,
			Direction: string(m.Direction),
			Tolerance: m.Tolerance,
			Median:    m.Value.Median,
			Min:       m.Value.Min,
			Max:       m.Value.Max,
			N:         m.Value.N,
			Stat:      m.Value,
		})
	}
	return out
}

type perfTableRow struct {
	Name        string
	Unit        string
	Values      map[string]perfMetric
	ColumnOrder []string
}

// perfRows builds the union of metric names in first-seen order across the
// sorted baselines.
func perfRows(c Collection) []perfTableRow {
	perCol := make([][]perfMetric, len(c.Perf))
	columns := make([]string, len(c.Perf))
	for i, p := range c.Perf {
		perCol[i] = perfMetrics(p.Report)
		columns[i] = p.Column
	}
	return metricRows(perCol, columns)
}

// metricRows builds the union of metric names in first-seen order across
// columns, sharing the table layout between eval-perf and MLX benchmark
// reports.
func metricRows(perCol [][]perfMetric, columns []string) []perfTableRow {
	order := []string{}
	meta := map[string]perfMetric{}
	byBaseline := make([]map[string]perfMetric, len(perCol))
	for i, ms := range perCol {
		m := make(map[string]perfMetric, len(ms))
		for _, pm := range ms {
			m[pm.Name] = pm
			if _, ok := meta[pm.Name]; !ok {
				meta[pm.Name] = pm
				order = append(order, pm.Name)
			}
		}
		byBaseline[i] = m
	}
	rows := make([]perfTableRow, 0, len(order))
	for _, name := range order {
		row := perfTableRow{Name: name, Unit: meta[name].Unit, Values: map[string]perfMetric{}}
		for i, col := range columns {
			if pm, ok := byBaseline[i][name]; ok {
				row.Values[col] = pm
			}
			row.ColumnOrder = append(row.ColumnOrder, col)
		}
		rows = append(rows, row)
	}
	return rows
}

// benchMetricValues flattens an MLX benchmark report into single-sample
// metrics: load time plus per-prompt TTFT, prefill/decode throughput and peak
// memory.
func benchMetrics(r benchmlx.Report) []perfMetric {
	scalar := func(v float64) bench.Stat {
		return bench.Stat{Median: v, Min: v, Max: v, N: 1}
	}
	var out []perfMetric
	add := func(name, unit, dir string, tol, v float64) {
		out = append(out, perfMetric{
			Name: name, Unit: unit, Direction: dir, Tolerance: tol,
			Median: v, Min: v, Max: v, N: 1, Stat: scalar(v),
		})
	}
	add("mlx.load_seconds", "s", string(evalperf.Lower), evalperf.ToleranceLatency, r.LoadSeconds)
	for _, c := range r.Cases {
		prefix := fmt.Sprintf("mlx.%d.", c.PromptTokens)
		add(prefix+"ttft_ms", "ms", string(evalperf.Lower), evalperf.ToleranceLatency, c.TTFTSeconds*1000)
		add(prefix+"prefill_tokens_per_second", "tok/s", string(evalperf.Higher), evalperf.ToleranceThroughput, c.PrefillTokensPerSecond)
		add(prefix+"decode_tokens_per_second", "tok/s", string(evalperf.Higher), evalperf.ToleranceThroughput, c.DecodeTokensPerSecond)
		add(prefix+"mlx_peak_mib", "MiB", string(evalperf.Lower), evalperf.ToleranceMemory, float64(c.MLXPeakBytes)/(1<<20))
		if c.RSSPeakBytes > 0 {
			add(prefix+"rss_peak_mib", "MiB", string(evalperf.Lower), evalperf.ToleranceMemory, float64(c.RSSPeakBytes)/(1<<20))
		}
	}
	return out
}

// tokenizerMetrics flattens a tokenizer benchmark report into corpus-level
// per-backend metric rows taken from each backend's summary block.
func tokenizerMetrics(r tokenizerbench.Report) []perfMetric {
	scalar := func(v float64) bench.Stat {
		return bench.Stat{Median: v, Min: v, Max: v, N: 1}
	}
	var out []perfMetric
	add := func(name, unit, dir string, tol, v float64) {
		out = append(out, perfMetric{
			Name: name, Unit: unit, Direction: dir, Tolerance: tol,
			Median: v, Min: v, Max: v, N: 1, Stat: scalar(v),
		})
	}
	for _, b := range r.Backends {
		if b.Status != tokenizerbench.StatusOK || b.Summary == nil {
			continue
		}
		prefix := "tokenizer." + b.Name + "."
		add(prefix+"encode_tokens_per_second", "tok/s", string(evalperf.Higher), evalperf.ToleranceThroughput, b.Summary.Encode.TokensPerSecond)
		add(prefix+"encode_ns_per_token", "ns/tok", string(evalperf.Lower), evalperf.ToleranceLatency, b.Summary.Encode.NsPerToken)
		add(prefix+"decode_tokens_per_second", "tok/s", string(evalperf.Higher), evalperf.ToleranceThroughput, b.Summary.Decode.TokensPerSecond)
		add(prefix+"decode_ns_per_token", "ns/tok", string(evalperf.Lower), evalperf.ToleranceLatency, b.Summary.Decode.NsPerToken)
		if b.Summary.Encode.AllocsPerToken != nil {
			add(prefix+"encode_allocs_per_token", "allocs/tok", string(evalperf.Lower), evalperf.ToleranceMemory, *b.Summary.Encode.AllocsPerToken)
		}
		if b.Summary.Encode.AllocBytesPerToken != nil {
			add(prefix+"encode_alloc_bytes_per_token", "B/tok", string(evalperf.Lower), evalperf.ToleranceMemory, *b.Summary.Encode.AllocBytesPerToken)
		}
	}
	return out
}

func tokenizerRows(c Collection) []perfTableRow {
	perCol := make([][]perfMetric, len(c.Tokenizer))
	columns := make([]string, len(c.Tokenizer))
	for i, t := range c.Tokenizer {
		perCol[i] = tokenizerMetrics(t.Report)
		columns[i] = t.Column
	}
	return metricRows(perCol, columns)
}

// asrMetrics flattens a transcription benchmark report into per-fixture and
// process-level metric rows.
func asrMetrics(r asrbench.Report) []perfMetric {
	var out []perfMetric
	for _, m := range r.Metrics() {
		out = append(out, perfMetric{
			Name: m.Name, Unit: m.Unit, Direction: m.Direction, Tolerance: m.Tolerance,
			Median: m.Value.Median, Min: m.Value.Min, Max: m.Value.Max, N: m.Value.N, Stat: m.Value,
		})
	}
	return out
}

func asrRows(c Collection) []perfTableRow {
	perCol := make([][]perfMetric, len(c.ASR))
	columns := make([]string, len(c.ASR))
	for i, a := range c.ASR {
		perCol[i] = asrMetrics(a.Report)
		columns[i] = a.Column
	}
	return metricRows(perCol, columns)
}

func asrMetaLines(r asrbench.Report) []string {
	fp := r.Fingerprint
	model := r.Model.Name
	if model == "" {
		model = r.Model.ID
	}
	date := r.GeneratedAt
	if date == "" {
		date = fp.Date
	}
	lines := []string{
		fmt.Sprintf("library: whisper.cpp %s (%s) load=%.0f ms", defaultString(r.Library.Version), defaultString(r.Library.Release), r.Library.LoadMS),
		fmt.Sprintf("model: %s (%s) engine=%s engine_version=%s quant=%s runtime=%s os=%s date=%s",
			defaultString(model), defaultString(r.Model.ID), defaultString(fp.Engine), defaultString(fp.EngineVersion),
			defaultString(fp.Quant), defaultString(fp.RuntimeVersion), defaultString(fp.OS), defaultString(date)),
	}
	if detail := fingerprintDetail(fp); detail != "" {
		lines = append(lines, "metadata: "+detail)
	}
	lines = append(lines,
		fmt.Sprintf("hardware: %s", perfHardwareSummary(fp.Hardware)),
		fmt.Sprintf("loadavg: %s -> %s shared_host=%t", loadString(fp.Hardware.LoadAvgStart), loadString(fp.Hardware.LoadAvgEnd), fp.Hardware.SharedHost),
	)
	if cfg := canonicalJSON(fp.Config); cfg != "" && cfg != "null" {
		lines = append(lines, "config: "+cfg)
	}
	var fixtures []string
	for _, f := range r.Fixtures {
		status := "pass"
		if !f.Quality.Passed {
			status = "fail"
		}
		fixtures = append(fixtures, fmt.Sprintf("%s %.2fs %s %s", f.Name, f.AudioSeconds, f.Quality.DetectedLanguage, status))
	}
	lines = append(lines, "fixtures: "+strings.Join(fixtures, "; "))
	if r.Process.PeakRSSMiB > 0 {
		lines = append(lines, fmt.Sprintf("peak_rss: %.1f MiB", r.Process.PeakRSSMiB))
	}
	for _, note := range r.Notes {
		lines = append(lines, "note: "+note)
	}
	return lines
}

func tokenizerMetaLines(r tokenizerbench.Report) []string {
	fp := r.Fingerprint
	model := r.Model.Name
	if model == "" {
		model = r.Model.ID
	}
	date := r.GeneratedAt
	if date == "" {
		date = fp.Date
	}
	lines := []string{
		fmt.Sprintf("corpus: %s sha256=%s cases=%d buckets=%s",
			defaultString(r.Corpus.Path), r.Corpus.SHA256, r.Corpus.Cases, strings.Join(r.Corpus.Buckets, ",")),
		fmt.Sprintf("model: %s (%s) engine=%s engine_version=%s quant=%s runtime=%s os=%s date=%s",
			defaultString(model), defaultString(r.Model.ID), defaultString(fp.Engine), defaultString(fp.EngineVersion),
			defaultString(fp.Quant), defaultString(fp.RuntimeVersion), defaultString(fp.OS), defaultString(date)),
	}
	if detail := fingerprintDetail(fp); detail != "" {
		lines = append(lines, "metadata: "+detail)
	}
	lines = append(lines,
		fmt.Sprintf("hardware: %s", perfHardwareSummary(fp.Hardware)),
		fmt.Sprintf("loadavg: %s -> %s shared_host=%t", loadString(fp.Hardware.LoadAvgStart), loadString(fp.Hardware.LoadAvgEnd), fp.Hardware.SharedHost),
	)
	if cfg := canonicalJSON(fp.Config); cfg != "" && cfg != "null" {
		lines = append(lines, "config: "+cfg)
	}
	var backends []string
	for _, b := range r.Backends {
		entry := defaultString(b.Name) + "=" + defaultString(b.Version) + " " + b.Status
		if b.Summary != nil {
			p := b.Summary.Parity
			entry += fmt.Sprintf(" %d/%d/%d", p.Matched, p.Mismatched, p.Declined+p.Skipped)
		}
		if b.Reason != "" {
			entry += " (" + b.Reason + ")"
		}
		backends = append(backends, entry)
	}
	lines = append(lines, "backends: "+strings.Join(backends, "; "))
	for _, note := range r.Notes {
		lines = append(lines, "note: "+note)
	}
	return lines
}

func benchRows(c Collection) []perfTableRow {
	perCol := make([][]perfMetric, len(c.Bench))
	columns := make([]string, len(c.Bench))
	for i, b := range c.Bench {
		perCol[i] = benchMetrics(b.Report)
		columns[i] = b.Column
	}
	return metricRows(perCol, columns)
}

// displayUnit converts millisecond rows whose median reaches one second to
// seconds for readability; all other units pass through unchanged.
func displayUnit(unit string, row perfTableRow) (string, float64) {
	if unit == "ms" {
		for _, col := range row.ColumnOrder {
			if pm, ok := row.Values[col]; ok && math.Abs(pm.Median) >= 1000 {
				return "s", 0.001
			}
		}
	}
	return unit, 1
}

func decimalsFor(v float64) int {
	a := math.Abs(v)
	switch {
	case a == 0:
		return 0
	case a >= 1000:
		return 0
	case a >= 100:
		return 1
	case a >= 10:
		return 2
	case a >= 1:
		return 3
	default:
		return 4
	}
}

func formatNumber(v float64) string {
	return fmt.Sprintf("%.*f", decimalsFor(v), v)
}

func withUnit(s, unit string) string {
	switch unit {
	case "", "count":
		return s
	case "%":
		return s + "%"
	default:
		return s + " " + unit
	}
}

func formatPerfCell(pm perfMetric, unit string, scale float64) string {
	if pm.N == 0 {
		return "-"
	}
	median := pm.Median * scale
	dec := decimalsFor(median)
	fmtNum := func(v float64) string { return fmt.Sprintf("%.*f", dec, v) }
	if pm.Min == pm.Max {
		return withUnit(fmtNum(median), unit)
	}
	return withUnit(fmt.Sprintf("%s (%s-%s)", fmtNum(median), fmtNum(pm.Min*scale), fmtNum(pm.Max*scale)), unit)
}

// ---- Markdown ----

func mdCell(s string) string {
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "|", `\|`)
	if s == "" {
		return "-"
	}
	return s
}

func writeMDTable(b *strings.Builder, header []string, rows [][]string) {
	b.WriteByte('|')
	for _, h := range header {
		b.WriteString(" ")
		b.WriteString(mdCell(h))
		b.WriteString(" |")
	}
	b.WriteByte('\n')
	b.WriteByte('|')
	for range header {
		b.WriteString("---|")
	}
	b.WriteByte('\n')
	for _, row := range rows {
		b.WriteByte('|')
		for _, cell := range row {
			b.WriteString(" ")
			b.WriteString(mdCell(cell))
			b.WriteString(" |")
		}
		b.WriteByte('\n')
	}
}

func renderMarkdown(c Collection, cases bool) []byte {
	var b strings.Builder
	if len(c.Quality) > 0 {
		if cases {
			b.WriteString("## Quality cases\n")
			for _, m := range buildCaseMatrices(c) {
				fmt.Fprintf(&b, "\n### Suite: %s\n\n", m.Suite)
				header := append([]string{"case"}, m.Columns...)
				rows := make([][]string, 0, len(m.Rows))
				for _, r := range m.Rows {
					row := make([]string, 0, len(m.Columns)+1)
					row = append(row, r.Case)
					for _, col := range m.Columns {
						row = append(row, r.Status[col])
					}
					rows = append(rows, row)
				}
				writeMDTable(&b, header, rows)
			}
		} else {
			b.WriteString("## Quality baselines\n\n")
			rows := qualityRows(c)
			header := []string{"label", "file", "suite", "model", "os", "hardware", "engine", "engine version", "quant", "backend", "context", "passed/total", "pass %", "hard checks", "tags"}
			table := make([][]string, 0, len(rows))
			for _, r := range rows {
				table = append(table, []string{
					r.Column, r.File, r.Suite, r.Model, r.OS, r.Hardware, r.Engine, r.EngineVersion, r.Quant, r.Backend, r.Context,
					fmt.Sprintf("%d/%d", r.Passed, r.Total),
					fmt.Sprintf("%.1f%%", r.PassPct),
					fmt.Sprintf("%d/%d", r.HardPassed, r.HardTotal),
					r.Tags,
				})
			}
			writeMDTable(&b, header, table)
		}
	}
	if len(c.Quality) > 0 && len(c.Perf) > 0 {
		b.WriteByte('\n')
	}
	if len(c.Perf) > 0 {
		b.WriteString("## Performance baselines\n\n")
		for i, p := range c.Perf {
			r := p.Report
			fp := r.Fingerprint
			fmt.Fprintf(&b, "label: %s (%s)\n", p.Column, p.File)
			model := r.Model.Name
			if model == "" {
				model = r.Model.ID
			}
			date := r.GeneratedAt
			if date == "" {
				date = fp.Date
			}
			fmt.Fprintf(&b, "model: %s (%s) engine=%s engine_version=%s quant=%s runtime=%s os=%s date=%s\n",
				defaultString(model), defaultString(r.Model.ID), defaultString(fp.Engine), defaultString(fp.EngineVersion),
				defaultString(fp.Quant), defaultString(fp.RuntimeVersion), defaultString(fp.OS), defaultString(date))
			if detail := fingerprintDetail(fp); detail != "" {
				fmt.Fprintf(&b, "metadata: %s\n", detail)
			}
			fmt.Fprintf(&b, "hardware: %s\n", perfHardwareSummary(fp.Hardware))
			fmt.Fprintf(&b, "loadavg: %s -> %s shared_host=%t\n",
				loadString(fp.Hardware.LoadAvgStart), loadString(fp.Hardware.LoadAvgEnd), fp.Hardware.SharedHost)
			if cfg := canonicalJSON(fp.Config); cfg != "" && cfg != "null" {
				fmt.Fprintf(&b, "config: %s\n", cfg)
			}
			if i < len(c.Perf)-1 {
				b.WriteByte('\n')
			}
		}
		b.WriteByte('\n')
		header := []string{"metric", "unit"}
		for _, p := range c.Perf {
			header = append(header, p.Column)
		}
		rows := perfRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, p := range c.Perf {
				if pm, ok := row.Values[p.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		writeMDTable(&b, header, table)
	}
	if len(c.Bench) > 0 {
		if len(c.Quality) > 0 || len(c.Perf) > 0 {
			b.WriteByte('\n')
		}
		b.WriteString("## MLX benchmarks\n\n")
		for i, bench := range c.Bench {
			fmt.Fprintf(&b, "label: %s (%s)\n", bench.Column, bench.File)
			for _, line := range benchMetaLines(bench.Report) {
				fmt.Fprintln(&b, line)
			}
			if i < len(c.Bench)-1 {
				b.WriteByte('\n')
			}
		}
		b.WriteByte('\n')
		header := []string{"metric", "unit"}
		for _, bench := range c.Bench {
			header = append(header, bench.Column)
		}
		rows := benchRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, bench := range c.Bench {
				if pm, ok := row.Values[bench.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		writeMDTable(&b, header, table)
	}
	if len(c.Tokenizer) > 0 {
		if len(c.Quality) > 0 || len(c.Perf) > 0 || len(c.Bench) > 0 {
			b.WriteByte('\n')
		}
		b.WriteString("## Tokenizer benchmarks\n\n")
		for i, t := range c.Tokenizer {
			fmt.Fprintf(&b, "label: %s (%s)\n", t.Column, t.File)
			for _, line := range tokenizerMetaLines(t.Report) {
				fmt.Fprintln(&b, line)
			}
			if i < len(c.Tokenizer)-1 {
				b.WriteByte('\n')
			}
		}
		b.WriteByte('\n')
		header := []string{"metric", "unit"}
		for _, t := range c.Tokenizer {
			header = append(header, t.Column)
		}
		rows := tokenizerRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, t := range c.Tokenizer {
				if pm, ok := row.Values[t.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		writeMDTable(&b, header, table)
	}
	if len(c.ASR) > 0 {
		if len(c.Quality) > 0 || len(c.Perf) > 0 || len(c.Bench) > 0 || len(c.Tokenizer) > 0 {
			b.WriteByte('\n')
		}
		b.WriteString("## ASR benchmarks\n\n")
		for i, a := range c.ASR {
			fmt.Fprintf(&b, "label: %s (%s)\n", a.Column, a.File)
			for _, line := range asrMetaLines(a.Report) {
				fmt.Fprintln(&b, line)
			}
			if i < len(c.ASR)-1 {
				b.WriteByte('\n')
			}
		}
		b.WriteByte('\n')
		header := []string{"metric", "unit"}
		for _, a := range c.ASR {
			header = append(header, a.Column)
		}
		rows := asrRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, a := range c.ASR {
				if pm, ok := row.Values[a.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		writeMDTable(&b, header, table)
	}
	return []byte(b.String())
}

// fingerprintDetail renders the optional self-describing fingerprint fields
// (model revision/family, OS version/arch, Go/module versions) when present.
// Older artifacts omit all of them and produce an empty string, keeping
// existing reports unchanged.
func fingerprintDetail(fp eval.Fingerprint) string {
	var parts []string
	add := func(key, value string) {
		if strings.TrimSpace(value) != "" {
			parts = append(parts, key+"="+value)
		}
	}
	add("model_name", fp.ModelName)
	add("model_revision", fp.ModelRevision)
	add("model_family", fp.ModelFamily)
	add("model_file", fp.ModelFile)
	add("os_version", fp.OSVersion)
	add("arch", fp.Arch)
	add("go_version", fp.GoVersion)
	add("module_version", fp.ModuleVersion)
	return strings.Join(parts, " ")
}

func benchMetaLines(r benchmlx.Report) []string {
	fp := r.Fingerprint
	model := r.Model
	name := model.Name
	if name == "" {
		name = fp.ModelName
	}
	repo := model.Repo
	if repo == "" {
		repo = fp.ModelName
	}
	revision := model.Revision
	if revision == "" {
		revision = fp.ModelRevision
	}
	family := model.Family
	if family == "" {
		family = fp.ModelFamily
	}
	quant := model.Quantization
	if quant == "" {
		quant = fp.Quant
	}
	date := r.GeneratedAt
	if date == "" {
		date = fp.Date
	}
	lines := []string{
		fmt.Sprintf("model: %s repo=%s revision=%s family=%s quant=%s",
			defaultString(name), defaultString(repo), defaultString(revision), defaultString(family), defaultString(quant)),
		fmt.Sprintf("engine: %s engine_version=%s runtime=%s os=%s os_version=%s arch=%s date=%s",
			defaultString(fp.Engine), defaultString(fp.EngineVersion), defaultString(fp.RuntimeVersion),
			defaultString(fp.OS), defaultString(fp.OSVersion), defaultString(fp.Arch), defaultString(date)),
		fmt.Sprintf("hardware: %s", hardwareSummary(eval.Hardware{CPUModel: fp.Hardware.CPUModel, Cores: fp.Hardware.Cores, RAMBytes: fp.Hardware.RAMBytes, GPU: fp.Hardware.GPU})),
		fmt.Sprintf("loadavg: %s -> %s shared_host=%t",
			loadString(fp.Hardware.LoadAvgStart), loadString(fp.Hardware.LoadAvgEnd), fp.Hardware.SharedHost),
	}
	if cfg := canonicalJSON(fp.Config); cfg != "" && cfg != "null" {
		lines = append(lines, "config: "+cfg)
	}
	if r.Legacy {
		lines = append(lines, "note: converted from legacy bench-mlx JSON (unrecorded fields stay empty)")
	}
	return lines
}

// ---- terminal table ----

func writeTextTable(b *strings.Builder, header []string, rows [][]string) {
	tw := tabwriter.NewWriter(b, 0, 8, 2, ' ', 0)
	writeRow := func(cells []string) {
		for i, cell := range cells {
			if i > 0 {
				io.WriteString(tw, "\t")
			}
			cell = strings.ReplaceAll(cell, "\n", " ")
			if cell == "" {
				cell = "-"
			}
			io.WriteString(tw, cell)
		}
		io.WriteString(tw, "\n")
	}
	writeRow(header)
	for _, row := range rows {
		writeRow(row)
	}
	tw.Flush()
}

func tableHeading(b *strings.Builder, title string) {
	b.WriteString(title)
	b.WriteByte('\n')
	b.WriteString(strings.Repeat("=", len(title)))
	b.WriteString("\n\n")
}

func renderTable(c Collection, cases bool) []byte {
	var b strings.Builder
	if len(c.Quality) > 0 {
		if cases {
			tableHeading(&b, "Quality cases")
			for i, m := range buildCaseMatrices(c) {
				if i > 0 {
					b.WriteByte('\n')
				}
				fmt.Fprintf(&b, "suite: %s\n\n", m.Suite)
				header := append([]string{"case"}, m.Columns...)
				rows := make([][]string, 0, len(m.Rows))
				for _, r := range m.Rows {
					row := make([]string, 0, len(m.Columns)+1)
					row = append(row, r.Case)
					for _, col := range m.Columns {
						row = append(row, r.Status[col])
					}
					rows = append(rows, row)
				}
				writeTextTable(&b, header, rows)
			}
		} else {
			tableHeading(&b, "Quality baselines")
			rows := qualityRows(c)
			header := []string{"label", "suite", "model", "passed", "pass%", "hard", "engine", "engine ver", "quant", "backend", "ctx"}
			table := make([][]string, 0, len(rows))
			for _, r := range rows {
				table = append(table, []string{
					r.Column, r.Suite, r.Model,
					fmt.Sprintf("%d/%d", r.Passed, r.Total),
					fmt.Sprintf("%.1f%%", r.PassPct),
					fmt.Sprintf("%d/%d", r.HardPassed, r.HardTotal),
					r.Engine, r.EngineVersion, r.Quant, r.Backend, r.Context,
				})
			}
			writeTextTable(&b, header, table)
			for i, r := range rows {
				if i == 0 {
					b.WriteByte('\n')
				}
				fmt.Fprintf(&b, "  %s: %s\n", r.Column, r.File)
				fmt.Fprintf(&b, "    os=%s hardware=%s\n", r.OS, r.Hardware)
				fmt.Fprintf(&b, "    tags: %s\n", r.Tags)
			}
		}
	}
	if len(c.Quality) > 0 && len(c.Perf) > 0 {
		b.WriteByte('\n')
	}
	if len(c.Perf) > 0 {
		tableHeading(&b, "Performance baselines")
		for i, p := range c.Perf {
			r := p.Report
			fp := r.Fingerprint
			fmt.Fprintf(&b, "label: %s (%s)\n", p.Column, p.File)
			model := r.Model.Name
			if model == "" {
				model = r.Model.ID
			}
			date := r.GeneratedAt
			if date == "" {
				date = fp.Date
			}
			fmt.Fprintf(&b, "model: %s (%s) engine=%s engine_version=%s quant=%s runtime=%s os=%s date=%s\n",
				defaultString(model), defaultString(r.Model.ID), defaultString(fp.Engine), defaultString(fp.EngineVersion),
				defaultString(fp.Quant), defaultString(fp.RuntimeVersion), defaultString(fp.OS), defaultString(date))
			if detail := fingerprintDetail(fp); detail != "" {
				fmt.Fprintf(&b, "metadata: %s\n", detail)
			}
			fmt.Fprintf(&b, "hardware: %s\n", perfHardwareSummary(fp.Hardware))
			fmt.Fprintf(&b, "loadavg: %s -> %s shared_host=%t\n",
				loadString(fp.Hardware.LoadAvgStart), loadString(fp.Hardware.LoadAvgEnd), fp.Hardware.SharedHost)
			if cfg := canonicalJSON(fp.Config); cfg != "" && cfg != "null" {
				fmt.Fprintf(&b, "config: %s\n", cfg)
			}
			if i < len(c.Perf)-1 {
				b.WriteByte('\n')
			}
		}
		b.WriteByte('\n')
		header := []string{"metric", "unit"}
		for _, p := range c.Perf {
			header = append(header, p.Column)
		}
		rows := perfRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, p := range c.Perf {
				if pm, ok := row.Values[p.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		writeTextTable(&b, header, table)
	}
	if len(c.Bench) > 0 {
		if len(c.Quality) > 0 || len(c.Perf) > 0 {
			b.WriteByte('\n')
		}
		tableHeading(&b, "MLX benchmarks")
		for i, bench := range c.Bench {
			fmt.Fprintf(&b, "label: %s (%s)\n", bench.Column, bench.File)
			for _, line := range benchMetaLines(bench.Report) {
				fmt.Fprintln(&b, line)
			}
			if i < len(c.Bench)-1 {
				b.WriteByte('\n')
			}
		}
		b.WriteByte('\n')
		header := []string{"metric", "unit"}
		for _, bench := range c.Bench {
			header = append(header, bench.Column)
		}
		rows := benchRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, bench := range c.Bench {
				if pm, ok := row.Values[bench.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		writeTextTable(&b, header, table)
	}
	if len(c.Tokenizer) > 0 {
		if len(c.Quality) > 0 || len(c.Perf) > 0 || len(c.Bench) > 0 {
			b.WriteByte('\n')
		}
		tableHeading(&b, "Tokenizer benchmarks")
		for i, t := range c.Tokenizer {
			fmt.Fprintf(&b, "label: %s (%s)\n", t.Column, t.File)
			for _, line := range tokenizerMetaLines(t.Report) {
				fmt.Fprintln(&b, line)
			}
			if i < len(c.Tokenizer)-1 {
				b.WriteByte('\n')
			}
		}
		b.WriteByte('\n')
		header := []string{"metric", "unit"}
		for _, t := range c.Tokenizer {
			header = append(header, t.Column)
		}
		rows := tokenizerRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, t := range c.Tokenizer {
				if pm, ok := row.Values[t.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		writeTextTable(&b, header, table)
	}
	if len(c.ASR) > 0 {
		if len(c.Quality) > 0 || len(c.Perf) > 0 || len(c.Bench) > 0 || len(c.Tokenizer) > 0 {
			b.WriteByte('\n')
		}
		tableHeading(&b, "ASR benchmarks")
		for i, a := range c.ASR {
			fmt.Fprintf(&b, "label: %s (%s)\n", a.Column, a.File)
			for _, line := range asrMetaLines(a.Report) {
				fmt.Fprintln(&b, line)
			}
			if i < len(c.ASR)-1 {
				b.WriteByte('\n')
			}
		}
		b.WriteByte('\n')
		header := []string{"metric", "unit"}
		for _, a := range c.ASR {
			header = append(header, a.Column)
		}
		rows := asrRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, a := range c.ASR {
				if pm, ok := row.Values[a.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		writeTextTable(&b, header, table)
	}
	return []byte(b.String())
}

func canonicalJSON(v any) string {
	data, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return string(data)
}

// ---- CSV ----

func renderCSV(c Collection, cases bool) ([]byte, error) {
	var kinds []string
	if len(c.Quality) > 0 {
		kinds = append(kinds, "quality")
	}
	if len(c.Perf) > 0 {
		kinds = append(kinds, "performance")
	}
	if len(c.Bench) > 0 {
		kinds = append(kinds, "benchmark")
	}
	if len(c.Tokenizer) > 0 {
		kinds = append(kinds, "tokenizer")
	}
	if len(c.ASR) > 0 {
		kinds = append(kinds, "asr")
	}
	if len(kinds) > 1 {
		return nil, fmt.Errorf("CSV output handles one baseline kind per invocation, but %s baselines were selected (%d quality, %d performance, %d benchmark, %d tokenizer, %d asr); select one kind with --files or use --format md/json",
			strings.Join(kinds, " and "), len(c.Quality), len(c.Perf), len(c.Bench), len(c.Tokenizer), len(c.ASR))
	}
	var buf bytes.Buffer
	wrote := false
	if len(c.Quality) > 0 {
		var rows [][]string
		var header []string
		if cases {
			header = []string{"suite", "case"}
			for _, q := range c.Quality {
				header = append(header, q.Column)
			}
			statusByCol := map[string]map[string]string{}
			for _, q := range c.Quality {
				m := map[string]string{}
				for _, cs := range q.Baseline.Cases {
					st := cs.Status
					if st == "" {
						st = "-"
					}
					m[cs.ID] = st
				}
				statusByCol[q.Column] = m
			}
			suiteCols := map[string][]string{}
			caseSets := map[string]map[string]bool{}
			for _, q := range c.Quality {
				suite := q.Baseline.Suite
				suiteCols[suite] = append(suiteCols[suite], q.Column)
				if caseSets[suite] == nil {
					caseSets[suite] = map[string]bool{}
				}
				for _, cs := range q.Baseline.Cases {
					caseSets[suite][cs.ID] = true
				}
			}
			suites := make([]string, 0, len(suiteCols))
			for s := range suiteCols {
				suites = append(suites, s)
			}
			sort.Strings(suites)
			for _, suite := range suites {
				ids := make([]string, 0, len(caseSets[suite]))
				for id := range caseSets[suite] {
					ids = append(ids, id)
				}
				sort.Strings(ids)
				suiteSet := map[string]bool{}
				for _, col := range suiteCols[suite] {
					suiteSet[col] = true
				}
				for _, id := range ids {
					row := []string{suite, id}
					for _, q := range c.Quality {
						if !suiteSet[q.Column] {
							row = append(row, "-")
							continue
						}
						if st, ok := statusByCol[q.Column][id]; ok {
							row = append(row, st)
						} else {
							row = append(row, "-")
						}
					}
					rows = append(rows, row)
				}
			}
		} else {
			header = []string{"label", "file", "suite", "model", "os", "hardware", "engine", "engine_version", "quant", "backend", "context", "passed", "total", "pass_pct", "hard_checks_passed", "hard_checks_total", "tags"}
			for _, r := range qualityRows(c) {
				rows = append(rows, []string{
					r.Column, r.File, r.Suite, r.Model, r.OS, r.Hardware, r.Engine, r.EngineVersion, r.Quant, r.Backend, r.Context,
					strconv.Itoa(r.Passed), strconv.Itoa(r.Total), fmt.Sprintf("%.1f", r.PassPct),
					strconv.Itoa(r.HardPassed), strconv.Itoa(r.HardTotal), r.Tags,
				})
			}
		}
		if err := writeCSVTable(&buf, header, rows); err != nil {
			return nil, err
		}
		wrote = true
	}
	if len(c.Perf) > 0 {
		if wrote {
			buf.WriteByte('\n')
		}
		header := []string{"metric", "unit"}
		for _, p := range c.Perf {
			header = append(header, p.Column)
		}
		rows := perfRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, p := range c.Perf {
				if pm, ok := row.Values[p.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		if err := writeCSVTable(&buf, header, table); err != nil {
			return nil, err
		}
	}
	if len(c.Bench) > 0 {
		if wrote {
			buf.WriteByte('\n')
		}
		header := []string{"metric", "unit"}
		for _, bench := range c.Bench {
			header = append(header, bench.Column)
		}
		rows := benchRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, bench := range c.Bench {
				if pm, ok := row.Values[bench.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		if err := writeCSVTable(&buf, header, table); err != nil {
			return nil, err
		}
	}
	if len(c.Tokenizer) > 0 {
		if wrote {
			buf.WriteByte('\n')
		}
		header := []string{"metric", "unit"}
		for _, t := range c.Tokenizer {
			header = append(header, t.Column)
		}
		rows := tokenizerRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, t := range c.Tokenizer {
				if pm, ok := row.Values[t.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		if err := writeCSVTable(&buf, header, table); err != nil {
			return nil, err
		}
	}
	if len(c.ASR) > 0 {
		if wrote {
			buf.WriteByte('\n')
		}
		header := []string{"metric", "unit"}
		for _, a := range c.ASR {
			header = append(header, a.Column)
		}
		rows := asrRows(c)
		table := make([][]string, 0, len(rows))
		for _, row := range rows {
			unit, scale := displayUnit(row.Unit, row)
			r := []string{row.Name, unit}
			for _, a := range c.ASR {
				if pm, ok := row.Values[a.Column]; ok {
					r = append(r, formatPerfCell(pm, unit, scale))
				} else {
					r = append(r, "-")
				}
			}
			table = append(table, r)
		}
		if err := writeCSVTable(&buf, header, table); err != nil {
			return nil, err
		}
	}
	return buf.Bytes(), nil
}

func writeCSVTable(w io.Writer, header []string, rows [][]string) error {
	cw := csv.NewWriter(w)
	if err := cw.Write(header); err != nil {
		return err
	}
	for _, row := range rows {
		safe := make([]string, len(row))
		for i, cell := range row {
			safe[i] = csvSafeCell(cell)
		}
		if err := cw.Write(safe); err != nil {
			return err
		}
	}
	cw.Flush()
	return cw.Error()
}

// csvSafeCell neutralizes spreadsheet formula prefixes in a cell while
// leaving plain numbers and the "-" empty placeholder unchanged.
func csvSafeCell(s string) string {
	if s == "" {
		return s
	}
	switch s[0] {
	case '=', '+', '@', '\t', '\r':
		return "'" + s
	case '-':
		if len(s) > 1 && !(s[1] >= '0' && s[1] <= '9' || s[1] == '.') {
			return "'" + s
		}
	}
	return s
}

// ---- JSON ----

type jsonDocument struct {
	Schema    string           `json:"schema"`
	Quality   []qualityJSON    `json:"quality,omitempty"`
	Perf      []perfJSON       `json:"perf,omitempty"`
	Bench     []benchJSON      `json:"bench,omitempty"`
	Tokenizer []tokenizerJSON  `json:"tokenizer,omitempty"`
	ASR       []asrJSON        `json:"asr,omitempty"`
	Cases     []caseMatrixJSON `json:"cases,omitempty"`
}

type qualityJSON struct {
	Label         string                     `json:"label"`
	Column        string                     `json:"column"`
	File          string                     `json:"file"`
	Suite         string                     `json:"suite"`
	Model         string                     `json:"model"`
	Date          string                     `json:"date"`
	OS            string                     `json:"os"`
	Hardware      eval.Hardware              `json:"hardware"`
	Engine        string                     `json:"engine"`
	EngineVersion string                     `json:"engine_version"`
	Quant         string                     `json:"quant"`
	Backend       string                     `json:"backend"`
	Context       *int                       `json:"context,omitempty"`
	Passed        int                        `json:"passed"`
	Failed        int                        `json:"failed"`
	Total         int                        `json:"total"`
	PassRate      float64                    `json:"pass_rate"`
	PassPct       float64                    `json:"pass_pct"`
	HardChecks    eval.HardChecks            `json:"hard_checks"`
	Tags          map[string]eval.TagSummary `json:"tags"`
	Fingerprint   eval.Fingerprint           `json:"fingerprint"`
}

type perfJSON struct {
	Label       string               `json:"label"`
	Column      string               `json:"column"`
	File        string               `json:"file"`
	Model       string               `json:"model"`
	GeneratedAt string               `json:"generated_at"`
	Fingerprint evalperf.Fingerprint `json:"fingerprint"`
	ModelInfo   evalperf.ModelInfo   `json:"model_info"`
	Metrics     []perfMetricJSON     `json:"metrics"`
	Notes       []string             `json:"notes,omitempty"`
}

type perfMetricJSON struct {
	Name      string  `json:"name"`
	Unit      string  `json:"unit"`
	Direction string  `json:"direction"`
	Tolerance float64 `json:"tolerance"`
	Median    float64 `json:"median"`
	Min       float64 `json:"min"`
	Max       float64 `json:"max"`
	N         int     `json:"n"`
}

type benchJSON struct {
	Label       string               `json:"label"`
	Column      string               `json:"column"`
	File        string               `json:"file"`
	Model       string               `json:"model"`
	GeneratedAt string               `json:"generated_at,omitempty"`
	Legacy      bool                 `json:"legacy,omitempty"`
	Fingerprint evalperf.Fingerprint `json:"fingerprint"`
	ModelInfo   evalperf.ModelInfo   `json:"model_info"`
	Metrics     []perfMetricJSON     `json:"metrics"`
	Notes       []string             `json:"notes,omitempty"`
}

type tokenizerJSON struct {
	Label       string                    `json:"label"`
	Column      string                    `json:"column"`
	File        string                    `json:"file"`
	Model       string                    `json:"model"`
	GeneratedAt string                    `json:"generated_at"`
	Fingerprint evalperf.Fingerprint      `json:"fingerprint"`
	ModelInfo   artifact.Model            `json:"model_info"`
	Corpus      tokenizerbench.CorpusInfo `json:"corpus"`
	Backends    []tokenizerBackendJSON    `json:"backends"`
	Metrics     []perfMetricJSON          `json:"metrics"`
	Notes       []string                  `json:"notes,omitempty"`
}

type tokenizerBackendJSON struct {
	Name    string                         `json:"name"`
	Kind    string                         `json:"kind"`
	Version string                         `json:"version,omitempty"`
	Status  string                         `json:"status"`
	Reason  string                         `json:"reason,omitempty"`
	Summary *tokenizerbench.BackendSummary `json:"summary,omitempty"`
}

type asrJSON struct {
	Label       string                   `json:"label"`
	Column      string                   `json:"column"`
	File        string                   `json:"file"`
	Model       string                   `json:"model"`
	GeneratedAt string                   `json:"generated_at"`
	Fingerprint evalperf.Fingerprint     `json:"fingerprint"`
	ModelInfo   artifact.Model           `json:"model_info"`
	Library     asrbench.Library         `json:"library"`
	Fixtures    []asrbench.FixtureResult `json:"fixtures"`
	Process     asrbench.Process         `json:"process"`
	Metrics     []perfMetricJSON         `json:"metrics"`
	Notes       []string                 `json:"notes,omitempty"`
}

type caseMatrixJSON struct {
	Suite     string              `json:"suite"`
	Baselines []string            `json:"baselines"`
	Rows      []caseMatrixRowJSON `json:"rows"`
}

type caseMatrixRowJSON struct {
	Case   string            `json:"case"`
	Status map[string]string `json:"status"`
}

func renderJSON(c Collection, cases bool) ([]byte, error) {
	doc := jsonDocument{Schema: ReportSchema}
	for _, q := range c.Quality {
		b := q.Baseline
		fp := b.Fingerprint
		backend := configString(fp.Config, "backend")
		if backend == "" {
			backend = configString(fp.Config, "mode")
		}
		pct := 0.0
		if b.Summary.Total > 0 {
			pct = float64(b.Summary.Passed) / float64(b.Summary.Total) * 100
		} else if b.Summary.PassRate != 0 {
			pct = b.Summary.PassRate * 100
		}
		tags := b.Summary.Tags
		if tags == nil {
			tags = map[string]eval.TagSummary{}
		}
		doc.Quality = append(doc.Quality, qualityJSON{
			Label: q.Label, Column: q.Column, File: q.File, Suite: b.Suite, Model: b.Model, Date: b.Date,
			OS: fp.OS, Hardware: fp.Hardware, Engine: fp.Engine, EngineVersion: fp.EngineVersion, Quant: fp.Quant, Backend: backend,
			Context: configInt(fp.Config, "context"),
			Passed:  b.Summary.Passed, Failed: b.Summary.Failed, Total: b.Summary.Total,
			PassRate: b.Summary.PassRate, PassPct: pct, HardChecks: b.Summary.HardChecks, Tags: tags,
			Fingerprint: fp,
		})
	}
	for _, p := range c.Perf {
		r := p.Report
		model := r.Model.Name
		if model == "" {
			model = r.Model.ID
		}
		entry := perfJSON{
			Label: p.Label, Column: p.Column, File: p.File,
			Model: model, GeneratedAt: r.GeneratedAt,
			Fingerprint: r.Fingerprint, ModelInfo: r.Model, Notes: r.Notes,
		}
		for _, m := range perfMetrics(r) {
			entry.Metrics = append(entry.Metrics, perfMetricJSON{
				Name: m.Name, Unit: m.Unit, Direction: m.Direction, Tolerance: m.Tolerance,
				Median: m.Median, Min: m.Min, Max: m.Max, N: m.N,
			})
		}
		doc.Perf = append(doc.Perf, entry)
	}
	for _, b := range c.Bench {
		r := b.Report
		model := r.Model.Name
		if model == "" {
			model = r.Model.Repo
		}
		if model == "" {
			model = r.Fingerprint.ModelName
		}
		entry := benchJSON{
			Label: b.Label, Column: b.Column, File: b.File,
			Model: model, GeneratedAt: r.GeneratedAt, Legacy: r.Legacy,
			Fingerprint: r.Fingerprint, ModelInfo: r.Model, Notes: r.Notes,
		}
		for _, m := range benchMetrics(r) {
			entry.Metrics = append(entry.Metrics, perfMetricJSON{
				Name: m.Name, Unit: m.Unit, Direction: m.Direction, Tolerance: m.Tolerance,
				Median: m.Median, Min: m.Min, Max: m.Max, N: m.N,
			})
		}
		doc.Bench = append(doc.Bench, entry)
	}
	for _, t := range c.Tokenizer {
		r := t.Report
		model := r.Model.Name
		if model == "" {
			model = r.Model.ID
		}
		entry := tokenizerJSON{
			Label: t.Label, Column: t.Column, File: t.File,
			Model: model, GeneratedAt: r.GeneratedAt,
			Fingerprint: r.Fingerprint, ModelInfo: r.Model, Corpus: r.Corpus,
			Notes: r.Notes,
		}
		for _, b := range r.Backends {
			entry.Backends = append(entry.Backends, tokenizerBackendJSON{
				Name: b.Name, Kind: b.Kind, Version: b.Version, Status: b.Status, Reason: b.Reason, Summary: b.Summary,
			})
		}
		for _, m := range tokenizerMetrics(r) {
			entry.Metrics = append(entry.Metrics, perfMetricJSON{
				Name: m.Name, Unit: m.Unit, Direction: m.Direction, Tolerance: m.Tolerance,
				Median: m.Median, Min: m.Min, Max: m.Max, N: m.N,
			})
		}
		doc.Tokenizer = append(doc.Tokenizer, entry)
	}
	for _, a := range c.ASR {
		r := a.Report
		model := r.Model.Name
		if model == "" {
			model = r.Model.ID
		}
		entry := asrJSON{
			Label: a.Label, Column: a.Column, File: a.File,
			Model: model, GeneratedAt: r.GeneratedAt,
			Fingerprint: r.Fingerprint, ModelInfo: r.Model,
			Library: r.Library, Fixtures: r.Fixtures, Process: r.Process,
			Notes: r.Notes,
		}
		for _, m := range asrMetrics(r) {
			entry.Metrics = append(entry.Metrics, perfMetricJSON{
				Name: m.Name, Unit: m.Unit, Direction: m.Direction, Tolerance: m.Tolerance,
				Median: m.Median, Min: m.Min, Max: m.Max, N: m.N,
			})
		}
		doc.ASR = append(doc.ASR, entry)
	}
	if cases && len(c.Quality) > 0 {
		for _, m := range buildCaseMatrices(c) {
			jm := caseMatrixJSON{Suite: m.Suite, Baselines: m.Columns}
			for _, r := range m.Rows {
				jm.Rows = append(jm.Rows, caseMatrixRowJSON{Case: r.Case, Status: r.Status})
			}
			doc.Cases = append(doc.Cases, jm)
		}
	}
	data, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

// errNoFiles is returned by the CLI when default discovery finds no baselines.
var errNoFiles = errors.New("no baseline files found")

// DefaultFiles resolves the default baseline locations, returning an error
// when neither eval/baselines/*.json nor eval/perf/*.json matches anything.
func DefaultFiles() ([]string, error) {
	files, err := Expand(DefaultPatterns, false)
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("%w in %s or %s", errNoFiles, DefaultPatterns[0], DefaultPatterns[1])
	}
	return files, nil
}
