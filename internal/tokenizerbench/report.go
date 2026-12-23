package tokenizerbench

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/atomicfile"
	"github.com/tingly-dev/tingly-infer/limitread"
)

// Schema identifies the tokenizer benchmark artifact format.
const Schema = artifact.TokenizerBenchSchema

// Backend status values.
const (
	StatusOK          = "ok"
	StatusDeclined    = "declined"
	StatusUnavailable = "unavailable"
	StatusFailed      = "failed"
)

// Parity values recorded per case.
const (
	ParityReference  = "reference"
	ParityMatch      = "match"
	ParityMismatch   = "mismatch"
	ParityUnverified = "unverified"
)

// Backend names used by the harness.
const (
	BackendTokenizer = "tokenizer"
	BackendGoInfer   = "goinfer"
	BackendLlama     = "llama"
	BackendHF        = "hf-tokenizers"
)

// Stat is a median with the observed range across repetitions.
type Stat struct {
	Median float64 `json:"median"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
	N      int     `json:"n"`
}

// NewStat computes median/min/max for vals. An empty slice returns the zero
// Stat. The slice is not modified.
func NewStat(vals []float64) Stat {
	if len(vals) == 0 {
		return Stat{}
	}
	sorted := append([]float64(nil), vals...)
	sort.Float64s(sorted)
	mid := len(sorted) / 2
	median := sorted[mid]
	if len(sorted)%2 == 0 {
		median = (sorted[mid-1] + sorted[mid]) / 2
	}
	return Stat{Median: median, Min: sorted[0], Max: sorted[len(sorted)-1], N: len(sorted)}
}

// Rep is one recorded repetition of an operation loop.
type Rep struct {
	Ops             int     `json:"ops"`
	NsPerOp         float64 `json:"ns_per_op"`
	NsPerToken      float64 `json:"ns_per_token"`
	TokensPerSecond float64 `json:"tokens_per_second"`
	AllocsPerOp     float64 `json:"allocs_per_op,omitempty"`
	AllocBytesPerOp float64 `json:"alloc_bytes_per_op,omitempty"`
}

// Metrics aggregates the repetitions of one operation (encode or decode) on
// one case. OpsPerRep is the calibrated loop count; TokensPerOp is fixed by
// the case and backend ids. AllocsPerOp and AllocBytesPerOp are present only
// when the backend reports memory accounting (Go runtime MemStats); native
// llama.cpp and Python tokenizer allocations are not included.
type Metrics struct {
	OpsPerRep       int   `json:"ops_per_rep"`
	TokensPerOp     int   `json:"tokens_per_op"`
	NsPerOp         Stat  `json:"ns_per_op"`
	NsPerToken      Stat  `json:"ns_per_token"`
	TokensPerSecond Stat  `json:"tokens_per_second"`
	AllocsPerOp     *Stat `json:"allocs_per_op,omitempty"`
	AllocBytesPerOp *Stat `json:"alloc_bytes_per_op,omitempty"`
	Reps            []Rep `json:"reps,omitempty"`
}

// Valid reports whether the metrics carry at least one usable timing sample.
func (m Metrics) Valid() bool {
	return m.OpsPerRep > 0 && m.TokensPerOp > 0 && m.NsPerOp.N > 0 && m.NsPerToken.N > 0 && m.TokensPerSecond.N > 0
}

// CaseResult is one backend's measurement of one corpus case.
type CaseResult struct {
	ID           string  `json:"id"`
	Bucket       string  `json:"bucket"`
	Kind         string  `json:"kind"`
	InputBytes   int     `json:"input_bytes"`
	DecodedBytes int     `json:"decoded_bytes,omitempty"`
	Tokens       int     `json:"tokens"`
	EncodeSHA256 string  `json:"encode_ids_sha256"`
	DecodeSHA256 string  `json:"decode_text_sha256"`
	Encode       Metrics `json:"encode"`
	Decode       Metrics `json:"decode"`
	Parity       string  `json:"parity,omitempty"`
	DecodeParity string  `json:"decode_parity,omitempty"`
}

// ParitySummary counts corpus cases by parity outcome. For every backend the
// four outcome buckets add up to Cases.
type ParitySummary struct {
	Cases            int `json:"cases"`
	Matched          int `json:"matched"`
	Mismatched       int `json:"mismatched"`
	Declined         int `json:"declined"`
	Skipped          int `json:"skipped"`
	DecodeMatched    int `json:"decode_matched,omitempty"`
	DecodeMismatched int `json:"decode_mismatched,omitempty"`
}

// Aggregate is a corpus- or bucket-level throughput aggregate: the sum of
// per-case median operation times over the sum of tokens, so it equals the
// time to tokenize one pass of the bucket/corpus.
type Aggregate struct {
	Cases              int      `json:"cases"`
	Tokens             int      `json:"tokens"`
	NsPerToken         float64  `json:"ns_per_token"`
	TokensPerSecond    float64  `json:"tokens_per_second"`
	AllocsPerToken     *float64 `json:"allocs_per_token,omitempty"`
	AllocBytesPerToken *float64 `json:"alloc_bytes_per_token,omitempty"`
}

// BucketSummary aggregates one bucket for one backend.
type BucketSummary struct {
	Bucket string    `json:"bucket"`
	Cases  int       `json:"cases"`
	Tokens int       `json:"tokens"`
	Encode Aggregate `json:"encode"`
	Decode Aggregate `json:"decode"`
}

// BackendSummary is the backend-level roll-up reported alongside the per-case
// measurements.
type BackendSummary struct {
	Parity  ParitySummary   `json:"parity"`
	Tokens  int             `json:"tokens"`
	Encode  Aggregate       `json:"encode"`
	Decode  Aggregate       `json:"decode"`
	Buckets []BucketSummary `json:"buckets,omitempty"`
}

// BackendResult is one tokenizer implementation's measurement on the corpus.
type BackendResult struct {
	Name         string          `json:"name"`
	Kind         string          `json:"kind"`
	Version      string          `json:"version,omitempty"`
	Status       string          `json:"status"`
	Reason       string          `json:"reason,omitempty"`
	PeakRSSBytes uint64          `json:"peak_rss_bytes,omitempty"`
	AllocSource  string          `json:"alloc_source,omitempty"`
	Summary      *BackendSummary `json:"summary,omitempty"`
	Cases        []CaseResult    `json:"cases,omitempty"`
}

// CorpusInfo records the corpus identity inside a report.
type CorpusInfo struct {
	Path    string   `json:"path,omitempty"`
	SHA256  string   `json:"sha256"`
	Cases   int      `json:"cases"`
	Buckets []string `json:"buckets"`
}

// Report is the committed tokenizer benchmark artifact: a shared fingerprint
// (model, machine, versions, config), the corpus identity, and every backend's
// per-case measurements and parity roll-up.
type Report struct {
	Schema      string               `json:"schema"`
	GeneratedAt string               `json:"generated_at"`
	Fingerprint artifact.Fingerprint `json:"fingerprint"`
	Model       artifact.Model       `json:"model"`
	Corpus      CorpusInfo           `json:"corpus"`
	Backends    []BackendResult      `json:"backends"`
	Notes       []string             `json:"notes,omitempty"`
}

// Validate checks the report structure and the shared fingerprint.
func (r Report) Validate() error {
	if r.Schema != Schema {
		return fmt.Errorf("unsupported tokenizer benchmark schema %q (want %q)", r.Schema, Schema)
	}
	if err := r.Fingerprint.Validate(); err != nil {
		return fmt.Errorf("tokenizer benchmark report: %w", err)
	}
	if r.Model.Name == "" && r.Model.ID == "" {
		return errors.New("tokenizer benchmark report: missing model description")
	}
	if r.GeneratedAt == "" {
		return errors.New("tokenizer benchmark report: missing generated_at")
	}
	if r.Corpus.SHA256 == "" || r.Corpus.Cases <= 0 || len(r.Corpus.Buckets) == 0 {
		return errors.New("tokenizer benchmark report: incomplete corpus block")
	}
	if len(r.Backends) == 0 {
		return errors.New("tokenizer benchmark report: no backends recorded")
	}
	seen := map[string]bool{}
	for _, b := range r.Backends {
		if b.Name == "" {
			return errors.New("tokenizer benchmark report: backend with empty name")
		}
		if seen[b.Name] {
			return fmt.Errorf("tokenizer benchmark report: duplicate backend %q", b.Name)
		}
		seen[b.Name] = true
		switch b.Status {
		case StatusOK, StatusDeclined, StatusUnavailable, StatusFailed:
		default:
			return fmt.Errorf("tokenizer benchmark report: backend %q has unknown status %q", b.Name, b.Status)
		}
		if b.Summary == nil {
			return fmt.Errorf("tokenizer benchmark report: backend %q has no summary", b.Name)
		}
		p := b.Summary.Parity
		if p.Cases != r.Corpus.Cases {
			return fmt.Errorf("tokenizer benchmark report: backend %q parity cases %d != corpus cases %d", b.Name, p.Cases, r.Corpus.Cases)
		}
		if p.Matched+p.Mismatched+p.Declined+p.Skipped != p.Cases {
			return fmt.Errorf("tokenizer benchmark report: backend %q parity counts do not add up", b.Name)
		}
		if b.Status == StatusOK {
			if len(b.Cases) > r.Corpus.Cases {
				return fmt.Errorf("tokenizer benchmark report: backend %q recorded %d cases, want at most %d", b.Name, len(b.Cases), r.Corpus.Cases)
			}
			if p.Matched+p.Mismatched > len(b.Cases) {
				return fmt.Errorf("tokenizer benchmark report: backend %q recorded %d cases but parity claims %d matched/mismatched", b.Name, len(b.Cases), p.Matched+p.Mismatched)
			}
		}
		for _, c := range b.Cases {
			if c.ID == "" || c.Bucket == "" || c.Kind == "" || c.Tokens <= 0 {
				return fmt.Errorf("tokenizer benchmark report: backend %q has incomplete case result %q", b.Name, c.ID)
			}
			if !c.Encode.Valid() || !c.Decode.Valid() {
				return fmt.Errorf("tokenizer benchmark report: backend %q case %q has invalid metrics", b.Name, c.ID)
			}
			if c.Encode.TokensPerOp != c.Tokens || c.Decode.TokensPerOp != c.Tokens {
				return fmt.Errorf("tokenizer benchmark report: backend %q case %q token count mismatch", b.Name, c.ID)
			}
		}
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

// ParseReport decodes and validates a tokenizer benchmark report.
func ParseReport(data []byte) (Report, error) {
	var r Report
	if err := json.Unmarshal(data, &r); err != nil {
		return Report{}, fmt.Errorf("parse tokenizer benchmark report: %w", err)
	}
	if err := r.Validate(); err != nil {
		return Report{}, err
	}
	return r, nil
}

// ReadReport reads and parses one report file.
func ReadReport(path string) (Report, error) {
	data, err := limitread.File(path, 64<<20)
	if err != nil {
		return Report{}, err
	}
	return ParseReport(data)
}

// WriteReport validates and writes the report JSON, creating parent
// directories.
func WriteReport(path string, r Report) error {
	if err := r.Validate(); err != nil {
		return err
	}
	data, err := MarshalReport(r)
	if err != nil {
		return err
	}
	if dir := filepath.Dir(path); dir != "." && dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return atomicfile.WriteFile(path, data, 0o644)
}

// ConfigInt reads an integer configuration value stored in a fingerprint
// config map (also after a JSON round trip).
func ConfigInt(cfg map[string]any, key string) int {
	v, ok := cfg[key]
	if !ok || v == nil {
		return 0
	}
	switch t := v.(type) {
	case int:
		return t
	case int64:
		return int(t)
	case float64:
		return int(t)
	case json.Number:
		n, err := t.Int64()
		if err == nil {
			return int(n)
		}
	}
	return 0
}

// DefaultOutputPath returns the versioned eval/perf path for a report:
// eval/perf/<model>.<hardware>-tokenizer-<version>-<threads>t.json.
func DefaultOutputPath(r Report) string {
	threads := ConfigInt(r.Fingerprint.Config, "threads")
	if threads <= 0 {
		threads = 1
	}
	return artifact.PerfOutputPath(r.Model.Name, r.Fingerprint, threads)
}

// SummarizeBackend fills b.Summary from b.Cases and corpus. For backends that
// did not complete a measurement all corpus cases are counted as declined,
// skipped or failed.
func SummarizeBackend(b *BackendResult, corpus *Corpus) {
	total := len(corpus.Cases)
	if b.Status != StatusOK {
		p := ParitySummary{Cases: total}
		switch b.Status {
		case StatusDeclined:
			p.Declined = total
		default:
			p.Skipped = total
		}
		b.Summary = &BackendSummary{Parity: p}
		return
	}
	byID := make(map[string]CaseResult, len(b.Cases))
	for _, c := range b.Cases {
		byID[c.ID] = c
	}
	ordered := make([]CaseResult, 0, len(corpus.Cases))
	for _, tc := range corpus.Cases {
		if c, ok := byID[tc.ID]; ok {
			ordered = append(ordered, c)
		}
	}
	b.Cases = ordered

	sum := BackendSummary{}
	sum.Parity.Cases = total
	type agg struct {
		cases         int
		tokens        int
		encNS         float64
		decNS         float64
		encAllocs     float64
		encBytes      float64
		decAllocs     float64
		decBytes      float64
		encAllocsSeen bool
		decAllocsSeen bool
	}
	totalAgg := agg{}
	byBucket := map[string]*agg{}
	for _, bkt := range corpus.Buckets() {
		byBucket[bkt] = &agg{}
	}
	for _, c := range b.Cases {
		switch c.Parity {
		case ParityReference, ParityMatch:
			sum.Parity.Matched++
		case ParityMismatch:
			sum.Parity.Mismatched++
		default:
			// Empty or unverified parity means the case was not compared.
			sum.Parity.Skipped++
		}
		switch c.DecodeParity {
		case ParityReference, ParityMatch:
			sum.Parity.DecodeMatched++
		case ParityMismatch:
			sum.Parity.DecodeMismatched++
		}
		addAgg := func(a *agg) {
			a.cases++
			a.tokens += c.Tokens
			a.encNS += c.Encode.NsPerOp.Median
			a.decNS += c.Decode.NsPerOp.Median
			if c.Encode.AllocsPerOp != nil {
				a.encAllocsSeen = true
				a.encAllocs += c.Encode.AllocsPerOp.Median
				if c.Encode.AllocBytesPerOp != nil {
					a.encBytes += c.Encode.AllocBytesPerOp.Median
				}
			}
			if c.Decode.AllocsPerOp != nil {
				a.decAllocsSeen = true
				a.decAllocs += c.Decode.AllocsPerOp.Median
				if c.Decode.AllocBytesPerOp != nil {
					a.decBytes += c.Decode.AllocBytesPerOp.Median
				}
			}
		}
		addAgg(&totalAgg)
		if a, ok := byBucket[c.Bucket]; ok {
			addAgg(a)
		}
	}
	// Any corpus case missing from CaseResults counts as skipped so the parity
	// outcomes always add up to the corpus size.
	measured := len(b.Cases)
	if measured < total {
		sum.Parity.Skipped += total - measured
	}
	aggregate := func(a agg, ns, allocs, bytes float64, seen bool) Aggregate {
		out := Aggregate{
			Cases: a.cases, Tokens: a.tokens,
			NsPerToken:      perToken(ns, a.tokens),
			TokensPerSecond: perSecond(ns, a.tokens),
		}
		if seen && a.tokens > 0 {
			apt := allocs / float64(a.tokens)
			bpt := bytes / float64(a.tokens)
			out.AllocsPerToken = &apt
			out.AllocBytesPerToken = &bpt
		}
		return out
	}
	sum.Tokens = totalAgg.tokens
	sum.Encode = aggregate(totalAgg, totalAgg.encNS, totalAgg.encAllocs, totalAgg.encBytes, totalAgg.encAllocsSeen)
	sum.Decode = aggregate(totalAgg, totalAgg.decNS, totalAgg.decAllocs, totalAgg.decBytes, totalAgg.decAllocsSeen)
	for _, bkt := range corpus.Buckets() {
		a := byBucket[bkt]
		if a.cases == 0 {
			continue
		}
		sum.Buckets = append(sum.Buckets, BucketSummary{
			Bucket: bkt,
			Cases:  a.cases,
			Tokens: a.tokens,
			Encode: aggregate(*a, a.encNS, a.encAllocs, a.encBytes, a.encAllocsSeen),
			Decode: aggregate(*a, a.decNS, a.decAllocs, a.decBytes, a.decAllocsSeen),
		})
	}
	b.Summary = &sum
}

func perToken(ns float64, tokens int) float64 {
	if tokens <= 0 || ns <= 0 || math.IsNaN(ns) || math.IsInf(ns, 0) {
		return 0
	}
	return ns / float64(tokens)
}

func perSecond(ns float64, tokens int) float64 {
	if tokens <= 0 || ns <= 0 || math.IsNaN(ns) || math.IsInf(ns, 0) {
		return 0
	}
	return float64(tokens) / (ns / 1e9)
}

// BuildFingerprint assembles the shared self-describing provenance block for a
// tokenizer benchmark run. versions carries the recorded backend/library
// versions (tokenizer, goinfer, llama, hf_tokenizers) that also appear in the
// runtime version string.
func BuildFingerprint(model artifact.Model, cfg map[string]any, versions map[string]string, runtimeVersion string, sharedHost bool, date time.Time, loadStart, loadEnd []float64, host *artifact.Host) artifact.Fingerprint {
	if len(loadStart) == 0 {
		loadStart = artifact.LoadAvg()
	}
	if len(loadEnd) == 0 {
		loadEnd = artifact.LoadAvg()
	}
	moduleVersion := versions["goinfer"]
	if moduleVersion == "unknown" {
		moduleVersion = ""
	}
	return artifact.Build(artifact.BuildInput{
		Model:          model,
		Engine:         BackendTokenizer,
		EngineVersion:  versions["tokenizer"],
		ModuleVersion:  moduleVersion,
		RuntimeVersion: runtimeVersion,
		Config:         cfg,
		GPU:            "none",
		SharedHost:     sharedHost,
		Date:           date,
		LoadAvgStart:   loadStart,
		LoadAvgEnd:     loadEnd,
		Host:           host,
	})
}
