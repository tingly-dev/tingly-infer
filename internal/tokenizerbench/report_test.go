package tokenizerbench

import (
	"encoding/json"
	"flag"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
)

var updateGolden = flag.Bool("update", false, "rewrite testdata golden files")

func testCorpus() *Corpus {
	return &Corpus{
		Schema: CorpusSchema,
		Cases: []Case{
			{ID: "cjk/plain", Bucket: "cjk", Text: "今天天气真好。"},
			{ID: "english/prose", Bucket: "english", Text: "The quick brown fox."},
			{ID: "chat/simple", Bucket: "chat", Segments: []Segment{{Text: "<|im_start|>user\n", Special: true}, {Text: "hi"}}},
		},
	}
}

func fixedStat(v float64, n int) Stat {
	return Stat{Median: v, Min: v * 0.9, Max: v * 1.1, N: n}
}

func fixedMetrics(tokens, ops int, nsPerOp float64, allocs bool) Metrics {
	nsTok := nsPerOp / float64(tokens)
	m := Metrics{
		OpsPerRep:       ops,
		TokensPerOp:     tokens,
		NsPerOp:         fixedStat(nsPerOp, 2),
		NsPerToken:      fixedStat(nsTok, 2),
		TokensPerSecond: fixedStat(float64(tokens)/(nsPerOp/1e9), 2),
		Reps: []Rep{
			{Ops: ops, NsPerOp: nsPerOp * 0.9, NsPerToken: nsTok * 0.9, TokensPerSecond: float64(tokens) / (nsPerOp * 0.9 / 1e9)},
			{Ops: ops, NsPerOp: nsPerOp * 1.1, NsPerToken: nsTok * 1.1, TokensPerSecond: float64(tokens) / (nsPerOp * 1.1 / 1e9)},
		},
	}
	if allocs {
		a := fixedStat(2, 2)
		b := fixedStat(64, 2)
		m.AllocsPerOp = &a
		m.AllocBytesPerOp = &b
	}
	return m
}

func fixedReport() Report {
	c := testCorpus()
	tok := BackendResult{
		Name: BackendTokenizer, Kind: "go-pure", Version: "v1", Status: StatusOK,
		PeakRSSBytes: 32 << 20, AllocSource: "go-memstats",
		Cases: []CaseResult{
			{ID: "cjk/plain", Bucket: "cjk", Kind: "text", InputBytes: 18, Tokens: 6, EncodeSHA256: strings.Repeat("a", 64), DecodeSHA256: strings.Repeat("b", 64), Encode: fixedMetrics(6, 10, 900, true), Decode: fixedMetrics(6, 10, 120, true), Parity: ParityReference, DecodeParity: ParityReference},
			{ID: "english/prose", Bucket: "english", Kind: "text", InputBytes: 20, Tokens: 5, EncodeSHA256: strings.Repeat("c", 64), DecodeSHA256: strings.Repeat("d", 64), Encode: fixedMetrics(5, 10, 800, true), Decode: fixedMetrics(5, 10, 100, true), Parity: ParityReference, DecodeParity: ParityReference},
			{ID: "chat/simple", Bucket: "chat", Kind: "segments", InputBytes: 20, Tokens: 7, EncodeSHA256: strings.Repeat("e", 64), DecodeSHA256: strings.Repeat("f", 64), Encode: fixedMetrics(7, 10, 700, true), Decode: fixedMetrics(7, 10, 90, true), Parity: ParityReference, DecodeParity: ParityReference},
		},
	}
	SummarizeBackend(&tok, c)
	legacy := BackendResult{
		Name: BackendGoInfer, Kind: "go-legacy", Version: "v0.27.0", Status: StatusDeclined,
		Reason: `GGUF tokenizer.ggml.pre="smollm" is not a known pre-tokenizer`,
	}
	SummarizeBackend(&legacy, c)
	model := artifact.Model{
		Name: "qwen2.5-0.5b", ID: "qwen2.5-0.5b-instruct", Architecture: "qwen2", Family: "qwen2",
		SHA256: strings.Repeat("1", 64), Quantization: "Q8_0", FileBytes: 123456789, FileMiB: 117.737,
		Repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF", Revision: strings.Repeat("2", 40), File: "model.gguf",
	}
	host := artifact.Host{
		OS: "linux", OSVersion: "Test Linux 1.0", Arch: "amd64",
		CPUModel: "Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz", Cores: 80, RAMBytes: 1 << 33,
		LoadAvg: []float64{1, 2, 3},
	}
	cfg := map[string]any{
		"threads": 1, "warmups": 2, "repetitions": 2, "target_ms": 20, "max_ops": 4096,
		"backends": []string{BackendTokenizer, BackendGoInfer}, "tokenizer_version": "v1",
		"goinfer_version": "v0.27.0", "llama_version": "b13368",
		"hf_tokenizers_version": "", "corpus_sha256": strings.Repeat("3", 64),
	}
	versions := map[string]string{"tokenizer": "v1", "goinfer": "v0.27.0", "llama": "b13368"}
	date := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	fp := BuildFingerprint(model, cfg, versions, "go1.27.0 goinfer=v0.27.0 llama.cpp=b13368 tokenizer=v1", true, date, []float64{1, 2, 3}, []float64{1.5, 2, 3}, &host)
	// BuildFingerprint takes the Go patch release from the host, but CI
	// resolves go.mod's go1.27.0 while developers may run a newer patch. Pin
	// it so the golden measures the marshal contract, not the toolchain.
	fp.GoVersion = "go1.27.0"
	return Report{
		Schema:      Schema,
		GeneratedAt: date.Format(time.RFC3339),
		Fingerprint: fp,
		Model:       model,
		Corpus:      CorpusInfo{Path: "benchmark/tokenizer/corpus.json", SHA256: strings.Repeat("3", 64), Cases: 3, Buckets: []string{"cjk", "english", "chat"}},
		Backends:    []BackendResult{tok, legacy},
		Notes:       []string{"fixture note"},
	}
}

func TestReportMarshalDeterministicGolden(t *testing.T) {
	r := fixedReport()
	if err := r.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	data, err := MarshalReport(r)
	if err != nil {
		t.Fatal(err)
	}
	again, err := MarshalReport(r)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != string(again) {
		t.Fatal("MarshalReport is not deterministic")
	}
	golden := filepath.Join("testdata", "report.golden.json")
	if *updateGolden {
		if err := os.MkdirAll("testdata", 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(golden, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(golden)
	if err != nil {
		t.Fatalf("read golden (run go test ./internal/tokenizerbench -update): %v", err)
	}
	if string(data) != string(want) {
		t.Fatalf("report JSON differs from %s\n--- got ---\n%s\n--- want ---\n%s", golden, data, want)
	}
	parsed, err := ParseReport(data)
	if err != nil {
		t.Fatalf("ParseReport: %v", err)
	}
	if parsed.Schema != Schema || len(parsed.Backends) != 2 || parsed.Backends[0].Summary == nil {
		t.Fatalf("parsed report = %+v", parsed)
	}
	if got := parsed.Backends[0].Summary.Encode.TokensPerSecond; got <= 0 {
		t.Fatalf("summary encode throughput = %v", got)
	}
	if got := DefaultOutputPath(r); got != "eval/perf/qwen2.5-0.5b.xeon-e5-2698-v4-tokenizer-v1-1t.json" {
		t.Fatalf("DefaultOutputPath = %q", got)
	}
}

func TestReportValidateRejectsBadMetadata(t *testing.T) {
	cases := []struct {
		name string
		mut  func(*Report)
		want string
	}{
		{"schema", func(r *Report) { r.Schema = "tingly-infer/tokenizer-bench-v9" }, "unsupported tokenizer benchmark schema"},
		{"fingerprint", func(r *Report) { r.Fingerprint.Engine = "" }, "fingerprint is missing"},
		{"corpus", func(r *Report) { r.Corpus.SHA256 = "" }, "incomplete corpus"},
		{"duplicate backend", func(r *Report) { r.Backends[1].Name = r.Backends[0].Name }, "duplicate backend"},
		{"unknown status", func(r *Report) { r.Backends[0].Status = "weird" }, "unknown status"},
		{"nil summary", func(r *Report) { r.Backends[0].Summary = nil }, "no summary"},
		{"parity sum", func(r *Report) { r.Backends[0].Summary.Parity.Matched-- }, "parity counts do not add up"},
		{"case count", func(r *Report) { r.Backends[0].Cases = r.Backends[0].Cases[:1] }, "recorded 1 cases"},
		{"bad metrics", func(r *Report) { r.Backends[0].Cases[0].Encode.TokensPerOp = 99 }, "token count mismatch"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := fixedReport()
			tc.mut(&r)
			err := r.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Validate() = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestParseReportRejectsUnknownSchema(t *testing.T) {
	raw, err := json.Marshal(map[string]any{"schema": "tingly-infer/something-v1"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ParseReport(raw); err == nil || !strings.Contains(err.Error(), "unsupported tokenizer benchmark schema") {
		t.Fatalf("ParseReport err = %v", err)
	}
}

func TestSummarizeBackendAggregates(t *testing.T) {
	c := testCorpus()
	b := BackendResult{
		Name: BackendGoInfer, Kind: "go-legacy", Status: StatusDeclined,
	}
	SummarizeBackend(&b, c)
	if b.Summary == nil || b.Summary.Parity.Cases != 3 || b.Summary.Parity.Declined != 3 || b.Summary.Encode.Tokens != 0 {
		t.Fatalf("declined summary = %+v", b.Summary)
	}

	b = BackendResult{
		Name: BackendTokenizer, Status: StatusOK,
		Cases: []CaseResult{
			{ID: "english/prose", Bucket: "english", Tokens: 5, Encode: fixedMetrics(5, 10, 500, true), Decode: fixedMetrics(5, 10, 100, true), Parity: ParityMatch, DecodeParity: ParityMatch},
			{ID: "cjk/plain", Bucket: "cjk", Tokens: 15, Encode: fixedMetrics(15, 10, 900, true), Decode: fixedMetrics(15, 10, 300, true), Parity: ParityMismatch, DecodeParity: ParityMismatch},
		},
	}
	SummarizeBackend(&b, c)
	// Cases are re-ordered into corpus order and the missing case is skipped.
	if len(b.Cases) != 2 || b.Cases[0].ID != "cjk/plain" || b.Cases[1].ID != "english/prose" {
		t.Fatalf("ordered cases = %+v", b.Cases)
	}
	s := b.Summary
	p := s.Parity
	if p.Cases != 3 || p.Matched != 1 || p.Mismatched != 1 || p.Skipped != 1 || p.Declined != 0 {
		t.Fatalf("parity = %+v", p)
	}
	if p.DecodeMatched != 1 || p.DecodeMismatched != 1 {
		t.Fatalf("decode parity = %+v", p)
	}
	// Aggregate = sum of per-case median ns/op over sum of tokens.
	if s.Tokens != 20 || s.Encode.Cases != 2 {
		t.Fatalf("summary tokens/cases = %+v", s)
	}
	wantNS := (900.0 + 500.0) / 20.0
	if got := s.Encode.NsPerToken; got != wantNS {
		t.Fatalf("encode ns/token = %v, want %v", got, wantNS)
	}
	wantDec := (300.0 + 100.0) / 20.0
	if got := s.Decode.NsPerToken; got != wantDec {
		t.Fatalf("decode ns/token = %v, want %v", got, wantDec)
	}
	if s.Encode.AllocsPerToken == nil || *s.Encode.AllocsPerToken != (2.0+2.0)/20.0 {
		t.Fatalf("allocs/token = %v", s.Encode.AllocsPerToken)
	}
	if s.Encode.AllocBytesPerToken == nil || *s.Encode.AllocBytesPerToken != (64.0+64.0)/20.0 {
		t.Fatalf("alloc bytes/token = %v", s.Encode.AllocBytesPerToken)
	}
	if len(s.Buckets) != 2 || s.Buckets[0].Bucket != "cjk" || s.Buckets[1].Bucket != "english" {
		t.Fatalf("buckets = %+v", s.Buckets)
	}
	if got, want := s.Buckets[0].Encode.TokensPerSecond, 15.0/(900.0/1e9); math.Abs(got-want) > want*1e-9 {
		t.Fatalf("cjk tokens/s = %v, want %v", got, want)
	}

	// A backend without allocation accounting omits the alloc fields.
	b = BackendResult{
		Name: BackendHF, Status: StatusOK,
		Cases: []CaseResult{
			{ID: "cjk/plain", Bucket: "cjk", Tokens: 6, Encode: fixedMetrics(6, 10, 600, false), Decode: fixedMetrics(6, 10, 60, false),
				EncodeSHA256: "x", DecodeSHA256: "y"},
			{ID: "english/prose", Bucket: "english", Tokens: 5, Encode: fixedMetrics(5, 10, 500, false), Decode: fixedMetrics(5, 10, 50, false),
				EncodeSHA256: "x", DecodeSHA256: "y"},
			{ID: "chat/simple", Bucket: "chat", Tokens: 7, Encode: fixedMetrics(7, 10, 700, false), Decode: fixedMetrics(7, 10, 70, false),
				EncodeSHA256: "x", DecodeSHA256: "y"},
		},
	}
	SummarizeBackend(&b, c)
	if b.Summary.Parity.Matched != 0 || b.Summary.Parity.Skipped != 3 || b.Summary.Encode.AllocsPerToken != nil {
		t.Fatalf("hf summary = %+v", b.Summary)
	}

	// Missing case results plus unverified parity must still add up to the
	// corpus size, and encode-only allocation accounting must not leak zero
	// allocation fields into the decode aggregate.
	b = BackendResult{
		Name: BackendTokenizer, Status: StatusOK,
		Cases: []CaseResult{
			{ID: "cjk/plain", Bucket: "cjk", Kind: "text", Tokens: 6,
				EncodeSHA256: strings.Repeat("a", 64), DecodeSHA256: strings.Repeat("b", 64),
				Encode: fixedMetrics(6, 10, 600, true), Decode: fixedMetrics(6, 10, 60, false),
				Parity: ParityReference, DecodeParity: ParityUnverified},
		},
	}
	SummarizeBackend(&b, c)
	p = b.Summary.Parity
	if p.Cases != 3 || p.Matched != 1 || p.Skipped != 2 {
		t.Fatalf("partial parity = %+v", p)
	}
	if b.Summary.Encode.AllocsPerToken == nil {
		t.Fatalf("encode allocs missing: %+v", b.Summary.Encode)
	}
	if b.Summary.Decode.AllocsPerToken != nil || b.Summary.Decode.AllocBytesPerToken != nil {
		t.Fatalf("decode allocs leaked from encode: %+v", b.Summary.Decode)
	}
	// A report with an intentionally skipped case is writable and re-readable.
	r := fixedReport()
	r.Backends = []BackendResult{b}
	if err := r.Validate(); err != nil {
		t.Fatalf("Validate partial status-ok report: %v", err)
	}
}
