package sampling

// Recorded equivalence with GoInfer's sampler, the implementation this
// package replaced. testdata/goinfer_streams.json holds, for every stream
// below, a SHA-256 over what GoInfer v0.27.0 returned (token, logprob and top
// alternatives, bit for bit, plus the error flag), recorded before the module
// was dropped. A change that alters any of them changes what users' seeds
// draw. See testdata/README.md.

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

// rowKind shapes a synthetic logit row like the ones decoding sees.
type rowKind int

const (
	rowSpread rowKind = iota // wide, roughly normal logits
	rowPeaked                // one or two dominant tokens
	rowFlat                  // near-uniform, many ties after rounding
	rowMasked                // most entries -Inf, as a grammar mask leaves them
	rowTies                  // integer logits, many exact ties
)

func makeRow(r *rand.Rand, n int, kind rowKind) []float32 {
	row := make([]float32, n)
	for i := range row {
		switch kind {
		case rowSpread:
			row[i] = float32(r.NormFloat64() * 4)
		case rowPeaked:
			row[i] = float32(r.NormFloat64())
		case rowFlat:
			row[i] = float32(r.NormFloat64() * 1e-3)
		case rowMasked:
			row[i] = float32(math.Inf(-1))
		case rowTies:
			row[i] = float32(r.Intn(4))
		}
	}
	switch kind {
	case rowPeaked:
		row[r.Intn(n)] += 15
		row[r.Intn(n)] += 14
	case rowMasked:
		for range max(1, n/50) {
			row[r.Intn(n)] = float32(r.NormFloat64() * 3)
		}
	}
	return row
}

func equivalenceConfigs() map[string]Params {
	bias := map[int]float32{3: 5, 7: -100, 11: 2.5, 1 << 30: 9, -1: 9}
	return map[string]Params{
		"greedy":             {},
		"greedy-logprobs":    {Logprobs: true, TopLogprobs: 5},
		"temp":               {Temperature: 0.8},
		"temp-hot":           {Temperature: 1.7},
		"temp-cold":          {Temperature: 0.05},
		"temp-tiny":          {Temperature: 1e-45},
		"temp-logprobs":      {Temperature: 0.7, Logprobs: true, TopLogprobs: 3},
		"topk":               {Temperature: 0.9, TopK: 40},
		"topk1":              {Temperature: 0.9, TopK: 1},
		"topk-huge":          {Temperature: 0.9, TopK: 1 << 20},
		"topp":               {Temperature: 0.9, TopP: 0.9},
		"topp-small":         {Temperature: 1.2, TopP: 0.3},
		"topp-one":           {Temperature: 0.9, TopP: 1},
		"minp":               {Temperature: 1, MinP: 0.05},
		"minp-over":          {Temperature: 1, MinP: 1.5},
		"all-filters":        {Temperature: 0.7, TopK: 50, TopP: 0.95, MinP: 0.02},
		"filters-cold":       {Temperature: 0.01, TopK: 64, TopP: 0.8},
		"repeat":             {Temperature: 0.8, TopK: 40, RepeatPenalty: 1.3},
		"repeat-window":      {Temperature: 0.8, RepeatPenalty: 1.1, RepeatLastN: 8},
		"presence-frequency": {Temperature: 0.8, TopP: 0.9, PresencePenalty: 0.6, FrequencyPenalty: 0.4},
		"penalties-greedy":   {RepeatPenalty: 1.2, PresencePenalty: 1, FrequencyPenalty: 0.5, RepeatLastN: 16},
		"bias":               {Temperature: 0.8, LogitBias: bias},
		"bias-greedy":        {LogitBias: bias, Logprobs: true, TopLogprobs: 4},
		"everything":         {Temperature: 0.9, TopK: 30, TopP: 0.9, MinP: 0.01, RepeatPenalty: 1.15, PresencePenalty: 0.3, FrequencyPenalty: 0.2, RepeatLastN: 32, LogitBias: bias, Logprobs: true, TopLogprobs: 8},
	}
}

// streamCase is one multi-step stream: a config, a vocabulary size, a row
// kind and a seed. Vocabularies cover the serial chunk path (< 4096) and the
// parallel one.
type streamCase struct {
	key   string
	p     Params
	n     int
	kind  rowKind
	steps int
}

func streamCases(short bool) []streamCase {
	vocabs := []int{1, 5, 64, 1000, 4095, 8192}
	if short {
		vocabs = []int{1, 5, 64, 1000, 8192}
	}
	allSeeds := []int64{0, 1, 42, -7, math.MaxInt64}
	var out []streamCase
	for name, p := range equivalenceConfigs() {
		for _, n := range vocabs {
			for kind := rowSpread; kind <= rowTies; kind++ {
				// Large rows cost the most and exercise the same code as
				// 4095+ (the parallel chunks), so they run fewer streams.
				seeds, steps := allSeeds, 24
				switch {
				case n > 4096:
					seeds, steps = allSeeds[1:3], 6
				case n >= 1000:
					seeds, steps = allSeeds[:3], 12
				}
				for _, seed := range seeds {
					p := p
					p.Seed = seed
					out = append(out, streamCase{key: fmt.Sprintf("%s/v%d/k%d/s%d", name, n, kind, seed), p: p, n: n, kind: kind, steps: steps})
				}
			}
		}
	}
	return out
}

// runStream feeds a stream to a sampler and hashes every result. sample must
// not keep or change the row it is given.
func runStream(t *testing.T, c streamCase, observe func(...int), sample func([]float32) (Result, error)) string {
	t.Helper()
	r := rand.New(rand.NewSource(c.p.Seed ^ int64(c.n)<<8 ^ int64(c.kind)))
	prompt := make([]int, r.Intn(20))
	for i := range prompt {
		prompt[i] = r.Intn(c.n)
	}
	observe(prompt...)
	h := sha256.New()
	put := func(v uint64) { h.Write(binary.LittleEndian.AppendUint64(nil, v)) }
	for step := range c.steps {
		row := makeRow(r, c.n, c.kind)
		orig := append([]float32(nil), row...)
		res, err := sample(row)
		for i := range row {
			if math.Float32bits(row[i]) != math.Float32bits(orig[i]) {
				t.Fatalf("%s step %d: caller's logits changed at %d", c.key, step, i)
			}
		}
		if err != nil {
			put(1)
			continue
		}
		put(0)
		put(uint64(int64(res.ID)))
		put(math.Float64bits(res.Logprob))
		if res.Top == nil {
			put(math.MaxUint64)
		} else {
			put(uint64(len(res.Top)))
		}
		for _, tl := range res.Top {
			put(uint64(int64(tl.ID)))
			put(math.Float64bits(tl.Logprob))
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

// nanRows pin the behaviour on malformed rows (NaN logits), where comparison
// order decides the answer.
func nanRows() [][]float32 {
	nan := float32(math.NaN())
	return [][]float32{
		{nan, 1, 2, 3},
		{1, nan, 5, 2, 3, 9, 1},
		{1, 2, 3, 4, 5, nan, 2, 8, 1},
	}
}

type goinferGolden struct {
	Streams map[string]string `json:"streams"`
	NaN     map[string][]int  `json:"nan"`
}

const goldenPath = "testdata/goinfer_streams.json"

func loadGolden(t *testing.T) goinferGolden {
	t.Helper()
	raw, err := os.ReadFile(filepath.FromSlash(goldenPath))
	if err != nil {
		t.Fatal(err)
	}
	var g goinferGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	return g
}

// TestMatchesGoInferStreams replays every recorded stream through this
// sampler.
func TestMatchesGoInferStreams(t *testing.T) {
	g := loadGolden(t)
	cases := streamCases(testing.Short())
	rows := 0
	for _, c := range cases {
		want, ok := g.Streams[c.key]
		if !ok {
			t.Fatalf("%s: no recorded stream", c.key)
		}
		s := New(c.p)
		if got := runStream(t, c, s.Observe, s.SampleWithInfo); got != want {
			t.Errorf("%s: results differ from GoInfer's recording", c.key)
		}
		rows += c.steps
	}
	t.Logf("%d streams, %d sampled rows matched", len(cases), rows)
}

func TestMatchesGoInferNaN(t *testing.T) {
	g := loadGolden(t)
	for name, p := range equivalenceConfigs() {
		want := g.NaN[name]
		if len(want) != len(nanRows()) {
			t.Fatalf("%s: no recorded NaN rows", name)
		}
		for i, row := range nanRows() {
			p := p
			p.Seed = 9
			a, _ := New(p).SampleWithInfo(row)
			if a.ID != want[i] {
				t.Errorf("%s row %d: got %d, GoInfer %d", name, i, a.ID, want[i])
			}
		}
	}
}

func TestEmptyLogitsError(t *testing.T) {
	if _, err := New(Params{}).SampleWithInfo(nil); err == nil {
		t.Fatal("empty logits: no error")
	}
}
