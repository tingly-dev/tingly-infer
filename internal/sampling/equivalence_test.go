package sampling

// Equivalence with GoInfer's sampler, the implementation this package
// replaces. Same params, same seed, same logits: the same token, logprob and
// top alternatives, bit for bit, over many steps. This file is the only place
// that imports GoInfer here and goes away with the dependency.

import (
	"flag"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

var qwenVocab = flag.Bool("qwen-vocab", false, "also compare at a 151936-token vocabulary (slow)")

func toDecoder(p Params) decoder.SamplingParams {
	if p.TopP >= 1 {
		// Deliberate divergence: GoInfer treated top-p ≥ 1 alone as a filter
		// (a full-vocabulary sort and the math/rand stream). Here it is off, so
		// it must match GoInfer with top-p unset.
		p.TopP = 0
	}
	return decoder.SamplingParams{Temperature: p.Temperature, TopK: p.TopK, TopP: p.TopP, MinP: p.MinP, Seed: p.Seed,
		RepeatPenalty: p.RepeatPenalty, PresencePenalty: p.PresencePenalty, FrequencyPenalty: p.FrequencyPenalty,
		RepeatLastN: p.RepeatLastN, LogitBias: p.LogitBias, Logprobs: p.Logprobs, TopLogprobs: p.TopLogprobs}
}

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

func sameResult(a Result, b decoder.SampleInfo) bool {
	if a.ID != b.ID || math.Float64bits(a.Logprob) != math.Float64bits(b.Logprob) || len(a.Top) != len(b.Top) || (a.Top == nil) != (b.Top == nil) {
		return false
	}
	for i := range a.Top {
		if a.Top[i].ID != b.Top[i].ID || math.Float64bits(a.Top[i].Logprob) != math.Float64bits(b.Top[i].Logprob) {
			return false
		}
	}
	return true
}

// TestEquivalentToGoInfer runs both samplers over the same multi-step streams.
// Vocabularies cover the serial chunk path (< 4096) and the parallel one. A
// 32000 row and a Qwen-sized row (151936) add about a minute to this package, so it is opt-in:
// go test -run EquivalentToGoInfer -args -qwen-vocab.
func TestEquivalentToGoInfer(t *testing.T) {
	vocabs := []int{1, 5, 64, 1000, 4095, 8192}
	if *qwenVocab {
		vocabs = append(vocabs, 32000, 151936)
	}
	seeds := []int64{0, 1, 42, -7, math.MaxInt64}
	if testing.Short() {
		vocabs = []int{1, 5, 64, 1000, 8192}
	}
	compared, rows := 0, 0
	for name, p := range equivalenceConfigs() {
		for _, n := range vocabs {
			for kind := rowSpread; kind <= rowTies; kind++ {
				// Large rows cost the most and exercise the same code as
				// 4095+ (the parallel chunks), so they run fewer streams.
				seeds, steps := seeds, 24
				switch {
				case n > 4096:
					seeds, steps = seeds[1:3], 6
				case n >= 1000:
					seeds, steps = seeds[:3], 12
				}
				for _, seed := range seeds {
					t.Run(fmt.Sprintf("%s/v%d/k%d/s%d", name, n, kind, seed), func(t *testing.T) {
						p := p
						p.Seed = seed
						ours, theirs := New(p), decoder.NewSampler(toDecoder(p))
						r := rand.New(rand.NewSource(seed ^ int64(n)<<8 ^ int64(kind)))
						prompt := make([]int, r.Intn(20))
						for i := range prompt {
							prompt[i] = r.Intn(n)
						}
						ours.Observe(prompt...)
						theirs.Observe(prompt...)
						for step := range steps {
							row := makeRow(r, n, kind)
							orig := append([]float32(nil), row...)
							a, errA := ours.SampleWithInfo(row)
							b, errB := theirs.SampleWithInfo(append([]float32(nil), orig...))
							if (errA != nil) != (errB != nil) {
								t.Fatalf("step %d: errors differ: %v vs %v", step, errA, errB)
							}
							if !sameResult(a, b) {
								t.Fatalf("step %d: got %+v, GoInfer %+v", step, a, b)
							}
							for i := range row {
								if math.Float32bits(row[i]) != math.Float32bits(orig[i]) {
									t.Fatalf("step %d: caller's logits changed at %d", step, i)
								}
							}
						}
					})
					compared++
					rows += steps
				}
			}
		}
	}
	t.Logf("%d streams, %d sampled rows matched", compared, rows)
}

// TestEquivalentToGoInferNaN pins the behaviour on malformed rows (NaN
// logits), where comparison order decides the answer.
func TestEquivalentToGoInferNaN(t *testing.T) {
	nan := float32(math.NaN())
	rows := [][]float32{
		{nan, 1, 2, 3},
		{1, nan, 5, 2, 3, 9, 1},
		{1, 2, 3, 4, 5, nan, 2, 8, 1},
	}
	for name, p := range equivalenceConfigs() {
		for i, row := range rows {
			p := p
			p.Seed = 9
			a, _ := New(p).SampleWithInfo(append([]float32(nil), row...))
			b, _ := decoder.NewSampler(toDecoder(p)).SampleWithInfo(append([]float32(nil), row...))
			if a.ID != b.ID {
				t.Errorf("%s row %d: got %d, GoInfer %d", name, i, a.ID, b.ID)
			}
		}
	}
}

func TestEquivalentToGoInferEmpty(t *testing.T) {
	_, errA := New(Params{}).SampleWithInfo(nil)
	_, errB := decoder.NewSampler(decoder.SamplingParams{}).SampleWithInfo(nil)
	if errA == nil || errB == nil {
		t.Fatalf("empty logits: got %v, GoInfer %v", errA, errB)
	}
}
