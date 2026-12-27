// Package sampling turns a logit row into the next token: greedy argmax,
// temperature with top-k, top-p and min-p filters, logit bias, repetition,
// presence and frequency penalties, and log-probability reporting.
//
// Every backend that samples on the host (llama.cpp, mlxgo, the parity
// engines) uses it, so a request's options mean the same thing on each.
//
// The algorithms follow GoInfer's sampler (github.com/townsendmerino/goinfer,
// MIT, Copyright (c) 2026 Francis Townsend-Merino) step for step, so a seed
// draws the same tokens it did before the move: temperature-only sampling is
// a Philox4x32-10 Gumbel-max draw, filtered sampling a cumulative draw from
// math/rand, and the top-p normaliser is folded over a fixed chunk shape so
// the result does not depend on the machine's core count.
package sampling

import (
	"cmp"
	"errors"
	"math"
	"math/rand"
	"slices"
)

// Params controls next-token selection. The zero value (Temperature 0) is
// greedy argmax.
type Params struct {
	Temperature float64 // 0 = greedy; >0 scales logits before softmax
	TopK        int     // 0 = off; keep the K most likely tokens
	TopP        float64 // 0 or ≥1 = off; smallest set whose probability reaches TopP
	MinP        float64 // 0 = off; keep tokens with p ≥ MinP·p_max (values above 1 act as 1)
	Seed        int64   // RNG seed; the same seed and logits give the same tokens

	// Repetition controls adjust the logits of tokens already seen in the
	// last RepeatLastN tokens (prompt plus output; the decode loop observes
	// the prompt). They compose.
	//   RepeatPenalty    llama.cpp style: a positive logit is divided by it,
	//                    a negative one multiplied. 0 or 1 = off.
	//   PresencePenalty  OpenAI style: subtracted once if the token is present.
	//   FrequencyPenalty OpenAI style: subtracted once per occurrence.
	RepeatPenalty    float64
	PresencePenalty  float64
	FrequencyPenalty float64
	RepeatLastN      int // penalty window: ≤0 = whole history

	// LogitBias adds a per-token offset to that token's logit before sampling.
	LogitBias map[int]float32

	// Logprobs reports the chosen token's log-probability; TopLogprobs also
	// reports that many most likely alternatives. Both are computed over the
	// full-vocabulary softmax after bias and penalties, at the sampling
	// temperature (1 when greedy).
	Logprobs    bool
	TopLogprobs int

	// StopIDs are extra token ids that end generation besides the model's
	// end-of-generation tokens. The decode loop checks them; the sampler does
	// not.
	StopIDs []int
	// LogitProcessor, when set, is called by the decode loop each step with the
	// ids generated so far and that step's logits, which it may change in
	// place before sampling (constrained decoding, thinking budgets).
	LogitProcessor func(generated []int, logits []float32)
	// LogitProcessorGate, when set with LogitProcessor, tells a decode loop
	// that can skip the processor whether the next step needs it. It must be a
	// pure function of the generated ids. Loops that always run the processor
	// ignore it.
	LogitProcessorGate func(generated []int) bool
}

// TokenLogprob is a token id with its log-probability.
type TokenLogprob struct {
	ID      int
	Logprob float64
}

// Result is one sampled token. Logprob and Top are set only when
// Params.Logprobs is.
type Result struct {
	ID      int
	Logprob float64        // log P(ID)
	Top     []TokenLogprob // up to TopLogprobs entries, most likely first
}

// Sampler picks tokens for one generation. It owns its RNG, so a run is
// reproducible from Params.Seed, and it keeps the token history the
// penalties read. It is not safe for concurrent use.
type Sampler struct {
	p       Params
	rng     *rand.Rand // filtered draws
	seed    uint64     // Philox key for temperature-only draws
	draw    uint64     // index of the next temperature-only draw
	history []int
	// counts tracks occurrences over the whole history when penalties use an
	// unbounded window, so a step does not rescan the history.
	counts map[int]int

	work  []float32 // bias/penalty copy of the logits
	exps  []float64 // top-p normaliser scratch and softmax output
	cands []int
	pairs []weighted
}

// New returns a sampler for p.
func New(p Params) *Sampler {
	// A min-p above 1 would keep nothing; 1 keeps only tokens tied with the max.
	if p.MinP > 1 {
		p.MinP = 1
	}
	return &Sampler{p: p, rng: rand.New(rand.NewSource(p.Seed)), seed: uint64(p.Seed)}
}

// Observe adds already-seen tokens (normally the prompt) to the penalty
// history. Each sample records its own token.
func (s *Sampler) Observe(ids ...int) {
	for _, id := range ids {
		s.record(id)
	}
}

func (s *Sampler) record(id int) {
	if !s.penalized() {
		return // only the penalties read the history
	}
	s.history = append(s.history, id)
	if s.p.RepeatLastN <= 0 {
		if s.counts == nil {
			s.counts = map[int]int{}
		}
		s.counts[id]++
	}
}

// Sample returns the chosen token id for logits (one entry per vocabulary
// token).
func (s *Sampler) Sample(logits []float32) (int, error) {
	r, err := s.SampleWithInfo(logits)
	return r.ID, err
}

// SampleWithInfo is Sample plus log-probabilities when Params.Logprobs is set.
//
// Temperature ≤ 0 is argmax and ignores the filters. A positive temperature
// with any of top-k, top-p or min-p draws from the filtered, renormalised
// distribution; temperature alone is a Gumbel-max draw. Bias and penalties
// are applied first, to a copy: the caller's slice is never changed.
func (s *Sampler) SampleWithInfo(logits []float32) (Result, error) {
	if len(logits) == 0 {
		return Result{}, errors.New("sampling: empty logits")
	}
	work := logits
	if len(s.p.LogitBias) > 0 || (len(s.history) > 0 && s.penalized()) {
		s.work = grow(s.work, len(logits))
		work = s.work
		copy(work, logits)
		for id, b := range s.p.LogitBias {
			if id >= 0 && id < len(work) {
				work[id] += b
			}
		}
		s.applyPenalties(work)
	}

	var r Result
	switch {
	case s.p.Temperature <= 0:
		r.ID = Argmax(work)
	case s.p.TopK > 0 || s.nucleus() || s.p.MinP > 0:
		r.ID = s.drawFiltered(s.filter(work))
		if r.ID < 0 {
			// Every token masked to -Inf: nothing to draw from, take the
			// argmax as the Gumbel path does.
			r.ID = Argmax(work)
		}
	default:
		r.ID = s.gumbelDraw(work)
	}
	if s.p.Logprobs {
		s.exps = grow(s.exps, len(work))
		r.Logprob, r.Top = logprobs(work, r.ID, s.p.Temperature, s.p.TopLogprobs, s.exps)
	}
	s.record(r.ID)
	return r, nil
}

// nucleus reports whether top-p actually cuts. GoInfer sent top-p ≥ 1 alone
// through the filtered path, which sorted the whole vocabulary every step and
// drew from a different stream than top-p 0; here it is off, as documented.
func (s *Sampler) nucleus() bool { return s.p.TopP > 0 && s.p.TopP < 1 }

// penalized reports whether any repetition control is configured.
func (s *Sampler) penalized() bool {
	return (s.p.RepeatPenalty > 0 && s.p.RepeatPenalty != 1) || s.p.PresencePenalty != 0 || s.p.FrequencyPenalty != 0
}

func (s *Sampler) applyPenalties(logits []float32) {
	if len(s.history) == 0 || !s.penalized() {
		return
	}
	counts := s.counts
	if n := s.p.RepeatLastN; n > 0 {
		window := s.history
		if n < len(window) {
			window = window[len(window)-n:]
		}
		counts = make(map[int]int, len(window))
		for _, id := range window {
			counts[id]++
		}
	}
	rep := s.p.RepeatPenalty
	for id, c := range counts {
		if id < 0 || id >= len(logits) {
			continue
		}
		if rep > 0 && rep != 1 {
			if logits[id] > 0 {
				logits[id] = float32(float64(logits[id]) / rep)
			} else {
				logits[id] = float32(float64(logits[id]) * rep)
			}
		}
		if s.p.PresencePenalty != 0 {
			logits[id] -= float32(s.p.PresencePenalty)
		}
		if s.p.FrequencyPenalty != 0 {
			logits[id] -= float32(s.p.FrequencyPenalty * float64(c))
		}
	}
}

// drawFiltered draws one id from renormalised (id, p) pairs, or returns -1
// when there are none.
func (s *Sampler) drawFiltered(pairs []weighted) int {
	if len(pairs) == 0 {
		return -1
	}
	r := s.rng.Float64()
	var cum float64
	for _, w := range pairs {
		cum += w.p
		if r < cum {
			return w.id
		}
	}
	return pairs[len(pairs)-1].id // float rounding
}

// Argmax returns the index of the largest logit; ties go to the lowest index.
func Argmax(logits []float32) int {
	if len(logits) == 0 {
		return 0
	}
	best, bi := logits[0], 0
	for i, v := range logits[1:] {
		if v > best {
			best, bi = v, i+1
		}
	}
	return bi
}

// logprobs returns log P(chosen) and the topN most likely (id, logprob) pairs
// over the full softmax at temperature (1 when ≤0). dst is softmax scratch of
// len(logits).
func logprobs(logits []float32, chosen int, temperature float64, topN int, dst []float64) (float64, []TokenLogprob) {
	if temperature <= 0 {
		temperature = 1
	}
	probs := softmax(logits, temperature, dst)
	lp := math.Log(probs[chosen])
	if topN <= 0 {
		return lp, nil
	}
	topN = min(topN, len(probs))
	idx := topKByLogit(logits, topN)
	slices.SortFunc(idx, func(a, b int) int {
		return cmp.Or(cmp.Compare(probs[b], probs[a]), cmp.Compare(a, b))
	})
	top := make([]TokenLogprob, topN)
	for i, id := range idx {
		top[i] = TokenLogprob{ID: id, Logprob: math.Log(probs[id])}
	}
	return lp, top
}

// softmax writes softmax(logits/temperature) into dst (len(logits)) and
// returns it.
func softmax(logits []float32, temperature float64, dst []float64) []float64 {
	maxv := float64(logits[0])
	for _, v := range logits[1:] {
		if float64(v) > maxv {
			maxv = float64(v)
		}
	}
	var sum float64
	for i, v := range logits {
		e := math.Exp((float64(v) - maxv) / temperature)
		dst[i] = e
		sum += e
	}
	for i := range dst {
		dst[i] /= sum
	}
	return dst
}

func grow[T any](b []T, n int) []T {
	if cap(b) < n {
		return make([]T, n)
	}
	return b[:n]
}
