package sampling

import (
	"math"
	"runtime"
	"slices"
	"sync"
)

// weighted is a token id with its (unnormalised, then normalised) probability.
type weighted struct {
	id int
	p  float64
}

// filter applies top-k, then min-p, then top-p to work at the sampler's
// temperature and returns the surviving tokens with renormalised
// probabilities, most likely first, or nil when every logit is -Inf.
//
// Two orders are part of the seeded result and must not change: equal
// probabilities sort by ascending id (the cumulative draw walks this order),
// and every probability sum runs in descending-probability order (a different
// grouping moves the sum by ULPs and can move a token across the draw
// boundary).
//
// Top-k and min-p are decided on raw logits, since temperature scaling and exp
// are monotone; exp runs only over the candidates. Top-p needs the
// full-vocabulary normaliser Z, folded over fixed chunks (chunkedZ).
func (s *Sampler) filter(logits []float32) []weighted {
	temperature, topK, topP, minP := s.p.Temperature, s.p.TopK, s.p.TopP, s.p.MinP
	maxL := float64(maxLogit(logits))
	if math.IsInf(maxL, -1) {
		// A fully masked row has no distribution (every e would be NaN).
		// GoInfer returned an arbitrary token here; the caller takes the argmax.
		return nil
	}
	nucleus := s.nucleus()
	var z float64
	if nucleus {
		s.exps = grow(s.exps, len(logits))
		z = chunkedZ(logits, maxL, temperature, s.exps)
	}

	// cand is a superset of the retained set, bounded by the most restrictive
	// selector; the cuts below trim it.
	var cand []int
	switch {
	case topK > 0:
		cand = topKByLogit(logits, topK)
	case minP > 0:
		// e_i ≥ minP·e_max ⟺ logit_i ≥ maxL + T·ln(minP)
		s.cands = grow(s.cands, len(logits))
		cand = minPCandidates(logits, maxL+temperature*math.Log(minP), s.cands)
	default: // only top-p: SampleWithInfo filters only when one of the three cuts
		cand = topPCandidates(logits, temperature, maxL, z, topP)
	}

	// Sort by e, not by logit: at low temperature distinct logits underflow to
	// the same e and must tie-break by id.
	s.pairs = grow(s.pairs, len(cand))
	pairs := s.pairs
	for i, id := range cand {
		pairs[i] = weighted{id: id, p: math.Exp((float64(logits[id]) - maxL) / temperature)}
	}
	slices.SortFunc(pairs, func(a, b weighted) int {
		switch {
		case a.p > b.p:
			return -1
		case a.p < b.p:
			return 1
		default:
			return a.id - b.id
		}
	})

	if minP > 0 && len(pairs) > 0 {
		thresh := minP * pairs[0].p
		cut := len(pairs)
		for i := range pairs {
			if pairs[i].p < thresh {
				cut = i
				break
			}
		}
		pairs = pairs[:max(cut, 1)]
	}
	if nucleus {
		// Smallest descending prefix with Σe ≥ topP·Z; all of them when the
		// candidates hold less mass than that.
		target := topP * z
		var cum float64
		cut := len(pairs)
		for i := range pairs {
			cum += pairs[i].p
			if cum >= target {
				cut = i + 1
				break
			}
		}
		pairs = pairs[:max(cut, 1)]
	}
	// Drop zero-probability tokens (temperature underflow): they carry no mass
	// and the draw can never reach them. The argmax has e=1 and stays.
	nz := pairs[:0]
	for _, w := range pairs {
		if w.p > 0 {
			nz = append(nz, w)
		}
	}
	pairs = nz
	var sum float64
	for i := range pairs {
		sum += pairs[i].p
	}
	for i := range pairs {
		pairs[i].p /= sum
	}
	return pairs
}

// maxLogit returns the largest logit, comparing the maximum of each group of
// four after the first entry. (A NaN in a group hides that group, which keeps
// the result identical to GoInfer's for malformed rows.)
func maxLogit(logits []float32) float32 {
	m := logits[0]
	i := 1
	for ; i+3 < len(logits); i += 4 {
		if g := max(logits[i], logits[i+1], logits[i+2], logits[i+3]); g > m {
			m = g
		}
	}
	for ; i < len(logits); i++ {
		if logits[i] > m {
			m = logits[i]
		}
	}
	return m
}

// topKByLogit returns the indices of the k highest logits, ties toward the
// smaller id, in no particular order. It keeps a k-entry min-heap.
func topKByLogit(logits []float32, k int) []int {
	n := len(logits)
	if k >= n {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	// worse: lower logit, or the larger id on a tie. The root is the worst kept.
	worse := func(a, b int) bool {
		if logits[a] != logits[b] {
			return logits[a] < logits[b]
		}
		return a > b
	}
	h := make([]int, 0, k)
	for id := range n {
		if len(h) < k {
			h = append(h, id)
			for i := len(h) - 1; i > 0; {
				p := (i - 1) / 2
				if !worse(h[i], h[p]) {
					break
				}
				h[p], h[i] = h[i], h[p]
				i = p
			}
			continue
		}
		if !worse(h[0], id) {
			continue
		}
		h[0] = id
		for i := 0; ; {
			l, r, m := 2*i+1, 2*i+2, i
			if l < len(h) && worse(h[l], h[m]) {
				m = l
			}
			if r < len(h) && worse(h[r], h[m]) {
				m = r
			}
			if m == i {
				break
			}
			h[i], h[m] = h[m], h[i]
			i = m
		}
	}
	return h
}

// topPCandidates returns a superset of the top-p nucleus: the top b logits for
// the smallest b (32, ×8 each round) whose exp-mass reaches topP·Z.
func topPCandidates(logits []float32, temperature, maxL, z, topP float64) []int {
	n := len(logits)
	target := topP * z
	b := min(32, n)
	for {
		cand := topKByLogit(logits, b)
		var sum float64
		for _, id := range cand {
			sum += math.Exp((float64(logits[id]) - maxL) / temperature)
		}
		if sum >= target || b >= n {
			return cand
		}
		b = min(b*8, n)
	}
}

// minPCandidates returns the ids whose logit is at least thr, ascending, in
// scratch (len(logits)).
func minPCandidates(logits []float32, thr float64, scratch []int) []int {
	cand := scratch[:0]
	for i, v := range logits {
		if float64(v) >= thr {
			cand = append(cand, i)
		}
	}
	return cand
}

// numChunks fixes how the vocabulary is split for the top-p normaliser and the
// Gumbel draw. It must stay a constant: float addition is not associative, so
// the chunk shape decides Z's last bits, and Z decides near-boundary draws. A
// chunk count that followed the core count would make a seed's output depend
// on the machine. Workers may run chunks in any order; results are folded in
// ascending chunk order.
const numChunks = 64

func chunkBounds(n, c int) (int, int) {
	return n * c / numChunks, n * (c + 1) / numChunks
}

// forEachChunk runs fn over every chunk, in parallel for large rows.
func forEachChunk(n int, fn func(c, lo, hi int)) {
	workers := min(runtime.GOMAXPROCS(0), numChunks)
	if workers <= 1 || n < numChunks*64 {
		for c := range numChunks {
			lo, hi := chunkBounds(n, c)
			fn(c, lo, hi)
		}
		return
	}
	next := make(chan int, numChunks)
	for c := range numChunks {
		next <- c
	}
	close(next)
	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() {
			for c := range next {
				lo, hi := chunkBounds(n, c)
				fn(c, lo, hi)
			}
		})
	}
	wg.Wait()
}

// chunkedZ returns Σ exp((logit−maxv)/T): each chunk summed in ascending id,
// the chunk sums folded in ascending chunk order. scratch (len(logits))
// receives the exp values.
func chunkedZ(logits []float32, maxv, temperature float64, scratch []float64) float64 {
	var sums [numChunks]float64
	forEachChunk(len(logits), func(c, lo, hi int) {
		var s float64
		for i := lo; i < hi; i++ {
			e := math.Exp((float64(logits[i]) - maxv) / temperature)
			scratch[i] = e
			s += e
		}
		sums[c] = s
	})
	var z float64
	for _, s := range sums {
		z += s
	}
	return z
}
