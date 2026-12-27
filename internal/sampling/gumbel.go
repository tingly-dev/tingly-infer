package sampling

import "math"

// Temperature-only sampling is a Gumbel-max draw: for logits l at temperature
// T the token is
//
//	argmax_i ( l_i/T + G_i ),  G_i = -ln(-ln(1 - w_i)),  w_i = (h_i + 0.5) / 2^32
//
// where h_i is lane i&3 of Philox4x32-10 keyed by the seed with counter
// (i>>2, draw, draw>>32, 0). That is an exact draw from softmax(l/T) with no
// normalisation, and each entry's noise depends only on (seed, draw, i), so
// the stream is a function of the seed, the step and the logits.
//
// G spans about [-3.1, 22.9], so a token more than ~26 nats below the maximum
// can never win where the exact draw would give it e^-gap; the total mass
// affected is below 1e-6 even at a 262k vocabulary.

func (s *Sampler) gumbelDraw(logits []float32) int {
	invT := float32(1 / s.p.Temperature)
	seed, draw := s.seed, s.draw
	s.draw++
	if math.IsInf(float64(invT), 0) { // temperature too small to scale: greedy
		return Argmax(logits)
	}
	key := [2]uint32{uint32(seed), uint32(seed >> 32)}
	var keys [numChunks]float32
	var idxs [numChunks]int
	forEachChunk(len(logits), func(c, lo, hi int) {
		keys[c], idxs[c] = gumbelArgmax(logits, lo, hi, invT, key, draw)
	})
	best := float32(math.Inf(-1))
	idx := -1
	for c := range numChunks { // ascending chunks with strict >: lowest index wins a tie
		if idxs[c] >= 0 && keys[c] > best {
			best, idx = keys[c], idxs[c]
		}
	}
	if idx < 0 {
		return Argmax(logits)
	}
	return idx
}

// gumbelArgmax returns the best (key, index) over logits[lo:hi], or index -1
// when no key compares greater than -Inf.
func gumbelArgmax(logits []float32, lo, hi int, invT float32, key [2]uint32, draw uint64) (float32, int) {
	best := float32(math.Inf(-1))
	idx := -1
	d0, d1 := uint32(draw), uint32(draw>>32)
	for b := lo >> 2; b<<2 < hi; b++ {
		r := philox4x32([4]uint32{uint32(b), d0, d1, 0}, key)
		for lane := range 4 {
			i := b<<2 + lane
			if i < lo || i >= hi {
				continue
			}
			if k := gumbelKey(logits[i], invT, r[lane]); k > best {
				best, idx = k, i
			}
		}
	}
	return best, idx
}

// gumbelKey is one entry's score. The float32 conversion of the product stops
// the compiler fusing it into the add (FMA), which would make the result
// depend on the CPU.
func gumbelKey(logit, invT float32, h uint32) float32 {
	return float32(logit*invT) + gumbelNoise(h)
}

// gumbelNoise maps 32 random bits to a standard Gumbel variate. w is never 0
// or 1, and log1p keeps the large-G end precise.
func gumbelNoise(h uint32) float32 {
	w := (float64(h) + 0.5) * (1.0 / 4294967296.0)
	e := -math.Log1p(-w)
	return float32(-math.Log(e))
}

// philox4x32 is Philox4x32-10 (Salmon et al., "Parallel Random Numbers: As
// Easy as 1, 2, 3", SC'11), a counter-based generator: the output is a pure
// function of (counter, key). Checked against the Random123 known-answer
// vectors in the tests.
func philox4x32(ctr [4]uint32, key [2]uint32) [4]uint32 {
	const (
		m0 = 0xD2511F53
		m1 = 0xCD9E8D57
		w0 = 0x9E3779B9 // golden ratio
		w1 = 0xBB67AE85 // sqrt(3) - 1
	)
	for r := range 10 {
		if r > 0 { // the key is bumped between rounds, not before the first
			key[0] += w0
			key[1] += w1
		}
		p0 := uint64(m0) * uint64(ctr[0])
		p1 := uint64(m1) * uint64(ctr[2])
		ctr = [4]uint32{
			uint32(p1>>32) ^ ctr[1] ^ key[0],
			uint32(p1),
			uint32(p0>>32) ^ ctr[3] ^ key[1],
			uint32(p0),
		}
	}
	return ctr
}
