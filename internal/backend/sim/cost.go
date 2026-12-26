package sim

import (
	"cmp"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/model"
)

// Fallback figures for devices whose scenario omits them [inferred
// magnitudes, see .design/vdevice.md §6.3].
const (
	defaultDeviceBandwidth = 500e9 // bytes/s
	defaultDeviceTFLOPS    = 50
	defaultCPUBandwidth    = 50e9
	defaultCPUTFLOPS       = 1
	defaultLinkBW          = 25e9 // PCIe 4.0 x16, effective
	defaultLinkLatency     = 10 * time.Microsecond
	defaultNodeLinkBW      = 125e6 // 1 GbE, between machines without a scenario link
	defaultNodeLinkLatency = 200 * time.Microsecond
	deviceInit             = 100 * time.Millisecond // per device, on load
	gqa                    = 4                      // assumed query heads per KV head
)

// workload is the device-independent cost of one model, from its GGUF
// header: everything is per token unless noted.
type workload struct {
	weights float64 // bytes read per decode step (all layers)
	flops   float64 // dense FLOPs per token, about 2 x parameters
	attn    float64 // attention FLOPs per (token, earlier token) pair
	kv      float64 // KV bytes per cached token, all layers
	act     float64 // activation bytes crossing a layer boundary
	// hostExperts are expert bytes the CPU reads per step at hostBW, out
	// of weights (CPU experts of offloaded layers). Like the rest of the
	// model they are read whole: the roofline treats MoE as dense.
	hostExperts, hostBW float64
	// kvHost keeps the KV cache and the attention on the CPU (hostBW,
	// hostFlops).
	kvHost    bool
	hostFlops float64
}

// hostTime is the CPU's serial share of a step for host-resident experts.
func (w workload) hostTime() float64 {
	if w.hostExperts <= 0 || w.hostBW <= 0 {
		return 0
	}
	return w.hostExperts / w.hostBW
}

// bitsPerWeight approximates a GGUF quantization label, defaulting to 8.
func bitsPerWeight(q string) float64 {
	q = strings.ToUpper(q)
	for _, p := range []struct {
		prefix string
		bits   float64
	}{{"F32", 32}, {"F16", 16}, {"BF16", 16}, {"Q8", 8.5}, {"Q6", 6.6}, {"Q5", 5.5}, {"Q4", 4.5}, {"IQ4", 4.3}, {"Q3", 3.5}, {"IQ3", 3.3}, {"Q2", 2.6}, {"IQ2", 2.3}} {
		if strings.HasPrefix(q, p.prefix) {
			return p.bits
		}
	}
	return 8
}

func newWorkload(spec model.Spec, fileBytes uint64, kv model.KVType) workload {
	params := float64(fileBytes) * 8 / bitsPerWeight(spec.Quantization)
	g := spec.KV
	hidden := float64(g.KVHeads*g.KeyLength) * gqa
	return workload{
		weights: float64(fileBytes),
		flops:   2 * params,
		attn:    4 * float64(g.Blocks) * hidden,
		kv:      float64(g.BytesPerToken(kv)),
		act:     2 * hidden,
	}
}

// segment is the part of the layers one device runs, in pipeline order.
type segment struct {
	id     string  // device ID
	frac   float64 // share of the layers
	bw     float64 // achieved bytes/s
	flops  float64 // achieved FLOP/s
	linkBW float64 // to the next segment
	linkLt time.Duration
	// linkA/linkB name the link to the next segment as the scenario does:
	// the two devices, or their nodes across machines without a direct link.
	linkA, linkB string
	// parallel marks a member of a row/tensor stage: consecutive parallel
	// segments run at once and the stage costs its slowest member plus
	// syncs reductions per token over syncBW/syncLt.
	parallel bool
	syncs    float64
	syncBW   float64
	syncLt   time.Duration
}

// stages walks segs, folding each run of parallel members into one stage.
// cost returns one member's time; sync returns a stage's reduction time.
func stages(segs []segment, cost func(segment) float64, sync func(segment) float64, hop func(segment) float64) float64 {
	var t float64
	for i := 0; i < len(segs); i++ {
		s := segs[i]
		stage := cost(s)
		if s.parallel {
			for i+1 < len(segs) && segs[i+1].parallel {
				i++
				stage = max(stage, cost(segs[i]))
			}
			stage += sync(s)
			s = segs[i]
		}
		t += stage
		if i < len(segs)-1 {
			t += hop(s)
		}
	}
	return t
}

func seconds(s float64) time.Duration {
	if math.IsNaN(s) || math.IsInf(s, 0) || s < 0 {
		return 0
	}
	return time.Duration(s * float64(time.Second))
}

// lane is one sequence's share of an engine step: n prompt tokens after
// past cached ones (prefill), or one generated token at position past.
type lane struct {
	n, past int
	decode  bool
}

// prefill is the time to evaluate n prompt tokens after past cached ones.
func (w workload) prefill(segs []segment, n, past int) time.Duration {
	return w.step(segs, []lane{{n: n, past: past}})
}

// decode is the time of one generated token at position pos.
func (w workload) decode(segs []segment, pos int) time.Duration {
	return w.step(segs, []lane{{n: 1, past: pos, decode: true}})
}

// step is the time of one engine step over several sequences, as llama.cpp's
// continuous batching runs it: each segment reads its weights once for the
// whole step, plus the KV cache of every decoding sequence, or is bound by
// the summed compute; segments run one after another and the activations of
// every token cross each boundary. A single lane is the unbatched cost.
func (w workload) step(segs []segment, lanes []lane) time.Duration {
	// Sum in a fixed order so concurrent arrivals give identical times.
	lanes = slices.Clone(lanes)
	slices.SortFunc(lanes, func(a, b lane) int {
		return cmp.Or(cmp.Compare(a.n, b.n), cmp.Compare(a.past, b.past), cmp.Compare(boolInt(a.decode), boolInt(b.decode)))
	})
	var tokens, kvRead, comp, attn float64
	for _, l := range lanes {
		nf, pf := float64(l.n), float64(l.past)
		tokens += nf
		if l.decode {
			kvRead += w.kv * pf
			comp += w.flops
			attn += w.attn * pf
		} else {
			comp += nf * w.flops
			attn += w.attn * nf * (pf + nf/2)
		}
	}
	host := w.hostTime()
	if w.kvHost {
		// The KV cache and the attention over it run on the CPU, serially
		// with the device stage. All of it moves, including the share of
		// layers a partial offload already leaves on the CPU segment, so
		// partial offload with a host KV is an upper bound.
		host += max(kvRead/w.hostBW, attn/w.hostFlops)
		kvRead, attn = 0, 0
	}
	comp += attn
	// Row/tensor members run in parallel and pay their reductions for every
	// token of the step (stages).
	return seconds(host + stages(segs, func(s segment) float64 {
		return max((w.weights+kvRead)*s.frac/s.bw, comp*s.frac/s.flops)
	}, func(s segment) float64 {
		return s.syncs * (tokens*w.act/s.syncBW + s.syncLt.Seconds())
	}, func(s segment) float64 {
		return tokens*w.act/s.linkBW + s.linkLt.Seconds()
	}))
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}
