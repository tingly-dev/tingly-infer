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
	weights float64 // dense bytes read per decode step (all layers, not routed experts)
	flops   float64 // dense FLOPs per token, about 2 x parameters
	// experts are the routed-expert bytes on the devices (all layers) and
	// expertFlops the FLOPs one token spends in its routed share of them.
	// route is expert_used_count / expert_count: a token reads only its
	// routed experts, a step of T tokens the union touched(T) of theirs.
	experts, expertFlops, route float64
	attn                        float64 // attention FLOPs per (token, earlier token) pair
	kv                          float64 // KV bytes per cached token, all layers
	act                         float64 // activation bytes crossing a layer boundary
	// hostExperts are routed-expert bytes of offloaded layers kept in host
	// memory (CPU experts). The CPU reads the touched share of them at
	// hostBW and runs hostExpertFlops per token at hostFlops, serially with
	// the device stage. hostRoute is their routed share (1 for bytes that
	// are not routed experts, such as generic CPU tensor overrides).
	hostExperts, hostExpertFlops, hostRoute, hostBW float64
	// kvHost keeps the KV cache and the attention on the CPU (hostBW,
	// hostFlops).
	kvHost    bool
	hostFlops float64
}

// touched is the share of the experts a step of tokens reads when each
// token routes to the share route of them independently: 1-(1-route)^T.
// Dense weights (route 1) are always read whole.
func touched(route, tokens float64) float64 {
	if route >= 1 || route <= 0 {
		return 1
	}
	return 1 - math.Pow(1-route, max(tokens, 1))
}

// read is the bytes a step of tokens reads from the device weights.
func (w workload) read(tokens float64) float64 {
	return w.weights + w.experts*touched(w.route, tokens)
}

// hostTime is the CPU's serial share of a step of tokens for host-resident
// experts: reading the touched experts or computing the routed ones.
func (w workload) hostTime(tokens float64) float64 {
	if w.hostExperts <= 0 || w.hostBW <= 0 {
		return 0
	}
	t := w.hostExperts * touched(w.hostRoute, tokens) / w.hostBW
	if w.hostFlops > 0 {
		t = max(t, tokens*w.hostExpertFlops/w.hostFlops)
	}
	return t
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

// newWorkload sizes a model. A mixture-of-experts checkpoint (expert_count
// and expert_used_count in the header, routed-expert tensors in the tensor
// table) reads and computes only its routed share of the experts per token;
// a dense one reads every weight.
func newWorkload(spec model.Spec, fileBytes uint64, kv model.KVType) workload {
	bpw := bitsPerWeight(spec.Quantization)
	file := float64(fileBytes)
	var experts float64
	route := 1.0
	if spec.Experts > 0 && spec.ExpertsUsed > 0 && spec.ExpertsUsed < spec.Experts && spec.Weights != nil {
		for _, b := range spec.Weights.Blocks {
			experts += float64(b.Experts)
		}
		experts = min(experts, file)
		route = float64(spec.ExpertsUsed) / float64(spec.Experts)
	}
	g := spec.KV
	hidden := float64(g.KVHeads*g.KeyLength) * gqa
	return workload{
		weights:     file - experts,
		flops:       2 * (file - experts) * 8 / bpw,
		experts:     experts,
		expertFlops: 2 * experts * 8 / bpw * route,
		route:       route,
		hostRoute:   1,
		attn:        4 * float64(g.Blocks) * hidden,
		kv:          float64(g.BytesPerToken(kv)),
		act:         2 * hidden,
	}
}

// withHost moves hostBytes of the device weights to the CPU (CPU experts):
// routed experts first, and the rest, if the checkpoint has no routed
// experts (generic CPU tensor overrides), out of the dense weights.
func (w workload) withHost(hostBytes, hostBW, hostFlops float64) workload {
	w.hostBW, w.hostFlops = hostBW, hostFlops
	if hostBytes <= 0 {
		return w
	}
	if w.experts > 0 {
		moved := min(hostBytes, w.experts)
		share := moved / w.experts
		w.hostExperts, w.hostRoute = moved, w.route
		w.hostExpertFlops = w.expertFlops * share
		w.experts -= moved
		w.expertFlops -= w.hostExpertFlops
		return w
	}
	moved := min(hostBytes, w.weights)
	share := moved / max(w.weights, 1)
	w.hostExperts, w.hostRoute = moved, 1
	w.hostExpertFlops = w.flops * share
	w.weights -= moved
	w.flops -= w.hostExpertFlops
	return w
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
	// syncs reductions per step. Each reduction moves the step's
	// activations syncCopies times over syncBW, paying syncLt per copy, plus
	// syncOverhead for synchronizing the members (see linkSync).
	parallel     bool
	syncs        float64
	syncBW       float64
	syncLt       time.Duration
	syncCopies   float64
	syncOverhead time.Duration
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
			comp += w.flops + w.expertFlops
			attn += w.attn * pf
		} else {
			comp += nf * (w.flops + w.expertFlops)
			attn += w.attn * nf * (pf + nf/2)
		}
	}
	host := w.hostTime(tokens)
	if w.kvHost {
		// The KV cache and the attention over it run on the CPU, serially
		// with the device stage. All of it moves, including the share of
		// layers a partial offload already leaves on the CPU segment, so
		// partial offload with a host KV is an upper bound.
		host += max(kvRead/w.hostBW, attn/w.hostFlops)
		kvRead, attn = 0, 0
	}
	comp += attn
	weights := w.read(tokens)
	// Row/tensor members run in parallel and pay their reductions for every
	// step (stages).
	return seconds(host + stages(segs, func(s segment) float64 {
		return max((weights+kvRead)*s.frac/s.bw, comp*s.frac/s.flops)
	}, func(s segment) float64 {
		return s.syncs * (s.syncCopies*(tokens*w.act/s.syncBW+s.syncLt.Seconds()) + s.syncOverhead.Seconds())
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
