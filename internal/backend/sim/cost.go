package sim

import (
	"math"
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
}

func seconds(s float64) time.Duration {
	if math.IsNaN(s) || math.IsInf(s, 0) || s < 0 {
		return 0
	}
	return time.Duration(s * float64(time.Second))
}

// prefill is the time to evaluate n prompt tokens after past cached ones:
// each segment is bound by reading its weights or by compute, segments run
// one after another, and activations cross every boundary.
func (w workload) prefill(segs []segment, n, past int) time.Duration {
	var t float64
	nf, pf := float64(n), float64(past)
	for i, s := range segs {
		mem := w.weights * s.frac / s.bw
		comp := (nf*w.flops + w.attn*nf*(pf+nf/2)) * s.frac / s.flops
		t += max(mem, comp)
		if i < len(segs)-1 {
			t += nf*w.act/s.linkBW + s.linkLt.Seconds()
		}
	}
	return seconds(t)
}

// decode is the time of one generated token at position pos: reading the
// weights and the KV cache dominates on every device of the pipeline.
func (w workload) decode(segs []segment, pos int) time.Duration {
	var t float64
	pf := float64(pos)
	for i, s := range segs {
		mem := (w.weights + w.kv*pf) * s.frac / s.bw
		comp := (w.flops + w.attn*pf) * s.frac / s.flops
		t += max(mem, comp)
		if i < len(segs)-1 {
			t += w.act/s.linkBW + s.linkLt.Seconds()
		}
	}
	return seconds(t)
}
