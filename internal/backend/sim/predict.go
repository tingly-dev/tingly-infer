package sim

import (
	"errors"
	"fmt"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// Prediction is what the cost model says one request takes on a placement,
// with the faults in effect now but without queueing behind other work.
type Prediction struct {
	Devices []string      `json:"devices"` // pipeline device IDs, CPU last when present
	Load    time.Duration `json:"load"`
	// TTFT is the prefill of the prompt plus the first token; Decode the
	// mean time of one generated token over the answer.
	TTFT      time.Duration `json:"ttft"`
	Decode    time.Duration `json:"decode"`
	DecodeTPS float64       `json:"decode_tokens_per_second"`
	// Total is TTFT plus the remaining tokens.
	Total time.Duration `json:"total"`
	// Fits reports whether cfg's Shares and HostBytes fit the free memory
	// of their devices and the node's RAM now; Misfits names each one
	// that does not. The timings assume the placement loaded anyway.
	Fits    bool     `json:"fits"`
	Misfits []string `json:"misfits,omitempty"`
}

// Predict evaluates the cost model for one request of prompt tokens and an
// answer of output tokens on cfg's placement, without loading, allocating or
// waiting: a quick "what if this ran there" for comparing placements and
// machines (including layer pipelines across nodes). Durations are modelled
// time, before TimeScale.
func Predict(spec model.Spec, cfg Config, prompt, output int) (Prediction, error) {
	if prompt < 1 || output < 1 {
		return Prediction{}, errors.New("sim: predict needs a prompt and an answer")
	}
	switch cfg.SplitMode {
	case "", "layer", "row", "tensor":
	default:
		return Prediction{}, fmt.Errorf("sim: unknown split mode %q", cfg.SplitMode)
	}
	devices, cpu, topo, err := resolve(cfg)
	if err != nil {
		return Prediction{}, err
	}
	cfg.SplitMode = appliedSplit(cfg.SplitMode, devices)
	e := newEngine(spec, cfg, devices, cpu, topo)
	segs := e.adjusted()
	p := Prediction{Devices: e.ids, Load: loadTime(cfg.FileBytes, e.segs, topo, len(devices))}
	for i, d := range devices {
		if cfg.Shares[i] > d.FreeBytes {
			p.Misfits = append(p.Misfits, fmt.Sprintf("%s needs %s, %s free", d.ID, vdevice.Bytes(cfg.Shares[i]), vdevice.Bytes(d.FreeBytes)))
		}
	}
	if cfg.HostBytes > cpu.FreeBytes {
		p.Misfits = append(p.Misfits, fmt.Sprintf("host memory of %s needs %s, %s free", cpu.Node, vdevice.Bytes(cfg.HostBytes), vdevice.Bytes(cpu.FreeBytes)))
	}
	p.Fits = len(p.Misfits) == 0
	p.TTFT = e.work.prefill(segs, prompt, 0) + e.work.decode(segs, prompt)
	var sum time.Duration
	for i := range output {
		sum += e.work.decode(segs, prompt+i)
	}
	p.Decode = sum / time.Duration(output)
	if p.Decode > 0 {
		p.DecodeTPS = float64(time.Second) / float64(p.Decode)
	}
	p.Total = p.TTFT + sum - e.work.decode(segs, prompt)
	return p, nil
}
