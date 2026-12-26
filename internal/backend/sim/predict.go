package sim

import (
	"cmp"
	"errors"
	"fmt"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/model"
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
	e := &engine{cfg: cfg, work: newWorkload(spec, cfg.FileBytes, cfg.KVType)}
	e.segs, e.ids = layout(cfg, devices, cpu, topo.Links)
	segs := e.adjusted()
	var disk float64
	for _, n := range topo.Nodes {
		if n.ID == cpu.Node {
			disk = n.Disk
		}
	}
	p := Prediction{Devices: e.ids, Load: seconds(float64(cfg.FileBytes)/cmp.Or(disk, 2e9)) + time.Duration(len(devices))*deviceInit}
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
