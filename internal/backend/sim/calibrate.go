package sim

import (
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// Residual compares one measurement with the cost model before and after
// the fit, in the measurement's unit (tokens/s for decode, ms otherwise).
type Residual struct {
	Kind     string  `json:"kind"`
	Tokens   int     `json:"tokens,omitempty"`
	Measured float64 `json:"measured"`
	Before   float64 `json:"before"`
	After    float64 `json:"after"`
}

// ErrorBefore and ErrorAfter are relative errors of the model, in percent.
func (r Residual) ErrorBefore() float64 { return 100 * (r.Before - r.Measured) / r.Measured }
func (r Residual) ErrorAfter() float64  { return 100 * (r.After - r.Measured) / r.Measured }

// Fit is the result of a calibration: the fitted efficiencies of the device
// (or CPU), the node's disk speed, and how well the model matches before and
// after. A zero field was not fitted and keeps the scenario's value.
type Fit struct {
	Device  string     `json:"device"`
	Memory  float64    `json:"memory_efficiency,omitempty"`
	Compute float64    `json:"compute_efficiency,omitempty"`
	Disk    float64    `json:"disk,omitempty"` // bytes/s
	Rows    []Residual `json:"rows"`
	Notes   []string   `json:"notes,omitempty"`
}

// Calibrate fits a device's achieved fractions of its peak bandwidth and
// compute to measurements of one model on it (.design/vdevice.md §9.4):
//   - decode is taken as memory bound: efficiency = bytes read per token
//     (weights plus the KV at that position) / (peak bandwidth x time);
//   - TTFT minus the fitted first token is the prefill, taken as compute
//     bound when it lasts longer than reading the weights: efficiency =
//     prefill FLOPs / (peak compute x time); prompts under 64 tokens are
//     dominated by overheads and skipped;
//   - load gives the disk speed after the per-device initialization.
//
// Each estimate is the median over its measurements and capped at 1 (a note
// then says the profile's peak is too low). disk is the node's current disk
// speed in bytes/s.
func Calibrate(spec model.Spec, fileBytes uint64, kv model.KVType, dev vdevice.DeviceState, disk float64, ms []vdevice.Measurement) (Fit, error) {
	if fileBytes == 0 {
		return Fit{}, errors.New("sim: calibration needs the model's file size")
	}
	w := newWorkload(spec, fileBytes, kv)
	cpu := dev.Kind == vdevice.KindCPU
	peakBW, peakF := dev.MemBandwidth, dev.TFLOPS*1e12
	if peakBW == 0 {
		peakBW = map[bool]float64{true: defaultCPUBandwidth, false: defaultDeviceBandwidth}[cpu]
	}
	if peakF == 0 {
		peakF = map[bool]float64{true: defaultCPUTFLOPS, false: defaultDeviceTFLOPS}[cpu] * 1e12
	}
	inits := time.Duration(0)
	if !cpu {
		inits = deviceInit
	}
	seg := func(em, ec float64) []segment {
		return []segment{{id: dev.ID, frac: 1, bw: peakBW * em, flops: peakF * ec}}
	}
	fit := Fit{Device: dev.ID}
	median := func(v []float64) float64 {
		if len(v) == 0 {
			return 0
		}
		slices.Sort(v)
		return v[len(v)/2]
	}
	capped := func(name string, v float64) float64 {
		if v > 1 {
			fit.Notes = append(fit.Notes, fmt.Sprintf("measured %s is %.0f%% of the profile's peak: raise the peak (efficiency capped at 1)", name, 100*v))
			return 1
		}
		return v
	}
	var mem []float64
	for _, m := range ms {
		if m.Kind == vdevice.MeasureDecode {
			t := 1 / m.TokensPerSecond
			mem = append(mem, (w.read(1)+w.kv*float64(m.Tokens))/(peakBW*t))
		}
	}
	fit.Memory = capped("memory bandwidth", median(mem))
	em := cmp0(fit.Memory, dev.MemEfficiency)
	var comp []float64
	for _, m := range ms {
		if m.Kind != vdevice.MeasureTTFT || m.Tokens < 64 {
			continue
		}
		n := float64(m.Tokens)
		pre := m.Ms/1000 - w.decode(seg(em, 1), m.Tokens).Seconds()
		if pre <= 0 || w.read(float64(m.Tokens))/(peakBW*em) >= pre {
			continue // memory bound or overhead: says nothing about compute
		}
		comp = append(comp, (n*(w.flops+w.expertFlops)+w.attn*n*n/2)/(peakF*pre))
	}
	fit.Compute = capped("compute", median(comp))
	var disks []float64
	for _, m := range ms {
		if m.Kind == vdevice.MeasureLoad {
			if t := time.Duration(m.Ms*float64(time.Millisecond)) - inits; t > 0 {
				disks = append(disks, float64(fileBytes)/t.Seconds())
			}
		}
	}
	fit.Disk = median(disks)
	if fit.Memory == 0 && fit.Compute == 0 && fit.Disk == 0 {
		return fit, errors.New("sim: no measurement could be fitted (decode, ttft of 64+ tokens, or load)")
	}
	predict := func(m vdevice.Measurement, em, ec, disk float64) float64 {
		s := seg(em, ec)
		switch m.Kind {
		case vdevice.MeasureDecode:
			return 1 / w.decode(s, m.Tokens).Seconds()
		case vdevice.MeasureTTFT:
			return (w.prefill(s, m.Tokens, 0) + w.decode(s, m.Tokens)).Seconds() * 1000
		}
		return (seconds(float64(fileBytes)/disk) + inits).Seconds() * 1000
	}
	for _, m := range ms {
		measured := m.Ms
		if m.Kind == vdevice.MeasureDecode {
			measured = m.TokensPerSecond
		}
		fit.Rows = append(fit.Rows, Residual{
			Kind: m.Kind, Tokens: m.Tokens, Measured: measured,
			Before: predict(m, dev.MemEfficiency, dev.ComputeEfficiency, disk),
			After:  predict(m, cmp0(fit.Memory, dev.MemEfficiency), cmp0(fit.Compute, dev.ComputeEfficiency), cmp0(fit.Disk, disk)),
		})
	}
	return fit, nil
}

// cmp0 is v, or def when v is zero.
func cmp0(v, def float64) float64 {
	if v == 0 {
		return def
	}
	return v
}
