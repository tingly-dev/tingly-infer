package parity

import (
	"fmt"
	"math"
)

// Divergence is the first mismatch between two engines (or between two runs of
// the same engine for internal consistency checks).
type Divergence struct {
	Stage  string  `json:"stage"`
	Index  int     `json:"index,omitempty"`
	A      string  `json:"a,omitempty"`
	B      string  `json:"b,omitempty"`
	Detail string  `json:"detail,omitempty"`
	MaxAbs float64 `json:"max_abs,omitempty"`
	MaxRel float64 `json:"max_rel,omitempty"`
	Cosine float64 `json:"cosine,omitempty"`
}

func (d *Divergence) Error() string {
	if d == nil {
		return ""
	}
	if d.Detail != "" {
		return d.Stage + ": " + d.Detail
	}
	return d.Stage
}

// vectorDiff summarizes one numeric comparison.
type vectorDiff struct {
	MaxAbs     float64
	MaxRel     float64
	Cosine     float64
	FirstIndex int
}

// compareVectors checks lengths, the element-wise tolerance and the minimum
// cosine. The tolerance is absolute plus relative, the shape that tolerates
// accumulator rounding without hiding a genuinely different distribution.
func compareVectors(a, b []float32, abs, rel, minCosine float64) (vectorDiff, bool) {
	d := vectorDiff{FirstIndex: -1}
	if len(a) != len(b) {
		d.FirstIndex = min(len(a), len(b))
		return d, false
	}
	if len(a) == 0 {
		d.FirstIndex = 0
		return d, false
	}
	var dot, na, nb float64
	ok := true
	for i, x := range a {
		y := b[i]
		fx, fy := float64(x), float64(y)
		scale := math.Max(math.Abs(fx), math.Abs(fy))
		diff := math.Abs(fx - fy)
		// Relative error is only meaningful away from zero; use the absolute
		// tolerance there instead of dividing by an almost-zero logit.
		r := diff
		if scale > 1e-6 {
			r = diff / scale
		}
		if diff > d.MaxAbs {
			d.MaxAbs = diff
		}
		if r > d.MaxRel {
			d.MaxRel = r
		}
		if diff > abs+rel*scale {
			if ok {
				d.FirstIndex = i
				ok = false
			}
		}
		dot += fx * fy
		na += fx * fx
		nb += fy * fy
	}
	if na > 0 && nb > 0 {
		d.Cosine = dot / (math.Sqrt(na) * math.Sqrt(nb))
	}
	if d.Cosine < minCosine {
		ok = false
	}
	return d, ok
}

func compareInts(stage string, a, b []int) *Divergence {
	if len(a) != len(b) {
		return &Divergence{Stage: stage, Index: min(len(a), len(b)),
			Detail: fmt.Sprintf("length %d != %d", len(a), len(b))}
	}
	for i := range a {
		if a[i] != b[i] {
			return &Divergence{Stage: stage, Index: i,
				A: fmt.Sprintf("%d", a[i]), B: fmt.Sprintf("%d", b[i]),
				Detail: fmt.Sprintf("token %d differs", i)}
		}
	}
	return nil
}

func compareText(stage, a, b string) *Divergence {
	if a == b {
		return nil
	}
	i := 0
	for i < len(a) && i < len(b) && a[i] == b[i] {
		i++
	}
	return &Divergence{Stage: stage, Index: i,
		A: snippet(a, i), B: snippet(b, i),
		Detail: fmt.Sprintf("text differs at byte %d", i)}
}

func snippet(s string, i int) string {
	const pad = 24
	lo := max(0, i-pad)
	hi := min(len(s), i+pad)
	out := s[lo:hi]
	if lo > 0 {
		out = "..." + out
	}
	if hi < len(s) {
		out += "..."
	}
	return out
}

func compareVector(stage string, a, b []float32, abs, rel, cosine float64) (*Divergence, vectorDiff) {
	d, ok := compareVectors(a, b, abs, rel, cosine)
	if ok {
		return nil, d
	}
	div := &Divergence{Stage: stage, Index: d.FirstIndex,
		A:      fmt.Sprintf("%.6g", valueAt(a, d.FirstIndex)),
		B:      fmt.Sprintf("%.6g", valueAt(b, d.FirstIndex)),
		Detail: fmt.Sprintf("max_abs=%.3g max_rel=%.3g cosine=%.7f", d.MaxAbs, d.MaxRel, d.Cosine),
		MaxAbs: d.MaxAbs, MaxRel: d.MaxRel, Cosine: d.Cosine}
	if len(a) != len(b) {
		div.Detail = fmt.Sprintf("length %d != %d", len(a), len(b))
	}
	return div, d
}

func valueAt(v []float32, i int) float32 {
	if i < 0 || i >= len(v) {
		return 0
	}
	return v[i]
}

// compareExact requires bit-identical rows. It is used where two bindings run
// the same native call and any difference is a migration defect, not
// accumulation drift.
func compareExact(stage string, a, b []float32) (*Divergence, vectorDiff) {
	// A NaN difference is invisible to the tolerance test (every comparison
	// with NaN is false) and leaves MaxAbs at zero, so reject it explicitly
	// instead of reporting an exact match.
	if len(a) == len(b) {
		for i := range a {
			if math.IsNaN(float64(a[i])) != math.IsNaN(float64(b[i])) {
				d, _ := compareVectors(a, b, 0, 0, 0)
				return &Divergence{Stage: stage, Index: i,
					A: fmt.Sprintf("%v", a[i]), B: fmt.Sprintf("%v", b[i]),
					Detail: "one side is NaN",
					MaxAbs: d.MaxAbs, MaxRel: d.MaxRel, Cosine: d.Cosine}, d
			}
		}
	}
	return compareVector(stage, a, b, 0, 0, 0)
}
