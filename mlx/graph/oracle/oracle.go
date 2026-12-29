// Package oracle compares a Go implementation of an MLX model step against a
// compact reference captured from Python mlx-lm (script/mlxexport/oracle.py).
//
// The reference is a JSON file holding the prompt token ids and, for every
// decode position, either the full logits (small vocabularies) or the top-k
// logits plus their indices, along with the argmax and the greedy token. The
// harness feeds the prompt to Step.Prefill, then the reference's greedy token
// to Step.Step step by step, so every comparison uses the same context on both
// sides. It reports, per step, the largest absolute logit difference, whether
// the argmax agrees and whether the greedy token agrees.
//
// Greedy tokens must match exactly: a graph that changes a rank is wrong no
// matter how small the numeric difference. Logits are allowed a small absolute
// tolerance (see DefaultTolerance) because a different but valid kernel order
// can move float16 logits by a few ULPs while preserving every rank.
//
// The package does not load MLX or weights; the Step implementation does that.
package oracle

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"strings"
)

// Format is the reference file layout this package reads.
const Format = 1

// DefaultTolerance is the default absolute logit tolerance. Float16 logits
// reach magnitude 30, where one ULP is 2^-6 = 0.0156, and a different but
// valid kernel order can move a logit by a few ULPs. 5e-2 is about three ULPs
// there and still far below what a wrong graph produces (the deliberately
// shifted-position runs in script/mlxexport/runner differ by 2.2 to 6.1 while
// greedy tokens diverge). A reference may carry its own logit_tolerance, and a
// caller may override it in Options.
const DefaultTolerance = 5e-2

// BFloat16ULPs is the logit tolerance, in units in the last place, of a
// reference whose model computes bfloat16 logits (logit_dtype "bfloat16").
// bfloat16 keeps 8 significand bits to float16's 11, so one ULP at magnitude
// 16 to 32 is 0.125: DefaultTolerance is below a single bfloat16 step, and any
// valid change of kernel order (another CPU's SIMD width, Accelerate instead
// of OpenBLAS) fails the check while every rank is preserved. Qwen3-0.6B-4bit
// captured on linux/amd64 CPU and replayed on an M2 Max CPU differs by 0.375,
// three ULPs, with 16/16 argmax and greedy matches. Four ULPs (0.5 there, 0.25
// below 16) still sits well under the 2.2 to 6.1 a wrong graph produces.
const BFloat16ULPs = 4

// Logit dtypes a reference may record.
const (
	Float32  = "float32"
	Float16  = "float16"
	BFloat16 = "bfloat16"
)

// Reduction kinds.
const (
	TopK = "top-k"
	Full = "full"
)

// Step is one MLX model instance under test. Prefill consumes the whole
// prompt and returns the logits of its last token; Step appends one token and
// returns the logits at that position. Both return one logit per vocabulary
// entry, in vocabulary order.
type Step interface {
	Prefill(tokens []int32) ([]float32, error)
	Step(token int32) ([]float32, error)
}

// Versions records the stack that produced a reference.
type Versions struct {
	MLX    string `json:"mlx"`
	MLXLM  string `json:"mlx_lm"`
	Python string `json:"python,omitempty"`
}

// Reduction describes how the per-step logits were compressed.
type Reduction struct {
	Kind string `json:"kind"` // TopK or Full
	K    int    `json:"k,omitempty"`
}

// Reference is one model's captured mlx-lm behaviour.
type Reference struct {
	Format     int
	Model      string
	Revision   string
	PromptText string
	Prompt     []int32
	Steps      int
	VocabSize  int
	Versions   Versions
	Reduction  Reduction
	Tolerance  float64
	// LogitDType is the dtype the model computes logits in before the
	// float32 cast (float32, float16 or bfloat16); empty when unrecorded.
	LogitDType string
	Argmax     []int32 // argmax of each position's logits
	Greedy     []int32 // token produced at each position (same as Argmax in mlx-lm)

	topIndices []int32   // Steps*K, descending by value
	topValues  []float32 // Steps*K
	fullLogits []float32 // Steps*VocabSize
}

// wire is the on-disk JSON form. Logits travel as base64 little-endian
// arrays: float32 values and uint32 indices, which keeps a 16-step, top-64
// reference in the tens of kilobytes and preserves every bit.
type wire struct {
	Format         int       `json:"format"`
	Model          string    `json:"model"`
	Revision       string    `json:"revision,omitempty"`
	PromptText     string    `json:"prompt_text,omitempty"`
	Prompt         []int32   `json:"prompt"`
	Steps          int       `json:"steps"`
	VocabSize      int       `json:"vocab_size"`
	Versions       Versions  `json:"versions"`
	Reduction      Reduction `json:"reduction"`
	LogitTolerance float64   `json:"logit_tolerance,omitempty"`
	LogitDType     string    `json:"logit_dtype,omitempty"`
	Argmax         []int32   `json:"argmax"`
	Greedy         []int32   `json:"greedy"`
	TopIndices     string    `json:"top_indices_b64,omitempty"`
	TopValues      string    `json:"top_values_b64,omitempty"`
	Logits         string    `json:"logits_b64,omitempty"`
}

// Load reads a reference file and validates its shape.
func Load(path string) (*Reference, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var w wire
	if err := json.Unmarshal(b, &w); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	r := &Reference{
		Format: w.Format, Model: w.Model, Revision: w.Revision, PromptText: w.PromptText,
		Prompt: w.Prompt, Steps: w.Steps, VocabSize: w.VocabSize, Versions: w.Versions,
		Reduction: w.Reduction, Tolerance: w.LogitTolerance, LogitDType: w.LogitDType, Argmax: w.Argmax, Greedy: w.Greedy,
	}
	if err := r.validate(w); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return r, nil
}

func (r *Reference) validate(w wire) error {
	if r.Format != Format {
		return fmt.Errorf("format %d, want %d", r.Format, Format)
	}
	if r.Model == "" {
		return fmt.Errorf("no model")
	}
	switch r.LogitDType {
	case "", Float32, Float16, BFloat16:
	default:
		return fmt.Errorf("unknown logit_dtype %q", r.LogitDType)
	}
	if len(r.Prompt) == 0 {
		return fmt.Errorf("empty prompt")
	}
	if r.Steps <= 0 {
		return fmt.Errorf("steps %d", r.Steps)
	}
	if r.VocabSize <= 0 {
		return fmt.Errorf("vocab_size %d", r.VocabSize)
	}
	if len(r.Argmax) != r.Steps || len(r.Greedy) != r.Steps {
		return fmt.Errorf("%d argmax and %d greedy tokens, want steps=%d", len(r.Argmax), len(r.Greedy), r.Steps)
	}
	if r.Versions.MLX == "" || r.Versions.MLXLM == "" {
		return fmt.Errorf("missing mlx or mlx_lm version")
	}
	switch r.Reduction.Kind {
	case Full:
		v, err := decodeF32(w.Logits, r.Steps*r.VocabSize)
		if err != nil {
			return fmt.Errorf("logits_b64: %w", err)
		}
		if err := finite(v); err != nil {
			return fmt.Errorf("logits: %w", err)
		}
		r.fullLogits = v
	case TopK:
		k := r.Reduction.K
		if k <= 0 || k > r.VocabSize {
			return fmt.Errorf("top-k %d for vocab %d", k, r.VocabSize)
		}
		idx, err := decodeI32(w.TopIndices, r.Steps*k)
		if err != nil {
			return fmt.Errorf("top_indices_b64: %w", err)
		}
		val, err := decodeF32(w.TopValues, r.Steps*k)
		if err != nil {
			return fmt.Errorf("top_values_b64: %w", err)
		}
		if err := finite(val); err != nil {
			return fmt.Errorf("top values: %w", err)
		}
		for i, v := range idx {
			if v < 0 || int(v) >= r.VocabSize {
				return fmt.Errorf("top index %d at entry %d, vocab %d", v, i, r.VocabSize)
			}
		}
		r.topIndices, r.topValues = normalizeTopK(idx, val, k)
	default:
		return fmt.Errorf("reduction %q, want %q or %q", r.Reduction.Kind, TopK, Full)
	}
	for i, a := range r.Argmax {
		if a < 0 || int(a) >= r.VocabSize {
			return fmt.Errorf("argmax %d at step %d, vocab %d", a, i, r.VocabSize)
		}
	}
	for i, g := range r.Greedy {
		if g < 0 || int(g) >= r.VocabSize {
			return fmt.Errorf("greedy %d at step %d, vocab %d", g, i, r.VocabSize)
		}
	}
	return nil
}

// normalizeTopK sorts each step's entries by value descending so the rank-wise
// comparison can index them directly.
func normalizeTopK(idx []int32, val []float32, k int) ([]int32, []float32) {
	oi := make([]int32, len(idx))
	ov := make([]float32, len(val))
	for s := 0; s < len(idx)/k; s++ {
		order := make([]int, k)
		for i := range order {
			order[i] = s*k + i
		}
		sort.SliceStable(order, func(a, b int) bool { return val[order[a]] > val[order[b]] })
		for i, o := range order {
			oi[s*k+i] = idx[o]
			ov[s*k+i] = val[o]
		}
	}
	return oi, ov
}

func decodeF32(s string, want int) ([]float32, error) {
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		return nil, err
	}
	if len(b) != want*4 {
		return nil, fmt.Errorf("%d bytes, want %d", len(b), want*4)
	}
	out := make([]float32, want)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out, nil
}

func decodeI32(s string, want int) ([]int32, error) {
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		return nil, err
	}
	if len(b) != want*4 {
		return nil, fmt.Errorf("%d bytes, want %d", len(b), want*4)
	}
	out := make([]int32, want)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out, nil
}

func finite(v []float32) error {
	for i, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return fmt.Errorf("non-finite value %v at %d", x, i)
		}
	}
	return nil
}

// stored returns the reference logits of one step: every vocabulary entry for
// Full, or the k retained entries for TopK.
func (r *Reference) stored(step int) (indices []int32, values []float32) {
	if r.Reduction.Kind == Full {
		return nil, r.fullLogits[step*r.VocabSize : (step+1)*r.VocabSize]
	}
	k := r.Reduction.K
	return r.topIndices[step*k : (step+1)*k], r.topValues[step*k : (step+1)*k]
}

// Options tunes a run.
type Options struct {
	// Tolerance overrides the reference's logit_tolerance and the default
	// when positive.
	Tolerance float64
}

// StepReport is the comparison at one position.
type StepReport struct {
	Step       int
	MaxAbsDiff float64
	MaxAtIndex int // vocabulary index of the largest compared difference
	Argmax     int
	RefArgmax  int
	ArgmaxOK   bool
	Greedy     int // the token the graph would emit here
	RefGreedy  int
	GreedyOK   bool
	WithinTol  bool
	// Tolerance is the bound this step was held to: the run's tolerance,
	// widened to BFloat16ULPs at the step's largest reference logit for a
	// bfloat16 reference.
	Tolerance float64
}

// Report is the outcome of one oracle run.
type Report struct {
	Model     string
	Versions  Versions
	Reduction Reduction
	Prompt    int
	// Tolerance is the widest bound any step was held to.
	Tolerance  float64
	LogitDType string

	Steps           []StepReport
	MaxAbsDiff      float64
	ArgmaxMatches   int
	GreedyMatches   int
	OK              bool
	FirstDivergence int // step where greedy first differs, or -1
}

func (r *Report) failures() []string {
	var out []string
	for _, s := range r.Steps {
		if !s.GreedyOK {
			out = append(out, fmt.Sprintf("step %d: greedy token %d, reference %d", s.Step, s.Greedy, s.RefGreedy))
		}
		if !s.WithinTol {
			at := fmt.Sprintf("at index %d", s.MaxAtIndex)
			if s.MaxAtIndex < 0 {
				at = "at an unretained rank"
			}
			out = append(out, fmt.Sprintf("step %d: max |logit diff| %g %s exceeds tolerance %g",
				s.Step, s.MaxAbsDiff, at, s.Tolerance))
		}
	}
	return out
}

// Run feeds the reference prompt and greedy tokens through step and compares
// every position. An error means the step implementation or the reference is
// unusable (wrong shape, a failing call); a false Report.OK means the graph
// disagrees with mlx-lm.
func Run(step Step, ref *Reference, opt Options) (*Report, error) {
	tol := opt.Tolerance
	if tol <= 0 {
		tol = ref.Tolerance
	}
	if tol <= 0 {
		tol = DefaultTolerance
	}
	rep := &Report{
		Model: ref.Model, Versions: ref.Versions, Reduction: ref.Reduction,
		Prompt: len(ref.Prompt), Tolerance: tol, LogitDType: ref.LogitDType, FirstDivergence: -1,
	}
	logits, err := step.Prefill(ref.Prompt)
	if err != nil {
		return nil, fmt.Errorf("prefill: %w", err)
	}
	for i := 0; i < ref.Steps; i++ {
		if i > 0 {
			if logits, err = step.Step(ref.Greedy[i-1]); err != nil {
				return nil, fmt.Errorf("step %d: %w", i, err)
			}
		}
		sr, err := compareStep(ref, i, logits, tol)
		if err != nil {
			return nil, err
		}
		rep.Steps = append(rep.Steps, sr)
		rep.MaxAbsDiff = max(rep.MaxAbsDiff, sr.MaxAbsDiff)
		rep.Tolerance = max(rep.Tolerance, sr.Tolerance)
		if sr.ArgmaxOK {
			rep.ArgmaxMatches++
		}
		if sr.GreedyOK {
			rep.GreedyMatches++
		}
		if !sr.GreedyOK && rep.FirstDivergence < 0 {
			rep.FirstDivergence = i
		}
	}
	rep.OK = rep.GreedyMatches == ref.Steps && rep.ArgmaxMatches == ref.Steps
	for _, s := range rep.Steps {
		if !s.WithinTol {
			rep.OK = false
		}
	}
	return rep, nil
}

func compareStep(ref *Reference, i int, got []float32, tol float64) (StepReport, error) {
	if len(got) != ref.VocabSize {
		return StepReport{}, fmt.Errorf("step %d: got %d logits, reference has %d", i, len(got), ref.VocabSize)
	}
	if err := finite(got); err != nil {
		return StepReport{}, fmt.Errorf("step %d: %w", i, err)
	}
	sr := StepReport{Step: i, MaxAtIndex: -1}
	indices, values := ref.stored(i)
	for j, v := range values {
		at := j
		if indices != nil {
			at = int(indices[j])
		}
		if d := math.Abs(float64(got[at] - v)); d > sr.MaxAbsDiff {
			sr.MaxAbsDiff, sr.MaxAtIndex = d, at
		}
	}
	if ref.Reduction.Kind == TopK {
		// Also compare the k largest values rank by rank. A wrong graph can
		// lift an index the reference did not keep into the top ranks; the
		// index-wise comparison above cannot see that, this one can.
		k := ref.Reduction.K
		top := topValues(got, k)
		for j := 0; j < k; j++ {
			if d := math.Abs(float64(top[j] - values[j])); d > sr.MaxAbsDiff {
				sr.MaxAbsDiff, sr.MaxAtIndex = d, -1
			}
		}
	}
	sr.Argmax = argmax(got)
	sr.RefArgmax = int(ref.Argmax[i])
	sr.ArgmaxOK = sr.Argmax == sr.RefArgmax
	sr.Greedy, sr.RefGreedy = sr.Argmax, int(ref.Greedy[i])
	sr.GreedyOK = sr.Greedy == sr.RefGreedy
	sr.Tolerance = tol
	if ref.LogitDType == BFloat16 {
		var peak float64
		for _, v := range values {
			peak = max(peak, math.Abs(float64(v)))
		}
		sr.Tolerance = max(tol, BFloat16ULPs*bfloat16ULP(peak))
	}
	sr.WithinTol = sr.MaxAbsDiff <= sr.Tolerance
	return sr, nil
}

// bfloat16ULP is the spacing of bfloat16 values at magnitude x: 7 stored
// significand bits, so 2^(exponent-7).
func bfloat16ULP(x float64) float64 {
	if x == 0 || math.IsInf(x, 0) || math.IsNaN(x) {
		return 0
	}
	_, exp := math.Frexp(x) // x = frac * 2^exp, frac in [0.5, 1)
	return math.Ldexp(1, exp-1-7)
}

func argmax(v []float32) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// topValues returns the k largest values in descending order.
func topValues(v []float32, k int) []float32 {
	k = min(k, len(v))
	sorted := slices.Clone(v)
	slices.Sort(sorted)
	out := make([]float32, k)
	for i := range out {
		out[i] = sorted[len(sorted)-1-i]
	}
	return out
}

// String renders a human-readable report: a per-step table followed by a
// pass/fail line and, on failure, one line per disagreeing check.
func (r *Report) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "oracle: %s (mlx %s, mlx-lm %s)\n", r.Model, r.Versions.MLX, r.Versions.MLXLM)
	red := "full logits"
	if r.Reduction.Kind == TopK {
		red = fmt.Sprintf("top-%d logits", r.Reduction.K)
	}
	tol := fmt.Sprintf("tolerance %g", r.Tolerance)
	if r.LogitDType == BFloat16 {
		tol += fmt.Sprintf(" (bfloat16 logits: %d ULPs)", BFloat16ULPs)
	}
	fmt.Fprintf(&b, "prompt %d tokens, %d positions, %s, %s\n", r.Prompt, len(r.Steps), red, tol)
	b.WriteString("step   max|logit diff|   argmax      greedy\n")
	for _, s := range r.Steps {
		arg := "ok"
		if !s.ArgmaxOK {
			arg = fmt.Sprintf("got %d want %d", s.Argmax, s.RefArgmax)
		}
		gre := "ok"
		if !s.GreedyOK {
			gre = fmt.Sprintf("got %d want %d", s.Greedy, s.RefGreedy)
		}
		fmt.Fprintf(&b, "%4d   %13g   %-10s  %s\n", s.Step, s.MaxAbsDiff, arg, gre)
	}
	if r.OK {
		fmt.Fprintf(&b, "PASS: %d/%d argmax, %d/%d greedy, max|diff| %g <= %g\n",
			r.ArgmaxMatches, len(r.Steps), r.GreedyMatches, len(r.Steps), r.MaxAbsDiff, r.Tolerance)
		return b.String()
	}
	fmt.Fprintf(&b, "FAIL: %d/%d argmax, %d/%d greedy, max|diff| %g, tolerance %g",
		r.ArgmaxMatches, len(r.Steps), r.GreedyMatches, len(r.Steps), r.MaxAbsDiff, r.Tolerance)
	if r.FirstDivergence >= 0 {
		fmt.Fprintf(&b, ", first greedy divergence at step %d", r.FirstDivergence)
	}
	b.WriteString("\n")
	for _, f := range r.failures() {
		b.WriteString("  " + f + "\n")
	}
	return b.String()
}
