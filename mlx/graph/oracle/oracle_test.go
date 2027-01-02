package oracle

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func encodeF32(v []float32) string {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return base64.StdEncoding.EncodeToString(b)
}

func encodeI32(v []int32) string {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(x))
	}
	return base64.StdEncoding.EncodeToString(b)
}

func writeWire(t *testing.T, w wire) string {
	t.Helper()
	b, err := json.Marshal(w)
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), "ref.json")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func baseWire(steps, vocab int, prompt []int32) wire {
	return wire{
		Format: Format, Model: "test/model", Prompt: prompt, Steps: steps, VocabSize: vocab,
		Versions: Versions{MLX: "0.33.0", MLXLM: "0.32.2"},
	}
}

// fakeStep replays per-position logits and records what it was fed.
type fakeStep struct {
	steps     [][]float32
	prefilled []int32
	stepped   []int32
}

func (f *fakeStep) Prefill(tokens []int32) ([]float32, error) {
	f.prefilled = append([]int32(nil), tokens...)
	return f.steps[0], nil
}

func (f *fakeStep) Step(token int32) ([]float32, error) {
	f.stepped = append(f.stepped, token)
	return f.steps[len(f.stepped)], nil
}

func fullRef(t *testing.T, logits [][]float32) *Reference {
	t.Helper()
	steps, vocab := len(logits), len(logits[0])
	var flat []float32
	w := baseWire(steps, vocab, []int32{10, 11})
	w.Reduction = Reduction{Kind: Full}
	for _, l := range logits {
		flat = append(flat, l...)
	}
	w.Logits = encodeF32(flat)
	w.Argmax = make([]int32, steps)
	w.Greedy = make([]int32, steps)
	for i, l := range logits {
		w.Argmax[i] = int32(argmax(l))
		w.Greedy[i] = int32(argmax(l))
	}
	ref, err := Load(writeWire(t, w))
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func TestRunExactFull(t *testing.T) {
	logits := [][]float32{
		{0, 1, 5, 2, 3},
		{0, 2, 4, 1, 3},
		{1, 0, 2, 6, 3},
	}
	ref := fullRef(t, logits)
	fs := &fakeStep{steps: logits}
	rep, err := Run(fs, ref, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if !rep.OK || rep.MaxAbsDiff != 0 || rep.ArgmaxMatches != 3 || rep.GreedyMatches != 3 {
		t.Fatalf("want exact pass, got %+v", rep)
	}
	if got, want := fs.prefilled, []int32{10, 11}; !equalI32(got, want) {
		t.Errorf("prefill tokens %v, want %v", got, want)
	}
	// Steps 1 and 2 must be fed the reference greedy token of the previous
	// position, not the graph's own output.
	if got, want := fs.stepped, []int32{2, 2}; !equalI32(got, want) {
		t.Errorf("step tokens %v, want %v", got, want)
	}
	if !strings.Contains(rep.String(), "PASS") {
		t.Errorf("report does not say PASS:\n%s", rep)
	}
}

func TestRunSmallDiffWithinTolerance(t *testing.T) {
	logits := [][]float32{{0, 1, 5, 2, 3}, {0, 2, 4, 1, 3}}
	ref := fullRef(t, logits)
	got := [][]float32{{0, 1, 5.005, 2, 3}, {0, 2, 3.99, 1, 3}}
	rep, err := Run(&fakeStep{steps: got}, ref, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if !rep.OK || rep.MaxAbsDiff > DefaultTolerance || rep.MaxAbsDiff == 0 {
		t.Fatalf("want a small pass, got %+v", rep)
	}
}

func TestRunDetectsGreedyChange(t *testing.T) {
	logits := [][]float32{{0, 1, 5, 2, 3}, {0, 2, 4, 1, 3}, {1, 0, 2, 6, 3}}
	ref := fullRef(t, logits)
	got := [][]float32{
		{0, 1, 5, 2, 3},
		{0, 2, 4, 1, 3},
		{9, 0, 2, 6, 3}, // argmax moves from 3 to 0
	}
	rep, err := Run(&fakeStep{steps: got}, ref, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if rep.OK || rep.FirstDivergence != 2 || rep.GreedyMatches != 2 {
		t.Fatalf("want failure at step 2, got %+v", rep)
	}
	s := rep.String()
	if !strings.Contains(s, "FAIL") || !strings.Contains(s, "greedy token 0") || !strings.Contains(s, "step 2") {
		t.Errorf("unhelpful report:\n%s", s)
	}
}

func TestRunDetectsLargeDiff(t *testing.T) {
	logits := [][]float32{{0, 1, 5, 2, 3}}
	ref := fullRef(t, logits)
	rep, err := Run(&fakeStep{steps: [][]float32{{0, 1, 5.5, 2, 3}}}, ref, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if rep.OK || rep.Steps[0].WithinTol {
		t.Fatalf("want tolerance failure, got %+v", rep)
	}
	if !strings.Contains(rep.String(), "exceeds tolerance") {
		t.Errorf("report lacks the tolerance failure:\n%s", rep)
	}
}

func TestRunTopKDetectsLiftedRank(t *testing.T) {
	// Reference keeps 3 of 6 logits. The graph leaves the argmax alone but
	// lifts unretained index 5 to rank 2; only the rank-wise comparison of
	// the largest values can see it.
	w := baseWire(1, 6, []int32{10})
	w.Reduction = Reduction{Kind: TopK, K: 3}
	w.Argmax = []int32{2}
	w.Greedy = []int32{2}
	w.TopIndices = encodeI32([]int32{2, 1, 3})
	w.TopValues = encodeF32([]float32{5, 4, 3})
	ref, err := Load(writeWire(t, w))
	if err != nil {
		t.Fatal(err)
	}
	got := []float32{0, 4, 5, 3, 0, 4.5}
	rep, err := Run(&fakeStep{steps: [][]float32{got}}, ref, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if rep.OK || rep.Steps[0].WithinTol {
		t.Fatalf("lifted rank not detected: %+v", rep)
	}
	if rep.Steps[0].MaxAbsDiff < 1 {
		t.Fatalf("max diff %g does not reflect the unretained 4.5 and 4", rep.Steps[0].MaxAbsDiff)
	}
}

func TestRunTopKExact(t *testing.T) {
	w := baseWire(1, 6, []int32{10})
	w.Reduction = Reduction{Kind: TopK, K: 3}
	w.Argmax = []int32{2}
	w.Greedy = []int32{2}
	w.TopIndices = encodeI32([]int32{3, 1, 2}) // deliberately unsorted
	w.TopValues = encodeF32([]float32{3, 4, 5})
	ref, err := Load(writeWire(t, w))
	if err != nil {
		t.Fatal(err)
	}
	rep, err := Run(&fakeStep{steps: [][]float32{{0, 4, 5, 3, 0, 0}}}, ref, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if !rep.OK || rep.MaxAbsDiff != 0 {
		t.Fatalf("want exact top-k pass, got %+v", rep)
	}
}

func TestToleranceOverride(t *testing.T) {
	logits := [][]float32{{0, 1, 5, 2, 3}}
	ref := fullRef(t, logits)
	got := [][]float32{{0, 1, 5.005, 2, 3}}
	if rep, _ := Run(&fakeStep{steps: got}, ref, Options{Tolerance: 1e-3}); rep.OK {
		t.Errorf("override 1e-3 should reject a 5e-3 difference: %+v", rep)
	}
	if rep, _ := Run(&fakeStep{steps: got}, ref, Options{Tolerance: 1e-2}); !rep.OK {
		t.Errorf("override 1e-2 should accept a 5e-3 difference: %+v", rep)
	}
}

func TestDefaultToleranceCoversOneFP16ULP(t *testing.T) {
	// One float16 ULP at 30 is 0.015625; the default tolerance must not
	// reject a graph that is off by that much while every rank is intact.
	logits := [][]float32{{0, 1, 30, 2, 3}}
	ref := fullRef(t, logits)
	got := [][]float32{{0, 1, 30.015625, 2, 3}}
	rep, err := Run(&fakeStep{steps: got}, ref, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if !rep.OK {
		t.Fatalf("one float16 ULP should be within the default tolerance: %+v", rep)
	}
}

func TestWrongVocabSize(t *testing.T) {
	ref := fullRef(t, [][]float32{{0, 1, 5, 2, 3}})
	_, err := Run(&fakeStep{steps: [][]float32{{0, 1, 5}}}, ref, Options{})
	if err == nil || !strings.Contains(err.Error(), "3 logits") {
		t.Fatalf("want a shape error, got %v", err)
	}
}

func TestLoadRejectsBadFiles(t *testing.T) {
	ok := baseWire(1, 3, []int32{1})
	ok.Reduction = Reduction{Kind: Full}
	ok.Argmax, ok.Greedy = []int32{0}, []int32{0}
	ok.Logits = encodeF32([]float32{1, 2, 3})

	cases := map[string]func(*wire){
		"format":              func(w *wire) { w.Format = 99 },
		"steps":               func(w *wire) { w.Steps = 2 },
		"short logits":        func(w *wire) { w.Logits = encodeF32([]float32{1, 2}) },
		"bad base64":          func(w *wire) { w.Logits = "!!" },
		"missing versions":    func(w *wire) { w.Versions = Versions{} },
		"greedy out of range": func(w *wire) { w.Greedy = []int32{7} },
		"unknown reduction":   func(w *wire) { w.Reduction = Reduction{Kind: "sampled"} },
		"unknown logit dtype": func(w *wire) { w.LogitDType = "float8" },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			w := ok
			mutate(&w)
			if _, err := Load(writeWire(t, w)); err == nil {
				t.Fatal("want an error")
			}
		})
	}
}

func TestLoadNonFinite(t *testing.T) {
	w := baseWire(1, 3, []int32{1})
	w.Reduction = Reduction{Kind: Full}
	w.Argmax, w.Greedy = []int32{0}, []int32{0}
	w.Logits = encodeF32([]float32{1, float32(math.NaN()), 3})
	if _, err := Load(writeWire(t, w)); err == nil {
		t.Fatal("want a non-finite error")
	}
}

func equalI32(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// A bfloat16 reference is held to BFloat16ULPs, not to DefaultTolerance,
// which is below one bfloat16 step at the magnitude of real logits. The
// numbers are Qwen3-0.6B-4bit's: a linux/amd64 CPU reference replayed on an
// Apple M2 Max CPU moved a logit near 22 by 0.375 (three ULPs).
func TestBFloat16ToleranceInULPs(t *testing.T) {
	logits := [][]float32{{0, 1, 22.875, 2, 3}, {0, 1, 9.5, 2, 3}}
	ref := fullRef(t, logits)
	ref.LogitDType = BFloat16
	for _, tc := range []struct {
		name string
		got  [][]float32
		ok   bool
	}{
		{"three ULPs at 22", [][]float32{{0, 1, 22.5, 2, 3}, {0, 1, 9.5, 2, 3}}, true},
		{"four ULPs at 22", [][]float32{{0, 1, 23.375, 2, 3}, {0, 1, 9.5, 2, 3}}, true},
		{"five ULPs at 22", [][]float32{{0, 1, 23.5, 2, 3}, {0, 1, 9.5, 2, 3}}, false},
		// The bound follows the step's own magnitude: 0.0625 per ULP below 16.
		{"four ULPs at 9.5", [][]float32{{0, 1, 22.875, 2, 3}, {0, 1, 9.75, 2, 3}}, true},
		{"five ULPs at 9.5", [][]float32{{0, 1, 22.875, 2, 3}, {0, 1, 9.8125, 2, 3}}, false},
		{"a wrong graph", [][]float32{{0, 1, 25, 2, 3}, {0, 1, 9.5, 2, 3}}, false},
	} {
		rep, err := Run(&fakeStep{steps: tc.got}, ref, Options{})
		if err != nil {
			t.Fatal(err)
		}
		if rep.OK != tc.ok {
			t.Errorf("%s: OK=%v, want %v\n%s", tc.name, rep.OK, tc.ok, rep)
		}
	}
	// Without the dtype the same three-ULP drift is a failure, as before.
	ref.LogitDType = ""
	if rep, _ := Run(&fakeStep{steps: [][]float32{{0, 1, 22.5, 2, 3}, {0, 1, 9.5, 2, 3}}}, ref, Options{}); rep.OK {
		t.Errorf("float16-default reference accepted 0.375:\n%s", rep)
	}
	if bfloat16ULP(16) != 0.125 || bfloat16ULP(15.9) != 0.0625 || bfloat16ULP(1) != 1.0/128 {
		t.Errorf("bfloat16ULP: %g %g %g", bfloat16ULP(16), bfloat16ULP(15.9), bfloat16ULP(1))
	}
}
