package sampling

import (
	"math"
	"runtime"
	"slices"
	"testing"
)

// TestPhiloxKnownAnswers pins philox4x32 to the Random123 "Philox4x32 10"
// known-answer vectors.
func TestPhiloxKnownAnswers(t *testing.T) {
	for _, c := range []struct {
		ctr  [4]uint32
		key  [2]uint32
		want [4]uint32
	}{
		{[4]uint32{0, 0, 0, 0}, [2]uint32{0, 0}, [4]uint32{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}},
		{[4]uint32{0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff}, [2]uint32{0xffffffff, 0xffffffff}, [4]uint32{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd}},
		{[4]uint32{0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344}, [2]uint32{0xa4093822, 0x299f31d0}, [4]uint32{0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1}},
	} {
		if got := philox4x32(c.ctr, c.key); got != c.want {
			t.Errorf("philox4x32(%08x, %08x) = %08x, want %08x", c.ctr, c.key, got, c.want)
		}
	}
}

// TestSeededStreams pins the first tokens a few seeds draw. They were
// recorded from GoInfer's sampler; a change here changes what users' seeds
// produce.
func TestSeededStreams(t *testing.T) {
	row := make([]float32, 64)
	for i := range row {
		row[i] = float32(math.Sin(float64(i)*0.7) * 3)
	}
	for _, c := range []struct {
		name string
		p    Params
	}{
		{"temp", Params{Temperature: 1, Seed: 42}},
		{"topk", Params{Temperature: 1, TopK: 8, Seed: 42}},
		{"topp", Params{Temperature: 1, TopP: 0.9, Seed: 42}},
		{"minp", Params{Temperature: 1, MinP: 0.1, Seed: 42}},
	} {
		s := New(c.p)
		var got []int
		for range 8 {
			id, err := s.Sample(row)
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, id)
		}
		if want := seededWant[c.name]; !slices.Equal(got, want) {
			t.Errorf("%s: got %v, want %v", c.name, got, want)
		}
	}
}

var seededWant = map[string][]int{
	"temp": {2, 28, 55, 48, 55, 56, 2, 10},
	"topk": {38, 56, 20, 47, 56, 38, 2, 38},
	"topp": {11, 56, 21, 38, 56, 11, 55, 11},
	"minp": {11, 56, 30, 29, 56, 11, 46, 11},
}

func TestGreedyIgnoresFilters(t *testing.T) {
	row := []float32{1, 5, 5, 2}
	s := New(Params{TopK: 1, TopP: 0.1, MinP: 0.9, Seed: 3})
	for range 4 {
		if id, _ := s.Sample(row); id != 1 {
			t.Fatalf("greedy = %d, want 1 (lowest tied index)", id)
		}
	}
}

func TestFiltersRestrictTheDraw(t *testing.T) {
	row := []float32{0, 4, 3.9, 1, 3.8, -2}
	for _, c := range []struct {
		name  string
		p     Params
		allow []int
	}{
		{"topk", Params{Temperature: 5, TopK: 2}, []int{1, 2}},
		{"topk1", Params{Temperature: 5, TopK: 1}, []int{1}},
		{"minp", Params{Temperature: 1, MinP: 0.5}, []int{1, 2, 4}},
		{"minp-over-one", Params{Temperature: 1, MinP: 3}, []int{1}},
		{"topp", Params{Temperature: 1, TopP: 0.3}, []int{1}},
	} {
		for seed := range int64(200) {
			c.p.Seed = seed
			if id, _ := New(c.p).Sample(row); !slices.Contains(c.allow, id) {
				t.Fatalf("%s seed %d drew %d, outside %v", c.name, seed, id, c.allow)
			}
		}
	}
}

func TestMaskedTokensAreNeverDrawn(t *testing.T) {
	inf := float32(math.Inf(-1))
	row := []float32{inf, 2, inf, 1, inf}
	for _, p := range []Params{{Temperature: 1}, {Temperature: 1, TopP: 0.99}, {Temperature: 2, MinP: 0.0001}, {Temperature: 3, TopK: 5}} {
		for seed := range int64(200) {
			p.Seed = seed
			if id, _ := New(p).Sample(row); id != 1 && id != 3 {
				t.Fatalf("%+v drew masked token %d", p, id)
			}
		}
	}
}

func TestPenaltiesAndBias(t *testing.T) {
	row := []float32{2, 1.9, 0}
	if id, _ := New(Params{LogitBias: map[int]float32{2: 10}}).Sample(row); id != 2 {
		t.Errorf("bias: got %d, want 2", id)
	}
	s := New(Params{RepeatPenalty: 2})
	s.Observe(0)
	if id, _ := s.Sample(row); id != 1 {
		t.Errorf("repeat penalty: got %d, want 1", id)
	}
	s = New(Params{FrequencyPenalty: 0.06})
	s.Observe(0) // one occurrence: 2-0.06 = 1.94 still wins
	if id, _ := s.Sample(row); id != 0 {
		t.Errorf("frequency once: got %d, want 0", id)
	}
	// Now 0 has two occurrences (observed + drawn): 2-0.12 < 1.9.
	if id, _ := s.Sample(row); id != 1 {
		t.Errorf("frequency twice: got %d, want 1", id)
	}
	s = New(Params{PresencePenalty: 1, RepeatLastN: 1})
	s.Observe(0, 1)
	if id, _ := s.Sample(row); id != 0 {
		t.Errorf("window: got %d, want 0 (only token 1 is in the window)", id)
	}
	orig := slices.Clone(row)
	s = New(Params{PresencePenalty: 5, LogitBias: map[int]float32{1: 3}})
	s.Observe(0, 1, 2)
	s.Sample(row)
	if !slices.Equal(row, orig) {
		t.Errorf("caller's logits changed: %v", row)
	}
}

func TestLogprobs(t *testing.T) {
	row := []float32{1, 3, 2, 3}
	r, err := New(Params{Logprobs: true, TopLogprobs: 3}).SampleWithInfo(row)
	if err != nil {
		t.Fatal(err)
	}
	z := math.Exp(1) + 2*math.Exp(3) + math.Exp(2)
	want := math.Log(math.Exp(3) / z)
	if r.ID != 1 || math.Abs(r.Logprob-want) > 1e-12 {
		t.Fatalf("got %+v, want id 1 logprob %v", r, want)
	}
	if ids := []int{r.Top[0].ID, r.Top[1].ID, r.Top[2].ID}; !slices.Equal(ids, []int{1, 3, 2}) {
		t.Errorf("top ids %v, want [1 3 2]", ids)
	}
	if r, _ := New(Params{}).SampleWithInfo(row); r.Logprob != 0 || r.Top != nil {
		t.Errorf("logprobs off: got %+v", r)
	}
}

func TestEmptyLogits(t *testing.T) {
	if _, err := New(Params{}).Sample(nil); err == nil {
		t.Fatal("want an error for empty logits")
	}
}

// TestMachineIndependent runs a parallel-chunk draw at several GOMAXPROCS
// values and requires the same stream.
func TestMachineIndependent(t *testing.T) {
	row := make([]float32, 20000)
	for i := range row {
		row[i] = float32(math.Sin(float64(i)*1.3) * 0.01)
	}
	draw := func() []int {
		var out []int
		for _, p := range []Params{{Temperature: 1, Seed: 5}, {Temperature: 1, TopP: 0.5, Seed: 5}} {
			s := New(p)
			for range 5 {
				id, _ := s.Sample(row)
				out = append(out, id)
			}
		}
		return out
	}
	want := draw()
	for _, procs := range []int{1, 2, 8} {
		t.Run("", func(t *testing.T) {
			prev := setProcs(procs)
			defer setProcs(prev)
			if got := draw(); !slices.Equal(got, want) {
				t.Errorf("GOMAXPROCS %d: got %v, want %v", procs, got, want)
			}
		})
	}
}

func setProcs(n int) int { return runtime.GOMAXPROCS(n) }

// TestFullyMaskedRow: with every token masked to -Inf there is no
// distribution, so every path returns the argmax (GoInfer's filtered path drew
// an arbitrary token from NaN probabilities).
func TestFullyMaskedRow(t *testing.T) {
	inf := float32(math.Inf(-1))
	row := []float32{inf, inf, inf, inf, inf}
	for _, p := range []Params{{}, {Temperature: 1}, {Temperature: 1, TopK: 2}, {Temperature: 1, TopP: 0.5}, {Temperature: 1, MinP: 0.1}, {Temperature: 1, TopP: 0.9, Logprobs: true}} {
		if id, err := New(p).Sample(row); err != nil || id != 0 {
			t.Errorf("%+v: got %d, %v; want 0", p, id, err)
		}
	}
}

// TestTopPOneIsOff: top-p ≥ 1 alone must draw the temperature-only stream.
func TestTopPOneIsOff(t *testing.T) {
	row := []float32{1, 2, 3, 2.5, 0}
	a, b := New(Params{Temperature: 1, Seed: 7}), New(Params{Temperature: 1, TopP: 1, Seed: 7})
	for range 50 {
		x, _ := a.Sample(row)
		y, _ := b.Sample(row)
		if x != y {
			t.Fatalf("top-p 1 drew %d, top-p 0 drew %d", y, x)
		}
	}
}
