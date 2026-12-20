package tokenizerbench

import (
	"strings"
	"testing"
)

func TestNewStat(t *testing.T) {
	if got := NewStat(nil); got != (Stat{}) {
		t.Fatalf("NewStat(nil) = %+v", got)
	}
	vals := []float64{5, 1, 3, 2, 4}
	got := NewStat(vals)
	if got.Median != 3 || got.Min != 1 || got.Max != 5 || got.N != 5 {
		t.Fatalf("NewStat odd = %+v", got)
	}
	// NewStat must not modify the caller's slice.
	for i, want := range []float64{5, 1, 3, 2, 4} {
		if vals[i] != want {
			t.Fatalf("input mutated: %v", vals)
		}
	}
	got = NewStat([]float64{4, 2})
	if got.Median != 3 || got.Min != 2 || got.Max != 4 || got.N != 2 {
		t.Fatalf("NewStat even = %+v", got)
	}
}

func TestCalibrateOps(t *testing.T) {
	cases := []struct {
		nsPerOp float64
		target  int64
		maxOps  int
		want    int
	}{
		{100, 1000, 100, 10},
		{0, 1000, 100, 100}, // coarse clock still yields the capped loop
		{10000, 1000, 100, 1},
		{1, 1000, 100, 100},
	}
	for _, tc := range cases {
		if got := CalibrateOps(tc.nsPerOp, tc.target, tc.maxOps); got != tc.want {
			t.Errorf("CalibrateOps(%v, %d, %d) = %d, want %d", tc.nsPerOp, tc.target, tc.maxOps, got, tc.want)
		}
	}
}

type fakeCodec struct{}

func (fakeCodec) Encode(c Case) ([]int, error) {
	text := c.FlatText()
	ids := make([]int, 0, len(text))
	for _, r := range text {
		ids = append(ids, int(r)%1000+3)
	}
	ids = append(ids, 1)
	return ids, nil
}

func (fakeCodec) Decode(ids []int) (string, error) {
	var b strings.Builder
	for _, id := range ids {
		if id == 1 {
			continue
		}
		b.WriteRune(rune(id - 3))
	}
	return b.String(), nil
}

func TestMeasureFakeCodec(t *testing.T) {
	corpus := testCorpus()
	cfg := MeasureConfig{Warmups: 1, Reps: 2, TargetNs: 200_000, MaxOps: 4}
	res, err := Measure(BackendTokenizer, "go-pure", "v1", "go-memstats", fakeCodec{}, corpus, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if res.Status != StatusOK || res.Name != BackendTokenizer || res.Version != "v1" {
		t.Fatalf("result header = %+v", res)
	}
	if res.Summary == nil || len(res.Cases) != len(corpus.Cases) {
		t.Fatalf("summary/cases = %+v", res)
	}
	// Measure alone performs no reference comparison, so every case is
	// unverified (skipped) until the caller applies parity.
	if res.Summary.Parity.Matched != 0 || res.Summary.Parity.Skipped != len(corpus.Cases) || res.Summary.Parity.Cases != len(corpus.Cases) {
		t.Fatalf("parity = %+v", res.Summary.Parity)
	}
	for i, tc := range corpus.Cases {
		cr := res.Cases[i]
		if cr.ID != tc.ID || cr.Bucket != tc.Bucket {
			t.Fatalf("case %d = %+v, want %s/%s", i, cr, tc.Bucket, tc.ID)
		}
		if cr.Kind == "segments" && !tc.IsSegments() {
			t.Fatalf("%s kind = segments for a text case", cr.ID)
		}
		if cr.Tokens == 0 || cr.Encode.TokensPerOp != cr.Tokens || cr.Decode.TokensPerOp != cr.Tokens {
			t.Fatalf("%s token counts = %+v", cr.ID, cr)
		}
		if !cr.Encode.Valid() || !cr.Decode.Valid() {
			t.Fatalf("%s metrics invalid: %+v / %+v", cr.ID, cr.Encode, cr.Decode)
		}
		if len(cr.Encode.Reps) != 2 || len(cr.Decode.Reps) != 2 {
			t.Fatalf("%s reps = %d/%d", cr.ID, len(cr.Encode.Reps), len(cr.Decode.Reps))
		}
		if cr.Encode.AllocsPerOp == nil || cr.Encode.AllocBytesPerOp == nil {
			t.Fatalf("%s missing alloc stats", cr.ID)
		}
		if cr.Encode.OpsPerRep < 1 || cr.Encode.OpsPerRep > cfg.MaxOps {
			t.Fatalf("%s ops per rep = %d", cr.ID, cr.Encode.OpsPerRep)
		}
	}
	// Running a second time produces the same ids/text digests even though
	// timings differ.
	again, err := Measure(BackendTokenizer, "go-pure", "v1", "go-memstats", fakeCodec{}, corpus, cfg)
	if err != nil {
		t.Fatal(err)
	}
	for i := range res.Cases {
		if res.Cases[i].EncodeSHA256 != again.Cases[i].EncodeSHA256 || res.Cases[i].DecodeSHA256 != again.Cases[i].DecodeSHA256 {
			t.Fatalf("case %s digests changed between runs", res.Cases[i].ID)
		}
		if res.Cases[i].Tokens != again.Cases[i].Tokens {
			t.Fatalf("case %s token count changed between runs", res.Cases[i].ID)
		}
	}
}

func TestMeasureRejectsBadConfig(t *testing.T) {
	corpus := testCorpus()
	bad := []MeasureConfig{
		{Warmups: -1, Reps: 1, TargetNs: 1, MaxOps: 1},
		{Warmups: 0, Reps: 0, TargetNs: 1, MaxOps: 1},
		{Warmups: 0, Reps: 1, TargetNs: 0, MaxOps: 1},
		{Warmups: 0, Reps: 1, TargetNs: 1, MaxOps: 0},
	}
	for _, cfg := range bad {
		if _, err := Measure("x", "y", "z", "", fakeCodec{}, corpus, cfg); err == nil {
			t.Errorf("Measure accepted invalid config %+v", cfg)
		}
	}
}
