package sampling

// TEMPORARY recorder for testdata/goinfer_streams.json; deleted with the
// GoInfer requirement. Run: TINGLY_RECORD_GOINFER=1 go test -run RecordGoInfer.

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

func toDecoder(p Params) decoder.SamplingParams {
	if p.TopP >= 1 {
		p.TopP = 0
	}
	return decoder.SamplingParams{Temperature: p.Temperature, TopK: p.TopK, TopP: p.TopP, MinP: p.MinP, Seed: p.Seed,
		RepeatPenalty: p.RepeatPenalty, PresencePenalty: p.PresencePenalty, FrequencyPenalty: p.FrequencyPenalty,
		RepeatLastN: p.RepeatLastN, LogitBias: p.LogitBias, Logprobs: p.Logprobs, TopLogprobs: p.TopLogprobs}
}

func theirSample(s *decoder.Sampler) func([]float32) (Result, error) {
	return func(row []float32) (Result, error) {
		b, err := s.SampleWithInfo(append([]float32(nil), row...))
		r := Result{ID: b.ID, Logprob: b.Logprob}
		if b.Top != nil {
			r.Top = []TokenLogprob{}
			for _, tl := range b.Top {
				r.Top = append(r.Top, TokenLogprob{ID: tl.ID, Logprob: tl.Logprob})
			}
		}
		return r, err
	}
}

func TestRecordGoInfer(t *testing.T) {
	if os.Getenv("TINGLY_RECORD_GOINFER") == "" {
		t.Skip("set TINGLY_RECORD_GOINFER=1")
	}
	g := goinferGolden{Streams: map[string]string{}, NaN: map[string][]int{}}
	for _, c := range streamCases(false) {
		theirs := decoder.NewSampler(toDecoder(c.p))
		h := runStream(t, c, theirs.Observe, theirSample(theirs))
		ours := New(c.p)
		if mine := runStream(t, c, ours.Observe, ours.SampleWithInfo); mine != h {
			t.Fatalf("%s: in-house differs from GoInfer", c.key)
		}
		g.Streams[c.key] = h
	}
	for name, p := range equivalenceConfigs() {
		p.Seed = 9
		for _, row := range nanRows() {
			b, _ := decoder.NewSampler(toDecoder(p)).SampleWithInfo(append([]float32(nil), row...))
			g.NaN[name] = append(g.NaN[name], b.ID)
		}
	}
	if _, err := decoder.NewSampler(decoder.SamplingParams{}).SampleWithInfo(nil); err == nil {
		t.Fatal("GoInfer accepted empty logits")
	}
	raw, err := json.MarshalIndent(g, "", " ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll("testdata", 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(goldenPath, append(raw, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("recorded %d streams", len(g.Streams))
}
