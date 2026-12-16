package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestArgmaxAndTopK(t *testing.T) {
	logits := []float32{0.1, 2.0, 2.0, -1}
	if got := argmaxOf(logits); got != 1 {
		t.Fatalf("argmax = %d, want lowest tie", got)
	}
	top := topK(logits, 2)
	if len(top) != 2 || top[0].ID != 1 || top[1].ID != 2 {
		t.Fatalf("topK = %+v", top)
	}
	if top[0].Logit != 2.0 {
		t.Fatalf("topK value = %+v", top)
	}
}

func TestCompareChat(t *testing.T) {
	base := &chatBaseline{
		ModelSHA256: "abc", FirstArgmax: 1, Tokens: []int{1, 2, 3},
		Top:      []logitSample{{ID: 1, Logit: 10}, {ID: 2, Logit: 5}},
		LogitsL2: 11,
	}
	c := compareChat(base, &chatBaseline{
		ModelSHA256: "abc", FirstArgmax: 1, Tokens: []int{1, 2, 3},
		Top:      []logitSample{{ID: 1, Logit: 10.001}, {ID: 2, Logit: 5}},
		LogitsL2: 11,
	})
	if c.Status != "PASS" {
		t.Fatalf("status %s: %s", c.Status, c.Detail)
	}
	c = compareChat(base, &chatBaseline{
		ModelSHA256: "abc", FirstArgmax: 1, Tokens: []int{1, 9, 3},
		Top: base.Top, LogitsL2: 11,
	})
	if c.Status != "FAIL" {
		t.Fatalf("divergent tokens: %s", c.Status)
	}
	c = compareChat(base, &chatBaseline{
		ModelSHA256: "abc", FirstArgmax: 1, Tokens: []int{1, 2, 3},
		Top: []logitSample{{ID: 7, Logit: 9}}, LogitsL2: 11,
	})
	if c.Status != "DRIFT" {
		t.Fatalf("logit drift: %s", c.Status)
	}
	if c := compareChat(base, &chatBaseline{ModelSHA256: "other"}); c.Status != "SKIP" {
		t.Fatalf("weight mismatch: %s", c.Status)
	}
}

func TestCompareEmbedding(t *testing.T) {
	base := &embedBaseline{ModelSHA256: "abc", Vector: []float64{0.6, 0.8}}
	if c := compareEmbedding(base, &embedBaseline{ModelSHA256: "abc", Vector: []float64{0.6, 0.8}}); c.Status != "PASS" {
		t.Fatalf("%s: %s", c.Status, c.Detail)
	}
	if c := compareEmbedding(base, &embedBaseline{ModelSHA256: "abc", Vector: []float64{0.8, 0.6}}); c.Status != "FAIL" {
		t.Fatalf("rotation accepted: %s", c.Status)
	}
	if c := compareEmbedding(base, &embedBaseline{ModelSHA256: "abc", Vector: []float64{0.6}}); c.Status != "FAIL" {
		t.Fatalf("dimension mismatch: %s", c.Status)
	}
	nan := math.NaN()
	if c := compareEmbedding(base, &embedBaseline{ModelSHA256: "abc", Vector: []float64{nan, 0.8}}); c.Status != "FAIL" {
		t.Fatalf("NaN embedding accepted: %s", c.Status)
	}
}

func TestCompareVision(t *testing.T) {
	base := &visionBaseline{ModelSHA256: "m", ProjectorSHA256: "p", Tokens: []int{2, 3, 0}, Text: " red."}
	if c := compareVision(base, &visionBaseline{ModelSHA256: "m", ProjectorSHA256: "p", Tokens: []int{2, 3, 0}, Text: " red."}); c.Status != "PASS" {
		t.Fatalf("%s: %s", c.Status, c.Detail)
	}
	if c := compareVision(base, &visionBaseline{ModelSHA256: "m", ProjectorSHA256: "p", Tokens: []int{2, 4}}); c.Status != "FAIL" {
		t.Fatalf("%s: %s", c.Status, c.Detail)
	}
}

func TestWriteBaselineCreatesParentAndRoundTrips(t *testing.T) {
	b := &behaviorBaseline{
		Pin: "b1", Chat: &chatBaseline{ModelSHA256: "m", Tokens: []int{1}},
	}
	path := filepath.Join(t.TempDir(), "nested", "behavior.json")
	if err := writeBaseline(path, b); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatal(err)
	}
	got, err := readBaseline(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.Chat == nil || len(got.Chat.Tokens) != 1 {
		t.Fatalf("roundtrip %+v", got)
	}
	if missing, err := readBaseline(filepath.Join(t.TempDir(), "absent.json")); err != nil || missing != nil {
		t.Fatalf("missing baseline = %v %v", missing, err)
	}
}
