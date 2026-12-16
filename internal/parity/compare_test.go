package parity

import (
	"math"
	"testing"
)

// TestCompareExactNaNMismatch guards the offload gate: a NaN on one side only
// must not read as an exact match just because every float comparison with NaN
// is false.
func TestCompareExactNaNMismatch(t *testing.T) {
	a := []float32{1, float32(math.NaN()), 3}
	b := []float32{1, 2, 3}
	div, metrics := compareExact("logits", a, b)
	if div == nil {
		t.Fatalf("NaN mismatch passed: %+v", metrics)
	}
	if div.Index != 1 {
		t.Fatalf("first index = %d, want 1", div.Index)
	}
	if d, _ := compareExact("logits", a, []float32{1, float32(math.NaN()), 3}); d != nil {
		t.Fatalf("identical NaN rows rejected: %+v", d)
	}
	// A numeric difference is still rejected.
	if d, _ := compareExact("logits", []float32{1}, []float32{2}); d == nil {
		t.Fatal("numeric difference passed")
	}
}
