package llamacpp

import "testing"

func TestLayers(t *testing.T) {
	for _, bad := range [][2]string{{"A", "1"}, {"A,A", ""}, {"A,", ""}, {"A,B", "1"}, {"A,B", "NaN,1"}, {"A,B", "1,0"}, {"A,B", "-1,1"}, {"A,B", "1,Inf"}} {
		if _, err := LayerRatios(bad[0], bad[1], -1); err == nil {
			t.Fatal(bad)
		}
	}
	split, err := LayerRatios("B,A", "3,2", -1)
	if err != nil || split[1] != 2 {
		t.Fatal(split, err)
	}
	if _, err := LayerRatios("A,B", "", 0); err == nil {
		t.Fatal("multiple devices without offload")
	}
	if !ValidSplitMode("") || !ValidSplitMode("layer") || !ValidSplitMode("row") || !ValidSplitMode("tensor") || ValidSplitMode("auto") || ValidSplitMode("Row") {
		t.Fatal("split mode validation")
	}
}
