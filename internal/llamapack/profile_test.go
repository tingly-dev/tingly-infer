package llamapack

import (
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/metal"
)

func TestProfileOfAndOffload(t *testing.T) {
	for _, tc := range []struct {
		dir     string
		profile string
		layers  int
	}{
		{"lib/b13368/linux-amd64-cpu", "cpu", 0},
		{"/Users/me/.tingly-infer/lib/b13368/darwin-arm64-metal/", "metal", metal.Auto},
		{"lib/b13368/darwin-arm64-cpu", "cpu", 0},
		{"lib/b13368/linux-amd64-cuda", "cuda", -1},
		{"lib/b13368/windows-amd64-amd", "amd", -1},
		{"/opt/llama.cpp/build/bin", "", 0},
		{"", "", 0},
		{"lib/b13368/plan9-amd64-metal", "", 0},
	} {
		if got := ProfileOf(tc.dir); got != tc.profile {
			t.Errorf("ProfileOf(%q) = %q, want %q", tc.dir, got, tc.profile)
		}
		if got := OffloadLayers(tc.dir); got != tc.layers {
			t.Errorf("OffloadLayers(%q) = %d, want %d", tc.dir, got, tc.layers)
		}
	}
}
