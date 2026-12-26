package main

import (
	"strings"
	"testing"

	infer "github.com/tingly-dev/tingly-infer"
)

func TestNewDeviceBudgetLimits(t *testing.T) {
	b, err := newDeviceBudget(16000, 512, " CUDA1=4000, local/ggml/0000:01:00.0=8000 ")
	if err != nil {
		t.Fatal(err)
	}
	got := b.DeviceLimits()
	if len(got) != 2 || got["CUDA1"] != 4000 || got["local/ggml/0000:01:00.0"] != 8000 || b.Limit() != 16000 {
		t.Fatalf("limits %v", got)
	}
	for _, bad := range []string{"CUDA0", "=10", "CUDA0=x", "CUDA0=100", "CUDA0=4000,CUDA0=5000"} {
		if _, err := newDeviceBudget(16000, 512, bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
	if _, err := newDeviceBudget(0, 0, "CUDA0=4000"); err == nil || !strings.Contains(err.Error(), "require a default") {
		t.Fatalf("limits without a default: %v", err)
	}
	if a, b := normalizeDeviceLimits("CUDA1=2048, CUDA0=4096"), normalizeDeviceLimits("CUDA0=4096,CUDA1=2048"); a != b || a != "CUDA0=4096,CUDA1=2048" {
		t.Fatalf("normalize %q vs %q", a, b)
	}
	var _ *infer.DeviceBudget = b
}
