package evalperf

import (
	"context"
	"os"
	"runtime"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestLiveMeasurement runs the full measurement path against a real model.
// It is opt-in because it loads weights and prefills 1024 tokens several
// times; set TINGLY_EVALPERF_LIVE=1 and point TINGLY_EVALPERF_MODEL or
// TINGLY_QWEN at a Qwen2.5-Q8_0 GGUF (or use .local/qwen.gguf) and LLAMA_LIB at a llama.cpp directory.
func TestLiveMeasurement(t *testing.T) {
	if os.Getenv("TINGLY_EVALPERF_LIVE") != "1" {
		t.Skip("set TINGLY_EVALPERF_LIVE=1 to run the live performance measurement")
	}
	model := os.Getenv("TINGLY_EVALPERF_MODEL")
	if model == "" {
		model = testassets.Getenv("TINGLY_QWEN")
	}
	if model == "" {
		model = ".local/qwen.gguf"
	}
	if st, err := os.Stat(model); err != nil || st.IsDir() {
		t.Skipf("live model %q not available", model)
	}
	opts := DefaultOptions()
	opts.Model = model
	lib := testassets.Getenv("LLAMA_LIB")
	if lib == "" {
		testassets.Skip(t, "set LLAMA_LIB to a llama.cpp library directory (there is no pure-Go engine)")
	}
	opts.Engine = EngineLlama
	opts.Library = lib
	opts.Reps = 1
	opts.LongReps = 1
	opts.DecodeTokens = 2
	opts.TTFTMaxTokens = 4
	opts.Concurrency = []int{1, 2}
	opts.ConcurrencyRounds = 1
	opts.StabilityDuration = 500 * time.Millisecond
	opts.SwitchColdReps = 1
	opts.ColdStartReps = 1
	if err := opts.normalize(); err != nil {
		t.Fatal(err)
	}
	runtime.GOMAXPROCS(opts.Threads)
	rt, err := openMainRuntime(opts)
	if err != nil {
		t.Fatalf("open model: %v", err)
	}
	dims, err := measureAll(context.Background(), rt, opts, nil)
	if err != nil {
		t.Fatalf("measure: %v", err)
	}
	if len(dims.TTFT) != 3 {
		t.Fatalf("TTFT results = %d, want 3", len(dims.TTFT))
	}
	for _, tt := range dims.TTFT {
		if tt.PromptTokens <= 0 || tt.TTFTMS.Median <= 0 || len(tt.Reps) == 0 {
			t.Fatalf("empty TTFT result: %+v", tt)
		}
	}
	if dims.Decode.DecodeTPS.Median <= 0 || len(dims.Decode.Reps) == 0 {
		t.Fatalf("decode result: %+v", dims.Decode)
	}
	if len(dims.Concurrency.Levels) != 2 {
		t.Fatalf("concurrency levels = %d, want 2", len(dims.Concurrency.Levels))
	}
	if dims.CacheHit.SamePrompt.WarmCachedTokens <= 0 {
		t.Fatalf("same-prompt cache reuse = %+v", dims.CacheHit.SamePrompt)
	}
	if dims.CacheHit.SystemPrompt.WarmCachedTokens <= 0 {
		t.Fatalf("system-prompt cache reuse = %+v", dims.CacheHit.SystemPrompt)
	}
	if dims.Memory.RSSMiB.Median <= 0 || dims.Memory.PeakRSSMiB <= 0 {
		t.Fatalf("memory result = %+v", dims.Memory)
	}
	if dims.ModelSwitch.ColdToFirstTokenMS.Median <= 0 || dims.ModelSwitch.ResidentFirstTokenMS.Median <= 0 {
		t.Fatalf("switch result = %+v", dims.ModelSwitch)
	}
	if dims.Disk.ModelBytes <= 0 || dims.Stability.Iterations <= 0 || dims.Stability.Errors != 0 {
		t.Fatalf("disk/stability result = %+v / %+v", dims.Disk, dims.Stability)
	}
}
