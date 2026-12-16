package bench

import (
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer"
)

func TestParseEngines(t *testing.T) {
	got, err := ParseEngines("yzma, own ,cpu")
	if err != nil {
		t.Fatal(err)
	}
	want := []EngineSpec{
		{Name: "yzma", Kind: KindLlama, Binding: "yzma"},
		{Name: "own", Kind: KindLlama, Binding: "own"},
		{Name: "cpu", Kind: KindCPU},
	}
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("engine %d: got %+v want %+v", i, got[i], want[i])
		}
	}
	for _, bad := range []string{"", "yzma,yzma", "gpu", "yzma,,own"} {
		if bad == "yzma,,own" {
			// Empty fields are ignored, so this list is valid.
			if _, err := ParseEngines(bad); err != nil {
				t.Fatalf("%q: %v", bad, err)
			}
			continue
		}
		if _, err := ParseEngines(bad); err == nil {
			t.Fatalf("%q: expected an error", bad)
		}
	}
}

func TestStatOf(t *testing.T) {
	odd := StatOf([]float64{3, 1, 2})
	if odd.Median != 2 || odd.Min != 1 || odd.Max != 3 || odd.N != 3 {
		t.Fatalf("odd: %+v", odd)
	}
	even := StatOf([]float64{4, 1, 3, 2})
	if even.Median != 2.5 || even.Min != 1 || even.Max != 4 {
		t.Fatalf("even: %+v", even)
	}
	if empty := StatOf(nil); empty.N != 0 || empty.Median != 0 {
		t.Fatalf("empty: %+v", empty)
	}
}

func TestBuildPrompt(t *testing.T) {
	small := BuildPrompt(128, 4)
	large := BuildPrompt(1024, 4)
	if len(large) <= len(small) {
		t.Fatalf("prompt did not grow: %d <= %d", len(large), len(small))
	}
	for _, p := range []string{small, large} {
		if !strings.HasSuffix(p, promptInstruction) {
			t.Fatal("instruction missing")
		}
		if !strings.HasPrefix(p, "The quick") {
			t.Fatal("filler missing")
		}
	}
	if BuildPrompt(128, 4) != small {
		t.Fatal("prompt is not deterministic")
	}
	if !strings.Contains(BuildPrompt(16, 4), promptInstruction) {
		t.Fatal("tiny prompt dropped the instruction")
	}
}

func TestAdjustTarget(t *testing.T) {
	if got := AdjustTarget(128, 128, 100); got != 156 {
		t.Fatalf("got %d", got)
	}
	if got := AdjustTarget(128, 128, 150); got != 106 {
		t.Fatalf("got %d", got)
	}
	if got := AdjustTarget(16, 16, 500); got != 16 {
		t.Fatalf("floor: got %d", got)
	}
}

func TestMeasureRefusesWithoutLibrary(t *testing.T) {
	res := Measure(Config{
		Model:       "model.gguf",
		Engine:      EngineSpec{Name: EngineOwn, Kind: KindLlama, Binding: EngineOwn},
		Prompts:     []PromptCase{{Name: "128", TargetTokens: 128, Text: "hi"}},
		Repetitions: 1, Tokens: 8, Context: 512, TimeoutMS: int(time.Second / time.Millisecond),
	})
	if res.Status != StatusUnavailable || !strings.Contains(res.Reason, "no llama.cpp library") {
		t.Fatalf("status=%q reason=%q", res.Status, res.Reason)
	}
	if res.Engine != EngineOwn || res.Binding != EngineOwn {
		t.Fatalf("identity lost: %+v", res)
	}
}

func TestMeasureRejectsInvalidConfig(t *testing.T) {
	for _, cfg := range []Config{
		{Model: "model.gguf", Engine: EngineSpec{Name: EngineCPU, Kind: KindCPU}, Prompts: []PromptCase{{Name: "128"}}},
		{Model: "model.gguf", Engine: EngineSpec{Name: EngineCPU, Kind: KindCPU}, Repetitions: 1, Context: 512},
	} {
		res := Measure(cfg)
		if res.Status != StatusFailed {
			t.Fatalf("got %+v", res)
		}
	}
}

func TestFormatTable(t *testing.T) {
	rep := func(decode, wall float64) []Rep {
		return []Rep{{DecodeTPS: decode, WallMS: wall, TTFTMS: 10, PrefillTPS: 100, PromptTokens: 128}}
	}
	report := BackendsReport{
		Schema: BackendsSchema, Tokens: 64, Repetitions: 2, Threads: 8,
		Model:   infer.ModelInfo{ID: "qwen"},
		Library: "/lib",
		Machine: Machine{Host: "host", CPU: "cpu", Cores: 8, LoadAvgStart: []float64{1, 2, 3}, LoadAvgEnd: []float64{2, 3, 4}},
		Engines: []EngineResult{
			{Engine: "yzma", Kind: KindLlama, Status: StatusOK, LoadMS: 1500, PeakRSSMiB: 800,
				Prompts: []PromptResult{{Name: "128", TargetTokens: 128, PromptTokens: 128,
					TTFT: StatOf([]float64{10, 20}), Prefill: StatOf([]float64{100, 200}),
					Decode: StatOf([]float64{50, 60}), Wall: StatOf([]float64{900, 1000}), Reps: rep(55, 950)}}},
			{Engine: "own", Kind: KindLlama, Status: StatusOK, LoadMS: 1400, PeakRSSMiB: 810,
				Prompts: []PromptResult{{Name: "128", TargetTokens: 128, PromptTokens: 128,
					TTFT: StatOf([]float64{9, 11}), Prefill: StatOf([]float64{110, 120}),
					Decode: StatOf([]float64{61, 63}), Wall: StatOf([]float64{880, 900}), Reps: rep(62, 890)}}},
			{Engine: "cpu", Kind: KindCPU, Status: StatusUnavailable, Reason: "model unsupported"},
		},
	}
	table := FormatTable(report)
	for _, want := range []string{"yzma", "own", "cpu", "unavailable: model unsupported", "prompt 128", "threads=8"} {
		if !strings.Contains(table, want) {
			t.Fatalf("table missing %q:\n%s", want, table)
		}
	}
}
