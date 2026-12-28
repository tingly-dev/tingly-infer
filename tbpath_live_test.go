package infer_test

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	infer "github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/setup"
)

// TestTBPathSmokeLive walks the path TB's native provider takes: the zero
// setup.Host (auto-detect) → setup.Plan → Ensure (offline, from the default
// install root and HF cache) → Doctor → Result.ModelConfig → Manager chat,
// then a tool call and a json_schema request through infer.Open. It needs
// smollm2-135m and qwen2.5-0.5b plus the runtime that `task live:fetch`
// installs, and skips otherwise.
func TestTBPathSmokeLive(t *testing.T) {
	smol, qwen := testassets.Getenv("TINGLY_SMOL"), testassets.Getenv("TINGLY_QWEN")
	if smol == "" || qwen == "" {
		testassets.Skip(t, "TB path smoke needs TINGLY_SMOL and TINGLY_QWEN")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	const model = "smollm2-135m"

	h := setup.DetectHost()
	t.Logf("DetectHost: profile=%q detected=%v devices=%d", h.Profile, h.ProfileDetected, len(h.Devices))
	plan, err := setup.Plan(ctx, model, setup.Host{}) // TB passes the zero Host
	if err != nil {
		t.Fatal(err)
	}
	opts := setup.Options{Offline: true}
	res, err := setup.Ensure(ctx, plan, opts)
	if errors.Is(err, setup.ErrOffline) {
		t.Skipf("runtime or model not installed for %s: %v; run `task live:fetch`", model, err)
	}
	if err != nil {
		t.Fatal(err)
	}
	rep, err := setup.Doctor(ctx, plan, opts)
	if err != nil || !rep.OK {
		t.Fatalf("doctor: %+v %v", rep, err)
	}
	cfg, err := res.ModelConfig(model)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("ModelConfig: backend=%q offloadLayers=%d lib=%s", cfg.Options.Backend, cfg.Options.OffloadLayers, cfg.Options.Library)
	want := 0
	switch h.Profile {
	case setup.ProfileMetal:
		want = infer.AutoMetal
	case setup.ProfileCUDA, setup.ProfileAMD:
		want = -1
	}
	if cfg.Options.OffloadLayers != want {
		t.Fatalf("profile %s wants OffloadLayers %d, got %d", h.Profile, want, cfg.Options.OffloadLayers)
	}

	m, err := infer.NewManager([]infer.ModelConfig{cfg}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var sb strings.Builder
	r, err := m.Chat(ctx, model, []infer.Message{{Role: "user", Content: "Say hello in five words."}}, infer.ChatOptions{MaxTokens: 24},
		func(s string) error { sb.WriteString(s); return nil })
	if err != nil || r.Text == "" || sb.String() != r.Text {
		t.Fatalf("manager chat: %+v streamed=%q err=%v", r, sb.String(), err)
	}
	t.Logf("Manager stream: %q (%d tokens)", r.Text, r.CompletionTokens)

	rq, err := infer.Open(qwen, infer.CPUOptions{Backend: "llama", Library: cfg.Options.Library})
	if err != nil {
		t.Fatal(err)
	}
	defer rq.Close()
	var tool infer.Tool
	tool.Type = "function"
	tool.Function.Name = "get_weather"
	tool.Function.Description = "Get weather for a city"
	tool.Function.Parameters = json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)
	r2, err := rq.Chat(ctx, []infer.Message{{Role: "user", Content: "What is the weather in Berlin? Use the tool."}},
		infer.ChatOptions{MaxTokens: 128, Tools: []infer.Tool{tool}}, nil)
	if err != nil || len(r2.ToolCalls) == 0 {
		t.Fatalf("tool call: %+v %v", r2, err)
	}
	t.Logf("tool call: %s %s", r2.ToolCalls[0].Function.Name, r2.ToolCalls[0].Function.Arguments)
	r3, err := rq.Chat(ctx, []infer.Message{{Role: "user", Content: "Give a person named Alice aged 30."}},
		infer.ChatOptions{MaxTokens: 96, ResponseFormat: &infer.ResponseFormat{Type: "json_schema",
			Schema: json.RawMessage(`{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}`)}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var person struct {
		Name string
		Age  int
	}
	if err := json.Unmarshal([]byte(r3.Text), &person); err != nil || person.Name == "" {
		t.Fatalf("json_schema: %q %v", r3.Text, err)
	}
	t.Logf("json_schema: %+v", person)
}
