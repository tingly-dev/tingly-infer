package mlxgo

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/model/mlxfixture"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// scripted is a fake sequence whose logits pick the next scripted token.
type scripted struct {
	mu       sync.Mutex
	script   []int
	pos      int
	prefills int
	steps    []int32
	prompt   []int32
	closed   bool
	block    chan struct{}
	err      error
	vocab    int // logits width; zero uses the fixture's
	eos      int // emitted after the script; zero uses the fixture's
}

func (s *scripted) logits() []float32 {
	n, id := mlxfixture.Vocab, mlxfixture.EOS
	if s.vocab > 0 {
		n, id = s.vocab, s.eos
	}
	v := make([]float32, n)
	if s.pos < len(s.script) {
		id = s.script[s.pos]
	}
	v[id] = 10
	s.pos++
	return v
}

func (s *scripted) Prefill(t []int32) ([]float32, error) {
	if s.block != nil {
		<-s.block
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.err != nil {
		return nil, s.err
	}
	s.prefills++
	s.pos = 0
	s.prompt = append([]int32(nil), t...)
	return s.logits(), nil
}

func (s *scripted) Step(t int32) ([]float32, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.steps = append(s.steps, t)
	return s.logits(), nil
}

func (s *scripted) Close() error { s.closed = true; return nil }

func fixtureSpec(t *testing.T) model.Spec {
	t.Helper()
	dir := t.TempDir()
	if err := mlxfixture.Write(dir); err != nil {
		t.Fatal(err)
	}
	spec, err := model.ResolveMLX(dir, false, model.ResolveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return spec
}

func tokenID(t *testing.T, spec model.Spec, text string) int {
	t.Helper()
	ids, err := spec.Tokens.Encode(text, false)
	if err != nil || len(ids) != 1 {
		t.Fatalf("encode %q = %v, %v", text, ids, err)
	}
	return ids[0]
}

func TestEngineChatStopsAtEOS(t *testing.T) {
	spec := fixtureSpec(t)
	h, i := tokenID(t, spec, "h"), tokenID(t, spec, "i")
	seq := &scripted{script: []int{h, i}}
	e := newEngine(seq, spec, 256, DeviceCPU)
	var streamed string
	res, err := e.Chat.Chat(context.Background(), []contracts.Message{{Role: "user", Content: "hello"}},
		contracts.ChatOptions{MaxTokens: 16}, func(s string) error { streamed += s; return nil })
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "hi" || streamed != "hi" || res.FinishReason != "stop" || res.CompletionTokens != 2 {
		t.Fatalf("result %+v streamed %q", res, streamed)
	}
	if seq.prefills != 1 || len(seq.steps) != 2 || len(seq.prompt) != res.PromptTokens {
		t.Fatalf("prefills %d steps %v prompt %d/%d", seq.prefills, seq.steps, len(seq.prompt), res.PromptTokens)
	}
	if e.Backend != "mlx" || e.Device != DeviceCPU || e.Resident {
		t.Fatalf("engine %+v", e.Engine)
	}
	if err := e.Close(); err != nil || !seq.closed {
		t.Fatal("close did not reach the sequence")
	}
}

func TestEngineChatLength(t *testing.T) {
	spec := fixtureSpec(t)
	h := tokenID(t, spec, "h")
	seq := &scripted{script: []int{h, h, h, h, h, h}}
	e := newEngine(seq, spec, 256, DeviceGPU)
	res, err := e.Chat.Chat(context.Background(), []contracts.Message{{Role: "user", Content: "x"}},
		contracts.ChatOptions{MaxTokens: 3}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "hhh" || res.FinishReason != "length" {
		t.Fatalf("result %+v", res)
	}
	// The last sampled token needs no further forward pass.
	if len(seq.steps) != 2 {
		t.Fatalf("steps %v", seq.steps)
	}
}

func TestEngineErrorsAndBusy(t *testing.T) {
	spec := fixtureSpec(t)
	seq := &scripted{err: errors.New("boom")}
	e := newEngine(seq, spec, 256, DeviceCPU)
	_, err := e.Chat.Chat(context.Background(), []contracts.Message{{Role: "user", Content: "x"}}, contracts.ChatOptions{MaxTokens: 2}, nil)
	if !errors.Is(err, contracts.ErrBackend) {
		t.Fatalf("prefill failure: %v", err)
	}

	block := make(chan struct{})
	seq = &scripted{block: block}
	e = newEngine(seq, spec, 256, DeviceCPU)
	done := make(chan error, 1)
	go func() {
		_, err := e.Chat.Chat(context.Background(), []contracts.Message{{Role: "user", Content: "x"}}, contracts.ChatOptions{MaxTokens: 2}, nil)
		done <- err
	}()
	for !e.busy.Load() {
	}
	_, err = e.decode(context.Background(), []int{1}, 1, nil, samplingZero(), nil)
	if !errors.Is(err, scheduler.ErrBusy) {
		t.Fatalf("concurrent decode: %v", err)
	}
	close(block)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

func TestEngineCancel(t *testing.T) {
	spec := fixtureSpec(t)
	seq := &scripted{script: []int{tokenID(t, spec, "h")}}
	e := newEngine(seq, spec, 256, DeviceCPU)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := e.Chat.Chat(ctx, []contracts.Message{{Role: "user", Content: "x"}}, contracts.ChatOptions{MaxTokens: 2}, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled chat: %v", err)
	}
}

func TestParseDevice(t *testing.T) {
	for _, s := range []string{"", "gpu", "GPU", "metal", "cpu"} {
		if _, err := ParseDevice(s); err != nil {
			t.Errorf("%q: %v", s, err)
		}
	}
	if _, err := ParseDevice("cuda"); err == nil {
		t.Error("cuda accepted")
	}
	if _, err := OpenLibrary(""); err == nil {
		t.Error("empty library accepted")
	}
}

func samplingZero() generation.Sampling { return generation.Sampling{} }

func TestEngineMasksPaddedRows(t *testing.T) {
	spec := fixtureSpec(t)
	if spec.Tokens.Size() >= mlxfixture.Vocab {
		t.Fatal("fixture has no padded embedding rows")
	}
	// The scripted favourite is a padding id; it must never be sampled.
	seq := &scripted{script: []int{mlxfixture.Vocab - 1}}
	e := newEngine(seq, spec, 256, DeviceCPU)
	_, err := e.Chat.Chat(context.Background(), []contracts.Message{{Role: "user", Content: "x"}}, contracts.ChatOptions{MaxTokens: 1}, nil)
	if err != nil {
		t.Fatalf("padded id reached the tokenizer: %v", err)
	}
}

// TestEngineToolCallQwen drives a forced tool call through the real
// Qwen2.5 MLX tokenizer and template with a scripted sequence. The goinfer
// masker constrains the scripted logits, so this checks that the MLX path
// honours LogitProcessor and that the parser returns the call. It needs only
// the tokenizer files from the hub cache, not a native library.
func TestEngineToolCallQwen(t *testing.T) {
	root := testassets.Getenv("MLX_GO_MODELS")
	if root == "" {
		testassets.Skip(t, "set MLX_GO_MODELS to a hub cache holding mlx-community/Qwen2.5-0.5B-Instruct-4bit")
	}
	dir := filepath.Join(root, "models--mlx-community--Qwen2.5-0.5B-Instruct-4bit", "snapshots", "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3")
	if _, err := os.Stat(dir); err != nil {
		t.Skip(err)
	}
	spec, err := model.ResolveMLX(dir, false, model.ResolveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !spec.Tools {
		t.Fatalf("Qwen2.5 MLX spec lost tool support: %+v", spec.Info)
	}
	call := "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"
	ids, err := spec.Tokens.Encode(call, false)
	if err != nil {
		t.Fatal(err)
	}
	end, ok := spec.Tokens.TokenID("<|im_end|>")
	if !ok {
		t.Fatal("no <|im_end|>")
	}
	seq := &scripted{script: append(ids, end), vocab: spec.MLX.Plan.Dims.Vocab, eos: end}
	e := newEngine(seq, spec, 1024, DeviceCPU)
	var tool contracts.Tool
	tool.Type = "function"
	tool.Function.Name = "get_weather"
	tool.Function.Parameters = json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)
	for _, choice := range []string{`"required"`, `"auto"`} {
		seq.pos = 0
		res, err := e.Chat.Chat(context.Background(), []contracts.Message{{Role: "user", Content: "Weather in Paris?"}},
			contracts.ChatOptions{MaxTokens: 64, Tools: []contracts.Tool{tool}, ToolChoice: json.RawMessage(choice)}, nil)
		if err != nil {
			t.Fatalf("%s: %v", choice, err)
		}
		if len(res.ToolCalls) != 1 || res.ToolCalls[0].Function.Name != "get_weather" || !strings.Contains(res.ToolCalls[0].Function.Arguments, "Paris") || res.FinishReason != "tool_calls" {
			t.Fatalf("%s: result %+v steps %v", choice, res, seq.steps)
		}
	}
}
