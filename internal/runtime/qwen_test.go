package runtime

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/internal/textmatch"
)

func TestQwen(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" || testassets.Getenv("YZMA_LIB") == "" {
		testassets.Skip(t, "set TINGLY_QWEN and YZMA_LIB")
	}
	q, err := LoadQwen(testassets.Getenv("YZMA_LIB"), path)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	// Echo prompt: "只回答数字：一加一等于几？" put "2" only 0.94 nat ahead of
	// "两" on CPU, a near-tie other numerics can flip.
	r, err := q.Generate(t.Context(), "只回复数字 2，不要输出其他内容。", 16)
	t.Logf("%+v", r)
	if err != nil || !textmatch.Echoes(r.Text, "2", "两", "二") {
		t.Fatalf("unexpected answer %+v: %v", r, err)
	}
}

func TestLlamaTools(t *testing.T) {
	lib := testassets.Getenv("YZMA_LIB")
	if lib == "" {
		testassets.Skip(t, "set YZMA_LIB")
	}
	for _, k := range []string{"TINGLY_QWEN", "TINGLY_QWEN3", "TINGLY_QWEN35", "TINGLY_QWEN_Q4"} {
		t.Run(k, func(t *testing.T) {
			path := testassets.Getenv(k)
			if path == "" {
				testassets.Skip(t, "set "+k)
			}
			r, err := Open(path, CPUOptions{Backend: "llama", Library: lib})
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			var tools []contracts.Tool
			if err := json.Unmarshal([]byte(weather), &tools); err != nil {
				t.Fatal(err)
			}
			msgs := []contracts.Message{{Role: "user", Content: "Call get_weather with city Paris. Use the tool."}}
			opt := contracts.ChatOptions{MaxTokens: 96, Tools: tools, ToolChoice: json.RawMessage(`"required"`)}
			var call contracts.ToolCall
			opt.OnToolCall = func(i int, c contracts.ToolCall) error { call = c; return nil }
			res, err := r.Chat(t.Context(), msgs, opt, nil)
			if err != nil || res.FinishReason != "tool_calls" || len(res.ToolCalls) != 1 || res.ToolCalls[0] != call || call.Function.Name != "get_weather" || !strings.Contains(call.Function.Arguments, "Paris") {
				t.Fatal(res, err)
			}
			msgs = append(msgs, contracts.Message{Role: "assistant", ToolCalls: res.ToolCalls}, contracts.Message{Role: "tool", ToolCallID: call.ID, Content: "Paris: 25 degrees Celsius."})
			opt.ToolChoice = nil
			var out strings.Builder
			res, err = r.Chat(t.Context(), msgs, opt, func(s string) error { out.WriteString(s); return nil })
			if err != nil || res.Text != out.String() || !strings.Contains(res.Text, "25") {
				t.Fatal(res, err)
			}
		})
	}
}

func TestLlamaSmol(t *testing.T) {
	path, lib := testassets.Getenv("TINGLY_SMOL"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_SMOL and YZMA_LIB")
	}
	r, err := Open(path, CPUOptions{Backend: "llama", Library: lib})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.ID() != model.SmolID {
		t.Fatal(r.ID())
	}
	msgs := []contracts.Message{{Role: "user", Content: "What is the capital of France? Answer in one word."}}
	var out strings.Builder
	res, err := r.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 32}, func(s string) error { out.WriteString(s); return nil })
	t.Log(res)
	if err != nil || res.Text != out.String() || !strings.Contains(res.Text, "Paris") {
		t.Fatal(res, err)
	}
	if _, err := r.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 4, Tools: []contracts.Tool{{}}}, nil); err == nil {
		t.Fatal("tools accepted")
	}
}

// The pinned Q4_K_M export runs on llama.cpp.
func TestQwenQ4(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN_Q4")
	if path == "" {
		t.Skip("set TINGLY_QWEN_Q4")
	}
	lib := testassets.Getenv("YZMA_LIB")
	if lib == "" {
		testassets.Skip(t, "set YZMA_LIB")
	}
	r, err := OpenPinned(path, CPUOptions{Backend: "llama", Library: lib, Sessions: 1, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	info := r.ModelInfo()
	if info.ID != model.Qwen4BitID || !info.Pinned || info.Quantization != "Q4_K_M" || r.Status().Backend != "llama" {
		t.Fatal(info, r.Status())
	}
	msgs := []contracts.Message{{Role: "user", Content: "What is the capital of France? Answer in one word."}}
	var out strings.Builder
	res, err := r.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 16}, func(s string) error { out.WriteString(s); return nil })
	t.Log(res)
	if err != nil || res.Text != out.String() || !strings.Contains(res.Text, "Paris") {
		t.Fatal(res, err)
	}
}
