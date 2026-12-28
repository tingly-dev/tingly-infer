package main

import (
	"context"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestAgentLive runs the default demo against a real Qwen checkpoint. Set
// TINGLY_QWEN and YZMA_LIB (the same variables the other live tests use) to
// enable it; it is skipped otherwise so the default test suite stays offline.
func TestAgentLive(t *testing.T) {
	path, lib := testassets.Getenv("TINGLY_QWEN"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_QWEN to a Qwen2.5 GGUF and YZMA_LIB to the llama.cpp directory")
	}
	if testing.Short() {
		t.Skip("live model test skipped in -short mode")
	}
	r, err := infer.Open(path, infer.CPUOptions{Library: lib})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	var out strings.Builder
	a := &agent{
		model:     r,
		tools:     newToolbox(t.TempDir()),
		out:       &out,
		quiet:     true,
		choice:    "auto",
		maxSteps:  5,
		maxTokens: 512,
	}
	s, err := a.run(context.Background(), defaultPrompt)
	if err != nil {
		t.Fatalf("%v\n%s", err, out.String())
	}
	text := out.String()
	t.Log(text)
	if !s.Answered || s.ToolCalls < 2 {
		t.Fatalf("stats = %+v, want a final answer after at least two tool calls", s)
	}
	if !strings.Contains(text, "391") {
		t.Fatalf("calculator result missing from transcript:\n%s", text)
	}
	// The 0.5B model on llama.cpp sometimes asks for UTC instead of
	// Asia/Shanghai; the runtime contract is only that the clock tool ran.
	if !strings.Contains(text, "[tool] clock ") {
		t.Fatalf("clock call missing from transcript:\n%s", text)
	}
	// The runtime prunes schema keywords a small model echoes into arguments
	// when the tool schema sets additionalProperties:false.
	if strings.Contains(text, `"required":`) {
		t.Fatalf("schema keywords echoed into tool arguments:\n%s", text)
	}
}
