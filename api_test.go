package infer_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"testing"

	infer "github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// Compile through the public import path, as the gateway and other Go clients do.
type native interface {
	ID() string
	Capabilities() infer.Capabilities
	Chat(context.Context, []infer.Message, infer.ChatOptions, func(string) error) (infer.Result, error)
	Close() error
}

var (
	_ native        = (*infer.Runtime)(nil)
	_ infer.Backend = (native)(nil)
	_ http.Handler  = (*infer.Directory)(nil)
	_ interface {
		native
		Handler() http.Handler
		Status() infer.Status
		Offload() (string, int)
		ChatSession(context.Context, string, string, []infer.Message, infer.ChatOptions, func(string) error) (infer.Result, string, error)
		ForgetSession(string, string) error
		ForgetPrefixes(string) error
	} = (*infer.Runtime)(nil)
	_ func(string, infer.CPUOptions) (*infer.Runtime, error)   = infer.Open
	_ func(string, infer.CPUOptions) (*infer.Directory, error) = infer.OpenDirectoryWithOptions
	_ func(string) ([]infer.Device, error)                     = infer.LlamaDevices
	_ func(uint64, uint64) (*infer.DeviceBudget, error)        = infer.NewDeviceBudget
)

func TestNativeContract(t *testing.T) {
	var req infer.ChatRequest
	if err := json.Unmarshal([]byte(`{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":12,"enable_thinking":true}`), &req); err != nil {
		t.Fatal(err)
	}
	opt, err := req.Options()
	if err != nil || opt.MaxTokens != 12 || !opt.EnableThinking || len(req.Messages) != 1 || req.Messages[0].Content != "hi" {
		t.Fatal(req, opt, err)
	}
	opt.Prefix = infer.PrefixKey{Scope: "private-scope", SessionID: "private-id"}
	opt.OnToolCall = func(int, infer.ToolCall) error { return nil }
	// Go callers must be able to name every ChatOptions field type.
	opt.ResponseFormat = &infer.ResponseFormat{Type: "json_schema", Schema: json.RawMessage(`{"type":"object"}`)}
	var r infer.Runtime
	if _, _, err := r.ChatSession(t.Context(), "owner", "new", req.Messages, opt, nil); !errors.Is(err, infer.ErrStale) {
		t.Fatalf("stale handle error changed: %v", err)
	}
}

// TB can scrape or embed the exposition through the public API.
var (
	_ infer.MetricsWriter = (*infer.Runtime)(nil)
	_ infer.MetricsWriter = (*infer.Directory)(nil)
	_ infer.MetricsWriter = (*infer.Manager)(nil)
	_ http.Handler        = infer.MetricsHandler((*infer.Manager)(nil))
)

func TestRegisterVDevice(t *testing.T) {
	sim := vdevice.MustNew(vdevice.MustProfile("rtx4060-8g-32g"))
	forget, err := infer.RegisterVDevice("api-test-4060", sim)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := infer.RegisterVDevice("api-test-4060", sim); err == nil {
		t.Fatal("duplicate name accepted")
	}
	forget()
	forget, err = infer.RegisterVDevice("api-test-4060", sim)
	if err != nil {
		t.Fatal(err)
	}
	forget()
}
