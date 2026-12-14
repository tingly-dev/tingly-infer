package contracts

import (
	"encoding/json"
	"errors"

	"github.com/tingly-dev/tingly-infer/internal/cache"
)

type Message struct {
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	Role       string     `json:"role"`
	Content    string     `json:"content"`
}

type ChatOptions struct {
	Prefix cache.PrefixKey `json:"-"`
	// Identity is set only by the trusted host or worker middleware. It
	// isolates explicit sessions and prefix entries per end user.
	Identity          cache.Identity `json:"-"`
	leasePrefix       func([]int) cache.State
	Tools             []Tool
	ToolChoice        json.RawMessage
	ParallelToolCalls *bool
	OnToolCall        func(int, ToolCall) error
	onFirstToken      func() error
	session           cache.State
	EnableThinking    bool
	MaxTokens         int
	Temperature, TopP float64
	Seed              int64
	// Priority orders admission and llama batch steps; higher runs first and
	// zero is normal. Only trusted callers should set it: the HTTP request
	// schema has no priority field and rejects unknown fields.
	Priority int `json:"-"`
}

type Tool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description,omitempty"`
		Parameters  json.RawMessage `json:"parameters,omitempty"`
		Strict      bool            `json:"strict,omitempty"`
	} `json:"function"`
}

type ToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type Result struct {
	ToolCalls                      []ToolCall
	Text                           string
	PromptTokens, CompletionTokens int
	CachedTokens, CacheWriteTokens int
	FinishReason                   string
}

var ErrBackend = errors.New("inference backend failed")

// Request hooks are private to the runtime and transport. The public options
// carry them by value so concurrent requests never share mutable bindings.
func BindSession(o *ChatOptions, s cache.State) { o.session = s }

func BindPrefix(o *ChatOptions, take func([]int) cache.State) { o.leasePrefix = take }

func Session(o ChatOptions, ids []int) cache.State {
	if o.leasePrefix != nil {
		return o.leasePrefix(ids)
	}
	return o.session
}

func BindStart(o *ChatOptions, start func() error) { o.onFirstToken = start }

func Start(o ChatOptions) error {
	if o.onFirstToken != nil {
		return o.onFirstToken()
	}
	return nil
}

// SessionRequest supplies an authenticated namespace and an optional handle callback.
type SessionRequest struct {
	Key, Owner string
	Publish    func(string)
}
