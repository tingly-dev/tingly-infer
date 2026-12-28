package contracts

import (
	"encoding/json"
	"errors"
	"fmt"

	"github.com/tingly-dev/tingly-infer/internal/cache"
)

type Message struct {
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	// Blocks carries Anthropic-style content blocks for a "user" or
	// "assistant" message instead of Content, ToolCalls and ToolCallID.
	// A user message holds tool_result blocks first, then text; an assistant
	// message holds thinking, text and tool_use blocks. Native callers only:
	// the OpenAI request schema has no such field.
	Blocks []Block `json:"-"`
}

type ChatOptions struct {
	Prefix cache.PrefixKey `json:"-"`
	// Identity is set only by the trusted host or worker middleware. It
	// isolates explicit sessions and prefix entries per end user.
	Identity          cache.Identity `json:"-"`
	leasePrefix       func([]int, []cache.Breakpoint) cache.State
	Tools             []Tool
	ToolChoice        json.RawMessage
	ParallelToolCalls *bool
	OnToolCall        func(int, ToolCall) error
	onFirstToken      func() error
	session           cache.State
	// Adapter selects a configured LoRA adapter by name. Empty runs the base model.
	Adapter string `json:"adapter,omitempty"`
	// AdapterScale multiplies the adapter delta. Zero runs the base model; set
	// 1 for the adapter's trained strength. HTTP defaults an omitted
	// adapter_scale to 1, while native callers must set the scale explicitly.
	AdapterScale float32 `json:"adapter_scale,omitempty"`
	// OnBlock receives the reply as content blocks (thinking, text and
	// tool_use) in Anthropic stream order. It may be combined with emit and
	// OnToolCall, which keep their meaning.
	OnBlock        func(BlockEvent) error
	EnableThinking bool
	// ThinkingBudget caps the free reasoning tokens when EnableThinking is
	// set, as Anthropic thinking.budget_tokens. When it runs out, <think>
	// families append a short closing phrase (and finish a split UTF-8
	// character) before closing the block, as llama.cpp does, so the thinking
	// block can exceed the budget by that phrase; Harmony fits its forced
	// transition inside the budget. Zero leaves only MaxTokens as the cap.
	ThinkingBudget int
	// System is the system prompt given separately from the messages, as in
	// Anthropic Messages. It cannot be combined with a leading system message.
	System string
	// SystemBlocks is the system prompt as Anthropic text blocks, used
	// instead of System when blocks carry cache_control. The texts are
	// joined with newlines; a breakpoint ends exactly after its block.
	SystemBlocks []Block
	MaxTokens    int
	// FitContext marks MaxTokens as an upper bound rather than a hard budget:
	// generation shrinks it to the context left after the prompt and reports
	// finish_reason length when it is reached. Zero MaxTokens then means
	// DefaultOutputTokens. The standalone HTTP API sets it when a request
	// omits its token limit; native callers pass MaxTokens explicitly.
	FitContext        bool
	Temperature, TopP float64
	// TopK keeps only the K most likely tokens when sampling. Zero disables it.
	TopK int
	Seed int64
	// Stop ends generation before the first occurrence of any string in the
	// visible answer. The matched text is not returned; Result.StopSequence
	// names it.
	Stop []string
	// ResponseFormat constrains the answer to JSON. Nil means plain text.
	ResponseFormat *ResponseFormat
	// Logprobs asks for per-token log-probabilities of the answer and
	// TopLogprobs for that many alternatives. Only backends whose sampler
	// reports them accept it.
	Logprobs                          bool
	TopLogprobs                       int
	PresencePenalty, FrequencyPenalty float64
	// LogitBias adds an offset in [-100, 100] to the logit of a token ID.
	LogitBias map[int]float32
	// Priority orders admission and llama batch steps; higher runs first and
	// zero is normal. Negative values are the background class: admission
	// caps how many of them run at once so interactive requests keep a slot.
	// The Chat Completions request schema has no priority field and rejects
	// unknown fields; the batch endpoint accepts one per item and runBatch
	// clamps it to PriorityBackground.
	Priority int `json:"-"`
	// Raw renders the single user message verbatim, bypassing the model's
	// chat template. It is the legacy /v1/completions path, not part of the
	// Anthropic-shaped native protocol: native callers should send messages
	// and let the template render them. Raw requires exactly one user message
	// with no system prompt, tools, thinking or media, and adds the model's
	// BOS token as llama.cpp's raw completion does.
	Raw bool `json:"-"`
	// overflow is the operator's context-overflow policy. It is set by the
	// runtime from Policy.ContextOverflow and never crosses the worker wire:
	// an isolated worker applies its own loaded policy instead.
	overflow string
}

// Context overflow policies for Policy.ContextOverflow. The zero value is
// treated as OverflowError for backwards compatibility.
const (
	// OverflowError rejects a prompt that does not fit the window.
	OverflowError = "error"
	// OverflowTruncate drops the oldest complete turns and then trims the
	// system prompt until the prompt fits, reporting the dropped tokens.
	OverflowTruncate = "truncate"
)

// ResponseFormat selects structured output. Type is "json_object" for any
// JSON object, or "json_schema" with Schema holding the JSON Schema.
type ResponseFormat struct {
	Type   string
	Schema json.RawMessage
}

// Plain reports whether options only use controls every backend honours:
// no stop strings, structured output, log-probabilities or logit shaping.
func (o ChatOptions) Plain() bool {
	return o.TopK == 0 && o.ThinkingBudget == 0 && o.System == "" && len(o.SystemBlocks) == 0 && len(o.Stop) == 0 && o.ResponseFormat == nil && !o.Logprobs && o.TopLogprobs == 0 && o.PresencePenalty == 0 && o.FrequencyPenalty == 0 && len(o.LogitBias) == 0
}

type Tool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description,omitempty"`
		Parameters  json.RawMessage `json:"parameters,omitempty"`
		Strict      bool            `json:"strict,omitempty"`
	} `json:"function"`
	// CacheControl marks a cache breakpoint after the tool definitions, as
	// Anthropic cache_control on a tool. Native callers only.
	CacheControl *CacheControl `json:"-"`
}

type ToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// TokenLogprob is one generated token in OpenAI logprobs form.
type TokenLogprob struct {
	Token   string         `json:"token"`
	Logprob float64        `json:"logprob"`
	Bytes   []int          `json:"bytes"`
	Top     []TokenLogprob `json:"top_logprobs,omitempty"`
}

type Result struct {
	// Blocks is the reply as content blocks in generation order: thinking,
	// text and tool_use. Text and ToolCalls hold the same answer and calls.
	Blocks    []Block
	ToolCalls []ToolCall
	// Logprobs is set only when ChatOptions.Logprobs was requested.
	Logprobs                       []TokenLogprob
	Text                           string
	PromptTokens, CompletionTokens int
	CachedTokens, CacheWriteTokens int
	// CacheWrite1hTokens is the part of CacheWriteTokens written under 1h
	// cache_control breakpoints.
	CacheWrite1hTokens int
	// TruncatedTokens is how many prompt tokens the truncate overflow policy
	// dropped from the conversation. It is zero for accepted prompts and for
	// the error policy's rejected prompts.
	TruncatedTokens int
	// FinishReason is the OpenAI value: stop, length or tool_calls.
	FinishReason string
	// StopReason is the Anthropic value: end_turn, max_tokens, stop_sequence
	// or tool_use. StopSequence is the matched entry of ChatOptions.Stop
	// when StopReason is stop_sequence.
	StopReason, StopSequence string
}

// DefaultOutputTokens caps a FitContext budget unless the deployment
// configures another default.
const DefaultOutputTokens = 4096

// FitOutput sizes an omitted output budget: the context left after the
// prompt, capped by limit, or by DefaultOutputTokens when limit is not
// positive. A result below 1 means the prompt fills the window.
func FitOutput(window, prompt, limit int) int {
	if limit < 1 {
		limit = DefaultOutputTokens
	}
	return min(window-prompt, limit)
}

var ErrBackend = errors.New("inference backend failed")

// ErrContextOverflow marks a prompt that does not fit the model window,
// including one that still does not fit after truncation.
var ErrContextOverflow = errors.New("prompt exceeds the model context")

// ContextOverflowError names the budget that was exceeded. PromptTokens is
// the counted prompt: the original prompt under the error policy, or the
// smallest remaining prompt when truncation could not fit. MaxTokens is the
// output budget the request asked for (the default cap when the client omitted
// one).
type ContextOverflowError struct {
	PromptTokens int
	Context      int
	MaxTokens    int
	// Truncation is true when the truncate policy was attempted.
	Truncation bool
	// Media is true when image or audio tokens are what keeps the prompt over
	// the window. Media is never truncated.
	Media bool
}

func (e *ContextOverflowError) Error() string {
	switch {
	case e.Media:
		return fmt.Sprintf("context length exceeded: prompt with image or audio is %d tokens, context is %d and max_tokens is %d; media cannot be truncated", e.PromptTokens, e.Context, e.MaxTokens)
	case e.Truncation:
		return fmt.Sprintf("context length exceeded after truncation: remaining prompt is %d tokens, context is %d and max_tokens is %d; the latest turn cannot be split", e.PromptTokens, e.Context, e.MaxTokens)
	default:
		return fmt.Sprintf("context length exceeded: prompt is %d tokens, context is %d and max_tokens is %d (%d over); reduce max_tokens or shorten the conversation", e.PromptTokens, e.Context, e.MaxTokens, e.PromptTokens+e.MaxTokens-e.Context)
	}
}

func (e *ContextOverflowError) Unwrap() error { return ErrContextOverflow }

// ErrHalt is returned by a decode callback to end generation early and
// cleanly, for example after a stop string. Backends treat it like an end
// token: the KV state stays valid and Decode reports no error.
var ErrHalt = errors.New("generation halted")

// Request hooks are private to the runtime and transport. The public options
// carry them by value so concurrent requests never share mutable bindings.
func BindSession(o *ChatOptions, s cache.State) { o.session = s }

func BindPrefix(o *ChatOptions, take func([]int, []cache.Breakpoint) cache.State) {
	o.leasePrefix = take
}

// Session leases the KV state for an encoded prompt. marks are its cache
// breakpoints; explicit sessions ignore them.
func Session(o ChatOptions, ids []int, marks []cache.Breakpoint) cache.State {
	if o.leasePrefix != nil {
		return o.leasePrefix(ids, marks)
	}
	return o.session
}

func BindStart(o *ChatOptions, start func() error) { o.onFirstToken = start }

// BindOverflow attaches the loaded instance's context-overflow policy. An
// empty value means OverflowError.
func BindOverflow(o *ChatOptions, policy string) { o.overflow = policy }

// OverflowPolicy reports the policy attached by the runtime.
func OverflowPolicy(o ChatOptions) string { return o.overflow }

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
