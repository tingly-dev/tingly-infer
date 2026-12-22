package protocol

import (
	"encoding/json"
	"io"
	"math/rand/v2"
	"strconv"
)

// StreamOptions is the OpenAI stream_options object. Only include_usage is
// supported.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// ResponseFormat is the wire form of response_format.
type ResponseFormat struct {
	Type       string `json:"type"`
	JSONSchema *struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Schema      json.RawMessage `json:"schema"`
		Strict      *bool           `json:"strict"`
	} `json:"json_schema"`
}

// Format is a validated response_format constraint. Schema is set only for
// type json_schema.
type Format struct {
	Type   string
	Schema json.RawMessage
}

// Normalize validates the wire form and returns the constraint the engine
// understands, or nil for plain text.
func (f *ResponseFormat) Normalize() (*Format, error) {
	if f == nil || f.Type == "text" {
		if f != nil && f.JSONSchema != nil {
			return nil, Invalid("response_format", "json_schema requires type json_schema")
		}
		return nil, nil
	}
	switch f.Type {
	case "json_object":
		if f.JSONSchema != nil {
			return nil, Invalid("response_format", "json_schema requires type json_schema")
		}
		return &Format{Type: f.Type}, nil
	case "json_schema":
		if f.JSONSchema == nil || len(f.JSONSchema.Schema) == 0 || f.JSONSchema.Name == "" {
			return nil, Invalid("response_format", "json_schema needs a name and a schema")
		}
		return &Format{Type: f.Type, Schema: f.JSONSchema.Schema}, nil
	}
	return nil, Invalid("response_format", "unsupported response_format type %q", f.Type)
}

// ChatRequest is the supported subset of Chat Completions inputs. Unknown
// fields are rejected, so a parameter is either honoured or a 400.
type ChatRequest struct {
	Tools             []Tool          `json:"tools"`
	ToolChoice        json.RawMessage `json:"tool_choice"`
	ParallelToolCalls *bool           `json:"parallel_tool_calls"`
	EnableThinking    bool            `json:"enable_thinking"`
	Model             string          `json:"model"`
	Messages          []Message       `json:"messages"`
	TopP              float64         `json:"top_p"`
	// Seed nil draws a fresh seed per request, as OpenAI samples do.
	Seed          *int64         `json:"seed"`
	StreamOptions *StreamOptions `json:"stream_options"`
	MaxTokens     *int           `json:"max_tokens"`
	// MaxCompletionTokens is the newer spelling of MaxTokens; only one may be
	// given.
	MaxCompletionTokens *int    `json:"max_completion_tokens"`
	Stream              bool    `json:"stream"`
	Temperature         float64 `json:"temperature"`
	// Stop is a string or an array of up to four strings.
	Stop           json.RawMessage `json:"stop"`
	N              *int            `json:"n"`
	ResponseFormat *ResponseFormat `json:"response_format"`
	Logprobs       bool            `json:"logprobs"`
	TopLogprobs    *int            `json:"top_logprobs"`
	// PresencePenalty and FrequencyPenalty follow OpenAI's units.
	PresencePenalty  float64            `json:"presence_penalty"`
	FrequencyPenalty float64            `json:"frequency_penalty"`
	LogitBias        map[string]float32 `json:"logit_bias"`
	// User is accepted for SDK compatibility and ignored. It is never an
	// identity: isolation comes only from trusted middleware.
	User string `json:"user"`
	// Adapter selects a configured LoRA adapter by name. AdapterScale defaults
	// to 1 when omitted; zero runs the base model.
	Adapter      string   `json:"adapter"`
	AdapterScale *float32 `json:"adapter_scale"`
}

// ParseChatRequest decodes one Chat Completions body. It enforces the body
// bound, unknown-field rejection and the single-object rule; policy such as
// model lookup, prompt media limits and identity stays with the caller.
func ParseChatRequest(r io.Reader) (ChatRequest, error) {
	var req ChatRequest
	if err := DecodeJSON(r, MaxBodyBytes, &req); err != nil {
		return ChatRequest{}, err
	}
	return req, nil
}

// Options is the validated, defaulted request policy derived from a wire
// request. It is transport and runtime agnostic.
type Options struct {
	Tools             []Tool
	ToolChoice        json.RawMessage
	ParallelToolCalls *bool
	EnableThinking    bool
	MaxTokens         int
	// FitContext marks MaxTokens as an upper bound rather than a hard budget.
	FitContext        bool
	Temperature, TopP float64
	Seed              int64
	Stop              []string
	ResponseFormat    *Format
	Logprobs          bool
	TopLogprobs       int
	// PresencePenalty and FrequencyPenalty follow OpenAI's units.
	PresencePenalty, FrequencyPenalty float64
	LogitBias                         map[int]float32
	Adapter                           string
	AdapterScale                      float32
	// Raw renders the single user message verbatim, bypassing the chat
	// template. Only the legacy completions route sets it.
	Raw bool
}

// OptionFields holds the shared option inputs of the chat and completion
// routes. Both requests expose their own named fields and hand them here, so
// the validation and defaults live in one place.
type OptionFields struct {
	Tools               []Tool
	ToolChoice          json.RawMessage
	ParallelToolCalls   *bool
	EnableThinking      bool
	MaxTokens           *int
	MaxCompletionTokens *int
	N                   *int
	Stop                json.RawMessage
	ResponseFormat      *ResponseFormat
	Logprobs            bool
	TopLogprobs         *int
	PresencePenalty     float64
	FrequencyPenalty    float64
	LogitBias           map[string]float32
	Seed                *int64
	Adapter             string
	AdapterScale        *float32
	Temperature         float64
	TopP                float64
}

// Parse applies the shared limits and defaults. Errors are *Error values
// naming the offending parameter.
func (f OptionFields) Parse() (Options, error) {
	// An omitted limit leaves the budget to the serving model: the context
	// left after the prompt, capped by the deployment default.
	var limit int
	fit := f.MaxTokens == nil && f.MaxCompletionTokens == nil
	if f.MaxTokens != nil {
		limit = *f.MaxTokens
	}
	if f.MaxCompletionTokens != nil {
		if f.MaxTokens != nil {
			return Options{}, Invalid("max_completion_tokens", "specify only one token limit")
		}
		limit = *f.MaxCompletionTokens
	}
	if f.N != nil && *f.N != 1 {
		return Options{}, Invalid("n", "only n=1 is supported")
	}
	stop, err := StopSequences(f.Stop)
	if err != nil {
		return Options{}, err
	}
	if len(stop) > 4 {
		return Options{}, Invalid("stop", "stop accepts at most 4 sequences")
	}
	format, err := f.ResponseFormat.Normalize()
	if err != nil {
		return Options{}, err
	}
	var bias map[int]float32
	if len(f.LogitBias) > 0 {
		bias = make(map[int]float32, len(f.LogitBias))
		for k, v := range f.LogitBias {
			id, err := strconv.Atoi(k)
			if err != nil {
				return Options{}, Invalid("logit_bias", "logit_bias keys must be token IDs")
			}
			bias[id] = v
		}
	}
	top := 0
	if f.TopLogprobs != nil {
		top = *f.TopLogprobs
	}
	var seed int64
	if f.Seed != nil {
		seed = *f.Seed
	} else {
		seed = rand.Int64()
	}
	scale := float32(0)
	if f.Adapter != "" {
		scale = 1
	}
	if f.AdapterScale != nil {
		if f.Adapter == "" {
			return Options{}, Invalid("adapter_scale", "adapter_scale requires adapter")
		}
		scale = *f.AdapterScale
	}
	return Options{Tools: f.Tools, ToolChoice: f.ToolChoice, ParallelToolCalls: f.ParallelToolCalls, EnableThinking: f.EnableThinking, MaxTokens: limit, FitContext: fit, Temperature: f.Temperature, TopP: f.TopP, Seed: seed,
		Stop: stop, ResponseFormat: format, Logprobs: f.Logprobs, TopLogprobs: top, PresencePenalty: f.PresencePenalty, FrequencyPenalty: f.FrequencyPenalty, LogitBias: bias,
		Adapter: f.Adapter, AdapterScale: scale}, nil
}

// Options validates the request and applies the chat route's defaults.
func (req ChatRequest) Options() (Options, error) {
	return OptionFields{
		Tools: req.Tools, ToolChoice: req.ToolChoice, ParallelToolCalls: req.ParallelToolCalls,
		EnableThinking: req.EnableThinking, MaxTokens: req.MaxTokens, MaxCompletionTokens: req.MaxCompletionTokens,
		N: req.N, Stop: req.Stop, ResponseFormat: req.ResponseFormat, Logprobs: req.Logprobs,
		TopLogprobs: req.TopLogprobs, PresencePenalty: req.PresencePenalty, FrequencyPenalty: req.FrequencyPenalty,
		LogitBias: req.LogitBias, Seed: req.Seed, Adapter: req.Adapter, AdapterScale: req.AdapterScale,
		Temperature: req.Temperature, TopP: req.TopP,
	}.Parse()
}

// StopSequences accepts a string or an array of strings. null and an absent
// value mean no stop sequences.
func StopSequences(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		return []string{one}, nil
	}
	var many []string
	if err := json.Unmarshal(raw, &many); err != nil {
		return nil, Invalid("stop", "stop must be a string or an array of strings")
	}
	return many, nil
}
