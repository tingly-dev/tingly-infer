package protocol

import (
	"encoding/json"
	"io"
	"math/rand/v2"
)

// CompletionRequest is the supported subset of the legacy OpenAI Completions
// inputs. Plain prompt completion is deprecated in the OpenAI API; Infer keeps
// it only for client compatibility and routes it through the chat engine with
// a raw template, so no chat template is applied. Unknown fields are rejected.
type CompletionRequest struct {
	Model  string          `json:"model"`
	Prompt json.RawMessage `json:"prompt"`
	// MaxTokens and Temperature have legacy defaults: 16 and 1, unlike the
	// chat route.
	MaxTokens   *int            `json:"max_tokens"`
	Temperature *float64        `json:"temperature"`
	TopP        float64         `json:"top_p"`
	Stop        json.RawMessage `json:"stop"`
	Seed        *int64          `json:"seed"`
	Stream      bool            `json:"stream"`
	Echo        bool            `json:"echo"`
	N           *int            `json:"n"`
	// Logprobs is the legacy integer form: 0 keeps only the chosen token's
	// log-probability, 1..5 keeps that many alternatives.
	Logprobs      *int           `json:"logprobs"`
	StreamOptions *StreamOptions `json:"stream_options"`
	// User is accepted for SDK compatibility and ignored, exactly as on the
	// chat route. Identity comes only from trusted middleware.
	User string `json:"user"`
}

// ParseCompletionRequest decodes one legacy completion body.
func ParseCompletionRequest(r io.Reader) (CompletionRequest, error) {
	var req CompletionRequest
	if err := DecodeJSON(r, MaxTextBytes, &req); err != nil {
		return CompletionRequest{}, err
	}
	return req, nil
}

// Options validates the completion fields and applies the shared chat options
// with the legacy defaults. The caller has already validated the prompt list
// shape.
func (req CompletionRequest) Options() (Options, error) {
	if req.N != nil && *req.N != 1 {
		return Options{}, Invalid("n", "only n=1 is supported")
	}
	if req.Logprobs != nil {
		if *req.Logprobs < 0 || *req.Logprobs > MaxCompletionLogprobs {
			return Options{}, Invalid("logprobs", "logprobs must be between 0 and %d", MaxCompletionLogprobs)
		}
		if req.Stream {
			return Options{}, Invalid("logprobs", "logprobs requires stream=false")
		}
		if req.Echo {
			return Options{}, Invalid("logprobs", "logprobs cannot be combined with echo: prompt token log-probabilities are not available")
		}
	}
	// The legacy API defaults to 16 tokens and temperature 1. They differ from
	// the chat route, which leaves the budget to the model and decodes greedily
	// when temperature is omitted; matching the legacy defaults is the point of
	// this compatibility surface.
	limit := 16
	if req.MaxTokens != nil {
		limit = *req.MaxTokens
	}
	temperature := 1.0
	if req.Temperature != nil {
		temperature = *req.Temperature
	}
	seed := rand.Int64()
	if req.Seed != nil {
		seed = *req.Seed
	}
	logprobs, top := false, 0
	if req.Logprobs != nil {
		logprobs, top = true, *req.Logprobs
	}
	opt, err := OptionFields{
		MaxTokens: &limit, Temperature: temperature, TopP: req.TopP, Seed: &seed,
		Stop: req.Stop, Logprobs: logprobs, TopLogprobs: &top,
	}.Parse()
	if err != nil {
		return Options{}, err
	}
	opt.Raw = true
	return opt, nil
}

// ParseCompletionPrompt accepts one prompt or an array of prompts. An array
// produces one completion per prompt, as the OpenAI route does. Empty prompts
// are rejected: the engine has no content to encode verbatim.
func ParseCompletionPrompt(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, Invalid("prompt", "prompt is required")
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		if one == "" {
			return nil, Invalid("prompt", "prompt must not be empty")
		}
		return []string{one}, nil
	}
	var many []*string
	if err := json.Unmarshal(raw, &many); err != nil {
		return nil, Invalid("prompt", "prompt must be a string or an array of strings; token ID arrays are not supported")
	}
	if len(many) == 0 {
		return nil, Invalid("prompt", "prompt array must contain at least one string")
	}
	if len(many) > MaxCompletionPrompts {
		return nil, Invalid("prompt", "prompt array accepts at most %d strings", MaxCompletionPrompts)
	}
	out := make([]string, len(many))
	for i, text := range many {
		if text == nil {
			return nil, Invalid("prompt", "prompt array must contain only strings")
		}
		if *text == "" {
			return nil, Invalid("prompt", "prompt array entries must not be empty")
		}
		out[i] = *text
	}
	return out, nil
}
