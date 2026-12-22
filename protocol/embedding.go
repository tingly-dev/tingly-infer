package protocol

import (
	"encoding/json"
	"io"
)

// EmbedRequest is the accepted subset of OpenAI embedding inputs. Input is a
// string or an array of strings; token-ID arrays are not supported.
type EmbedRequest struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	EncodingFormat string          `json:"encoding_format"`
	Dimensions     *int            `json:"dimensions"`
	// User is accepted for SDK compatibility and ignored. It is never an
	// identity: isolation comes only from trusted middleware.
	User string `json:"user"`
}

// ParseEmbedRequest decodes one embedding body.
func ParseEmbedRequest(r io.Reader) (EmbedRequest, error) {
	var req EmbedRequest
	if err := DecodeJSON(r, MaxEmbedBodyBytes, &req); err != nil {
		return EmbedRequest{}, err
	}
	return req, nil
}

// Inputs validates the unsupported parameters and returns the texts to embed.
// The model has already been resolved by the caller, matching the historical
// error order.
func (r EmbedRequest) Inputs() ([]string, error) {
	// Only float vectors are returned. base64 is a transport encoding OpenAI
	// clients can request; it is not implemented here.
	if r.EncodingFormat != "" && r.EncodingFormat != "float" {
		return nil, Invalid("encoding_format", "encoding_format %q is not supported, use float", r.EncodingFormat)
	}
	if r.Dimensions != nil {
		return nil, &Error{Status: StatusBadRequest, Message: "dimensions is not supported: the model returns its full pooled width", Param: "dimensions", Code: "unsupported_parameter"}
	}
	return ParseEmbedInput(r.Input)
}

// ParseEmbedInput accepts one string or a non-empty array of strings.
// Token-ID arrays are rejected rather than reinterpreted.
func ParseEmbedInput(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, Invalid("input", "input is required")
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		return []string{one}, nil
	}
	// Decode through pointers so null array elements are rejected instead of
	// silently becoming empty strings.
	var many []*string
	if err := json.Unmarshal(raw, &many); err != nil {
		return nil, Invalid("input", "input must be a string or an array of strings; token ID arrays are not supported")
	}
	if len(many) == 0 {
		return nil, Invalid("input", "input must contain at least one string")
	}
	if len(many) > MaxEmbedInputs {
		return nil, Invalid("input", "input contains %d strings, limit %d", len(many), MaxEmbedInputs)
	}
	out := make([]string, len(many))
	for i, text := range many {
		if text == nil {
			return nil, Invalid("input", "input array must contain only strings")
		}
		out[i] = *text
	}
	return out, nil
}
