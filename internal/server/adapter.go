package server

import (
	"errors"
	"io"
	"net/http"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/protocol"
)

// This file is the boundary between the public protocol package and the
// internal runtime contracts. Conversion stays here so protocol can remain
// importable by an external module: its exported types never name a type from
// internal/... .

// toContractsMessages converts parsed wire messages into the native message
// type. Only text, image and audio blocks can come from the HTTP surface.
func toContractsMessages(in []protocol.Message) []contracts.Message {
	if in == nil {
		return nil
	}
	out := make([]contracts.Message, len(in))
	for i, m := range in {
		out[i] = contracts.Message{Role: m.Role, Content: m.Content, ToolCalls: toContractsToolCalls(m.ToolCalls), ToolCallID: m.ToolCallID, Blocks: toContractsBlocks(m.Blocks)}
	}
	return out
}

func toContractsBlocks(in []protocol.Block) []contracts.Block {
	if in == nil {
		return nil
	}
	out := make([]contracts.Block, len(in))
	for i, b := range in {
		blk := contracts.Block{Type: b.Type, Text: b.Text}
		if b.Source != nil {
			blk.Source = &contracts.MediaSource{Type: b.Source.Type, MediaType: b.Source.MediaType, Data: b.Source.Data, URL: b.Source.URL}
		}
		out[i] = blk
	}
	return out
}

func toContractsToolCalls(in []protocol.ToolCall) []contracts.ToolCall {
	if in == nil {
		return nil
	}
	out := make([]contracts.ToolCall, len(in))
	for i, c := range in {
		out[i] = contracts.ToolCall{ID: c.ID, Type: c.Type}
		out[i].Function.Name = c.Function.Name
		out[i].Function.Arguments = c.Function.Arguments
	}
	return out
}

func toContractsTools(in []protocol.Tool) []contracts.Tool {
	if in == nil {
		return nil
	}
	out := make([]contracts.Tool, len(in))
	for i, t := range in {
		out[i] = contracts.Tool{Type: t.Type}
		out[i].Function.Name = t.Function.Name
		out[i].Function.Description = t.Function.Description
		out[i].Function.Parameters = t.Function.Parameters
		out[i].Function.Strict = t.Function.Strict
	}
	return out
}

func toProtocolToolCalls(in []contracts.ToolCall) []protocol.ToolCall {
	if in == nil {
		return nil
	}
	out := make([]protocol.ToolCall, len(in))
	for i, c := range in {
		out[i] = toProtocolToolCall(c)
	}
	return out
}

func toProtocolToolCall(c contracts.ToolCall) protocol.ToolCall {
	out := protocol.ToolCall{ID: c.ID, Type: c.Type}
	out.Function.Name = c.Function.Name
	out.Function.Arguments = c.Function.Arguments
	return out
}

// toContractsOptions converts validated protocol options into the native
// options the runtime consumes.
func toContractsOptions(o protocol.Options) contracts.ChatOptions {
	var format *contracts.ResponseFormat
	if o.ResponseFormat != nil {
		format = &contracts.ResponseFormat{Type: o.ResponseFormat.Type, Schema: o.ResponseFormat.Schema}
	}
	return contracts.ChatOptions{
		Tools: toContractsTools(o.Tools), ToolChoice: o.ToolChoice, ParallelToolCalls: o.ParallelToolCalls,
		EnableThinking: o.EnableThinking, MaxTokens: o.MaxTokens, FitContext: o.FitContext,
		Temperature: o.Temperature, TopP: o.TopP, Seed: o.Seed, Stop: o.Stop,
		ResponseFormat: format, Logprobs: o.Logprobs, TopLogprobs: o.TopLogprobs,
		PresencePenalty: o.PresencePenalty, FrequencyPenalty: o.FrequencyPenalty, LogitBias: o.LogitBias,
		Adapter: o.Adapter, AdapterScale: o.AdapterScale, Raw: o.Raw,
	}
}

// toProtocolResult converts a native result into the shape the encoders report.
func toProtocolResult(r contracts.Result) protocol.ChatResult {
	out := protocol.ChatResult{
		Text: r.Text, ToolCalls: toProtocolToolCalls(r.ToolCalls), FinishReason: r.FinishReason,
		PromptTokens: r.PromptTokens, CompletionTokens: r.CompletionTokens,
		CachedTokens: r.CachedTokens, CacheWriteTokens: r.CacheWriteTokens, TruncatedTokens: r.TruncatedTokens,
	}
	if len(r.Logprobs) > 0 {
		out.Logprobs = make([]protocol.TokenLogprob, len(r.Logprobs))
		for i, e := range r.Logprobs {
			out.Logprobs[i] = toProtocolTokenLogprob(e)
		}
	}
	return out
}

func toProtocolTokenLogprob(e contracts.TokenLogprob) protocol.TokenLogprob {
	out := protocol.TokenLogprob{Token: e.Token, Logprob: e.Logprob, Bytes: e.Bytes}
	if len(e.Top) > 0 {
		out.Top = make([]protocol.TokenLogprob, len(e.Top))
		for i, alt := range e.Top {
			out.Top[i] = toProtocolTokenLogprob(alt)
		}
	}
	return out
}

// limitBody bounds an HTTP request body with http.MaxBytesReader, keeping the
// io.ReadCloser shape the server and multipart reader expect. net/http is told
// the limit was hit, so it can answer with a bounded drain instead of a reset
// connection; the read error is translated to protocol.ErrBodyTooLarge so the
// parsers still report one 413 shape.
func limitBody(w http.ResponseWriter, body io.ReadCloser, limit int64) io.ReadCloser {
	return &translatedBody{rc: http.MaxBytesReader(w, body, limit)}
}

type translatedBody struct{ rc io.ReadCloser }

func (b *translatedBody) Read(p []byte) (int, error) {
	n, err := b.rc.Read(p)
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		return n, protocol.ErrBodyTooLarge
	}
	return n, err
}

func (b *translatedBody) Close() error { return b.rc.Close() }

// toProtocolSpeechResult converts a runtime transcription result into the
// protocol encoder's shape.
func toProtocolSpeechResult(r SpeechResult) protocol.SpeechResult {
	out := protocol.SpeechResult{Text: r.Text, Language: r.Language, Task: r.Task, Audio: r.Audio}
	if len(r.Segments) > 0 {
		out.Segments = make([]protocol.SpeechSegment, len(r.Segments))
		for i, s := range r.Segments {
			out.Segments[i] = protocol.SpeechSegment{Text: s.Text, Start: s.Start, End: s.End}
		}
	}
	return out
}

// protocolError extracts the typed error from err.
func protocolError(err error) (*protocol.Error, bool) {
	var pe *protocol.Error
	if errors.As(err, &pe) {
		return pe, true
	}
	return nil, false
}

// respondProtocolError renders err, preferring its typed status and fields.
func respondProtocolError(w http.ResponseWriter, trace *observe.Trace, err error) {
	if pe, ok := protocolError(err); ok {
		respond(w, pe.Status, protocol.ErrorResponse(pe, trace.ID()))
		return
	}
	respond(w, protocol.StatusBadRequest, protocol.ErrorBody(protocol.StatusBadRequest, err.Error(), "", "", trace.ID()))
}

// respondBytes writes an already encoded JSON response with the newline the
// previous json.Encoder-based helper produced.
func respondBytes(w http.ResponseWriter, status int, data []byte) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	w.Write(append(data, '\n'))
}
