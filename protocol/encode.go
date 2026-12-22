package protocol

import (
	"encoding/base64"
	"encoding/json"
	"strconv"
	"time"
)

// ChatResult is the answer of one generation in the shape the OpenAI surface
// reports. It is independent of the runtime's internal result type; a caller
// adapts its own result to this struct.
type ChatResult struct {
	Text         string
	ToolCalls    []ToolCall
	FinishReason string
	Logprobs     []TokenLogprob

	PromptTokens, CompletionTokens int
	CachedTokens, CacheWriteTokens int
	TruncatedTokens                int
}

// Usage renders the OpenAI usage object, including the cached-token details and
// the truncate-policy counter. cache_write_tokens appears only when a write
// happened, as on the existing surface.
func (r ChatResult) Usage() map[string]any {
	details := map[string]int{"cached_tokens": r.CachedTokens}
	if r.CacheWriteTokens > 0 {
		details["cache_write_tokens"] = r.CacheWriteTokens
	}
	return map[string]any{"prompt_tokens_details": details, "prompt_tokens": r.PromptTokens, "completion_tokens": r.CompletionTokens, "total_tokens": r.PromptTokens + r.CompletionTokens, "truncated_tokens": r.TruncatedTokens}
}

// EncodeChatResponse renders one non-streaming Chat Completions response.
// withLogprobs controls whether choices[].logprobs is populated.
func EncodeChatResponse(now time.Time, model string, result ChatResult, withLogprobs bool) ([]byte, error) {
	message := map[string]any{"role": "assistant", "content": result.Text, "refusal": nil}
	if len(result.ToolCalls) > 0 {
		message["tool_calls"] = result.ToolCalls
		if result.Text == "" {
			message["content"] = nil
		}
	}
	return json.Marshal(map[string]any{
		"id":      "chatcmpl-" + strconv.FormatInt(now.UnixNano(), 10),
		"created": now.Unix(), "object": "chat.completion", "model": model,
		"choices": []any{map[string]any{"index": 0, "finish_reason": result.FinishReason, "message": message, "logprobs": ChatLogprobs(withLogprobs, result)}},
		"usage":   result.Usage(),
	})
}

// EncodeCompletionResponse renders one non-streaming legacy completion. prompts
// preserves input order; results[i] answers prompts[i]. echo prepends the
// prompt to each choice's text.
func EncodeCompletionResponse(now time.Time, model string, prompts []string, results []ChatResult, echo, withLogprobs bool) ([]byte, error) {
	var total ChatResult
	choices := make([]map[string]any, len(results))
	for i, result := range results {
		total.PromptTokens += result.PromptTokens
		total.CompletionTokens += result.CompletionTokens
		total.CachedTokens += result.CachedTokens
		total.CacheWriteTokens += result.CacheWriteTokens
		text := result.Text
		if echo && i < len(prompts) {
			text = prompts[i] + text
		}
		choices[i] = map[string]any{"index": i, "text": text, "finish_reason": result.FinishReason,
			"logprobs": CompletionLogprobs(withLogprobs, result)}
	}
	return json.Marshal(map[string]any{
		"id": "cmpl-" + strconv.FormatInt(now.UnixNano(), 10), "object": "text_completion",
		"created": now.Unix(), "model": model, "choices": choices,
		"usage": map[string]any{"prompt_tokens": total.PromptTokens, "completion_tokens": total.CompletionTokens,
			"total_tokens": total.PromptTokens + total.CompletionTokens},
	})
}

// EncodeEmbeddingsResponse renders one embedding response. Vectors keep input
// order.
func EncodeEmbeddingsResponse(model string, vectors [][]float32, promptTokens int) ([]byte, error) {
	data := make([]map[string]any, len(vectors))
	for i, vec := range vectors {
		data[i] = map[string]any{"object": "embedding", "index": i, "embedding": vec}
	}
	return json.Marshal(map[string]any{
		"object": "list", "data": data, "model": model,
		"usage": map[string]any{"prompt_tokens": promptTokens, "total_tokens": promptTokens},
	})
}

// ImageUsage describes one completed image request for metering.
type ImageUsage struct {
	Images     int
	Steps      int
	Megapixels float64
	QueueWait  time.Duration
	Duration   time.Duration
}

// EncodeImageResponse renders one successful image run in the OpenAI shape.
// images holds complete PNG files, encoded as base64 inline.
func EncodeImageResponse(now time.Time, images [][]byte, usage ImageUsage) ([]byte, error) {
	data := make([]map[string]any, len(images))
	for i, png := range images {
		data[i] = map[string]any{"b64_json": base64.StdEncoding.EncodeToString(png), "revised_prompt": nil}
	}
	return json.Marshal(map[string]any{
		"created": now.Unix(),
		"data":    data,
		"usage": map[string]any{
			"images": usage.Images, "steps": usage.Steps,
			"megapixels":  usage.Megapixels,
			"queue_ms":    float64(usage.QueueWait) / float64(time.Millisecond),
			"duration_ms": float64(usage.Duration) / float64(time.Millisecond),
		},
	})
}

// RerankResult is one ranked document. Index is the input position; Document
// is set only when return_documents was requested.
type RerankResult struct {
	Index       int
	Score       float64
	Document    string
	HasDocument bool
}

// EncodeRerankResponse renders one rerank response.
func EncodeRerankResponse(now time.Time, model string, results []RerankResult, tokens int) ([]byte, error) {
	out := make([]map[string]any, len(results))
	for i, r := range results {
		entry := map[string]any{"index": r.Index, "relevance_score": r.Score}
		if r.HasDocument {
			entry["document"] = map[string]string{"text": r.Document}
		}
		out[i] = entry
	}
	return json.Marshal(map[string]any{
		"id": "rerank-" + strconv.FormatInt(now.UnixNano(), 10), "model": model, "results": out,
		"usage": map[string]any{"prompt_tokens": tokens, "total_tokens": tokens},
	})
}

// SpeechSegment is one transcribed span. Times are offsets into the input.
type SpeechSegment struct {
	Text       string
	Start, End time.Duration
}

// SpeechResult is the output of one transcription. Task is "transcribe" or
// "translate", the effective operation after the model and request defaults.
type SpeechResult struct {
	Text     string
	Language string
	Task     string
	Segments []SpeechSegment
	// Audio is the decoded duration after resampling to 16 kHz.
	Audio time.Duration
}

// EncodeTranscription renders one successful result in the requested shape and
// returns the media type the caller must send. format is already normalised by
// ParseTranscribeForm (json, text or verbose_json).
func EncodeTranscription(result SpeechResult, format string) (body []byte, contentType string, err error) {
	if result.Task == "" {
		result.Task = "transcribe"
	}
	switch format {
	case "text":
		return []byte(result.Text), "text/plain; charset=utf-8", nil
	case "verbose_json":
		segments := make([]map[string]any, len(result.Segments))
		for i, s := range result.Segments {
			segments[i] = map[string]any{
				"id": i, "seek": 0, "start": s.Start.Seconds(), "end": s.End.Seconds(),
				"text": s.Text, "tokens": []int{}, "temperature": 0,
				"avg_logprob": 0, "compression_ratio": 0, "no_speech_prob": 0,
			}
		}
		b, err := json.Marshal(map[string]any{
			"task": result.Task, "language": result.Language, "duration": result.Audio.Seconds(),
			"text": result.Text, "segments": segments,
		})
		return b, "application/json", err
	default:
		b, err := json.Marshal(map[string]any{"text": result.Text})
		return b, "application/json", err
	}
}

// ChatLogprobs renders choices[].logprobs: null unless requested.
func ChatLogprobs(requested bool, r ChatResult) any {
	if !requested {
		return nil
	}
	content := make([]map[string]any, len(r.Logprobs))
	for i, e := range r.Logprobs {
		top := make([]map[string]any, len(e.Top))
		for j, alt := range e.Top {
			top[j] = map[string]any{"token": alt.Token, "logprob": alt.Logprob, "bytes": alt.Bytes}
		}
		content[i] = map[string]any{"token": e.Token, "logprob": e.Logprob, "bytes": e.Bytes, "top_logprobs": top}
	}
	return map[string]any{"content": content, "refusal": nil}
}

// CompletionLogprobs renders the legacy logprobs object. nil keeps the field
// null, matching a request without logprobs.
func CompletionLogprobs(requested bool, r ChatResult) any {
	if !requested {
		return nil
	}
	tokens := make([]string, len(r.Logprobs))
	values := make([]float64, len(r.Logprobs))
	offsets := make([]int, len(r.Logprobs))
	// Legacy top_logprobs uses null for a token with no alternatives, not {}.
	tops := make([]any, len(r.Logprobs))
	offset := 0
	for i, e := range r.Logprobs {
		tokens[i], values[i], offsets[i] = e.Token, e.Logprob, offset
		if len(e.Top) > 0 {
			top := make(map[string]float64, len(e.Top))
			for _, alt := range e.Top {
				top[alt.Token] = alt.Logprob
			}
			tops[i] = top
		}
		offset += len([]byte(e.Token))
	}
	return map[string]any{"tokens": tokens, "token_logprobs": values, "top_logprobs": tops, "text_offset": offsets}
}
