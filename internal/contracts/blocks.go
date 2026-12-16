package contracts

import "encoding/json"

// Content block types. The names and JSON keys follow Anthropic Messages so a
// gateway can copy blocks in both directions without conversion.
const (
	BlockText             = "text"
	BlockImage            = "image"
	BlockAudio            = "audio"
	BlockThinking         = "thinking"
	BlockRedactedThinking = "redacted_thinking"
	BlockToolUse          = "tool_use"
	BlockToolResult       = "tool_result"
)

// MediaSource is the source of an image or audio block. Type is "base64" with
// MediaType and Data, or "url" with URL. The engine decodes base64 inputs and
// fetches http(s) URLs only for trusted native callers; the OpenAI HTTP surface
// accepts data: URIs and rejects remote URLs. Audio is accepted as base64 only.
type MediaSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type,omitempty"`
	Data      string `json:"data,omitempty"`
	URL       string `json:"url,omitempty"`
}

// ImageSource is the historical name of MediaSource. Images and audio share
// one source shape, the "source" field of their content blocks.
type ImageSource = MediaSource

// Stop reasons in Anthropic Messages terms. Result.FinishReason keeps the
// OpenAI values (stop, length, tool_calls) for existing callers.
const (
	StopEndTurn   = "end_turn"
	StopMaxTokens = "max_tokens"
	StopSequence  = "stop_sequence"
	StopToolUse   = "tool_use"
)

// Block is one content block of a message or a result.
//
// Request messages may carry text, thinking, redacted_thinking (accepted and
// dropped, it cannot be decoded locally), tool_use (assistant) and
// tool_result (user) blocks. Results carry thinking, text and tool_use blocks
// in generation order.
type Block struct {
	Type string `json:"type"`
	// Text is the text of a text block.
	Text string `json:"text,omitempty"`
	// Thinking is the reasoning of a thinking block. Infer does not sign
	// reasoning: Signature is kept on input and empty on output.
	Thinking  string `json:"thinking,omitempty"`
	Signature string `json:"signature,omitempty"`
	// Data is the opaque payload of a redacted_thinking block.
	Data string `json:"data,omitempty"`
	// ID, Name and Input describe a tool_use block. Input is a JSON object.
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`
	// ToolUseID, Content and IsError describe a tool_result block. Content
	// holds text blocks; a string result is one text block.
	ToolUseID string  `json:"tool_use_id,omitempty"`
	Content   []Block `json:"content,omitempty"`
	IsError   bool    `json:"is_error,omitempty"`
	// Source describes an image or audio block. Media is accepted on user
	// messages only and is passed to the native multimodal engine.
	Source *MediaSource `json:"source,omitempty"`
	// CacheControl marks the end of this block as a prompt-cache breakpoint,
	// as Anthropic cache_control. Allowed on request text, tool_use and
	// tool_result blocks and on ChatOptions.SystemBlocks; see CacheControl.
	CacheControl *CacheControl `json:"cache_control,omitempty"`
}

// CacheControl is an Anthropic cache_control marker. Type must be
// "ephemeral"; TTL is "5m" (the default when empty) or "1h". A request may
// carry at most four markers, and 1h markers must precede 5m ones in prompt
// order (tools, system, messages).
//
// Infer pins the KV prefix up to the marked boundary in the prefix pool of
// the request's Scope and Identity for the TTL, refreshed by every request
// that contains it, and reports writes up to the last honoured marker as
// cache_creation_input_tokens. Budgets may still evict a pinned prefix:
// markers are best effort and never fail a request. They need the prefix
// pool (PrefixSlots) and a Scope or Identity; elsewhere they are ignored.
type CacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

// ToolResultContent is the text a tool result reaches the model as. No chat
// template reads an is_error flag, and chat.Turn (goinfer v0.27) has no field
// for one, so the error signal has to travel in the content. An empty error
// result still says something.
func ToolResultContent(content string, isError bool) string {
	if !isError {
		return content
	}
	if content == "" {
		return "Error"
	}
	return "Error: " + content
}

// Block stream event kinds, mirroring content_block_start, content_block_delta
// and content_block_stop.
const (
	BlockStart = "start"
	BlockDelta = "delta"
	BlockStop  = "stop"
)

// BlockEvent reports streamed content block by block. For one request the
// events form a sequence of start, zero or more deltas and stop per block,
// with Index counting from zero and blocks never interleaved.
//
//   - start: Block has Type; tool_use blocks also carry ID and Name.
//   - delta: Block has Type and the new Text (text), Thinking (thinking) or
//     Input (tool_use, the complete validated arguments in one delta).
//   - stop: Block has Type only.
//
// The message-level events (message_start, message_delta, message_stop) are
// the caller's: send message_start before calling Chat and build
// message_delta from the returned Result.
type BlockEvent struct {
	Kind  string
	Index int
	Block Block
}

// Usage splits input tokens the way Anthropic Messages reports them. The
// three input fields add up to Result.PromptTokens.
type Usage struct {
	InputTokens              int `json:"input_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	// CacheCreation splits CacheCreationInputTokens by breakpoint TTL.
	CacheCreation CacheCreation `json:"cache_creation"`
	OutputTokens  int           `json:"output_tokens"`
}

// CacheCreation is Anthropic usage.cache_creation. Writes of the automatic
// prefix cache (requests without breakpoints) count as 5m.
type CacheCreation struct {
	Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens"`
	Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens"`
}

// Usage derives Anthropic usage from the local KV counters: reads are
// CachedTokens, writes CacheWriteTokens and the rest is uncached input.
// Output tokens include hidden reasoning, as Anthropic bills thinking.
func (r Result) Usage() Usage {
	read := min(max(r.CachedTokens, 0), max(r.PromptTokens, 0))
	write := min(max(r.CacheWriteTokens, 0), max(r.PromptTokens, 0)-read)
	hour := min(max(r.CacheWrite1hTokens, 0), write)
	return Usage{
		InputTokens:              max(r.PromptTokens, 0) - read - write,
		CacheCreationInputTokens: write,
		CacheReadInputTokens:     read,
		CacheCreation:            CacheCreation{Ephemeral5mInputTokens: write - hour, Ephemeral1hInputTokens: hour},
		OutputTokens:             r.CompletionTokens,
	}
}
