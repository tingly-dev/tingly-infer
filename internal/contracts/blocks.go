package contracts

import "encoding/json"

// Content block types. The names and JSON keys follow Anthropic Messages so a
// gateway can copy blocks in both directions without conversion.
const (
	BlockText             = "text"
	BlockThinking         = "thinking"
	BlockRedactedThinking = "redacted_thinking"
	BlockToolUse          = "tool_use"
	BlockToolResult       = "tool_result"
)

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
	OutputTokens             int `json:"output_tokens"`
}

// Usage derives Anthropic usage from the local KV counters: reads are
// CachedTokens, writes CacheWriteTokens and the rest is uncached input.
// Output tokens include hidden reasoning, as Anthropic bills thinking.
func (r Result) Usage() Usage {
	read := min(max(r.CachedTokens, 0), max(r.PromptTokens, 0))
	write := min(max(r.CacheWriteTokens, 0), max(r.PromptTokens, 0)-read)
	return Usage{
		InputTokens:              max(r.PromptTokens, 0) - read - write,
		CacheCreationInputTokens: write,
		CacheReadInputTokens:     read,
		OutputTokens:             r.CompletionTokens,
	}
}
