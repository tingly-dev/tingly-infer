package contracts

import (
	"encoding/json"

	"github.com/tingly-dev/tingly-infer/protocol"
)

// The OpenAI message and tool-call wire decoding lives in the public protocol
// package so the HTTP surface and the native ChatRequest share one
// implementation. These methods only map the parsed wire types onto the
// contract types the runtime consumes.

func (m *Message) UnmarshalJSON(data []byte) error {
	var pm protocol.Message
	if err := json.Unmarshal(data, &pm); err != nil {
		return err
	}
	*m = Message{Role: pm.Role, Content: pm.Content, ToolCallID: pm.ToolCallID,
		ToolCalls: fromProtocolToolCalls(pm.ToolCalls), Blocks: fromProtocolBlocks(pm.Blocks)}
	return nil
}

func (c *ToolCall) UnmarshalJSON(data []byte) error {
	var pc protocol.ToolCall
	if err := json.Unmarshal(data, &pc); err != nil {
		return err
	}
	*c = fromProtocolToolCall(pc)
	return nil
}

func fromProtocolToolCalls(in []protocol.ToolCall) []ToolCall {
	if in == nil {
		return nil
	}
	out := make([]ToolCall, len(in))
	for i, c := range in {
		out[i] = fromProtocolToolCall(c)
	}
	return out
}

func fromProtocolToolCall(c protocol.ToolCall) ToolCall {
	out := ToolCall{ID: c.ID, Type: c.Type}
	out.Function.Name = c.Function.Name
	out.Function.Arguments = c.Function.Arguments
	return out
}

func fromProtocolBlocks(in []protocol.Block) []Block {
	if in == nil {
		return nil
	}
	out := make([]Block, len(in))
	for i, b := range in {
		out[i] = Block{Type: b.Type, Text: b.Text}
		if b.Source != nil {
			out[i].Source = &MediaSource{Type: b.Source.Type, MediaType: b.Source.MediaType, Data: b.Source.Data, URL: b.Source.URL}
		}
	}
	return out
}
