package contracts

import (
	"bytes"
	"encoding/json"
	"errors"
)

// Box's OpenAI SDK can round-trip zero-valued fields on an assistant
// message. Accept only their empty shapes, keeping strict request decoding.
func (m *Message) UnmarshalJSON(data []byte) error {
	type plain Message
	var wire struct {
		plain
		Name        string            `json:"name"`
		Refusal     string            `json:"refusal"`
		Annotations []json.RawMessage `json:"annotations"`
		Audio       struct {
			Data, ID, Transcript string
			Expires              int64 `json:"expires_at"`
		} `json:"audio"`
		Legacy struct{ Name, Arguments string } `json:"function_call"`
	}
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&wire); err != nil {
		return err
	}
	if wire.Refusal != "" || len(wire.Annotations) > 0 || wire.Audio.Data != "" || wire.Audio.ID != "" || wire.Audio.Transcript != "" || wire.Audio.Expires != 0 || wire.Legacy.Name != "" || wire.Legacy.Arguments != "" || (wire.Name != "" && wire.Role != "tool") {
		return errors.New("unsupported message metadata")
	}
	*m = Message(wire.plain)
	return nil
}

func (c *ToolCall) UnmarshalJSON(data []byte) error {
	type plain ToolCall
	var wire struct {
		plain
		Custom struct{ Name, Input string } `json:"custom"`
	}
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&wire); err != nil {
		return err
	}
	if wire.Custom.Name != "" || wire.Custom.Input != "" {
		return errors.New("custom tools unsupported")
	}
	*c = ToolCall(wire.plain)
	return nil
}
