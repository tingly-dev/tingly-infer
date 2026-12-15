package contracts

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
)

// Box's OpenAI SDK can round-trip zero-valued fields on an assistant
// message. Accept only their empty shapes, keeping strict request decoding.
func (m *Message) UnmarshalJSON(data []byte) error {
	type plain Message
	var wire struct {
		plain
		Content     json.RawMessage   `json:"content"`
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
	content, err := textContent(wire.Content)
	if err != nil {
		return err
	}
	*m = Message(wire.plain)
	m.Content = content
	// Newer OpenAI SDKs send instructions as "developer"; templates only know system.
	if m.Role == "developer" {
		m.Role = "system"
	}
	return nil
}

// textContent accepts a string, null or an array of text parts, which SDKs
// and LangChain send interchangeably. Other part types (images, audio, files)
// are rejected rather than dropped.
func textContent(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var text string
	if raw[0] == '"' {
		err := json.Unmarshal(raw, &text)
		return text, err
	}
	var parts []struct {
		Type string  `json:"type"`
		Text *string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", errors.New("content must be a string or an array of text parts")
	}
	var b strings.Builder
	for _, p := range parts {
		if p.Type != "text" || p.Text == nil {
			return "", errors.New("only text content parts are supported")
		}
		b.WriteString(*p.Text)
	}
	return b.String(), nil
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
