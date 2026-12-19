package contracts

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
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
	content, blocks, err := messageContent(wire.Content, wire.plain.Role)
	if err != nil {
		return err
	}
	*m = Message(wire.plain)
	m.Content, m.Blocks = content, blocks
	// Newer OpenAI SDKs send instructions as "developer"; templates only know system.
	if m.Role == "developer" {
		m.Role = "system"
	}
	return nil
}

// messageContent accepts a string, null or an array of text, image_url and
// input_audio parts. Text-only arrays keep the historical single-string form;
// an array with media becomes ordered content blocks, which the native path
// renders without losing the position of a block between text parts.
func messageContent(raw json.RawMessage, role string) (string, []Block, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil, nil
	}
	var text string
	if raw[0] == '"' {
		err := json.Unmarshal(raw, &text)
		return text, nil, err
	}
	var parts []struct {
		Type     string  `json:"type"`
		Text     *string `json:"text"`
		ImageURL *struct {
			URL    string `json:"url"`
			Detail string `json:"detail"`
		} `json:"image_url"`
		InputAudio *struct {
			Data   string `json:"data"`
			Format string `json:"format"`
		} `json:"input_audio"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", nil, errors.New("content must be a string or an array of text, image_url and input_audio parts")
	}
	var joined strings.Builder
	var blocks []Block
	for _, p := range parts {
		switch p.Type {
		case "text":
			if p.Text == nil {
				return "", nil, errors.New("text content part requires text")
			}
			joined.WriteString(*p.Text)
			blocks = append(blocks, Block{Type: BlockText, Text: *p.Text})
		case "image_url":
			if p.ImageURL == nil || p.ImageURL.URL == "" {
				return "", nil, errors.New("image_url content part requires image_url.url")
			}
			if role != "user" {
				return "", nil, errors.New("images are only supported in user messages")
			}
			src, err := imageSource(p.ImageURL.URL)
			if err != nil {
				return "", nil, err
			}
			blocks = append(blocks, Block{Type: BlockImage, Source: src})
		case "input_audio":
			if p.InputAudio == nil || p.InputAudio.Data == "" {
				return "", nil, errors.New("input_audio content part requires input_audio.data")
			}
			if role != "user" {
				return "", nil, errors.New("audio is only supported in user messages")
			}
			mt, err := audioFormat(p.InputAudio.Format)
			if err != nil {
				return "", nil, err
			}
			blocks = append(blocks, Block{Type: BlockAudio, Source: &MediaSource{Type: "base64", MediaType: mt, Data: p.InputAudio.Data}})
		default:
			return "", nil, fmt.Errorf("unsupported content part %q; only text, image_url and input_audio are accepted", p.Type)
		}
	}
	hasMedia := slices.ContainsFunc(blocks, func(b Block) bool { return b.Type == BlockImage || b.Type == BlockAudio })
	if !hasMedia {
		return joined.String(), nil, nil
	}
	return "", blocks, nil
}

// audioFormat maps an OpenAI input_audio format to a media type. WAV and MP3
// are decoded locally by internal/media; AAC is documented as unsupported.
func audioFormat(format string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(format)) {
	case "wav":
		return "audio/wav", nil
	case "mp3", "mpeg":
		return "audio/mpeg", nil
	case "":
		return "", errors.New("input_audio.format is required (wav or mp3)")
	case "aac", "m4a", "mp4":
		return "", fmt.Errorf("input_audio format %q is not supported; send wav or mp3", format)
	default:
		return "", fmt.Errorf("unsupported input_audio format %q; only wav and mp3 are accepted", format)
	}
}

// imageSource turns the OpenAI image_url form into an Anthropic base64 source.
// Remote URLs need a fetch/allow policy the HTTP surface does not have, so
// they are rejected instead of silently ignored.
func imageSource(raw string) (*ImageSource, error) {
	if strings.HasPrefix(raw, "data:") {
		header, data, ok := strings.Cut(raw[len("data:"):], ",")
		if !ok {
			return nil, errors.New("invalid image data: URI")
		}
		parts := strings.Split(header, ";")
		if len(parts) < 2 || !strings.EqualFold(parts[len(parts)-1], "base64") {
			return nil, errors.New("image_url must be a base64 data: URI")
		}
		mt := strings.ToLower(strings.TrimSpace(parts[0]))
		if mt == "" {
			return nil, errors.New("image_url data: URI requires a media type")
		}
		return &ImageSource{Type: "base64", MediaType: mt, Data: data}, nil
	}
	if strings.HasPrefix(raw, "http://") || strings.HasPrefix(raw, "https://") {
		return nil, errors.New("remote image URLs are not fetched; send image_url as a data: URI with base64")
	}
	return nil, errors.New("image_url must be a data: URI with base64")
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
