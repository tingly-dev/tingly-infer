package protocol

import (
	"bytes"
	"errors"
	"testing"
)

func FuzzParseChatRequest(f *testing.F) {
	for _, body := range []string{
		`{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
		`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}],"stream":true}`,
		`{"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"x","type":"function","function":{"name":"f","arguments":"{}"}}]}]}`,
		`{"model":"m","messages":[],"max_tokens":-1,"stop":["x"]}`,
		`{"model":"m"} {}`, `[`, ``,
	} {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		req, err := ParseChatRequest(bytes.NewReader(body))
		if err == nil {
			_, err = req.Options()
		}
		parsedError(t, err)
	})
}

func FuzzParseEmbedRequest(f *testing.F) {
	for _, body := range []string{`{"model":"e","input":"x"}`, `{"model":"e","input":[1]}`, `{}`, ``} {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		req, err := ParseEmbedRequest(bytes.NewReader(body))
		if err == nil {
			_, err = req.Inputs()
		}
		parsedError(t, err)
	})
}

func FuzzParseImageRequest(f *testing.F) {
	for _, body := range []string{`{"model":"i","prompt":"x"}`, `{"model":"i","prompt":"x","size":"1x1","n":1}`, `{}`, ``} {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		req, err := ParseImageRequest(bytes.NewReader(body))
		if err == nil {
			_, err = req.Resolve()
		}
		parsedError(t, err)
	})
}

func FuzzParseRerankRequest(f *testing.F) {
	for _, body := range []string{`{"model":"e","query":"q","documents":["a"]}`, `{"model":"e","query":"q","texts":["a"]}`, `{}`, ``} {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		req, err := ParseRerankRequest(bytes.NewReader(body))
		if err == nil {
			_, err = req.Resolve()
		}
		parsedError(t, err)
	})
}

func FuzzParseBatch(f *testing.F) {
	for _, body := range []string{`{"model":"m","requests":[{"id":"a"}]}`, `{"requests":[]}`, `{}`, ``} {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		_, err := ParseBatch(bytes.NewReader(body))
		parsedError(t, err)
	})
}

// parsedError asserts that a parser failure is a client error, never a panic
// or a 5xx.
func parsedError(t *testing.T, err error) {
	t.Helper()
	if err == nil {
		return
	}
	var pe *Error
	if !errors.As(err, &pe) {
		// json decode errors inside a message are raw; the parser wraps them.
		t.Fatalf("untyped error %T: %v", err, err)
	}
	if pe.Status >= 500 {
		t.Fatalf("server error from parser: %+v", pe)
	}
}
