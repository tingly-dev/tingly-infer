package tokenizer

import "testing"

// FuzzLoadBytes treats tokenizer assets (tokenizer.json, a GGUF header slice
// and a tiktoken rank file) as untrusted input. Each loader must return an
// error or a bounded tokenizer without panicking or hanging.
func FuzzLoadBytes(f *testing.F) {
	f.Add(uint8(0), []byte(`{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}`))
	f.Add(uint8(0), []byte(`{"added_tokens":[{"id":0,"content":"x","special":true}],"model":{"vocab":{"a":0}}}`))
	f.Add(uint8(1), append([]byte("GGUF\x03\x00\x00\x00"), make([]byte, 32)...))
	f.Add(uint8(2), []byte("YQ== 0\n"))
	f.Add(uint8(2), []byte("YQ== 0 extra\n"))
	f.Fuzz(func(t *testing.T, which uint8, raw []byte) {
		switch which % 3 {
		case 0:
			_, _ = LoadJSONBytes(raw)
		case 1:
			_, _ = LoadGGUFBytes(raw)
		case 2:
			_, _ = parseTiktoken(raw, "")
		}
	})
}
