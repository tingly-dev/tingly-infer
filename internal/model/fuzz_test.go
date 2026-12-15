package model

import (
	"strings"
	"testing"
)

// FuzzParseHeader feeds arbitrary bytes to the bounded GGUF header parser
// used by Resolve and Inspect. Corrupt, truncated or oversized metadata must
// produce an error, never a panic or an unbounded allocation.
func FuzzParseHeader(f *testing.F) {
	for _, seed := range [][]byte{
		fixture(f, "llama", "smollm", "<|im_start|>user<|im_end|>", 1, 4),
		fixture(f, "qwen2", "qwen2", "<|im_start|>", 1, 3),
		fixture(f, "llama", "smollm", "{% for m in messages %}{{ m.content }}{% endfor %}", 1, 4),
		fixture(f, "inkling2_loop", "smollm", "<|im_start|>", 1, 3),
		[]byte("GGUF"),
		nil,
	} {
		f.Add(seed)
	}
	sum := strings.Repeat("a", 64)
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > maxHeader {
			return
		}
		m, err := parse(data, sum)
		if err != nil {
			return
		}
		if m.Architecture == "" || m.Context < 128 || m.Tokens == nil || m.ID == "" {
			t.Fatalf("accepted incomplete metadata: %+v", m.Info)
		}
	})
}
