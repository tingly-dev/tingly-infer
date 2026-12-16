package llamacpp

import (
	"os"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/parity"
)

// TestParityDetokenizeLongPieceLive exercises the buffer-growth path in
// Detokenize. Separator runs tokenize into pieces longer than the 64-byte
// scratch buffer, and a negative llama_token_to_piece length reports the size
// instead of an undecodable token.
func TestParityDetokenizeLongPieceLive(t *testing.T) {
	lib, path := os.Getenv("YZMA_LIB"), os.Getenv("TINGLY_QWEN")
	if lib == "" || path == "" {
		t.Skip("set YZMA_LIB and TINGLY_QWEN")
	}
	m, err := (ParityEngine{}).Open(parity.Options{Path: path, Library: lib, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	text := strings.Repeat("*", 96)
	ids, err := m.Tokenize(text, false, false)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.Detokenize(ids)
	if err != nil {
		t.Fatal(err)
	}
	if got != text {
		t.Fatalf("round trip = %q, want %q", got, text)
	}
}
