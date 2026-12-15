package model

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// qwenGeometry builds metadata-only GGUF v3 data. Tokenizer and chat-template
// entries are deliberately absent: Describe must not need them.
func qwenGeometry(t testing.TB) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(2))  // tensors
	write(uint64(11)) // metadata
	for _, kv := range [][2]string{{"general.name", "Qwen2.5-0.5B"}, {"general.architecture", "qwen2"}} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	for _, kv := range []struct {
		key string
		n   uint32
	}{
		{"qwen2.context_length", 32768},
		{"qwen2.block_count", 24},
		{"qwen2.attention.head_count", 14},
		{"qwen2.attention.head_count_kv", 2},
		{"qwen2.attention.key_length", 64},
		{"qwen2.attention.value_length", 64},
		{"qwen2.embedding_length", 896},
		{"general.file_type", 7}, // Q8_0
		{"split.count", 1},
	} {
		str(kv.key)
		write(uint32(4))
		write(kv.n)
	}
	str("token_embd.weight")
	write(uint32(2))
	write(uint64(896))
	write(uint64(151936))
	write(uint32(0))
	write(uint64(0))
	str("blk.0.attn_norm.weight")
	write(uint32(1))
	write(uint64(896))
	write(uint32(0))
	write(uint64(0))
	return append(b.Bytes(), make([]byte, 32)...)
}

func TestDescribeGGUF(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "qwen2.5-0.5b-q8_0.gguf")
	data := qwenGeometry(t)
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	d, err := Describe(path)
	if err != nil {
		t.Fatal(err)
	}
	if d.Name != "Qwen2.5-0.5B" || d.Architecture != "qwen2" || d.Quantization != "Q8_0" ||
		d.Context != 32768 || d.FileBytes != int64(len(data)) || d.EmbeddingOnly {
		t.Fatalf("descriptor = %+v", d)
	}
	if d.KV.Blocks != 24 || d.KV.KVHeads != 2 || d.KV.KeyLength != 64 || d.KV.ValueLength != 64 {
		t.Fatalf("geometry = %+v", d.KV)
	}
	if got := d.KV.DefaultBytesPerToken(); got != 12288 {
		t.Fatalf("bytes/token = %d", got)
	}
	// Full resolution needs a tokenizer, which the descriptor skipped.
	if _, err := Resolve(path, false); err == nil {
		t.Fatal("Resolve accepted a fixture without a tokenizer")
	}
}

func TestDescribeRejects(t *testing.T) {
	dir := t.TempDir()
	empty := filepath.Join(dir, "empty.gguf")
	if err := os.WriteFile(empty, nil, 0600); err != nil {
		t.Fatal(err)
	}
	bad := filepath.Join(dir, "bad.gguf")
	if err := os.WriteFile(bad, []byte("GGUF"), 0600); err != nil {
		t.Fatal(err)
	}
	split := qwenGeometry(t)
	// Flip split.count from 1 to 2 without rebuilding the whole fixture.
	split[bytes.LastIndex(split, []byte("split.count"))+len("split.count")+4] = 2
	splitPath := filepath.Join(dir, "split.gguf")
	if err := os.WriteFile(splitPath, split, 0600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{empty, bad, splitPath, filepath.Join(dir, "missing.gguf")} {
		if _, err := Describe(path); err == nil {
			t.Errorf("Describe accepted %s", path)
		}
	}
}
