package llamacpp

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
)

// loraFixture writes a minimal GGUF adapter. Only metadata and tensor names
// matter for the pre-check; llama.cpp never sees these bytes.
func loraFixture(t *testing.T, generalType, adapterType, arch string, blocks []int) []byte {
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
	write(uint64(2 * len(blocks)))
	write(uint64(5))
	for _, kv := range [][2]string{
		{"general.type", generalType},
		{"general.architecture", arch},
		{"adapter.type", adapterType},
		{"general.name", "fixture"},
	} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	str("adapter.lora.alpha")
	write(uint32(6))
	write(math.Float32bits(16))
	var data []byte
	for _, blk := range blocks {
		for _, suffix := range []string{"lora_a", "lora_b"} {
			str(fmt.Sprintf("blk.%d.attn_q.weight.%s", blk, suffix))
			write(uint32(2))
			write(uint64(896))
			write(uint64(8))
			write(uint32(0))
			write(uint64(len(data)))
			data = append(data, make([]byte, 896*8*4)...)
		}
	}
	return append(b.Bytes(), data...)
}

func writeAdapter(t *testing.T, data []byte) backend.LoRA {
	t.Helper()
	path := filepath.Join(t.TempDir(), "adapter.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return backend.LoRA{Name: "test", Path: path, SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
}

func TestLoRAInspection(t *testing.T) {
	valid := loraFixture(t, "adapter", "lora", "qwen2", []int{0, 23})
	a := writeAdapter(t, valid)
	size, err := inspectLoRA(a, "qwen2", 24)
	if err != nil || size != int64(len(valid)) {
		t.Fatal(size, err)
	}
	for name, tc := range map[string]struct {
		data   []byte
		arch   string
		blocks uint64
		want   string
	}{
		"architecture": {loraFixture(t, "adapter", "lora", "llama", []int{0}), "qwen2", 24, "does not match"},
		"base type":    {loraFixture(t, "model", "lora", "qwen2", []int{0}), "qwen2", 24, "general.type"},
		"adapter type": {loraFixture(t, "adapter", "dora", "qwen2", []int{0}), "qwen2", 24, "adapter.type"},
		"block":        {loraFixture(t, "adapter", "lora", "qwen2", []int{24}), "qwen2", 24, "beyond"},
	} {
		_, err := inspectLoRA(writeAdapter(t, tc.data), tc.arch, tc.blocks)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s: %v", name, err)
		}
	}
	bad := a
	bad.SHA256 = strings.Repeat("0", 64)
	if size, err := inspectLoRA(bad, "qwen2", 24); err == nil || !strings.Contains(err.Error(), "does not match pinned") || size != int64(len(valid)) {
		t.Fatal(size, err)
	}
	a.Path = filepath.Join(t.TempDir(), "missing.gguf")
	if _, err := inspectLoRA(a, "qwen2", 24); err == nil {
		t.Fatal("missing file accepted")
	}
}

func TestBlockIndex(t *testing.T) {
	if n, ok := blockIndex("blk.12.attn_q.weight.lora_a"); !ok || n != 12 {
		t.Fatal(n, ok)
	}
	for _, name := range []string{"blk.attn_q", "blk.-1.attn_q", "output.weight", "blk.x.attn_q"} {
		if n, ok := blockIndex(name); ok {
			t.Fatalf("%s => %d", name, n)
		}
	}
}
