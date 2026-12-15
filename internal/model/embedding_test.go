package model

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// embeddingHeader builds a bounded GGUF header for an encoder-only checkpoint.
// pool nil omits the pooling metadata. The tokenizer is not embedded because
// llama.cpp tokenizes encoder-only models and the descriptor skips Go tokenizer
// loading for them.
func embeddingHeader(t testing.TB, arch string, pool *uint32, embDim, rows uint64, decoder bool) []byte {
	t.Helper()
	return embeddingHeaderDims(t, arch, pool, embDim, embDim, rows, decoder)
}

// embeddingHeaderDims separates the declared embedding length from the token
// table width so the mismatch check can be exercised.
func embeddingHeaderDims(t testing.TB, arch string, pool *uint32, embDim, tokenDim, rows uint64, decoder bool) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	meta := uint64(5)
	if pool != nil {
		meta++
	}
	tensors := uint64(1)
	if decoder {
		tensors++
	}
	b.WriteString("GGUF")
	write(uint32(3))
	write(tensors)
	write(meta)
	for _, kv := range [][2]string{
		{"general.name", "bge / fake"}, {"general.architecture", arch},
		{"tokenizer.ggml.model", "bert"},
	} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	str(arch + ".context_length")
	write(uint32(4))
	write(uint32(512))
	str(arch + ".embedding_length")
	write(uint32(4))
	write(uint32(embDim))
	if pool != nil {
		str(arch + ".pooling_type")
		write(uint32(4))
		write(*pool)
	}
	// token_embd.weight [tokenDim, rows]
	str("token_embd.weight")
	write(uint32(2))
	write(tokenDim)
	write(rows)
	write(uint32(0))
	write(uint64(0))
	if decoder {
		str("blk.0.attn_norm.weight")
		write(uint32(1))
		write(uint64(embDim))
		write(uint32(0))
		write(uint64(0))
	}
	return append(b.Bytes(), make([]byte, 64)...)
}

func TestEmbeddingDescriptor(t *testing.T) {
	pool := uint32(2)
	dir := t.TempDir()
	path := filepath.Join(dir, "bge.gguf")
	if err := os.WriteFile(path, embeddingHeader(t, "bert", &pool, 384, 30522, false), 0600); err != nil {
		t.Fatal(err)
	}
	m, err := Resolve(path, false)
	if err != nil {
		t.Fatal(err)
	}
	if !m.Embedding || !m.EmbeddingOnly || m.Pooling != "cls" || m.EmbeddingDim != 384 ||
		m.Adapter != "embedding" || !m.LlamaOnly || m.NativeTokenizer != true || m.Tokens != nil ||
		m.MaxContext != 512 || m.Context != 512 || m.Format != nil || m.Program != nil {
		t.Fatalf("%+v", m.Info)
	}
	if m.CheckBackend("cpu") == nil || m.CheckBackend("llama") != nil {
		t.Fatal("encoder-only model must require the llama backend")
	}
	// A live descriptor is reused without rediscovering a chat template.
	live := map[string]*Spec{m.SHA256: &m}
	again, err := ResolveCached(path, false, live)
	if err != nil || again.Info != m.Info || again.Tokens != nil {
		t.Fatalf("%+v %v", again.Info, err)
	}
	// An encoder family stays embedding-only even if the converter emitted a
	// tensor that looks like a decoder normalisation layer.
	normed, err := parse(embeddingHeader(t, "bert", &pool, 384, 30522, true), m.SHA256)
	if err != nil || !normed.Embedding || !normed.EmbeddingOnly || normed.Tokens != nil {
		t.Fatalf("encoder with extra norms: %+v %v", normed.Info, err)
	}
	for name, pool := range map[string]uint32{"mean": 1, "last": 3} {
		want, err := parse(embeddingHeader(t, "bert", &pool, 384, 30522, false), m.SHA256)
		if err != nil || want.Pooling != name || !want.Embedding {
			t.Fatalf("%s: %+v %v", name, want.Info, err)
		}
	}
}

func TestEmbeddingDescriptorRejections(t *testing.T) {
	none, rank, cls := uint32(0), uint32(4), uint32(2)
	sum := ""
	for name, data := range map[string][]byte{
		"no pooling":     embeddingHeader(t, "bert", nil, 384, 30522, false),
		"none pooling":   embeddingHeader(t, "bert", &none, 384, 30522, false),
		"rank pooling":   embeddingHeader(t, "bert", &rank, 384, 30522, false),
		"zero embedding": embeddingHeader(t, "bert", &none, 0, 30522, false),
		"width mismatch": embeddingHeaderDims(t, "bert", &cls, 512, 384, 30522, false),
		"tokenizer rows": embeddingHeader(t, "bert", &rank, 384, 0, false),
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := parse(data, sum); err == nil {
				t.Fatal("invalid embedding metadata accepted")
			}
		})
	}
}
