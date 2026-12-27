package tokenizer

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/gguf"
)

// TestAddedTokenBounds rejects added tokens longer than the trie cap, which
// also bounds per-position match work, and keeps a normal special token
// working.
func TestAddedTokenBounds(t *testing.T) {
	doc := func(content string) []byte {
		raw, err := json.Marshal(map[string]any{
			"model": map[string]any{
				"type":   "BPE",
				"vocab":  map[string]int{"a": 0},
				"merges": []string{},
			},
			"added_tokens": []map[string]any{{"id": 0, "content": content, "special": true}},
		})
		if err != nil {
			t.Fatal(err)
		}
		return raw
	}
	if _, err := LoadJSONBytes(doc(strings.Repeat("a", maxAddedTokenLen+1))); err == nil {
		t.Fatal("overlong added token was accepted")
	}
	tok, err := LoadJSONBytes(doc(strings.Repeat("a", maxAddedTokenLen)))
	if err != nil {
		t.Fatal(err)
	}
	parts := tok.splitAdded(strings.Repeat("a", maxAddedTokenLen), true, true)
	if len(parts) != 1 || parts[0].id != 0 {
		t.Fatalf("max-length added token: parts=%+v", parts)
	}
}

// TestMarkAddedGrowsGeometrically catches the ascending-id quadratic copy:
// growing the flag slice is amortized, not one exact-size allocation per id.
func TestMarkAddedGeometricGrowth(t *testing.T) {
	tok := &Tokenizer{}
	grows, prev := 0, 0
	for id := range 5000 {
		tok.markAdded(id)
		if len(tok.isAdded) != prev {
			grows++
			prev = len(tok.isAdded)
		}
	}
	if grows > 32 {
		t.Fatalf("isAdded was reallocated %d times for 5000 ids", grows)
	}
	for id := range 5000 {
		if !tok.IsAdded(id) {
			t.Fatalf("id %d not marked", id)
		}
	}
	big := &Tokenizer{}
	big.markAdded(maxTokenID)
	if len(big.isAdded) != maxTokenID+1 || !big.IsAdded(maxTokenID) {
		t.Fatalf("large id: len=%d", len(big.isAdded))
	}
}

// TestTokenizerJSONDepthLimit bounds recursive normalizer and pre-tokenizer
// nodes instead of re-unmarshalling each remaining subtree at every level.
func TestTokenizerJSONDepthLimit(t *testing.T) {
	deepPre := `{"type":"Sequence","pretokenizers":[]}`
	deepNorm := `{"type":"Sequence","normalizers":[]}`
	deepMeta := `{"type":"Sequence","pretokenizers":[]}`
	for range 100 {
		deepPre = `{"type":"Sequence","pretokenizers":[` + deepPre + `]}`
		deepNorm = `{"type":"Sequence","normalizers":[` + deepNorm + `]}`
		deepMeta = `{"type":"Sequence","pretokenizers":[` + deepMeta + `]}`
	}
	if _, err := analyzePreTokenizer(json.RawMessage(deepPre)); err == nil {
		t.Fatal("deep pre-tokenizer was accepted")
	}
	if _, _, _, _, err := parseNormalizer([]byte(deepNorm)); err == nil {
		t.Fatal("deep normalizer was accepted")
	}
	if _, _, err := parseMetaspace([]byte(deepMeta), false); err == nil {
		t.Fatal("deep SPM pre-tokenizer was accepted")
	}
	// A shallow Sequence still parses.
	shallow := `{"type":"Sequence","normalizers":[{"type":"NFC"}]}`
	if _, _, _, _, err := parseNormalizer([]byte(shallow)); err != nil {
		t.Fatal(err)
	}
}

// TestGGUFRejectsDeclaredArrayBeyondInput keeps a tiny truncated header from
// preallocating a multi-million-entry token array before EOF is discovered.
func TestGGUFRejectsDeclaredArrayBeyondInput(t *testing.T) {
	key := keyTokens
	var b []byte
	b = append(b, "GGUF"...)
	b = binary.LittleEndian.AppendUint32(b, 3) // version
	b = binary.LittleEndian.AppendUint64(b, 0) // tensors
	b = binary.LittleEndian.AppendUint64(b, 1) // kv entries
	b = binary.LittleEndian.AppendUint64(b, uint64(len(key)))
	b = append(b, key...)
	b = binary.LittleEndian.AppendUint32(b, 9) // array
	b = binary.LittleEndian.AppendUint32(b, 8) // string elements
	b = binary.LittleEndian.AppendUint64(b, maxGGUFArray)
	_, err := LoadGGUFBytes(b)
	if !errors.Is(err, gguf.ErrFormat) || !strings.Contains(err.Error(), "more bytes than remain") {
		t.Fatalf("truncated declared array: %v", err)
	}
}

// TestTiktokenRankBounds rejects ranks above maxTokenID before allocating the
// id table, so a 14-byte file cannot force tens of MiB of slices.
func TestTiktokenRankBounds(t *testing.T) {
	raw := fmt.Sprintf("YQ== %d\n", maxTokenID+1)
	if _, err := parseTiktoken([]byte(raw), ""); err == nil {
		t.Fatal("rank above maxTokenID was accepted")
	}
}

// TestGGUFMetadataPrefixLoads keeps LoadGGUFBytes working on a slice that
// ends after the metadata, before the tensor table it declares.
func TestGGUFMetadataPrefixLoads(t *testing.T) {
	tokens := []string{"<unk>", "<s>", "</s>", "a", "b"}
	blob := writeGGUF(
		kvString(keyModel, "gpt2"),
		kvStringArray(keyTokens, tokens),
		kvStringArray(keyMerges, []string{"a b"}),
	)
	binary.LittleEndian.PutUint64(blob[8:], 3) // three tensors, none present
	tok, err := LoadGGUFBytes(blob)
	if err != nil {
		t.Fatal(err)
	}
	if tok.Size() != len(tokens) {
		t.Fatalf("size = %d", tok.Size())
	}
}
