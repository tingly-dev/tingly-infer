package tokenizer

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"testing"
)

var jsonMarshal = json.Marshal

// --- synthetic GGUF metadata writer -----------------------------------------

type testKV struct {
	key   string
	write func(*bytes.Buffer)
}

func writeGGUFString(b *bytes.Buffer, s string) {
	_ = binary.Write(b, binary.LittleEndian, uint64(len(s)))
	b.WriteString(s)
}

func writeGGUF(kvs ...testKV) []byte {
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(0)) // tensors
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(kvs)))
	for _, kv := range kvs {
		writeGGUFString(&b, kv.key)
		kv.write(&b)
	}
	return b.Bytes()
}

func kvString(key, val string) testKV {
	return testKV{key: key, write: func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, uint32(8))
		writeGGUFString(b, val)
	}}
}

func kvUint(key string, val uint64, vtype uint32) testKV {
	return testKV{key: key, write: func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, vtype)
		switch vtype {
		case 4:
			_ = binary.Write(b, binary.LittleEndian, uint32(val))
		case 7:
			b.WriteByte(byte(val))
		default:
			_ = binary.Write(b, binary.LittleEndian, val)
		}
	}}
}

func kvBool(key string, val bool) testKV {
	v := byte(0)
	if val {
		v = 1
	}
	return testKV{key: key, write: func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, uint32(7))
		b.WriteByte(v)
	}}
}

func kvStringArray(key string, vals []string) testKV {
	return testKV{key: key, write: func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, uint32(9))
		_ = binary.Write(b, binary.LittleEndian, uint32(8))
		_ = binary.Write(b, binary.LittleEndian, uint64(len(vals)))
		for _, s := range vals {
			writeGGUFString(b, s)
		}
	}}
}

func kvInt32Array(key string, vals []int32) testKV {
	return testKV{key: key, write: func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, uint32(9))
		_ = binary.Write(b, binary.LittleEndian, uint32(5))
		_ = binary.Write(b, binary.LittleEndian, uint64(len(vals)))
		for _, v := range vals {
			_ = binary.Write(b, binary.LittleEndian, v)
		}
	}}
}

func kvFloat32Array(key string, vals []float32) testKV {
	return testKV{key: key, write: func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, uint32(9))
		_ = binary.Write(b, binary.LittleEndian, uint32(6))
		_ = binary.Write(b, binary.LittleEndian, uint64(len(vals)))
		for _, v := range vals {
			_ = binary.Write(b, binary.LittleEndian, v)
		}
	}}
}

// --- synthetic tokenizer.json fixtures --------------------------------------

// byteLevelBaseVocab returns the 256 single-byte byte-level pieces with ids
// 0..255.
func byteLevelBaseVocab() map[string]int {
	enc, _ := buildByteLevelTables()
	vocab := make(map[string]int, 256)
	for b := range 256 {
		vocab[string(enc[b])] = b
	}
	return vocab
}

// tinyByteLevelJSON builds a self-contained tokenizer.json with the byte-level
// base vocabulary plus optional extra vocab entries and added tokens.
func tinyByteLevelJSON(t *testing.T, extra map[string]int, added []jsonAddedToken, merges any, normalizer, preTokenizer any) []byte {
	t.Helper()
	base := byteLevelBaseVocab()
	vocab := make(map[string]int, len(base)+len(extra))
	for k, v := range base {
		vocab[k] = v
	}
	for k, v := range extra {
		vocab[k] = v
	}
	doc := map[string]any{
		"model": map[string]any{
			"type": "BPE", "vocab": vocab, "merges": merges,
			"byte_fallback": false, "ignore_merges": false,
		},
		"decoder":       map[string]any{"type": "ByteLevel"},
		"pre_tokenizer": preTokenizer,
		"added_tokens":  added,
		"normalizer":    normalizer,
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

// tinyByteLevel builds a tokenizer with a base byte vocab and a single merge
// (so Encode is available) and returns it.
func tinyByteLevel(t *testing.T) *Tokenizer {
	t.Helper()
	raw := tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil,
		[]string{"h i"}, nil,
		map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{
				"Regex": `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
			}, "behavior": "Isolated"},
			map[string]any{"type": "ByteLevel", "use_regex": false},
		}})
	tok, err := LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// byteIDs returns the byte-level ids for the UTF-8 bytes of s in tinyByteLevel.
func byteIDs(t *testing.T, tok *Tokenizer, s string) []int {
	t.Helper()
	out := make([]int, 0, len(s))
	for i := 0; i < len(s); i++ {
		id, ok := tok.TokenID(string(buildByteLevelTablesRune(t, tok, s[i])))
		if !ok {
			t.Fatalf("no byte piece for %q", s[i])
		}
		out = append(out, id)
	}
	return out
}

func buildByteLevelTablesRune(t *testing.T, tok *Tokenizer, b byte) rune {
	t.Helper()
	enc, _ := buildByteLevelTables()
	return enc[b]
}
