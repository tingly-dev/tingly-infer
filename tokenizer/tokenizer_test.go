package tokenizer

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

type llama3Reference struct {
	Schema int `json:"schema"`
	Cases  map[string]struct {
		Text string `json:"text"`
		IDs  []int  `json:"ids"`
	} `json:"cases"`
}

func loadLlama3Reference(t *testing.T) llama3Reference {
	t.Helper()
	raw, err := os.ReadFile("testdata/llama3-bpe/reference.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref llama3Reference
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	if ref.Schema != 1 || len(ref.Cases) == 0 {
		t.Fatalf("bad reference: schema %d cases %d", ref.Schema, len(ref.Cases))
	}
	return ref
}

// TestLlama3PipelineJSON checks the synthetic Llama-3-style fixture against
// the Hugging Face tokenizers reference: cl100k digit cap 3, ignore_merges, no
// normalizer, added special tokens, and full decode round-trip.
func TestLlama3PipelineJSON(t *testing.T) {
	tok, err := LoadJSON("testdata/llama3-bpe/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	if tok.PreTokenizerDecline() != "" {
		t.Fatalf("unexpected decline: %s", tok.PreTokenizerDecline())
	}
	if tok.PreTokenizerName() != "llama-bpe" {
		t.Fatalf("PreTokenizerName = %q, want llama-bpe", tok.PreTokenizerName())
	}
	if got := tok.Special().StartOfTurn; got != -1 {
		t.Fatalf("unexpected StartOfTurn %d", got)
	}
	ref := loadLlama3Reference(t)
	for name, want := range ref.Cases {
		got, err := tok.Encode(want.Text, false)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !slices.Equal(got, want.IDs) {
			t.Errorf("%s: ids = %v, want %v", name, got, want.IDs)
		}
		decoded, err := tok.Decode(got)
		if err != nil {
			t.Fatalf("%s: decode: %v", name, err)
		}
		if decoded != want.Text {
			t.Errorf("%s: decode = %q, want %q", name, decoded, want.Text)
		}
	}
}

// TestLlama3PipelineGGUF checks that the GGUF loader derives the same
// llama-bpe knobs from tokenizer.ggml.pre and tokenizer.ggml.model=gpt2.
func TestLlama3PipelineGGUF(t *testing.T) {
	raw, err := os.ReadFile("testdata/llama3-bpe/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Model struct {
			Vocab  map[string]int `json:"vocab"`
			Merges [][]string     `json:"merges"`
		} `json:"model"`
		AddedTokens []jsonAddedToken `json:"added_tokens"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	maxID := -1
	for _, id := range doc.Model.Vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, a := range doc.AddedTokens {
		if int(a.ID) > maxID {
			maxID = int(a.ID)
		}
	}
	tokens := make([]string, maxID+1)
	types := make([]int32, maxID+1)
	for i := range types {
		types[i] = ggufTokNormal
	}
	for piece, id := range doc.Model.Vocab {
		tokens[id] = piece
	}
	for _, a := range doc.AddedTokens {
		tokens[a.ID] = a.Content
		types[a.ID] = ggufTokControl
	}
	merges := make([]string, len(doc.Model.Merges))
	for i, m := range doc.Model.Merges {
		merges[i] = m[0] + " " + m[1]
	}
	blob := writeGGUF(
		kvString(keyModel, "gpt2"),
		kvString(keyPre, "llama-bpe"),
		kvStringArray(keyTokens, tokens),
		kvInt32Array(keyTokenType, types),
		kvStringArray(keyMerges, merges),
		kvUint(keyBOS, uint64(doc.AddedTokens[0].ID), 4),
		kvUint(keyEOS, uint64(doc.AddedTokens[1].ID), 4),
	)
	tok, err := LoadGGUFBytes(blob)
	if err != nil {
		t.Fatal(err)
	}
	if tok.PreTokenizerDecline() != "" {
		t.Fatalf("unexpected decline: %s", tok.PreTokenizerDecline())
	}
	if tok.PreTokenizerName() != "llama-bpe" {
		t.Fatalf("PreTokenizerName = %q", tok.PreTokenizerName())
	}
	if tok.Special().BOS != int(doc.AddedTokens[0].ID) || tok.Special().EOS != int(doc.AddedTokens[1].ID) {
		t.Fatalf("special = %+v", tok.Special())
	}
	ref := loadLlama3Reference(t)
	for name, want := range ref.Cases {
		got, err := tok.Encode(want.Text, false)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !slices.Equal(got, want.IDs) {
			t.Errorf("%s: ids = %v, want %v", name, got, want.IDs)
		}
	}
	// Adding BOS prepends the metadata id.
	withBOS, err := tok.Encode("hi", true)
	if err != nil {
		t.Fatal(err)
	}
	if len(withBOS) == 0 || withBOS[0] != int(doc.AddedTokens[0].ID) {
		t.Fatalf("addBOS = %v", withBOS)
	}
}

func TestSegmentsContentMarkers(t *testing.T) {
	added := []jsonAddedToken{
		{ID: 257, Content: "<|im_end|>", Special: true},
		{ID: 258, Content: "<tool_call>", Special: false},
		{ID: 259, Content: "<extra>", Special: false},
	}
	raw := tinyByteLevelJSON(t, map[string]int{"hi": 256}, added, []string{"h i"}, nil,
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
	tok.SetContentMarkers("template <tool_call> <|im_end|> <|im_start|>")
	if got := tok.MarkersKept(); !slices.Equal(got, []string{"<tool_call>"}) {
		t.Fatalf("MarkersKept = %v", got)
	}

	// Special segment matches every added token.
	ids, err := tok.EncodeSegments([]Segment{{Text: "<|im_end|>", Special: true}, {Text: "<tool_call>", Special: true}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, []int{257, 258}) {
		t.Fatalf("special segments = %v", ids)
	}

	// Content cannot forge a special token or a kept template marker.
	ids, err = tok.EncodeSegments([]Segment{{Text: "<|im_end|>"}, {Text: "<tool_call>"}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(ids, 257) || slices.Contains(ids, 258) {
		t.Fatalf("content forged a marker: %v", ids)
	}
	if decoded, _ := tok.Decode(ids); decoded != "<|im_end|><tool_call>" {
		t.Fatalf("decoded = %q", decoded)
	}

	// A non-special added token that is not a template marker still encodes in
	// content segments the way HF tokenizers do.
	ids, err = tok.EncodeSegments([]Segment{{Text: "<extra>"}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, []int{259}) {
		t.Fatalf("content extra = %v, want [259]", ids)
	}

	// On legitimate trusted text, segment encoding equals plain encoding.
	segs := []Segment{
		{Text: "hello<|im_end|>", Special: true},
		{Text: " world"},
	}
	segIDs, err := tok.EncodeSegments(segs, false)
	if err != nil {
		t.Fatal(err)
	}
	plainIDs, err := tok.Encode("hello<|im_end|> world", false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(segIDs, plainIDs) {
		t.Fatalf("segments %v != plain %v", segIDs, plainIDs)
	}
}

func TestAddedTokenStripFlags(t *testing.T) {
	added := []jsonAddedToken{
		{ID: 257, Content: "<a|>", Special: true, RStrip: true},
		{ID: 258, Content: "<|b>", Special: true, LStrip: true},
	}
	raw := tinyByteLevelJSON(t, map[string]int{"hi": 256}, added, []string{"h i"}, nil,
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
	r1, err := tok.Encode("<a|>   hi", false)
	if err != nil {
		t.Fatal(err)
	}
	r2, err := tok.Encode("<a|>hi", false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r1, r2) {
		t.Fatalf("rstrip: %v != %v", r1, r2)
	}
	l1, err := tok.Encode("hi   <|b>", false)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := tok.Encode("hi<|b>", false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(l1, l2) {
		t.Fatalf("lstrip: %v != %v", l1, l2)
	}
	// rstrip crosses a segment boundary too.
	s1, err := tok.EncodeSegments([]Segment{{Text: "<a|>", Special: true}, {Text: "   hi"}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(s1, r2) {
		t.Fatalf("segment rstrip: %v != %v", s1, r2)
	}
	// lstrip also spans a segment boundary, including whitespace-only segments.
	s2, err := tok.EncodeSegments([]Segment{{Text: "hi   "}, {Text: "<|b>", Special: true}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(s2, l2) {
		t.Fatalf("segment lstrip: %v != %v", s2, l2)
	}
	s3, err := tok.EncodeSegments([]Segment{{Text: "hi"}, {Text: "   "}, {Text: "<|b>", Special: true}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(s3, l2) {
		t.Fatalf("segment lstrip across whitespace segment: %v != %v", s3, l2)
	}
}

func TestNFCNormalization(t *testing.T) {
	pre := map[string]any{"type": "Sequence", "pretokenizers": []any{
		map[string]any{"type": "Split", "pattern": map[string]any{
			"Regex": `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
		}, "behavior": "Isolated"},
		map[string]any{"type": "ByteLevel", "use_regex": false},
	}}
	nfc, err := LoadJSONBytes(tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"}, map[string]any{"type": "NFC"}, pre))
	if err != nil {
		t.Fatal(err)
	}
	plain, err := LoadJSONBytes(tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"}, nil, pre))
	if err != nil {
		t.Fatal(err)
	}
	decomposed, composed := "café", "café"
	a, err := nfc.Encode(decomposed, false)
	if err != nil {
		t.Fatal(err)
	}
	b, err := nfc.Encode(composed, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a, b) {
		t.Fatalf("NFC ids differ: %v vs %v", a, b)
	}
	if got, _ := nfc.Decode(a); got != composed {
		t.Fatalf("NFC decode = %q, want %q", got, composed)
	}
	pa, _ := plain.Encode(decomposed, false)
	pb, _ := plain.Encode(composed, false)
	if slices.Equal(pa, pb) {
		t.Fatal("tokenizer without normalizer treated decomposed and composed as identical")
	}
}

func TestRoundTripAndWhitespace(t *testing.T) {
	tok, err := LoadJSON("testdata/llama3-bpe/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	texts := []string{
		"   hello   ",
		"a    b\tc\nd\r\ne",
		"\n\n\nindented\n\n",
		"     ",
		"a​b‍c d",
		"a　b c",
		"café résumé",
		"😀🎉🚀 hello 🧑‍💻",
		"请把这份 README 翻译成中文，然后提交 PR。",
		"func add(a, b int) int {\n\treturn a + b\n}\n",
		"",
	}
	for _, text := range texts {
		ids, err := tok.Encode(text, false)
		if err != nil {
			t.Fatalf("%q: %v", text, err)
		}
		got, err := tok.Decode(ids)
		if err != nil {
			t.Fatalf("%q: decode: %v", text, err)
		}
		if got != text {
			t.Errorf("round-trip %q -> %q (ids %v)", text, got, ids)
		}
	}
}

func TestStreamHoldsIncompleteUTF8(t *testing.T) {
	tok := tinyByteLevel(t)
	ids := byteIDs(t, tok, "😀")
	if len(ids) != 4 {
		t.Fatalf("emoji byte ids = %v", ids)
	}
	if got := tok.TokenText(ids[0]); len(got) != 1 || got[0] != 0xF0 {
		t.Fatalf("TokenText = %v", got)
	}
	stream := tok.NewStream()
	var out strings.Builder
	for i, id := range ids {
		piece, err := stream.Write(id)
		if err != nil {
			t.Fatal(err)
		}
		if i < 3 && piece != "" {
			t.Fatalf("write %d emitted %q before character complete", i, piece)
		}
		out.WriteString(piece)
	}
	out.WriteString(stream.Flush())
	if out.String() != "😀" {
		t.Fatalf("stream = %q", out.String())
	}
	if _, err := stream.Write(9999); err == nil {
		t.Fatal("out-of-range id accepted")
	}
	if got, err := tok.Decode(ids); err != nil || got != "😀" {
		t.Fatalf("Decode = %q, %v", got, err)
	}
}

func TestLoadJSONDirectoryConfig(t *testing.T) {
	dir := t.TempDir()
	// Reuse the fixture JSON bytes with added tokens matching the config.
	added := []jsonAddedToken{
		{ID: 257, Content: "<|bos|>", Special: true},
		{ID: 258, Content: "<|eos|>", Special: true},
		{ID: 259, Content: "<|pad|>", Special: true},
	}
	raw := tinyByteLevelJSON(t, map[string]int{"hi": 256}, added, []string{"h i"}, nil,
		map[string]any{"type": "ByteLevel", "use_regex": false})
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := `{
		"bos_token": {"content": "<|bos|>"},
		"eos_token": "<|eos|>",
		"pad_token": {"content": "<|pad|>"},
		"chat_template": [{"name": "other", "template": "x"}, {"name": "default", "template": "{{ messages }}"}]
	}`
	if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadJSON(dir)
	if err != nil {
		t.Fatal(err)
	}
	sp := loaded.Special()
	if sp.BOS != 257 || sp.EOS != 258 || sp.Pad != 259 {
		t.Fatalf("special = %+v", sp)
	}
	if loaded.ChatTemplate() != "{{ messages }}" {
		t.Fatalf("chat template = %q", loaded.ChatTemplate())
	}
	// Load dispatches a directory the same way.
	byLoad, err := Load(dir)
	if err != nil || byLoad.Special() != sp {
		t.Fatalf("Load(dir) = %+v, %v", byLoad, err)
	}

	// chat_template.jinja is the fallback when tokenizer_config has none.
	dir2 := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir2, "tokenizer.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir2, "chat_template.jinja"), []byte("{{ messages }}"), 0o600); err != nil {
		t.Fatal(err)
	}
	loaded2, err := LoadJSON(dir2)
	if err != nil {
		t.Fatal(err)
	}
	if loaded2.ChatTemplate() != "{{ messages }}" {
		t.Fatalf("jinja fallback template = %q", loaded2.ChatTemplate())
	}
	if loaded2.Special().BOS != -1 {
		t.Fatalf("unexpected BOS without config: %+v", loaded2.Special())
	}
}

// TestLoadJSONBoundedSiblingFiles keeps the sibling tokenizer_config.json and
// chat_template.jinja reads bounded: a symlink to an endless device (or any
// non-regular / oversized file) must be refused without reading, instead of
// os.ReadFile blocking or allocating until the size check can run.
func TestLoadJSONBoundedSiblingFiles(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("no /dev/zero")
	}
	if _, err := os.Stat("/dev/zero"); err != nil {
		t.Skip("no /dev/zero")
	}
	dir := t.TempDir()
	raw := tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"}, nil,
		map[string]any{"type": "ByteLevel", "use_regex": false})
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"tokenizer_config.json", "chat_template.jinja"} {
		if err := os.Symlink("/dev/zero", filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	loaded, err := LoadJSON(dir)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.ChatTemplate() != "" || loaded.Special().BOS != -1 {
		t.Fatalf("endless sibling file was read: template=%q special=%+v", loaded.ChatTemplate(), loaded.Special())
	}
}

func TestDeclineUnknownPreTokenizer(t *testing.T) {
	blob := writeGGUF(
		kvString(keyModel, "gpt2"),
		kvString(keyPre, "mystery-family"),
		kvStringArray(keyTokens, []string{"h", "i"}),
		kvStringArray(keyMerges, []string{"h i"}),
	)
	tok, err := LoadGGUFBytes(blob)
	if err != nil {
		t.Fatalf("declined tokenizer should still load for decode: %v", err)
	}
	if !strings.Contains(tok.PreTokenizerDecline(), "mystery-family") {
		t.Fatalf("decline = %q", tok.PreTokenizerDecline())
	}
	if _, err := tok.Encode("hi", false); !errors.Is(err, ErrUnsupportedPreTokenizer) {
		t.Fatalf("Encode error = %v, want ErrUnsupportedPreTokenizer", err)
	}
	if _, err := tok.EncodeSegments([]Segment{{Text: "hi", Special: true}}, false); !errors.Is(err, ErrUnsupportedPreTokenizer) {
		t.Fatalf("EncodeSegments error = %v", err)
	}
	if got, err := tok.Decode([]int{0, 1}); err != nil || got != "hi" {
		t.Fatalf("Decode = %q, %v", got, err)
	}

	// An unrecognised tokenizer.json Split regex declines too.
	raw := tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"}, nil,
		map[string]any{"type": "Split", "pattern": map[string]any{"Regex": `(?i:abc)+`}, "behavior": "Isolated"})
	bad, err := LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	if bad.PreTokenizerDecline() == "" {
		t.Fatal("unknown Split regex was accepted without a decline")
	}
	if _, err := bad.Encode("hi", false); !errors.Is(err, ErrUnsupportedPreTokenizer) {
		t.Fatalf("Encode error = %v", err)
	}
	// decode still works
	if got, err := bad.Decode([]int{0}); err != nil || got != "\x00" {
		t.Fatalf("Decode = %q, %v", got, err)
	}

	// An unsupported pre-tokenizer node type (not Split/Digits/ByteLevel) is
	// declined rather than silently walked with no split.
	rawWS := tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"}, nil,
		map[string]any{"type": "Whitespace"})
	ws, err := LoadJSONBytes(rawWS)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(ws.PreTokenizerDecline(), "Whitespace") {
		t.Fatalf("Whitespace pre-tokenizer decline = %q", ws.PreTokenizerDecline())
	}
	if _, err := ws.Encode("hi", false); !errors.Is(err, ErrUnsupportedPreTokenizer) {
		t.Fatalf("Whitespace Encode error = %v", err)
	}
	rawPrefix := tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"}, nil,
		map[string]any{"type": "ByteLevel", "use_regex": true, "add_prefix_space": true})
	ap, err := LoadJSONBytes(rawPrefix)
	if err != nil {
		t.Fatal(err)
	}
	if ap.PreTokenizerDecline() == "" {
		t.Fatal("ByteLevel add_prefix_space=true was not declined")
	}
}

func TestTruncatedGGUFReturnsError(t *testing.T) {
	blob := writeGGUF(
		kvString(keyModel, "gpt2"),
		kvString(keyPre, "qwen2"),
		kvStringArray(keyTokens, []string{"a", "b"}),
		kvInt32Array(keyTokenType, []int32{1, 1}),
		kvStringArray(keyMerges, []string{"a b"}),
		kvUint(keyBOS, 0, 4),
		kvUint(keyEOS, 1, 4),
	)
	for cut := 4; cut < len(blob); cut++ {
		if _, err := LoadGGUFBytes(blob[:cut]); err == nil {
			t.Fatalf("truncated GGUF (%d/%d bytes) loaded without error", cut, len(blob))
		}
	}
}

func TestLoadRejectsMalformed(t *testing.T) {
	cases := []struct {
		name string
		blob []byte
	}{
		{"not gguf", []byte("not a gguf file")},
		{"unsupported model", writeGGUF(
			kvString(keyModel, "bert"),
			kvStringArray(keyTokens, []string{"a"}),
		)},
		{"missing tokens", writeGGUF(kvString(keyModel, "gpt2"))},
		{"bad merge", writeGGUF(
			kvString(keyModel, "gpt2"),
			kvString(keyPre, "qwen2"),
			kvStringArray(keyTokens, []string{"a", "b"}),
			kvStringArray(keyMerges, []string{"nospace"}),
		)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := LoadGGUFBytes(tc.blob); err == nil {
				t.Fatal("malformed GGUF accepted")
			}
		})
	}

	badJSON := []string{
		`{"model":{"type":"Unigram","vocab":{"a":0}}}`,
		`{"model":{"type":"BPE","vocab":{}}}`,
		`{"model":{"type":"BPE","vocab":{"a":0,"b":0}}}`,
		`{"model":{"type":"BPE","vocab":{"a":0},"merges":["nospace"]}}`,
		`{"model":{"type":"BPE","vocab":{"a":0}},"added_tokens":[{"id":1,"content":"x","single_word":true}]}`,
		`{"model":{"type":"BPE","vocab":{"a":0}},"added_tokens":[{"id":1,"content":"x","normalized":true,"lstrip":true}]}`,
	}
	for _, raw := range badJSON {
		if _, err := LoadJSONBytes([]byte(raw)); err == nil {
			t.Errorf("malformed tokenizer.json accepted: %s", raw)
		}
	}
}

func TestSupportedPreTokenizers(t *testing.T) {
	names := SupportedPreTokenizers()
	for _, want := range []string{"qwen2", "qwen35", "llama-bpe", "smollm", "gpt2", "inkling2"} {
		if !slices.Contains(names, want) {
			t.Errorf("SupportedPreTokenizers missing %q: %v", want, names)
		}
	}
}

// byteLevelGGUF builds a gpt2-model GGUF from the 256 single-byte runes plus
// any extra vocab pieces and merges, using the named tokenizer.ggml.pre.
func byteLevelGGUF(t *testing.T, pre string, extra []string, merges []string) *Tokenizer {
	t.Helper()
	enc, _ := buildByteLevelTables()
	tokens := make([]string, 256)
	for b := range 256 {
		tokens[b] = string(enc[b])
	}
	tokens = append(tokens, extra...)
	blob := writeGGUF(
		kvString(keyModel, "gpt2"),
		kvString(keyPre, pre),
		kvStringArray(keyTokens, tokens),
		kvStringArray(keyMerges, merges),
	)
	tok, err := LoadGGUFBytes(blob)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestPreTokenizerRegistryShapes(t *testing.T) {
	enc, _ := buildByteLevelTables()
	piece := func(b byte) string { return string(enc[b]) }

	// smollm: GPT-2 original alternation, individual digit splitting, no NFC.
	smol := byteLevelGGUF(t, "smollm", []string{"'S", "12"}, []string{piece('\'') + " " + piece('S'), piece('1') + " " + piece('2')})
	// gpt2: GPT-2 original without digit splitting, no NFC.
	gpt2 := byteLevelGGUF(t, "gpt2", []string{"'S", "12"}, []string{piece('\'') + " " + piece('S'), piece('1') + " " + piece('2')})
	// qwen2: cl100k with 1-digit cap, case-insensitive contractions, NFC.
	qwen := byteLevelGGUF(t, "qwen2", []string{"'S", "12"}, []string{piece('\'') + " " + piece('S'), piece('1') + " " + piece('2')})
	// qwen35: cl100k variant whose letter runs include combining marks.
	qwen35 := byteLevelGGUF(t, "qwen35", []string{"'S", "12"}, []string{piece('\'') + " " + piece('S'), piece('1') + " " + piece('2')})

	for _, tc := range []struct {
		name string
		tok  *Tokenizer
	}{
		{"smollm", smol}, {"gpt2", gpt2}, {"qwen2", qwen}, {"qwen35", qwen35},
	} {
		if tc.tok.PreTokenizerName() == "" || tc.tok.PreTokenizerDecline() != "" {
			t.Fatalf("%s: name=%q decline=%q", tc.name, tc.tok.PreTokenizerName(), tc.tok.PreTokenizerDecline())
		}
	}

	// Case-insensitive contraction in cl100k: "'S" is one pretoken and merges
	// to token 256. GPT-2's original regex is case-sensitive, so "'" and "S"
	// stay separate pretokens in smollm and gpt2.
	if ids, err := qwen.Encode("'S", false); err != nil || !slices.Equal(ids, []int{256}) {
		t.Fatalf("qwen2 Encode('S) = %v, %v; want [256]", ids, err)
	}
	for _, tc := range []struct {
		name string
		tok  *Tokenizer
	}{{"smollm", smol}, {"gpt2", gpt2}} {
		ids, err := tc.tok.Encode("'S", false)
		if err != nil || slices.Equal(ids, []int{256}) {
			t.Fatalf("%s Encode('S) = %v, %v; should not merge case-sensitively", tc.name, ids, err)
		}
	}

	// Individual digits in smollm keep "12" as two pretokens; gpt2 merges the
	// whole digit run to token 257; qwen2 caps digits at one.
	if ids, _ := smol.Encode("12", false); len(ids) != 2 {
		t.Fatalf("smollm Encode(12) = %v, want two single-digit tokens", ids)
	}
	if ids, _ := gpt2.Encode("12", false); !slices.Equal(ids, []int{257}) {
		t.Fatalf("gpt2 Encode(12) = %v, want [257]", ids)
	}
	if ids, _ := qwen.Encode("12", false); len(ids) != 2 {
		t.Fatalf("qwen2 Encode(12) = %v, want two single-digit tokens", ids)
	}

	// NFC applies only where the registry says so.
	composed, decomposed := "é", "é"
	q1, _ := qwen.Encode(composed, false)
	q2, _ := qwen.Encode(decomposed, false)
	if !slices.Equal(q1, q2) {
		t.Fatalf("qwen2 NFC: %v != %v", q1, q2)
	}
	g1, _ := gpt2.Encode(composed, false)
	g2, _ := gpt2.Encode(decomposed, false)
	if slices.Equal(g1, g2) {
		t.Fatalf("gpt2 without NFC treated %q and %q as identical", composed, decomposed)
	}
}

// TestQwen35MarkAwarePreTokenizer pins the Qwen3.5 Split variant: combining
// marks stay inside letter runs, while the plain cl100k shape treats them as
// punctuation. HF tokenizes Devanagari किं as one pretoken; the qwen2 walker
// splits it before the marks.
func TestQwen35MarkAwarePreTokenizer(t *testing.T) {
	const devanagari = "किं"
	if got := splitQwen35(devanagari, 1); !slices.Equal(got, []string{devanagari}) {
		t.Fatalf("splitQwen35(%q) = %q, want one pretoken", devanagari, got)
	}
	if got := splitQwen35("123", 3); !slices.Equal(got, []string{"123"}) {
		t.Fatalf("splitQwen35(123, 3) = %q, want one 3-digit pretoken", got)
	}
	if got := splitCl100k(devanagari, 1); slices.Equal(got, []string{devanagari}) {
		t.Fatalf("splitCl100k(%q) = %q; expected marks to split under the cl100k shape", devanagari, got)
	}
	// Also check lowercase marks after a letter and a precomposed letter plus
	// leftover non-composing marks.
	const marks = "x⃝ ẹ́ ä́"
	if got := splitQwen35(marks, 1); !slices.Equal(got, []string{"x⃝", " ẹ́", " ä́"}) {
		t.Fatalf("splitQwen35(%q) = %q", marks, got)
	}

	// The tokenizer.json classifier selects the qwen35 shape by regex, not by
	// model name, and routes to the mark-aware walker.
	regex := `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	raw := tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"},
		map[string]any{"type": "NFC"},
		map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{"Regex": regex}, "behavior": "Isolated"},
			map[string]any{"type": "ByteLevel", "use_regex": false},
		}})
	tok, err := LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	if tok.PreTokenizerDecline() != "" {
		t.Fatalf("qwen35 tokenizer.json declined: %s", tok.PreTokenizerDecline())
	}
	if tok.PreTokenizerName() != "qwen35" {
		t.Fatalf("PreTokenizerName = %q, want qwen35", tok.PreTokenizerName())
	}
	if got := tok.splitPre(devanagari); !slices.Equal(got, []string{devanagari}) {
		t.Fatalf("tokenizer splitPre(%q) = %q", devanagari, got)
	}

	// A plain cl100k 1-digit regex still classifies as qwen2, not qwen35.
	plain := tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"}, map[string]any{"type": "NFC"},
		map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{
				"Regex": `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
			}, "behavior": "Isolated"},
			map[string]any{"type": "ByteLevel", "use_regex": false},
		}})
	qwen2, err := LoadJSONBytes(plain)
	if err != nil {
		t.Fatal(err)
	}
	if qwen2.PreTokenizerName() != "qwen2" || qwen2.PreTokenizerDecline() != "" {
		t.Fatalf("plain cl100k classified as name=%q decline=%q", qwen2.PreTokenizerName(), qwen2.PreTokenizerDecline())
	}

	// A mark-aware alternation with a different digit cap is not the Qwen3.5
	// shape and must decline rather than silently using the wrong granularity.
	otherCap := tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"},
		map[string]any{"type": "NFC"},
		map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{
				"Regex": `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
			}, "behavior": "Isolated"},
			map[string]any{"type": "ByteLevel", "use_regex": false},
		}})
	bad, err := LoadJSONBytes(otherCap)
	if err != nil {
		t.Fatal(err)
	}
	if bad.PreTokenizerDecline() == "" {
		t.Fatalf("mark-aware regex with a 3-digit cap was accepted as %q", bad.PreTokenizerName())
	}
}
