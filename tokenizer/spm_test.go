package tokenizer

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
)

func loadSPM(t *testing.T) (*Tokenizer, []string) {
	t.Helper()
	tokens := []string{"<unk>", "<s>", "</s>", "▁", "h", "i", "▁h", "▁hi"}
	for b := range 256 {
		tokens = append(tokens, fmt.Sprintf("<0x%02X>", b))
	}
	types := make([]int32, len(tokens))
	for i := range types {
		types[i] = ggufTokNormal
	}
	types[0] = ggufTokUnknown
	types[1], types[2] = ggufTokControl, ggufTokControl
	for i := 8; i < len(tokens); i++ {
		types[i] = ggufTokByte
	}
	blob := writeGGUF(
		kvString(keyModel, "llama"),
		kvStringArray(keyTokens, tokens),
		kvInt32Array(keyTokenType, types),
		kvStringArray(keyMerges, []string{"▁ h", "▁h i"}),
		kvUint(keyUnk, 0, 4),
		kvUint(keyBOS, 1, 4),
		kvUint(keyEOS, 2, 4),
		kvBool(keyAddPrefixSpace, true),
	)
	tok, err := LoadGGUFBytes(blob)
	if err != nil {
		t.Fatal(err)
	}
	return tok, tokens
}

func TestSentencePieceByteFallback(t *testing.T) {
	tok, tokens := loadSPM(t)
	if tok.PreTokenizerDecline() != "" {
		t.Fatalf("SPM declined: %s", tok.PreTokenizerDecline())
	}
	sp := tok.Special()
	if sp.BOS != 1 || sp.EOS != 2 || sp.Unk != 0 {
		t.Fatalf("special = %+v", sp)
	}
	ids, err := tok.Encode("hi", false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, []int{7}) {
		t.Fatalf("Encode(hi) = %v, want [7]", ids)
	}
	if got, _ := tok.Decode(ids); got != "hi" {
		t.Fatalf("Decode(hi) = %q", got)
	}
	if got, _ := tok.DecodePiece(7); got != " hi" {
		t.Fatalf("DecodePiece(▁hi) = %q, want %q", got, " hi")
	}
	if got, _ := tok.DecodeContinuation(ids); got != " hi" {
		t.Fatalf("DecodeContinuation = %q", got)
	}

	// Out-of-vocabulary rune becomes byte-fallback tokens and decodes back.
	ids, err = tok.Encode("héllo", false)
	if err != nil {
		t.Fatal(err)
	}
	// "▁h" merges first; the non-ASCII rune is two byte tokens.
	bC3 := slices.Index(tokens, "<0xC3>")
	bA9 := slices.Index(tokens, "<0xA9>")
	if !slices.Contains(ids, bC3) || !slices.Contains(ids, bA9) {
		t.Fatalf("byte fallback ids = %v", ids)
	}
	if got, _ := tok.Decode(ids); got != "héllo" {
		t.Fatalf("Decode(héllo) = %q", got)
	}
	if got := tok.TokenText(bC3); !slices.Equal(got, []byte{0xC3}) {
		t.Fatalf("TokenText(byte) = %v", got)
	}
	if got, _ := tok.DecodePiece(bC3); got != string([]byte{0xC3}) {
		t.Fatalf("DecodePiece(byte) = %q", got)
	}

	// BOS comes from GGUF metadata.
	withBOS, err := tok.Encode("hi", true)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(withBOS, []int{1, 7}) {
		t.Fatalf("Encode(hi, addBOS) = %v", withBOS)
	}

	// A special token in content stays literal; in a Special segment it is a
	// control id.
	content, err := tok.EncodeSegments([]Segment{{Text: "<s>"}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(content, 1) {
		t.Fatalf("content segment forged <s>: %v", content)
	}
	if got, _ := tok.Decode(content); got != "<s>" {
		t.Fatalf("content <s> decoded = %q", got)
	}
	special, err := tok.EncodeSegments([]Segment{{Text: "<s>", Special: true}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(special, []int{1}) {
		t.Fatalf("special <s> = %v", special)
	}

	// Stream applies the leading-space strip once and completes split UTF-8.
	stream := tok.NewStream()
	piece, err := stream.Write(7)
	if err != nil {
		t.Fatal(err)
	}
	if piece != "hi" {
		t.Fatalf("stream first piece = %q, want hi", piece)
	}
	stream2 := tok.NewStream()
	var out strings.Builder
	for _, id := range ids {
		p, err := stream2.Write(id)
		if err != nil {
			t.Fatal(err)
		}
		out.WriteString(p)
	}
	out.WriteString(stream2.Flush())
	if out.String() != "héllo" {
		t.Fatalf("stream(héllo) = %q", out.String())
	}
}

func TestSentencePieceScoreRank(t *testing.T) {
	tokens := []string{"<unk>", "<s>", "</s>", "▁", "h", "i", "▁h", "▁hi"}
	scores := []float32{0, 0, 0, 0, 0, 0, 1, 5}
	blob := writeGGUF(
		kvString(keyModel, "llama"),
		kvStringArray(keyTokens, tokens),
		kvFloat32Array(keyScores, scores),
		kvUint(keyUnk, 0, 4),
		kvUint(keyBOS, 1, 4),
		kvUint(keyEOS, 2, 4),
	)
	tok, err := LoadGGUFBytes(blob)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("hi", false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, []int{7}) {
		t.Fatalf("score-ranked Encode(hi) = %v, want [7]", ids)
	}
	if got, _ := tok.Decode(ids); got != "hi" {
		t.Fatalf("Decode = %q", got)
	}
}

func TestSentencePieceScoreRankSkipsControlPieces(t *testing.T) {
	// Score-ranked GGUF merging must not land on a control token: a content
	// segment that spells the marker still has to come out as text pieces.
	tokens := []string{"<unk>", "<s>", "<", "s", ">", "s>", "a", "b"}
	types := []int32{
		ggufTokUnknown, ggufTokControl, ggufTokNormal, ggufTokNormal,
		ggufTokNormal, ggufTokNormal, ggufTokNormal, ggufTokNormal,
	}
	scores := []float32{0, 10, 1, 1, 1, 2, 1, 1}
	blob := writeGGUF(
		kvString(keyModel, "llama"),
		kvStringArray(keyTokens, tokens),
		kvInt32Array(keyTokenType, types),
		kvFloat32Array(keyScores, scores),
		kvUint(keyUnk, 0, 4),
		kvUint(keyBOS, 1, 4),
		kvUint(keyEOS, 1, 4),
		kvBool(keyAddPrefixSpace, false),
	)
	tok, err := LoadGGUFBytes(blob)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.EncodeSegments([]Segment{{Text: "a<s>b"}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(ids, 1) {
		t.Fatalf("content segment merged into the <s> control token: %v", ids)
	}
	if got, err := tok.Decode(ids); err != nil || got != "a<s>b" {
		t.Fatalf("ids=%v Decode = %q, %v; want a<s>b", ids, got, err)
	}
}

func TestDecodeOnlyTokenizerRefusesEncode(t *testing.T) {
	blob := writeGGUF(
		kvString(keyModel, "llama"),
		kvStringArray(keyTokens, []string{"<unk>", "<s>", "</s>", "▁", "hi"}),
		kvUint(keyUnk, 0, 4),
	)
	tok, err := LoadGGUFBytes(blob)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tok.Encode("hi", false); err == nil {
		t.Fatal("decode-only tokenizer encoded without merge ranks or scores")
	}
	if got, err := tok.Decode([]int{4}); err != nil || got != "hi" {
		t.Fatalf("Decode = %q, %v", got, err)
	}
}

func spmJSONDoc(normalizer any, preTokenizer any) []byte {
	tokens := []string{"<unk>", "<s>", "</s>", "▁", "h", "i", "▁h", "▁hi"}
	for b := range 256 {
		tokens = append(tokens, fmt.Sprintf("<0x%02X>", b))
	}
	vocab := make(map[string]int, len(tokens))
	for i, tok := range tokens {
		vocab[tok] = i
	}
	doc := map[string]any{
		"model": map[string]any{
			"type": "BPE", "vocab": vocab, "unk_token": "<unk>", "byte_fallback": true,
			"merges": [][]string{{"▁", "h"}, {"▁h", "i"}},
		},
		"decoder":       map[string]any{"type": "Sequence", "decoders": []any{map[string]any{"type": "ByteFallback"}}},
		"normalizer":    normalizer,
		"pre_tokenizer": preTokenizer,
	}
	raw, err := jsonMarshal(doc)
	if err != nil {
		panic(err)
	}
	return raw
}

func TestSPMJSONNormalizerAndDecline(t *testing.T) {
	// Llama-2/Mistral-style Sequence [Prepend ▁, Replace " " -> "▁"].
	normalizer := map[string]any{"type": "Sequence", "normalizers": []any{
		map[string]any{"type": "Prepend", "prepend": "▁"},
		map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"},
	}}
	tok, err := LoadJSONBytes(spmJSONDoc(normalizer, nil))
	if err != nil {
		t.Fatal(err)
	}
	if tok.PreTokenizerDecline() != "" {
		t.Fatalf("spm JSON declined: %s", tok.PreTokenizerDecline())
	}
	ids, err := tok.Encode("hi", false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, []int{7}) {
		t.Fatalf("Encode(hi) = %v, want [7]", ids)
	}
	if got, _ := tok.Decode(ids); got != "hi" {
		t.Fatalf("Decode = %q", got)
	}

	// A declared NFC normalizer is applied to SPM gaps.
	nfc, err := LoadJSONBytes(spmJSONDoc(map[string]any{"type": "NFC"}, map[string]any{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "never", "split": false}))
	if err != nil {
		t.Fatal(err)
	}
	if nfc.PreTokenizerDecline() != "" {
		t.Fatalf("NFC SPM declined: %s", nfc.PreTokenizerDecline())
	}
	ids, err = nfc.Encode("e\u0301", false)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := nfc.Decode(ids); got != "é" {
		t.Fatalf("NFC SPM decode = %q, want é", got)
	}

	// An unsupported Metaspace shape still loads for decode but declines encode.
	bad, err := LoadJSONBytes(spmJSONDoc(nil, map[string]any{"type": "Metaspace", "replacement": "_"}))
	if err != nil {
		t.Fatalf("unsupported Metaspace should still load for decode: %v", err)
	}
	if bad.PreTokenizerDecline() == "" {
		t.Fatal("unsupported Metaspace was not declined")
	}
	if _, err := bad.Encode("hi", false); err == nil {
		t.Fatal("declined Metaspace encoded")
	}
	if got, err := bad.Decode([]int{7}); err != nil || got != " hi" {
		t.Fatalf("declined Metaspace Decode = %q, %v", got, err)
	}
}

func TestSPMGemmaSplitPreTokenizer(t *testing.T) {
	// Gemma-2/3 tokenizer.json: Replace " " -> ▁ normalizer plus Split on a
	// literal space with MergedWithPrevious (a no-op after normalization).
	normalizer := map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"}
	gemma := map[string]any{"type": "Split", "pattern": map[string]any{"String": " "}, "behavior": "MergedWithPrevious", "invert": false}
	tok, err := LoadJSONBytes(spmJSONDoc(normalizer, gemma))
	if err != nil {
		t.Fatal(err)
	}
	if tok.PreTokenizerDecline() != "" {
		t.Fatalf("Gemma SPM Split declined: %s", tok.PreTokenizerDecline())
	}
	// " hi" becomes "▁hi" and merges to the single ▁hi token (id 7).
	ids, err := tok.Encode(" hi", false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, []int{7}) {
		t.Fatalf("Encode(' hi') = %v, want [7]", ids)
	}
	if got, _ := tok.Decode(ids); got != " hi" {
		t.Fatalf("Decode = %q, want %q", got, " hi")
	}

	// The Split is only a no-op when the normalizer maps space to ▁. Without
	// that normalizer it must decline instead of ignoring the split.
	for _, norm := range []any{nil, map[string]any{"type": "NFC"}} {
		bad, err := LoadJSONBytes(spmJSONDoc(norm, gemma))
		if err != nil {
			t.Fatalf("Gemma Split with normalizer %v should still load for decode: %v", norm, err)
		}
		if bad.PreTokenizerDecline() == "" {
			t.Errorf("Gemma Split with normalizer %v was not declined", norm)
		}
		if _, err := bad.Encode(" hi", false); !errors.Is(err, ErrUnsupportedPreTokenizer) {
			t.Errorf("Gemma Split with normalizer %v Encode error = %v, want ErrUnsupportedPreTokenizer", norm, err)
		}
	}

	// Other SPM Split shapes and unknown nodes load for decode but decline
	// encode instead of guessing pretoken boundaries.
	unsupported := []any{
		map[string]any{"type": "Split", "pattern": map[string]any{"String": " "}, "behavior": "Isolated"},
		map[string]any{"type": "Split", "pattern": map[string]any{"String": "_"}, "behavior": "MergedWithPrevious"},
		map[string]any{"type": "Whitespace"},
		map[string]any{"type": "Sequence", "pretokenizers": []any{map[string]any{"type": "Whitespace"}}},
	}
	for _, pre := range unsupported {
		bad, err := LoadJSONBytes(spmJSONDoc(normalizer, pre))
		if err != nil {
			t.Fatalf("unsupported SPM pre-tokenizer %v should still load for decode: %v", pre, err)
		}
		if bad.PreTokenizerDecline() == "" {
			t.Errorf("unsupported SPM pre-tokenizer %v was not declined", pre)
		}
		if _, err := bad.Encode(" hi", false); !errors.Is(err, ErrUnsupportedPreTokenizer) {
			t.Errorf("unsupported SPM pre-tokenizer %v Encode error = %v, want ErrUnsupportedPreTokenizer", pre, err)
		}
	}
}
