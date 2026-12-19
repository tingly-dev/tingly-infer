package tokenizer

import (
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
