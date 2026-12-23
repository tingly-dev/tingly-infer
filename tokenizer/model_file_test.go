package tokenizer

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// --- synthetic SentencePiece ModelProto -------------------------------------

func pbVarint(v uint64) []byte {
	var b []byte
	for v >= 0x80 {
		b = append(b, byte(v)|0x80)
		v >>= 7
	}
	return append(b, byte(v))
}

func pbBytesField(field int, data []byte) []byte {
	out := pbVarint(uint64(field<<3 | 2))
	out = append(out, pbVarint(uint64(len(data)))...)
	return append(out, data...)
}

func pbVarintField(field int, v uint64) []byte {
	return append(pbVarint(uint64(field<<3)), pbVarint(v)...)
}

func pbFloatField(field int, f float32) []byte {
	out := pbVarint(uint64(field<<3 | 5))
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], math.Float32bits(f))
	return append(out, b[:]...)
}

func buildSPMPiece(p spmPiece) []byte {
	var b []byte
	b = append(b, pbBytesField(1, []byte(p.piece))...)
	b = append(b, pbFloatField(2, p.score)...)
	return append(b, pbVarintField(3, uint64(p.typ))...)
}

func buildSPMModel(pieces []spmPiece, modelType int, normName string, addDummy, removeExtra, escape bool) []byte {
	var b []byte
	for _, p := range pieces {
		b = append(b, pbBytesField(1, buildSPMPiece(p))...)
	}
	b = append(b, pbBytesField(2, pbVarintField(3, uint64(modelType)))...)
	var norm []byte
	norm = append(norm, pbBytesField(1, []byte(normName))...)
	norm = append(norm, pbVarintField(3, boolVarint(addDummy))...)
	norm = append(norm, pbVarintField(4, boolVarint(removeExtra))...)
	norm = append(norm, pbVarintField(5, boolVarint(escape))...)
	return append(b, pbBytesField(3, norm)...)
}

func boolVarint(on bool) uint64 {
	if on {
		return 1
	}
	return 0
}

func spmTestPieces() []spmPiece {
	pieces := []spmPiece{
		{piece: "<unk>", typ: spmPieceUnknown},
		{piece: "<s>", typ: spmPieceControl},
		{piece: "</s>", typ: spmPieceControl},
		{piece: "▁", score: 0, typ: spmPieceNormal},
		{piece: "h", score: -1, typ: spmPieceNormal},
		{piece: "i", score: -2, typ: spmPieceNormal},
		{piece: "▁h", score: 3, typ: spmPieceNormal},
		{piece: "▁hi", score: 4, typ: spmPieceNormal},
	}
	for b := range 256 {
		pieces = append(pieces, spmPiece{piece: fmt.Sprintf("<0x%02X>", b), typ: spmPieceByte})
	}
	return pieces
}

func mustLoadSPM(t *testing.T, raw []byte) *Tokenizer {
	t.Helper()
	spec, err := parseSPM(raw)
	if err != nil {
		t.Fatalf("parseSPM: %v", err)
	}
	tok, err := fromSPM(spec, "")
	if err != nil {
		t.Fatalf("fromSPM: %v", err)
	}
	return tok
}

func TestSentencePieceModelLoader(t *testing.T) {
	tok := mustLoadSPM(t, buildSPMModel(spmTestPieces(), spmModelBPE, "identity", true, false, true))
	if tok.PreTokenizerDecline() != "" {
		t.Fatalf("decline: %s", tok.PreTokenizerDecline())
	}
	if tok.PreTokenizerName() != "sentencepiece" || tok.Special().BOS != 1 || tok.Special().EOS != 2 || tok.Special().Unk != 0 {
		t.Fatalf("name=%q special=%+v", tok.PreTokenizerName(), tok.Special())
	}
	ids, err := tok.Encode("hi", false)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{7}; !slices.Equal(ids, want) { // ▁hi
		t.Fatalf("Encode(hi) = %v, want %v", ids, want)
	}
	if got, _ := tok.Decode(ids); got != "hi" {
		t.Fatalf("Decode = %q, want hi", got)
	}
	// A tab has a byte piece and round-trips through byte fallback.
	tab, err := tok.Encode("\t", false)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := tok.Decode(tab); got != "\t" {
		t.Fatalf("Decode(tab) = %q", got)
	}
}

func TestSentencePiecePieceLimit(t *testing.T) {
	// Empty field-1 messages are two bytes each; parsing must stop at the
	// token-id bound instead of growing the piece slice without limit.
	raw := bytes.Repeat([]byte{0x0A, 0x00}, maxTokenID+2)
	if _, err := parseSPM(raw); err == nil || !strings.Contains(err.Error(), "too many pieces") {
		t.Fatalf("error = %v, want the piece limit", err)
	}
}

func TestSentencePieceUserDefinedGreedy(t *testing.T) {
	// InternLM3 marks every non-special piece USER_DEFINED; SentencePiece then
	// uses a greedy longest match instead of BPE merges.
	pieces := []spmPiece{
		{piece: "<unk>", typ: spmPieceUnknown},
		{piece: "<s>", typ: spmPieceControl},
		{piece: "</s>", typ: spmPieceControl},
		{piece: "▁", typ: spmPieceUserDefined},
		{piece: "ab", typ: spmPieceUserDefined},
		{piece: "cd", typ: spmPieceUserDefined},
		{piece: "abcd", typ: spmPieceUserDefined},
	}
	for b := range 256 {
		pieces = append(pieces, spmPiece{piece: fmt.Sprintf("<0x%02X>", b), typ: spmPieceByte})
	}
	tok := mustLoadSPM(t, buildSPMModel(pieces, spmModelBPE, "identity", false, false, true))
	if !tok.spmGreedy {
		t.Fatal("expected greedy USER_DEFINED encoding")
	}
	ids, err := tok.Encode("abcd", false)
	if err != nil {
		t.Fatal(err)
	}
	// The longest piece wins, not the BPE merge of ab+cd.
	if want := []int{6}; !slices.Equal(ids, want) {
		t.Fatalf("Encode(abcd) = %v, want %v", ids, want)
	}
	if got, _ := tok.Decode(ids); got != "abcd" {
		t.Fatalf("Decode = %q", got)
	}
}

func TestSentencePieceModelDeclines(t *testing.T) {
	cases := []struct {
		name string
		raw  []byte
		want string
	}{
		{"unigram", buildSPMModel(spmTestPieces(), spmModelUnigram, "identity", false, false, true), "model type"},
		{"nfkc", buildSPMModel(spmTestPieces(), spmModelBPE, "nmt_nfkc", false, false, true), "normalizer"},
		{"remove extra whitespace", buildSPMModel(spmTestPieces(), spmModelBPE, "identity", false, true, true), "remove_extra_whitespaces"},
		{"no escape", buildSPMModel(spmTestPieces(), spmModelBPE, "identity", false, false, false), "escape_whitespaces"},
		{"malformed", []byte{0x0A, 0x80}, "truncated"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			spec, err := parseSPM(tc.raw)
			if err == nil {
				_, err = fromSPM(spec, "")
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestSentencePieceMergeSkipsControlPieces(t *testing.T) {
	// A control piece with a high score must not be reachable by merging a
	// content segment's characters: content text can spell "<s>", but emitting
	// the control id there would bypass the Segment/Special safety split.
	pieces := []spmPiece{
		{piece: "<unk>", typ: spmPieceUnknown},
		{piece: "<s>", score: 10, typ: spmPieceControl},
		{piece: "<", score: 1, typ: spmPieceNormal},
		{piece: "s", score: 1, typ: spmPieceNormal},
		{piece: ">", score: 1, typ: spmPieceNormal},
		{piece: "s>", score: 2, typ: spmPieceNormal},
		{piece: "a", score: 1, typ: spmPieceNormal},
		{piece: "b", score: 1, typ: spmPieceNormal},
	}
	for b := range 256 {
		pieces = append(pieces, spmPiece{piece: fmt.Sprintf("<0x%02X>", b), typ: spmPieceByte})
	}
	tok := mustLoadSPM(t, buildSPMModel(pieces, spmModelBPE, "identity", false, false, true))
	ids, err := tok.EncodeSegments([]Segment{{Text: "a<s>b"}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(ids, 1) {
		t.Fatalf("content segment merged into the <s> control token: %v", ids)
	}
	if got, err := tok.Decode(ids); err != nil || got != "a<s>b" {
		t.Fatalf("Decode = %q, %v; want a<s>b", got, err)
	}
	// A special segment still matches the literal marker.
	ids, err = tok.Encode("<s>", false)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{1}; !slices.Equal(ids, want) {
		t.Fatalf("Encode(<s>) = %v, want %v", ids, want)
	}
}

func TestSentencePieceSingleRuneControlPiece(t *testing.T) {
	// A one-rune control piece must not be picked up by the initial-symbol
	// lookup either, or content text could emit a marker id without a merge.
	pieces := []spmPiece{
		{piece: "<unk>", typ: spmPieceUnknown},
		{piece: "a", score: 10, typ: spmPieceControl},
	}
	for b := range 256 {
		pieces = append(pieces, spmPiece{piece: fmt.Sprintf("<0x%02X>", b), typ: spmPieceByte})
	}
	tok := mustLoadSPM(t, buildSPMModel(pieces, spmModelBPE, "identity", false, false, true))
	ids, err := tok.EncodeSegments([]Segment{{Text: "a"}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(ids, 1) {
		t.Fatalf("content rune emitted the control token: %v", ids)
	}
	if got, err := tok.Decode(ids); err != nil || got != "a" {
		t.Fatalf("ids=%v Decode = %q, %v; want a", ids, got, err)
	}
}

// --- synthetic tiktoken rank file -------------------------------------------

func tiktokenTestFile(t *testing.T, extra map[string]int) []byte {
	t.Helper()
	var b strings.Builder
	write := func(raw []byte, rank int) {
		fmt.Fprintf(&b, "%s %d\n", base64.StdEncoding.EncodeToString(raw), rank)
	}
	for i := range 256 {
		write([]byte{byte(i)}, i)
	}
	for text, rank := range extra {
		write([]byte(text), rank)
	}
	return []byte(b.String())
}

func TestLoadModelLeadingNewlineTiktoken(t *testing.T) {
	// A tiktoken rank file preceded by a blank line starts with 0x0A, the
	// SentencePiece first-field tag. Detection must fall back to the tiktoken
	// parser instead of failing, and the reverse fallback keeps a misdetected
	// protobuf loadable too.
	dir := t.TempDir()
	ranks := append([]byte("\n"), tiktokenTestFile(t, map[string]int{"ab": 256})...)
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.model"), ranks, 0o644); err != nil {
		t.Fatal(err)
	}
	tok, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if tok.PreTokenizerName() != "tiktoken" {
		t.Fatalf("pre-tokenizer = %q, want tiktoken", tok.PreTokenizerName())
	}
	ids, err := tok.Encode("ab", false)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{256}; !slices.Equal(ids, want) {
		t.Fatalf("Encode(ab) = %v, want %v", ids, want)
	}
}

func TestTiktokenLoader(t *testing.T) {
	dir := t.TempDir()
	ranks := tiktokenTestFile(t, map[string]int{"ab": 256, " a": 257})
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.model"), ranks, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := map[string]any{
		"eos_token": "<|x|>",
		"added_tokens_decoder": map[string]any{
			"300": map[string]any{"content": "<|x|>", "special": true},
		},
	}
	rawCfg, _ := json.Marshal(cfg)
	if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), rawCfg, 0o644); err != nil {
		t.Fatal(err)
	}
	tok, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if tok.PreTokenizerName() != "tiktoken" || tok.PreTokenizerDecline() != "" {
		t.Fatalf("name=%q decline=%q", tok.PreTokenizerName(), tok.PreTokenizerDecline())
	}
	for text, want := range map[string]int{"ab": 256, " a": 257} {
		ids, err := tok.Encode(text, false)
		if err != nil {
			t.Fatalf("Encode(%q): %v", text, err)
		}
		if !slices.Equal(ids, []int{want}) {
			t.Fatalf("Encode(%q) = %v, want [%d]", text, ids, want)
		}
	}
	if got, _ := tok.Decode([]int{256}); got != "ab" {
		t.Fatalf("Decode(256) = %q", got)
	}
	ids, err := tok.Encode("<|x|>", false)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{300}; !slices.Equal(ids, want) {
		t.Fatalf("Encode(special) = %v, want %v", ids, want)
	}
	if got, _ := tok.Decode(ids); got != "<|x|>" {
		t.Fatalf("Decode(special) = %q", got)
	}
	if tok.Special().EOS != 300 {
		t.Fatalf("EOS = %d, want 300", tok.Special().EOS)
	}
}

// TestTiktokenHostileWhitespace keeps the rank-file scanner from splitting the
// whole file into strings before validating each line: a newline-only or
// whitespace-flooded file must fail without proportional slice allocation.
func TestTiktokenHostileWhitespace(t *testing.T) {
	if _, err := parseTiktoken(bytes.Repeat([]byte("\n"), 1<<20), ""); err == nil {
		t.Fatal("newline-only rank file was accepted")
	}
	line := []byte("AAAA 1 " + strings.Repeat("x", 1<<20))
	if _, err := parseTiktoken(line, ""); err == nil {
		t.Fatal("three-field rank line was accepted")
	}
	// Normal lines around blank ones still parse.
	good := []byte("\n" + base64.StdEncoding.EncodeToString([]byte("ab")) + " 256\n\n")
	tok, err := parseTiktoken(good, "")
	if err != nil {
		t.Fatal(err)
	}
	if ids, err := tok.Encode("ab", false); err != nil || !slices.Equal(ids, []int{256}) {
		t.Fatalf("Encode(ab) = %v, %v", ids, err)
	}
}
