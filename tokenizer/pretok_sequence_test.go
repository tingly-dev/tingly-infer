package tokenizer

import (
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"testing"
)

const cl100kRe = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

func fmtHexByte(b int) string { return fmt.Sprintf("<0x%02X>", b) }

func mustRegexp(t *testing.T, pattern string) *regexp.Regexp {
	t.Helper()
	re, err := compileHFRegex(pattern)
	if err != nil {
		t.Fatalf("compile %q: %v", pattern, err)
	}
	return re
}

func TestSequencePipelineDetection(t *testing.T) {
	// The stage lists below mirror the tokenizer.json trees the detector keys
	// on; a recognized pipeline returns its name, an unknown variant does not.
	deepseek := []preStage{
		{kind: "Split", regex: "[\r\n]", behavior: "Isolated"},
		{kind: "Split", regex: `\s?[A-Za-z]+`, behavior: "Isolated"},
		{kind: "Split", regex: `\s?[!-/:-~！-／：-～‘-‟　-。]+`, behavior: "Isolated"},
		{kind: "Split", regex: `\s+$`, behavior: "Isolated"},
		{kind: "Split", regex: `[一-龥ࠀ-一가-퟿]+`, behavior: "Isolated"},
		{kind: "Digits", individual: true},
		{kind: "ByteLevel"},
	}
	shape, name, splits, ok := detectSequencePipeline(deepseek)
	if !ok || shape != shapeDeepSeek || name != "deepseek" || len(splits) != 5 {
		t.Fatalf("deepseek detect = %v %v %q %d", ok, shape, name, len(splits))
	}

	deepseek3 := []preStage{
		{kind: "Split", regex: `\p{N}{1,3}`, behavior: "Isolated"},
		{kind: "Split", regex: `[一-龥぀-ゟ゠-ヿ]+`, behavior: "Isolated"},
		{kind: "Split", regex: deepseek3MainRegex, behavior: "Isolated"},
		{kind: "ByteLevel"},
	}
	shape, name, splits, ok = detectSequencePipeline(deepseek3)
	if !ok || shape != shapeDeepSeek3 || name != "deepseek3" || len(splits) != 2 {
		t.Fatalf("deepseek3 detect = %v %v %q %d", ok, shape, name, len(splits))
	}

	falcon := []preStage{
		{kind: "Punctuation", behavior: "Contiguous"},
		{kind: "ByteLevel", useRegex: true},
		{kind: "Digits"},
		{kind: "Split", regex: `[0-9][0-9][0-9]`, behavior: "Isolated"},
	}
	shape, name, splits, ok = detectSequencePipeline(falcon)
	if !ok || shape != shapeFalcon || name != "falcon" || len(splits) != 1 {
		t.Fatalf("falcon detect = %v %v %q %d", ok, shape, name, len(splits))
	}

	// A variant that changes one stage is not silently treated as the family.
	changed := slices.Clone(deepseek)
	changed[2].regex = `\s?[!-/:-~]+`
	if _, _, _, ok := detectSequencePipeline(changed); ok {
		t.Fatal("changed deepseek punctuation stage was still detected")
	}
}

func TestAnalyzeInvertedRemovedSplit(t *testing.T) {
	// Phi-4 spells the cl100k Split as behavior=Removed + invert=true, which
	// keeps the matches and drops the gaps; every registered alternation
	// covers the whole string, so it equals Isolated.
	raw, err := json.Marshal(map[string]any{
		"type": "Sequence", "pretokenizers": []any{
			map[string]any{
				"type":     "Split",
				"pattern":  map[string]any{"Regex": cl100kRe},
				"behavior": "Removed",
				"invert":   true,
			},
			map[string]any{"type": "ByteLevel", "use_regex": false},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	a, err := analyzePreTokenizer(raw)
	if err != nil {
		t.Fatal(err)
	}
	if a.decline != "" || a.shape != shapeCl100k || a.maxDigits != 3 {
		t.Fatalf("inverted Removed cl100k = shape %v digits %d decline %q", a.shape, a.maxDigits, a.decline)
	}

	// Invert with any other behavior is not the equivalent form.
	raw, _ = json.Marshal(map[string]any{
		"type":    "Split",
		"pattern": map[string]any{"Regex": cl100kRe},
		"invert":  true,
	})
	a, err = analyzePreTokenizer(raw)
	if err != nil {
		t.Fatal(err)
	}
	if a.decline == "" {
		t.Fatal("inverted Split without behavior=Removed was accepted")
	}

	// An unsupported alternation stays declined even in the inverted form.
	raw, _ = json.Marshal(map[string]any{
		"type":     "Split",
		"pattern":  map[string]any{"Regex": `(?i:abc)+`},
		"behavior": "Removed",
		"invert":   true,
	})
	a, err = analyzePreTokenizer(raw)
	if err != nil {
		t.Fatal(err)
	}
	if a.decline == "" {
		t.Fatal("inverted Removed with an unknown regex was accepted")
	}
}

func TestAnalyzeRejectsPartialSequenceStages(t *testing.T) {
	cases := map[string]any{
		"punctuation alone": map[string]any{"type": "Punctuation", "behavior": "Contiguous"},
		"grouped digits":    map[string]any{"type": "Digits", "individual_digits": false},
	}
	for name, pre := range cases {
		raw, _ := json.Marshal(pre)
		a, err := analyzePreTokenizer(raw)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if a.decline == "" {
			t.Fatalf("%s was accepted without a decline", name)
		}
	}
}

func TestDeepSeekSplit(t *testing.T) {
	deepseek := &Tokenizer{
		seqDigits: true,
		seqSplits: []*regexp.Regexp{
			mustRegexp(t, "[\r\n]"),
			mustRegexp(t, `\s?[A-Za-zµ]+`),
			mustRegexp(t, `\s?[!-/:-~！-／：-～‘-‟　-。]+`),
			mustRegexp(t, `\s+$`),
			mustRegexp(t, `[一-龥ࠀ-一가-퟿]+`),
		},
	}
	got := deepseek.splitDeepSeek("hello, world!42\n中文")
	want := []string{"hello", ",", " world", "!", "4", "2", "\n", "中文"}
	if !slices.Equal(got, want) {
		t.Fatalf("splitDeepSeek = %q, want %q", got, want)
	}

	// deepseek-llm also splits each digit individually (b13865; b13368 grouped
	// digits through a final \p{N}+ Split).
	grouped := &Tokenizer{
		seqSplits: []*regexp.Regexp{
			mustRegexp(t, "[\r\n]"),
			mustRegexp(t, `[A-Za-zµ]+`),
			mustRegexp(t, `[!-/:-~！-／：-～‘-‟　-。]+`),
			mustRegexp(t, `\s+$`),
			mustRegexp(t, `[一-龥ࠀ-一가-퟿]+`),
		},
		seqDigits: true,
	}
	got = grouped.splitDeepSeek("age 42")
	want = []string{"age", " ", "4", "2"}
	if !slices.Equal(got, want) {
		t.Fatalf("grouped splitDeepSeek = %q, want %q", got, want)
	}
}

func TestDeepSeek3Split(t *testing.T) {
	tok := &Tokenizer{seqSplits: []*regexp.Regexp{
		mustRegexp(t, `\p{N}{1,3}`),
		mustRegexp(t, `[一-龥぀-ゟ゠-ヿ]+`),
	}}
	cases := []struct {
		in   string
		want []string
	}{
		{"Hello, world!", []string{"Hello", ",", " world", "!"}},
		{"foo_bar", []string{"foo", "_bar"}},
		{"(hello)", []string{"(hello", ")"}},
		{"123abc", []string{"123", "abc"}},
		{"中文abc", []string{"中文", "abc"}},
		{"a\nb", []string{"a", "\n", "b"}},
	}
	for _, tc := range cases {
		if got := tok.splitDeepSeek3(tc.in); !slices.Equal(got, tc.want) {
			t.Errorf("splitDeepSeek3(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	// Digits are handled by the first Split stage, so the staged alternation
	// keeps a 1-3 digit run together.
	if got, want := tok.splitDeepSeek3("12345"), []string{"123", "45"}; !slices.Equal(got, want) {
		t.Fatalf("splitDeepSeek3(12345) = %q, want %q", got, want)
	}
}

func TestFalconSplit(t *testing.T) {
	tok := &Tokenizer{seqSplits: []*regexp.Regexp{mustRegexp(t, `[0-9][0-9][0-9]`)}}
	cases := []struct {
		in   string
		want []string
	}{
		{"Hello, world!", []string{"Hello", ",", " world", "!"}},
		{"abc123def", []string{"abc", "123", "def"}},
		{"12 1234567", []string{"12", " ", "123", "456", "7"}},
		{"</end>", []string{"</", "end", ">"}},
		{"€ 1", []string{"€", " ", "1"}},
	}
	for _, tc := range cases {
		if got := tok.splitFalcon(tc.in); !slices.Equal(got, tc.want) {
			t.Errorf("splitFalcon(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestReplaceWhitespaceNormalizerDeclines(t *testing.T) {
	// A byte-level pipeline cannot apply the space -> ▁ Replace normalizer,
	// and a regex \s pattern spans more than the literal space implemented by
	// the SPM path, so both decline instead of being silently ignored.
	for name, normalizer := range map[string]any{
		"byte-level space": map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"},
		"regex whitespace": map[string]any{"type": "Replace", "pattern": map[string]any{"Regex": `\s`}, "content": "▁"},
	} {
		raw := tinyByteLevelJSON(t, map[string]int{"hi": 256}, nil, []string{"h i"}, normalizer, nil)
		tok, err := LoadJSONBytes(raw)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if tok.PreTokenizerDecline() == "" {
			t.Fatalf("%s normalizer was accepted", name)
		}
	}
}

func TestCompileHFRegexClassWhitespace(t *testing.T) {
	if _, err := compileHFRegex(`\s?\p{L}+`); err != nil {
		t.Fatalf("top-level \\s: %v", err)
	}
	if _, err := compileHFRegex(`\s?[^\s\p{L}]+`); err == nil {
		t.Fatal("\\s inside a character class compiled without an error")
	}
}

func TestMetaspaceWithNormalizedAddedToken(t *testing.T) {
	// Metaspace is a pre-tokenizer, so normalized=true tokens are matched in
	// the normalizer's output before its space -> ▁ transform. A token after
	// <s> therefore does not get the "first" prepend.
	vocab := map[string]int{"<unk>": 0, "<s>": 1, "▁": 2, "h": 3, "i": 4, "hi": 5, "▁h": 6, "▁hi": 7}
	raw, err := json.Marshal(map[string]any{
		"model": map[string]any{
			"type": "BPE", "unk_token": "<unk>", "vocab": vocab,
			"merges": []string{"▁ h", "h i", "▁h i"},
		},
		"pre_tokenizer": map[string]any{
			"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false,
		},
		"decoder": map[string]any{"type": "Sequence", "decoders": []any{
			map[string]any{"type": "Replace", "pattern": map[string]any{"String": "▁"}, "content": " "},
			map[string]any{"type": "ByteFallback"},
			map[string]any{"type": "Fuse"},
		}},
		"added_tokens": []any{
			map[string]any{"id": 1, "content": "<s>", "normalized": true, "special": true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := LoadJSONBytes(raw)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if tok.PreTokenizerDecline() != "" {
		t.Fatalf("decline: %s", tok.PreTokenizerDecline())
	}
	if ids, err := tok.Encode("<s>hi", false); err != nil || !slices.Equal(ids, []int{1, 5}) {
		t.Fatalf("Encode(<s>hi) = %v, %v; want [1 5]", ids, err)
	}
	if ids, err := tok.Encode("hi", false); err != nil || !slices.Equal(ids, []int{7}) {
		t.Fatalf("Encode(hi) = %v, %v; want [7]", ids, err)
	}
}

func TestGGUFSequencePresets(t *testing.T) {
	cases := []struct {
		pre         string
		shape       splitShape
		splits      int
		seqDigit    bool
		splitDigits bool
	}{
		{"starcoder", shapeGPT2Original, 0, false, true},
		{"mellum2", shapeGPT2Original, 0, false, true},
		{"olmo", shapeGPT2Original, 0, false, false},
		{"falcon", shapeFalcon, 1, false, false},
		{"deepseek-coder", shapeDeepSeek, 4, true, false},
		{"deepseek-llm", shapeDeepSeek, 5, true, false},
		{"deepseek-v3", shapeDeepSeek3, 2, false, false},
	}
	for _, tc := range cases {
		tok := byteLevelGGUF(t, tc.pre, nil, nil)
		if tok.PreTokenizerDecline() != "" {
			t.Fatalf("%s: decline %q", tc.pre, tok.PreTokenizerDecline())
		}
		if tok.PreTokenizerName() != tc.pre || tok.preShape != tc.shape {
			t.Fatalf("%s: name %q shape %v", tc.pre, tok.PreTokenizerName(), tok.preShape)
		}
		if len(tok.seqSplits) != tc.splits || tok.seqDigits != tc.seqDigit || tok.splitDigits != tc.splitDigits {
			t.Fatalf("%s: splits %d digits %v splitDigits %v", tc.pre, len(tok.seqSplits), tok.seqDigits, tok.splitDigits)
		}
	}
}

func TestNormalizedAddedTokens(t *testing.T) {
	vocab := map[string]int{"<unk>": 0, "<s>": 1, "▁": 2, "a": 3, "b": 4, "x": 5, "<": 6, "s": 7, ">": 8}
	raw, err := json.Marshal(map[string]any{
		"model": map[string]any{
			"type": "BPE", "vocab": vocab, "merges": []string{"▁ a"},
		},
		"normalizer": map[string]any{
			"type": "Sequence", "normalizers": []any{
				map[string]any{"type": "Prepend", "prepend": "▁"},
				map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"},
			},
		},
		"added_tokens": []any{
			map[string]any{"id": 1, "content": "<s>", "normalized": true, "special": true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := LoadJSONBytes(raw)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if tok.PreTokenizerDecline() != "" {
		t.Fatalf("decline: %s", tok.PreTokenizerDecline())
	}
	// The normalized surface carries the Prepend ▁; matching happens after
	// normalization, so the token only matches a word-initial occurrence.
	if got := tok.normalizeAddedSurface("<s>"); got != "▁<s>" {
		t.Fatalf("normalizeAddedSurface = %q", got)
	}
	if ids, err := tok.Encode("<s>", false); err != nil || !slices.Equal(ids, []int{1}) {
		t.Fatalf("Encode(<s>) = %v, %v", ids, err)
	}
	// One extra leading space normalizes to ▁▁<s>: the first ▁ is its own gap.
	if ids, err := tok.Encode(" <s>", false); err != nil || !slices.Equal(ids, []int{2, 1}) {
		t.Fatalf("Encode( <s>) = %v, %v", ids, err)
	}
	// "x<s>" normalizes to ▁x<s>, which does not contain the normalized token.
	ids, err := tok.Encode("x<s>", false)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(ids, 1) {
		t.Fatalf("Encode(x<s>) matched <s>: %v", ids)
	}

	// Normalized tokens cannot carry strip flags, whose offsets refer to the
	// raw text.
	bad, _ := json.Marshal(map[string]any{
		"model":        map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"▁ a"}},
		"added_tokens": []any{map[string]any{"id": 1, "content": "<s>", "normalized": true, "lstrip": true}},
	})
	if _, err := LoadJSONBytes(bad); err == nil || !strings.Contains(err.Error(), "normalized") {
		t.Fatalf("normalized+lstrip error = %v", err)
	}
}

func TestByteFallbackMissingPiece(t *testing.T) {
	// Gemma 2 sets byte_fallback but omits <0x09> because the raw tab is a
	// direct vocab piece; the loader must accept that and use the direct piece.
	vocab := map[string]int{"<unk>": 0, "\t": 1, "a": 2, "b": 3}
	next := 4
	for b := range 256 {
		if b == 0x09 {
			continue
		}
		vocab[fmtHexByte(b)] = next
		next++
	}
	raw, err := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "byte_fallback": true, "unk_token": "<unk>", "vocab": vocab, "merges": []string{"a b"}},
		"pre_tokenizer": nil,
	})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := LoadJSONBytes(raw)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	ids, err := tok.Encode("\t", false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, []int{1}) {
		t.Fatalf("Encode(tab) = %v, want [1]", ids)
	}
	if got, _ := tok.Decode(ids); got != "\t" {
		t.Fatalf("Decode(tab) = %q", got)
	}

	// A missing non-ASCII byte piece is still an error: the direct-rune
	// exception only covers an ASCII byte that is itself a vocab piece.
	broken := map[string]int{"<unk>": 0, "\t": 1, "a": 2, "b": 3}
	next = 4
	for b := range 256 {
		if b == 0x09 || b == 0x80 {
			continue
		}
		broken[fmtHexByte(b)] = next
		next++
	}
	raw, err = json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "byte_fallback": true, "unk_token": "<unk>", "vocab": broken, "merges": []string{"a b"}},
		"pre_tokenizer": nil,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LoadJSONBytes(raw); err == nil || !strings.Contains(err.Error(), "0x80") {
		t.Fatalf("missing <0x80> error = %v", err)
	}
}

func spmStripJSON(t *testing.T, start int) []byte {
	t.Helper()
	vocab := map[string]int{"<unk>": 0, "▁▁▁": 1, "hello": 2, "▁": 3, "h": 4}
	raw, err := json.Marshal(map[string]any{
		"model":      map[string]any{"type": "BPE", "unk_token": "<unk>", "vocab": vocab, "merges": []string{"▁ ▁"}},
		"normalizer": map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"},
		"decoder": map[string]any{"type": "Sequence", "decoders": []any{
			map[string]any{"type": "Replace", "pattern": map[string]any{"String": "▁"}, "content": " "},
			map[string]any{"type": "ByteFallback"},
			map[string]any{"type": "Fuse"},
			map[string]any{"type": "Strip", "content": " ", "start": start},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestSPMDecoderStripWithoutMetaspace(t *testing.T) {
	// Yi has no Metaspace pre-tokenizer but its decoder strips one leading
	// space, so Decode('   hello   ') keeps two leading spaces.
	tok, err := LoadJSONBytes(spmStripJSON(t, 1))
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if tok.stripLeadingSpace != 1 {
		t.Fatalf("stripLeadingSpace = %d, want 1", tok.stripLeadingSpace)
	}
	ids := []int{1, 2, 1}
	want := "  hello   "
	if got, _ := tok.Decode(ids); got != want {
		t.Fatalf("Decode = %q, want %q", got, want)
	}
	// A stream must remove the same leading spaces as whole-sequence Decode.
	stream := tok.NewStream()
	var out strings.Builder
	for _, id := range ids {
		piece, err := stream.Write(id)
		if err != nil {
			t.Fatal(err)
		}
		out.WriteString(piece)
	}
	out.WriteString(stream.Flush())
	if out.String() != want {
		t.Fatalf("stream = %q, want %q", out.String(), want)
	}

	// Strip removes up to `start` spaces, not exactly `start`.
	two, err := LoadJSONBytes(spmStripJSON(t, 2))
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := two.Decode(ids); got != " hello   " {
		t.Fatalf("Strip start:2 Decode = %q, want %q", got, " hello   ")
	}

	// An absurd strip count is declined rather than trusted.
	huge, err := LoadJSONBytes(spmStripJSON(t, 100000))
	if err != nil {
		t.Fatal(err)
	}
	if huge.PreTokenizerDecline() == "" {
		t.Fatal("Strip start:100000 was accepted")
	}
}
