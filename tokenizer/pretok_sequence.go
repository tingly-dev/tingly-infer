package tokenizer

import (
	"fmt"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Some common llama.cpp/MLX families use a Sequence of several pre-tokenizer
// stages instead of one Split alternation. The two below are recognised by
// their exact stage shape (not by model name) and reproduced stage by stage:
//
//   - deepseek: five literal Split stages (newline, letters, punctuation,
//     trailing whitespace, CJK), individual digits, then ByteLevel without its
//     own regex.
//   - falcon: punctuation runs isolated, the GPT-2 regex applied to the rest,
//     digit runs separated, then each digit run chunked three digits at a time.
//
// Any other combination declines; the stage shape is the ground truth, so a
// checkpoint that changes one pattern is not silently walked with a lookalike.

// hfSpaceClass is Rust regex's Unicode \s (White_Space). Go's \s is ASCII-only,
// and these pipelines are matched against the same text as Hugging Face, so a
// pattern's \s is rewritten to this class before compiling.
const (
	hfSpaceClass    = `[\x09-\x0D\x20\x{0085}\x{00A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}]`
	hfSpaceNegClass = `[^\x09-\x0D\x20\x{0085}\x{00A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}]`
)

// deepseek3MainRegex is the third Split of DeepSeek-V3/R1's pre-tokenizer. It
// uses a (?!\S) lookahead, which Go's regexp cannot express, so it is walked
// by splitDeepSeek3Main instead of compiled.
const deepseek3MainRegex = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"

// preStage is one node of a tokenizer.json pre_tokenizer tree in walk order.
type preStage struct {
	kind       string // "Split", "Punctuation", "Digits", "ByteLevel", ...
	regex      string // Split regex
	behavior   string
	invert     bool
	individual bool // Digits.individual_digits
	useRegex   bool // ByteLevel.use_regex
	addPrefix  bool // ByteLevel.add_prefix_space
}

// compileHFRegex compiles a Hugging Face pre-tokenizer regex, translating the
// Unicode \s/\S classes to their Go equivalents. The translation is
// class-aware: a \s inside [...] cannot be expanded by inserting a nested
// class, so it declines instead of producing a nonsense pattern.
func compileHFRegex(pattern string) (*regexp.Regexp, error) {
	var b strings.Builder
	b.Grow(len(pattern) + 64)
	inClass := false
	for i := 0; i < len(pattern); i++ {
		c := pattern[i]
		if c == '\\' && i+1 < len(pattern) {
			next := pattern[i+1]
			switch next {
			case 's', 'S':
				if inClass {
					return nil, fmt.Errorf("pre-tokenizer regex uses \\%c inside a character class, which is not supported", next)
				}
				if next == 's' {
					b.WriteString(hfSpaceClass)
				} else {
					b.WriteString(hfSpaceNegClass)
				}
			default:
				b.WriteByte(c)
				b.WriteByte(next)
			}
			i++
			continue
		}
		switch c {
		case '[':
			inClass = true
		case ']':
			inClass = false
		}
		b.WriteByte(c)
	}
	return regexp.Compile(b.String())
}

func isIsolatedSplit(stage preStage, pattern string) bool {
	return stage.kind == "Split" && !stage.invert &&
		(stage.behavior == "Isolated" || stage.behavior == "") && stage.regex == pattern
}

// detectSequencePipeline recognises the multi-stage pipelines above and
// compiles the regex stages they carry. The returned analysis has no name or
// shape set; the caller fills them from the pipeline kind.
func detectSequencePipeline(stages []preStage) (shape splitShape, name string, splits []*regexp.Regexp, ok bool) {
	if len(stages) == 7 &&
		isIsolatedSplit(stages[0], "[\r\n]") &&
		stages[1].kind == "Split" && !stages[1].invert &&
		(stages[1].behavior == "Isolated" || stages[1].behavior == "") &&
		strings.HasPrefix(stages[1].regex, `\s?[`) && strings.HasSuffix(stages[1].regex, `]+`) &&
		isIsolatedSplit(stages[2], `\s?[!-/:-~！-／：-～‘-‟　-。]+`) &&
		isIsolatedSplit(stages[3], `\s+$`) &&
		isIsolatedSplit(stages[4], `[一-龥ࠀ-一가-퟿]+`) &&
		stages[5].kind == "Digits" && stages[5].individual &&
		stages[6].kind == "ByteLevel" && !stages[6].useRegex && !stages[6].addPrefix {
		out := make([]*regexp.Regexp, 0, 5)
		for _, stage := range stages[:5] {
			re, err := compileHFRegex(stage.regex)
			if err != nil {
				return shapeUnknown, "", nil, false
			}
			out = append(out, re)
		}
		return shapeDeepSeek, "deepseek", out, true
	}
	if len(stages) == 4 &&
		isIsolatedSplit(stages[0], `\p{N}{1,3}`) &&
		isIsolatedSplit(stages[1], `[一-龥぀-ゟ゠-ヿ]+`) &&
		stages[2].kind == "Split" && !stages[2].invert &&
		(stages[2].behavior == "Isolated" || stages[2].behavior == "") &&
		stages[2].regex == deepseek3MainRegex &&
		stages[3].kind == "ByteLevel" && !stages[3].useRegex && !stages[3].addPrefix {
		out := make([]*regexp.Regexp, 0, 2)
		for _, stage := range stages[:2] {
			re, err := compileHFRegex(stage.regex)
			if err != nil {
				return shapeUnknown, "", nil, false
			}
			out = append(out, re)
		}
		return shapeDeepSeek3, "deepseek3", out, true
	}
	if len(stages) == 4 &&
		stages[0].kind == "Punctuation" && stages[0].behavior == "Contiguous" &&
		stages[1].kind == "ByteLevel" && stages[1].useRegex && !stages[1].addPrefix &&
		stages[2].kind == "Digits" && !stages[2].individual &&
		isIsolatedSplit(stages[3], `[0-9][0-9][0-9]`) {
		re, err := compileHFRegex(stages[3].regex)
		if err != nil {
			return shapeUnknown, "", nil, false
		}
		return shapeFalcon, "falcon", []*regexp.Regexp{re}, true
	}
	return shapeUnknown, "", nil, false
}

// applyRegexSplit reproduces HF Split{behavior: Isolated}: every regex match
// becomes its own segment and the text between matches stays as segments.
func applyRegexSplit(segs []string, re *regexp.Regexp) []string {
	var out []string
	for _, seg := range segs {
		last := 0
		for _, m := range re.FindAllStringIndex(seg, -1) {
			if m[0] > last {
				out = append(out, seg[last:m[0]])
			}
			if m[1] > m[0] {
				out = append(out, seg[m[0]:m[1]])
			}
			last = m[1]
		}
		if last < len(seg) {
			out = append(out, seg[last:])
		}
	}
	return out
}

func (t *Tokenizer) splitDeepSeek(s string) []string {
	if s == "" {
		return nil
	}
	segs := []string{s}
	for _, re := range t.seqSplits {
		segs = applyRegexSplit(segs, re)
	}
	if !t.seqDigits {
		return segs
	}
	out := make([]string, 0, len(segs))
	for _, seg := range segs {
		out = append(out, splitIndividualDigits(seg)...)
	}
	return out
}

func (t *Tokenizer) splitDeepSeek3(s string) []string {
	if s == "" {
		return nil
	}
	segs := applyRegexSplit([]string{s}, t.seqSplits[0])
	segs = applyRegexSplit(segs, t.seqSplits[1])
	out := make([]string, 0, len(segs))
	for _, seg := range segs {
		out = append(out, splitDeepSeek3Main(seg)...)
	}
	return out
}

// splitDeepSeek3Main walks DeepSeek-V3/R1's third Split alternation:
//
//	[ASCII punct][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|
//	 ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
func splitDeepSeek3Main(s string) []string {
	if s == "" {
		return nil
	}
	rs, off, s := runeOffsets(s)
	n := len(rs)
	out := make([]string, 0, n/3+1)
	gapStart := -1
	flushGap := func(pos int) {
		if gapStart >= 0 {
			out = append(out, s[off[gapStart]:off[pos]])
			gapStart = -1
		}
	}
	emit := func(a, b int) {
		flushGap(a)
		out = append(out, s[off[a]:off[b]])
	}
	isASCIIAlpha := func(r rune) bool {
		return r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z'
	}
	isASCIIPunct := func(r rune) bool {
		return r < utf8.RuneSelf && strings.ContainsRune(hfASCIIPunctuation, r)
	}
	isPunctOrSymbol := func(r rune) bool {
		return unicode.IsPunct(r) || unicode.IsSymbol(r)
	}

	for i := 0; i < n; {
		r := rs[i]

		// 1. [ASCII punct][A-Za-z]+
		if isASCIIPunct(r) && i+1 < n && isASCIIAlpha(rs[i+1]) {
			k := i + 2
			for k < n && isASCIIAlpha(rs[k]) {
				k++
			}
			emit(i, k)
			i = k
			continue
		}

		// 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
		j := i
		if !isNewlineRune(r) && !unicode.IsLetter(r) && !unicode.IsPunct(r) && !unicode.IsSymbol(r) &&
			i+1 < n && isLetterOrMarkRune(rs[i+1]) {
			j = i + 1
		}
		if isLetterOrMarkRune(rs[j]) {
			k := j
			for k < n && isLetterOrMarkRune(rs[k]) {
				k++
			}
			emit(i, k)
			i = k
			continue
		}

		// 3. " ?" [\p{P}\p{S}]+ [\r\n]*
		p := i
		if r == ' ' {
			p = i + 1
		}
		if p < n && isPunctOrSymbol(rs[p]) {
			k := p
			for k < n && isPunctOrSymbol(rs[k]) {
				k++
			}
			for k < n && isNewlineRune(rs[k]) {
				k++
			}
			emit(i, k)
			i = k
			continue
		}

		// 4-6. \s*[\r\n]+, \s+(?!\S), \s+
		if isSpaceRune(r) {
			w := i
			for w < n && isSpaceRune(rs[w]) {
				w++
			}
			last := -1
			for k := i; k < w; k++ {
				if isNewlineRune(rs[k]) {
					last = k
				}
			}
			if last >= 0 {
				emit(i, last+1)
				i = last + 1
				continue
			}
			if w == n {
				emit(i, w)
			} else if w-1 > i {
				emit(i, w-1)
				i = w - 1
				continue
			} else {
				emit(i, w)
			}
			i = w
			continue
		}

		if gapStart < 0 {
			gapStart = i
		}
		i++
	}
	flushGap(n)
	return out
}

// splitIndividualDigits splits each Unicode numeric rune into its own segment,
// as HF Digits{individual_digits: true} does.
func splitIndividualDigits(s string) []string {
	if s == "" {
		return nil
	}
	var out []string
	start := 0
	for i, r := range s {
		if !unicode.IsNumber(r) {
			continue
		}
		if i > start {
			out = append(out, s[start:i])
		}
		_, size := utf8.DecodeRuneInString(s[i:])
		out = append(out, s[i:i+size])
		start = i + size
	}
	if start < len(s) {
		out = append(out, s[start:])
	}
	return out
}

func (t *Tokenizer) splitFalcon(s string) []string {
	if s == "" {
		return nil
	}
	digitSplit := t.seqSplits[0]
	var out []string
	for _, run := range splitPunctuationRuns(s) {
		if isHFPunctuation(firstRune(run)) {
			out = append(out, run)
			continue
		}
		for _, piece := range splitGPT2Original(run) {
			for _, digitRun := range splitDigitRuns(piece) {
				out = append(out, applyRegexSplit([]string{digitRun}, digitSplit)...)
			}
		}
	}
	return out
}

func firstRune(s string) rune {
	r, _ := utf8.DecodeRuneInString(s)
	return r
}

// hfASCIIPunctuation is the set Rust's char::is_ascii_punctuation accepts.
const hfASCIIPunctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"

// isHFPunctuation matches Hugging Face's Punctuation pre-tokenizer class: ASCII
// punctuation plus every Unicode general-category P character. Symbols such as
// €, °, ± and emoji are not punctuation.
func isHFPunctuation(r rune) bool {
	if r < utf8.RuneSelf {
		return strings.ContainsRune(hfASCIIPunctuation, r)
	}
	return unicode.IsPunct(r)
}

// splitPunctuationRuns isolates maximal runs of Unicode punctuation
// (HF Punctuation{behavior: Contiguous}).
func splitPunctuationRuns(s string) []string {
	if s == "" {
		return nil
	}
	var out []string
	start := 0
	inPunct := false
	for i, r := range s {
		p := isHFPunctuation(r)
		if i == 0 {
			inPunct = p
			continue
		}
		if p != inPunct {
			out = append(out, s[start:i])
			start, inPunct = i, p
		}
	}
	out = append(out, s[start:])
	return out
}

// splitDigitRuns separates maximal Unicode numeric runs from non-numeric text
// (HF Digits{individual_digits: false}).
func splitDigitRuns(s string) []string {
	if s == "" {
		return nil
	}
	var out []string
	start := 0
	inDigit := false
	for i, r := range s {
		digit := unicode.IsNumber(r)
		if i == 0 {
			inDigit = digit
			continue
		}
		if digit != inDigit {
			out = append(out, s[start:i])
			start, inDigit = i, digit
		}
	}
	out = append(out, s[start:])
	return out
}
