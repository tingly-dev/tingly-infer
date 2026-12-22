package tokenizer

import (
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

// splitShape identifies which pre-tokenizer alternation a Split regex or
// registry entry expresses. Unknown shapes are declined, never guessed.
type splitShape uint8

const (
	shapeUnknown      splitShape = iota
	shapeNone                    // no splitting: the whole gap is one pre-token
	shapeCl100k                  // GPT-2/cl100k/Llama-3/Qwen alternation
	shapeQwen35                  // Qwen3.5 cl100k variant: letter runs include combining marks
	shapeGPT2Original            // GPT-2's own case-sensitive alternation
	shapeO200k                   // gpt-4o / o200k alternation (case split, attached contractions)
	shapeTekken                  // Mistral Tekken: o200k without attached contractions, one digit
	shapeFlint                   // RecursiveSI/flint multi-stage alternation
	shapeDeepSeek                // DeepSeek five-Split sequence + individual digits
	shapeDeepSeek3               // DeepSeek-V3/R1: digits, CJK, staged alternation
	shapeFalcon                  // Falcon punctuation, GPT-2, digit runs, 3-digit groups
)

func (s splitShape) String() string {
	switch s {
	case shapeNone:
		return "none"
	case shapeCl100k:
		return "cl100k"
	case shapeQwen35:
		return "qwen35"
	case shapeGPT2Original:
		return "gpt2-original"
	case shapeO200k:
		return "o200k"
	case shapeTekken:
		return "tekken"
	case shapeFlint:
		return "flint"
	case shapeDeepSeek:
		return "deepseek"
	case shapeDeepSeek3:
		return "deepseek3"
	case shapeFalcon:
		return "falcon"
	}
	return "unknown"
}

// preConfig is one registered pre-tokenizer family. normForm/normOn are the
// defaults a GGUF checkpoint implies (a tokenizer.json carries its normalizer
// explicitly); ignoreMerges is the model-level whole-word shortcut some
// families imply.
type preConfig struct {
	name         string
	shape        splitShape
	maxDigits    int
	splitDigits  bool
	normForm     norm.Form
	normOn       bool
	ignoreMerges bool
	seq          string // named multi-stage pipeline preset (llama.cpp pre value)
}

// preRegistry maps GGUF tokenizer.ggml.pre identifiers to pipeline settings.
// Adding a family here is the only way a GGUF model is accepted as supported;
// an absent name yields a non-empty PreTokenizerDecline.
var preRegistry = map[string]preConfig{
	"qwen2":     {name: "qwen2", shape: shapeCl100k, maxDigits: 1, normForm: norm.NFC, normOn: true},
	"qwen2.5":   {name: "qwen2", shape: shapeCl100k, maxDigits: 1, normForm: norm.NFC, normOn: true},
	"qwen":      {name: "qwen2", shape: shapeCl100k, maxDigits: 1, normForm: norm.NFC, normOn: true},
	"qwen35":    {name: "qwen35", shape: shapeQwen35, maxDigits: 1, normForm: norm.NFC, normOn: true},
	"llama-bpe": {name: "llama-bpe", shape: shapeCl100k, maxDigits: 3, normForm: norm.NFC, ignoreMerges: true},
	"llama3":    {name: "llama-bpe", shape: shapeCl100k, maxDigits: 3, normForm: norm.NFC, ignoreMerges: true},
	"llama-v3":  {name: "llama-bpe", shape: shapeCl100k, maxDigits: 3, normForm: norm.NFC, ignoreMerges: true},
	"smollm":    {name: "smollm", shape: shapeGPT2Original, splitDigits: true, normForm: norm.NFC},
	"gpt-2":     {name: "gpt2", shape: shapeGPT2Original, normForm: norm.NFC},
	"gpt2":      {name: "gpt2", shape: shapeGPT2Original, normForm: norm.NFC},
	"default":   {name: "gpt2", shape: shapeGPT2Original, normForm: norm.NFC},
	"":          {name: "gpt2", shape: shapeGPT2Original, normForm: norm.NFC},
	"gpt-4o":    {name: "o200k", shape: shapeO200k, maxDigits: 3, normForm: norm.NFC},
	"inkling2":  {name: "inkling2", shape: shapeO200k, maxDigits: 3, normForm: norm.NFC, ignoreMerges: true},
	"flint":     {name: "flint", shape: shapeFlint, maxDigits: 3, normForm: norm.NFC},
	"mellum2":   {name: "mellum2", shape: shapeCl100k, maxDigits: 1, splitDigits: true, normForm: norm.NFC},
	"dbrx":      {name: "dbrx", shape: shapeCl100k, maxDigits: 3, normForm: norm.NFC},
	"tekken":    {name: "tekken", shape: shapeTekken, maxDigits: 1, normForm: norm.NFC},
	// llama.cpp pre names that reproduce pipelines also seen in tokenizer.json.
	"starcoder":      {name: "starcoder", shape: shapeGPT2Original, splitDigits: true, normForm: norm.NFC},
	"olmo":           {name: "olmo", shape: shapeGPT2Original, normForm: norm.NFC},
	"falcon":         {name: "falcon", shape: shapeFalcon, seq: "falcon", normForm: norm.NFC},
	"deepseek-coder": {name: "deepseek-coder", shape: shapeDeepSeek, seq: "deepseek-coder", normForm: norm.NFC},
	"deepseek-llm":   {name: "deepseek-llm", shape: shapeDeepSeek, seq: "deepseek-llm", normForm: norm.NFC},
	"deepseek-v3":    {name: "deepseek-v3", shape: shapeDeepSeek3, seq: "deepseek-v3", normForm: norm.NFC},
	// Aliases llama.cpp routes to pipelines this package already implements.
	"deepseek-r1-qwen": {name: "qwen2", shape: shapeCl100k, maxDigits: 1, normForm: norm.NFC, normOn: true},
	"qwen4":            {name: "qwen35", shape: shapeQwen35, maxDigits: 1, normForm: norm.NFC, normOn: true},
	"falcon3":          {name: "llama-bpe", shape: shapeCl100k, maxDigits: 3, normForm: norm.NFC, ignoreMerges: true},
	"mpt":              {name: "gpt2", shape: shapeGPT2Original, normForm: norm.NFC},
	"phi-2":            {name: "gpt2", shape: shapeGPT2Original, normForm: norm.NFC},
}

// SupportedPreTokenizers returns the registered GGUF pre-tokenizer names in
// sorted order.
func SupportedPreTokenizers() []string {
	out := make([]string, 0, len(preRegistry))
	for k := range preRegistry {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

// registerPre adds or replaces a named pre-tokenizer family. Exposed for
// tests and external embedders that add a family with a known shape.
func registerPre(name string, cfg preConfig) {
	cfg.name = name
	preRegistry[name] = cfg
}

func init() {
	// Recompute canonical names (e.g. qwen2.5 -> qwen2) after map literal.
	for name, cfg := range preRegistry {
		if cfg.name == "" {
			cfg.name = name
			preRegistry[name] = cfg
		}
	}
}

func decodeRuneSize(s string) (rune, int) {
	r, sz := utf8.DecodeRuneInString(s)
	if sz == 0 {
		return r, 1
	}
	return r, sz
}

// splitPre applies the walker selected by the tokenizer's pre-tokenizer shape.
func (t *Tokenizer) splitPre(seg string) []string {
	switch t.preShape {
	case shapeNone:
		if seg == "" {
			return nil
		}
		return []string{seg}
	case shapeGPT2Original:
		return splitGPT2Original(seg)
	case shapeO200k:
		return splitO200kVariant(seg, true, max(1, t.maxDigits), false)
	case shapeTekken:
		return splitO200kVariant(seg, false, 1, false)
	case shapeFlint:
		return splitFlint(seg)
	case shapeDeepSeek:
		return t.splitDeepSeek(seg)
	case shapeDeepSeek3:
		return t.splitDeepSeek3(seg)
	case shapeFalcon:
		return t.splitFalcon(seg)
	case shapeCl100k:
		return splitCl100k(seg, max(1, t.maxDigits))
	case shapeQwen35:
		return splitQwen35(seg, max(1, t.maxDigits))
	}
	return splitCl100k(seg, max(1, t.maxDigits))
}

// runeOffsets returns s's runes, the byte offset of each plus len(s), and s
// with every invalid byte replaced by U+FFFD (as []rune does), so a cut
// s[off[a]:off[b]] is valid for any input.
func runeOffsets(s string) ([]rune, []int, string) {
	if !utf8.ValidString(s) {
		s = string([]rune(s))
	}
	rs := make([]rune, 0, len(s))
	off := make([]int, 0, len(s)+1)
	for i, r := range s {
		rs = append(rs, r)
		off = append(off, i)
	}
	return rs, append(off, len(s)), s
}

func isSpaceRune(r rune) bool   { return unicode.IsSpace(r) }
func isLetterRune(r rune) bool  { return unicode.IsLetter(r) }
func isNumberRune(r rune) bool  { return unicode.IsNumber(r) }
func isNewlineRune(r rune) bool { return r == '\r' || r == '\n' }

func isPunctRune(r rune) bool {
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r)
}

func isLetterOrMarkRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.Is(unicode.M, r)
}

// isPunctNoMarkRune is the punctuation class of the Qwen3.5 regex, which
// excludes combining marks (they belong to letter runs instead).
func isPunctNoMarkRune(r rune) bool {
	return !unicode.IsSpace(r) && !isLetterOrMarkRune(r) && !unicode.IsNumber(r)
}

// splitCl100k walks the cl100k / Qwen / Llama-3 alternation:
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,maxDigits}|
//	 ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// Go's regexp cannot express the (?!\S) lookahead, so the alternatives are
// applied in priority order, leftmost and greedy, exactly as a backtracking
// regex engine would.
func splitCl100k(s string, maxDigits int) []string {
	return splitCl100kVariant(s, maxDigits, false)
}

// splitQwen35 walks the Qwen3.5 variant of the cl100k alternation, where
// letter runs also contain combining marks and those marks are excluded from
// punctuation:
//
//	...|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,maxDigits}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|...
func splitQwen35(s string, maxDigits int) []string {
	return splitCl100kVariant(s, maxDigits, true)
}

func splitCl100kVariant(s string, maxDigits int, marks bool) []string {
	if s == "" {
		return nil
	}
	rs, off, s := runeOffsets(s)
	n := len(rs)
	out := make([]string, 0, n/3+1)
	emit := func(a, b int) { out = append(out, s[off[a]:off[b]]) }
	letter := isLetterRune
	punct := isPunctRune
	if marks {
		letter = isLetterOrMarkRune
		punct = isPunctNoMarkRune
	}

	for i := 0; i < n; {
		r := rs[i]

		// 1. Contractions, case-insensitive.
		if r == '\'' && i+1 < n {
			switch unicode.ToLower(rs[i+1]) {
			case 's', 't', 'm', 'd':
				emit(i, i+2)
				i += 2
				continue
			case 'r', 'v', 'l':
				if i+2 < n {
					c1, c2 := unicode.ToLower(rs[i+1]), unicode.ToLower(rs[i+2])
					if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
						emit(i, i+3)
						i += 3
						continue
					}
				}
			}
		}

		// 2. [^\r\n\p{L}\p{N}]?[\p{L}]+ (plus \p{M} in the Qwen3.5 shape).
		j := i
		if !isNewlineRune(r) && !isLetterRune(r) && !isNumberRune(r) && i+1 < n && letter(rs[i+1]) {
			j = i + 1
		}
		if letter(rs[j]) {
			k := j
			for k < n && letter(rs[k]) {
				k++
			}
			emit(i, k)
			i = k
			continue
		}

		// 3. \p{N}{1,maxDigits}
		if isNumberRune(r) {
			k := i + 1
			for k < n && k-i < maxDigits && isNumberRune(rs[k]) {
				k++
			}
			emit(i, k)
			i = k
			continue
		}

		// 4. " ?" [^\s\p{L}\p{N}]+ [\r\n]*
		p := i
		if r == ' ' {
			p = i + 1
		}
		if p < n && punct(rs[p]) {
			k := p
			for k < n && punct(rs[k]) {
				k++
			}
			for k < n && isNewlineRune(rs[k]) {
				k++
			}
			emit(i, k)
			i = k
			continue
		}

		// 5-7. Whitespace runs in priority order.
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

		emit(i, i+1)
		i++
	}
	return out
}

// splitGPT2Original walks GPT-2's own pre-tokenizer alternation:
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//
// Unlike cl100k the contractions are case-sensitive, digit runs are unbounded,
// and there is no [\r\n] clause on punctuation or whitespace.
func splitGPT2Original(s string) []string {
	if s == "" {
		return nil
	}
	rs, off, s := runeOffsets(s)
	n := len(rs)
	out := make([]string, 0, n/3+1)
	emit := func(a, b int) { out = append(out, s[off[a]:off[b]]) }

	for i := 0; i < n; {
		r := rs[i]

		// 1. Case-sensitive contractions.
		if r == '\'' && i+1 < n {
			switch rs[i+1] {
			case 's', 't', 'm', 'd':
				emit(i, i+2)
				i += 2
				continue
			case 'r', 'v', 'l':
				if i+2 < n {
					c1, c2 := rs[i+1], rs[i+2]
					if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
						emit(i, i+3)
						i += 3
						continue
					}
				}
			}
		}

		// 2-4. Optional ASCII space then one of letters, numbers, punctuation.
		// The optional space is greedy and yields when the rest cannot match.
		matched := -1
		for _, class := range []func(rune) bool{isLetterRune, isNumberRune, isPunctRune} {
			for _, withSpace := range []bool{true, false} {
				j := i
				if withSpace {
					if r != ' ' || i+1 >= n {
						continue
					}
					j = i + 1
				}
				if j < n && class(rs[j]) {
					k := j
					for k < n && class(rs[k]) {
						k++
					}
					matched = k
					break
				}
			}
			if matched > 0 {
				break
			}
		}
		if matched > 0 {
			emit(i, matched)
			i = matched
			continue
		}

		// 5-6. \s+(?!\S) then \s+.
		if isSpaceRune(r) {
			w := i
			for w < n && isSpaceRune(rs[w]) {
				w++
			}
			switch {
			case w == n:
				emit(i, w)
			case w-1 > i:
				emit(i, w-1)
				i = w - 1
				continue
			default:
				emit(i, w)
			}
			i = w
			continue
		}

		emit(i, i+1)
		i++
	}
	return out
}

// splitO200k walks the o200k / gpt-4o alternation:
//
//	[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//	[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//	\p{N}{1,3}
//	 ?[^\s\p{L}\p{N}]+[\r\n/]*
//	\s*[\r\n]+
//	\s+(?!\S)
//	\s+
func splitO200k(s string) []string { return splitO200kVariant(s, true, 3, false) }

func splitO200kVariant(s string, contractions bool, maxDigits int, flintPunct bool) []string {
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

	isUpperish := func(r rune) bool {
		return unicode.IsUpper(r) || unicode.Is(unicode.Lt, r) || unicode.Is(unicode.Lm, r) ||
			unicode.Is(unicode.Lo, r) || unicode.Is(unicode.M, r)
	}
	isLowerish := func(r rune) bool {
		return unicode.IsLower(r) || unicode.Is(unicode.Lm, r) || unicode.Is(unicode.Lo, r) ||
			unicode.Is(unicode.M, r)
	}
	isPunct := func(r rune) bool {
		if flintPunct {
			return unicode.IsPunct(r) || unicode.IsSymbol(r)
		}
		return isPunctRune(r)
	}
	contractionLen := func(i int) int {
		if !contractions || i >= n || rs[i] != '\'' || i+1 >= n {
			return 0
		}
		switch unicode.ToLower(rs[i+1]) {
		case 's', 't', 'm', 'd':
			return 2
		case 'r', 'v', 'l':
			if i+2 < n {
				c1, c2 := unicode.ToLower(rs[i+1]), unicode.ToLower(rs[i+2])
				if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
					return 3
				}
			}
		}
		return 0
	}

	for i := 0; i < n; {
		r := rs[i]
		hasPrefix := !isNewlineRune(r) && !isLetterRune(r) && !isNumberRune(r)
		alt1 := func(j int) int {
			kMax := j
			for kMax < n && isUpperish(rs[kMax]) {
				kMax++
			}
			for k := kMax; k >= j; k-- {
				lo := k
				for lo < n && isLowerish(rs[lo]) {
					lo++
				}
				if lo > k {
					return lo + contractionLen(lo)
				}
			}
			return -1
		}
		alt2 := func(j int) int {
			k := j
			for k < n && isUpperish(rs[k]) {
				k++
			}
			if k == j {
				return -1
			}
			lo := k
			for lo < n && isLowerish(rs[lo]) {
				lo++
			}
			return lo + contractionLen(lo)
		}
		matched := -1
		for _, try := range []struct {
			alt    func(int) int
			prefix bool
		}{{alt1, true}, {alt1, false}, {alt2, true}, {alt2, false}} {
			j := i
			if try.prefix {
				if !hasPrefix || i+1 >= n {
					continue
				}
				j = i + 1
			}
			if e := try.alt(j); e > 0 {
				matched = e
				break
			}
		}
		if matched > 0 {
			emit(i, matched)
			i = matched
			continue
		}

		if maxDigits > 0 && isNumberRune(r) {
			k := i + 1
			for k < n && k-i < maxDigits && isNumberRune(rs[k]) {
				k++
			}
			emit(i, k)
			i = k
			continue
		}

		p := i
		if r == ' ' {
			p = i + 1
		}
		if p < n && isPunct(rs[p]) {
			k := p
			for k < n && isPunct(rs[k]) {
				k++
			}
			for k < n && (isNewlineRune(rs[k]) || (!flintPunct && rs[k] == '/')) {
				k++
			}
			emit(i, k)
			i = k
			continue
		}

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

func isFlintCJKKana(r rune) bool {
	return (r >= 0x4e00 && r <= 0x9fa5) || (r >= 0x3040 && r <= 0x309f) || (r >= 0x30a0 && r <= 0x30ff)
}

// splitFlint walks RecursiveSI/flint's three-stage Split sequence.
func splitFlint(s string) []string {
	if s == "" {
		return nil
	}
	rs, off, s := runeOffsets(s)
	n := len(rs)
	out := make([]string, 0, n/3+1)
	spanStart := 0
	flushSpan := func(end int) {
		if end > spanStart {
			out = append(out, splitO200kVariant(s[off[spanStart]:off[end]], true, 0, true)...)
		}
	}
	for i := 0; i < n; {
		r := rs[i]
		if isNumberRune(r) {
			flushSpan(i)
			k := i + 1
			for k < n && k-i < 3 && isNumberRune(rs[k]) {
				k++
			}
			out = append(out, s[off[i]:off[k]])
			i = k
			spanStart = i
			continue
		}
		if isFlintCJKKana(r) {
			flushSpan(i)
			k := i + 1
			for k < n && isFlintCJKKana(rs[k]) {
				k++
			}
			out = append(out, s[off[i]:off[k]])
			i = k
			spanStart = i
			continue
		}
		i++
	}
	flushSpan(n)
	return out
}

// canonSplit normalizes incidental whitespace differences between spellings
// of the same alternation.
func canonSplit(re string) string {
	r := strings.ReplaceAll(re, "\n", "")
	r = strings.ReplaceAll(r, "\t", "")
	return r
}

// classifySplit names the alternation a Split regex expresses, or shapeUnknown.
func classifySplit(re string) splitShape {
	c := canonSplit(re)
	if c == "" {
		return shapeUnknown
	}
	o200kCase := strings.Contains(c, `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`)
	o200kAttached := strings.Contains(c, `+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`)
	qwen35Marks := strings.Contains(c, `[\p{L}\p{M}]+`) && strings.Contains(c, `[^\s\p{L}\p{M}\p{N}]+`)
	if qwen35Marks {
		// Only the exact Qwen3.5 digit clause is the registered shape; a
		// mark-aware alternation with a different digit cap must decline
		// instead of falling through to the plain cl100k walker.
		if strings.HasPrefix(c, `(?i:'s|'t|'re|'ve|'m|'ll|'d)|`) && strings.Contains(c, `|\p{N}|`) {
			return shapeQwen35
		}
		return shapeUnknown
	}
	switch {
	case o200kCase && o200kAttached:
		if strings.Contains(c, ` ?[\p{P}\p{S}]+[\r\n]*|`) {
			return shapeFlint
		}
		return shapeO200k
	case o200kCase && !o200kAttached && strings.Contains(c, `|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*`):
		return shapeTekken
	case strings.HasPrefix(c, `(?i:'s|'t|'re|'ve|'m|'ll|'d)|`):
		return shapeCl100k
	case strings.Contains(c, ` ?\p{L}+`) && strings.HasPrefix(c, `'s|'t|'re|'ve|'m|'ll|'d|`):
		return shapeGPT2Original
	}
	return shapeUnknown
}

// digitRunCap reads the pre-tokenizer's digit-run cap from its regex:
// \p{N}{1,N} -> N, a bare \p{N} -> 1.
func digitRunCap(pattern string) int {
	const marker = `\p{N}{1,`
	for {
		i := strings.Index(pattern, marker)
		if i < 0 {
			return 1
		}
		rest := pattern[i+len(marker):]
		j := 0
		for j < len(rest) && rest[j] >= '0' && rest[j] <= '9' {
			j++
		}
		if j > 0 && j < len(rest) && rest[j] == '}' {
			if n, err := strconv.Atoi(rest[:j]); err == nil && n >= 1 {
				return n
			}
		}
		pattern = rest
	}
}
