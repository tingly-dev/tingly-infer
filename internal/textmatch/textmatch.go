// Package textmatch compares small-model answers with expected text
// tolerantly. Greedy output of tiny models varies with numerics (another
// CPU, Metal, CUDA, a llama.cpp upgrade) in case, spacing, punctuation,
// Markdown emphasis, full-width forms and whether the answer is restated, so
// tests and eval checks that ask a model to echo a value match it with Echoes
// instead of byte equality. See .design/eval.md ("Deterministic cases").
package textmatch

import (
	"strings"
	"unicode"
)

// Normalize folds text for tolerant comparison: full-width ASCII forms and
// the ideographic space become ASCII, letters are lower-cased, punctuation
// (including Markdown emphasis, quotes and CJK punctuation) becomes a space,
// and runs of whitespace collapse to one space. A '.', ',', '-' or '/'
// between two digits is kept, so "2.5" and "2-1" stay intact. Symbols such as
// + = $ are kept.
func Normalize(s string) string {
	rs := []rune(s)
	for i, r := range rs {
		switch {
		case r >= 0xFF01 && r <= 0xFF5E:
			rs[i] = r - 0xFEE0
		case r == 0x3000:
			rs[i] = ' '
		}
	}
	var b strings.Builder
	b.Grow(len(s))
	space := true
	for i, r := range rs {
		r = unicode.ToLower(r)
		if strings.ContainsRune(".,-/", r) && i > 0 && i+1 < len(rs) && unicode.IsDigit(rs[i-1]) && unicode.IsDigit(rs[i+1]) {
			b.WriteRune(r)
			continue
		}
		if unicode.IsPunct(r) || unicode.IsSpace(r) {
			if !space {
				b.WriteByte(' ')
				space = true
			}
			continue
		}
		b.WriteRune(r)
		space = false
	}
	return strings.TrimSuffix(b.String(), " ")
}

// Echoes reports whether text contains any of the accepted values after
// Normalize, as a whole word: "The answer is **2**." echoes "2", "12" does
// not. Next to CJK text no word boundary is needed ("答案是2" echoes "2",
// "北京市" echoes "北京"). List spelling variants (for example "北京" and
// "Beijing") as separate values. Empty values never match.
func Echoes(text string, values ...string) bool {
	t := Normalize(text)
	for _, v := range values {
		if w := Normalize(v); w != "" && containsWord(t, w) {
			return true
		}
	}
	return false
}

// Equals reports whether text is one of the values after Normalize, so a
// restatement does not pass ("Paris." equals "paris"; "It is Paris" does
// not).
func Equals(text string, values ...string) bool {
	t := Normalize(text)
	for _, v := range values {
		if w := Normalize(v); w != "" && t == w {
			return true
		}
	}
	return false
}

func containsWord(t, w string) bool {
	first, last := []rune(w)[0], lastRune(w)
	for from := 0; ; {
		i := strings.Index(t[from:], w)
		if i < 0 {
			return false
		}
		i += from
		end := i + len(w)
		before, after := lastRune(t[:i]), firstRune(t[end:])
		if !joins(before, first) && !joins(last, after) && !decimal(t[:i], first, last, t[end:]) {
			return true
		}
		from = i + len(string(first))
	}
}

// joins reports whether two adjacent runes would continue one word, so a
// match ending or starting between them is not a whole-word match.
func joins(a, b rune) bool {
	return word(a) && word(b) && !cjk(a) && !cjk(b)
}

// decimal reports whether a digit match is part of a longer number such as
// 2.5 or 1,000 (Normalize keeps those separators) or an operand of an
// arithmetic expression such as 2+1 or 1×2. A result after "=" is not an
// operand, so "1+1=2" still echoes "2".
func decimal(before string, first, last rune, after string) bool {
	if unicode.IsDigit(last) {
		a := strings.TrimPrefix(after, " ")
		if r := firstRune(a); operator(r) || ((r == '.' || r == ',') && unicode.IsDigit(firstRune(a[1:]))) {
			return true
		}
	}
	if unicode.IsDigit(first) {
		b := strings.TrimSuffix(before, " ")
		if r := lastRune(b); operator(r) || ((r == '.' || r == ',') && unicode.IsDigit(lastRune(b[:len(b)-1]))) {
			return true
		}
	}
	return false
}

// operator reports arithmetic operators Normalize keeps between operands.
func operator(r rune) bool {
	return strings.ContainsRune("+-*/×÷^", r)
}

func word(r rune) bool { return r != 0 && (unicode.IsLetter(r) || unicode.IsDigit(r)) }

func cjk(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul)
}

func firstRune(s string) rune {
	for _, r := range s {
		return r
	}
	return 0
}

func lastRune(s string) rune {
	r := []rune(s)
	if len(r) == 0 {
		return 0
	}
	return r[len(r)-1]
}
