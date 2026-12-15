package gbnf

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// maxPatternRepeat bounds an explicit {m,n} quantifier so a schema cannot
// explode the generated grammar.
const maxPatternRepeat = 256

// compilePattern turns the anchored subset of ECMA-262 patterns that SDKs
// emit into a GBNF fragment over the raw characters of a JSON string value.
//
// Supported: literals, '.', character classes (including \d \w \D \W \S),
// groups, and the * + ? {m} {m,} {m,n} quantifiers. The pattern must be fully
// anchored with ^ and $. Characters a JSON string cannot hold unescaped
// (quote, backslash, controls) are subtracted from every class, so the
// fragment never admits text that would break the surrounding JSON.
func (c *compiler) compilePattern(pattern, path string) (string, error) {
	runes := []rune(pattern)
	if len(runes) < 2 || runes[0] != '^' || runes[len(runes)-1] != '$' {
		return "", fmt.Errorf(`schema at %s has a "pattern" that is not anchored: only ^...$ expressions compile to a grammar`, path)
	}
	parser := &patternParser{src: runes[1 : len(runes)-1], path: path}
	node, err := parser.parseAlternation()
	if err != nil {
		return "", err
	}
	if parser.pos != len(parser.src) {
		return "", parser.fail("unexpected %q", string(parser.src[parser.pos]))
	}
	return c.renderPattern(node)
}

type reKind int

const (
	reLiteral reKind = iota
	reClass
	reSequence
	reAlternation
	reRepeat
)

type reNode struct {
	kind     reKind
	char     rune
	class    charClass
	subs     []*reNode
	min, max int // max == -1 is unbounded
}

type runeRange struct{ lo, hi rune }

type charClass struct {
	neg    bool
	ranges []runeRange
}

type patternParser struct {
	src  []rune
	pos  int
	path string
}

func (p *patternParser) fail(format string, args ...any) error {
	return fmt.Errorf(`schema at %s has an unsupported "pattern": `+format,
		append([]any{p.path}, args...)...)
}

func (p *patternParser) peek() (rune, bool) {
	if p.pos >= len(p.src) {
		return 0, false
	}
	return p.src[p.pos], true
}

func (p *patternParser) eat(r rune) bool {
	if p.pos < len(p.src) && p.src[p.pos] == r {
		p.pos++
		return true
	}
	return false
}

func (p *patternParser) parseAlternation() (*reNode, error) {
	first, err := p.parseSequence()
	if err != nil {
		return nil, err
	}
	nodes := []*reNode{first}
	for p.eat('|') {
		next, err := p.parseSequence()
		if err != nil {
			return nil, err
		}
		nodes = append(nodes, next)
	}
	if len(nodes) == 1 {
		return first, nil
	}
	return &reNode{kind: reAlternation, subs: nodes}, nil
}

func (p *patternParser) parseSequence() (*reNode, error) {
	var nodes []*reNode
	for {
		r, ok := p.peek()
		if !ok || r == ')' || r == '|' {
			break
		}
		node, err := p.parseRepeat()
		if err != nil {
			return nil, err
		}
		nodes = append(nodes, node)
	}
	if len(nodes) == 1 {
		return nodes[0], nil
	}
	return &reNode{kind: reSequence, subs: nodes}, nil
}

func (p *patternParser) parseRepeat() (*reNode, error) {
	atom, err := p.parseAtom()
	if err != nil {
		return nil, err
	}
	r, ok := p.peek()
	if !ok {
		return atom, nil
	}
	min, max := 0, 0
	switch r {
	case '*':
		p.pos++
		min, max = 0, -1
	case '+':
		p.pos++
		min, max = 1, -1
	case '?':
		p.pos++
		min, max = 0, 1
	case '{':
		if min, max, err = p.parseBraces(); err != nil {
			return nil, err
		}
	default:
		return atom, nil
	}
	return &reNode{kind: reRepeat, subs: []*reNode{atom}, min: min, max: max}, nil
}

func (p *patternParser) parseBraces() (int, int, error) {
	p.pos++ // '{'
	read := func() (int, bool, error) {
		start := p.pos
		for p.pos < len(p.src) && p.src[p.pos] >= '0' && p.src[p.pos] <= '9' {
			p.pos++
		}
		if start == p.pos {
			return 0, false, nil
		}
		n, err := strconv.Atoi(string(p.src[start:p.pos]))
		if err != nil || n > maxPatternRepeat {
			return 0, false, p.fail("repetition count is too large")
		}
		return n, true, nil
	}
	min, ok, err := read()
	if err != nil {
		return 0, 0, err
	}
	if !ok {
		return 0, 0, p.fail("empty repetition")
	}
	max := min
	if p.eat(',') {
		if p.peek2('}') {
			max = -1
		} else {
			if max, ok, err = read(); err != nil {
				return 0, 0, err
			}
			if !ok {
				return 0, 0, p.fail("malformed repetition")
			}
		}
	}
	if !p.eat('}') {
		return 0, 0, p.fail("unclosed repetition")
	}
	if max >= 0 && max < min {
		return 0, 0, p.fail("repetition maximum is below its minimum")
	}
	return min, max, nil
}

func (p *patternParser) peek2(r rune) bool {
	i := p.pos
	if i < len(p.src) && p.src[i] == ',' {
		i++
	}
	return i < len(p.src) && p.src[i] == r
}

func (p *patternParser) parseAtom() (*reNode, error) {
	r, ok := p.peek()
	if !ok {
		return nil, p.fail("unexpected end")
	}
	switch r {
	case '(':
		p.pos++
		if p.eat('?') {
			if !p.eat(':') {
				return nil, p.fail("only (?:...) groups are supported")
			}
		}
		inner, err := p.parseAlternation()
		if err != nil {
			return nil, err
		}
		if !p.eat(')') {
			return nil, p.fail("unclosed group")
		}
		return inner, nil
	case '[':
		p.pos++
		return p.parseClass()
	case '.':
		p.pos++
		return &reNode{kind: reClass, class: charClass{neg: true, ranges: []runeRange{
			{'\n', '\n'}, {'\r', '\r'}, {0x2028, 0x2029},
		}}}, nil
	case '\\':
		p.pos++
		class, err := p.parseEscape()
		if err != nil {
			return nil, err
		}
		return &reNode{kind: reClass, class: class}, nil
	case '^', '$':
		return nil, p.fail("anchors are only supported at the edges")
	case '*', '+', '?', '{':
		return nil, p.fail("quantifier without an atom")
	}
	p.pos++
	if err := checkRawRune(r); err != nil {
		return nil, p.fail("%v", err)
	}
	return &reNode{kind: reLiteral, char: r}, nil
}

// parseEscape reads an escape outside a character class.
func (p *patternParser) parseEscape() (charClass, error) {
	r, ok := p.peek()
	if !ok {
		return charClass{}, p.fail("dangling escape")
	}
	p.pos++
	switch r {
	case 'd':
		return charClass{ranges: []runeRange{{'0', '9'}}}, nil
	case 'w':
		return charClass{ranges: wordRanges()}, nil
	case 's':
		return charClass{ranges: spaceRanges()}, nil
	case 'D':
		return charClass{neg: true, ranges: []runeRange{{'0', '9'}}}, nil
	case 'W':
		return charClass{neg: true, ranges: wordRanges()}, nil
	case 'S':
		return charClass{neg: true, ranges: spaceRanges()}, nil
	case 'x':
		return p.hexEscape(2)
	case 'u':
		return p.hexEscape(4)
	}
	if r >= '1' && r <= '9' {
		return charClass{}, p.fail("backreferences are not supported")
	}
	if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '0' {
		// An unknown letter or digit escape is not the character it names:
		// \n is a newline, not "n", and silently compiling the letter would
		// weaken the grammar. Only punctuation escapes are literals.
		return charClass{}, p.fail("unsupported escape \\%c", r)
	}
	if err := checkRawRune(r); err != nil {
		return charClass{}, p.fail("%v", err)
	}
	return charClass{ranges: []runeRange{{r, r}}}, nil
}

func (p *patternParser) hexEscape(width int) (charClass, error) {
	if p.pos+width > len(p.src) {
		return charClass{}, p.fail("short escape")
	}
	n, err := strconv.ParseInt(string(p.src[p.pos:p.pos+width]), 16, 32)
	if err != nil {
		return charClass{}, p.fail("malformed escape")
	}
	p.pos += width
	r := rune(n)
	if err := checkRawRune(r); err != nil {
		return charClass{}, p.fail("%v", err)
	}
	return charClass{ranges: []runeRange{{r, r}}}, nil
}

func (p *patternParser) parseClass() (*reNode, error) {
	class := charClass{neg: p.eat('^')}
	for {
		r, ok := p.peek()
		if !ok {
			return nil, p.fail("unclosed character class")
		}
		if r == ']' {
			p.pos++
			break
		}
		if r == '\\' {
			p.pos++
			inner, err := p.parseClassEscape()
			if err != nil {
				return nil, err
			}
			if inner.neg {
				if class.neg || len(class.ranges) > 0 || !p.classEnds() {
					return nil, p.fail(`a negated escape like \D must be the whole class`)
				}
				class.neg, class.ranges = true, inner.ranges
				continue
			}
			class.ranges = append(class.ranges, inner.ranges...)
			continue
		}
		p.pos++
		lo := r
		if p.pos+1 < len(p.src) && p.src[p.pos] == '-' && p.src[p.pos+1] != ']' {
			p.pos++
			hi, ok := p.peek()
			if !ok {
				return nil, p.fail("unclosed character range")
			}
			p.pos++
			if hi < lo {
				return nil, p.fail("character range is reversed")
			}
			class.ranges = append(class.ranges, runeRange{lo, hi})
			continue
		}
		class.ranges = append(class.ranges, runeRange{lo, lo})
	}
	if len(class.ranges) == 0 {
		return nil, p.fail("empty character class")
	}
	return &reNode{kind: reClass, class: class}, nil
}

// classEnds reports whether the current class closes immediately, which is
// the only place a negated escape can stand for the whole class.
func (p *patternParser) classEnds() bool {
	return p.pos < len(p.src) && p.src[p.pos] == ']'
}

func (p *patternParser) parseClassEscape() (charClass, error) {
	r, ok := p.peek()
	if !ok {
		return charClass{}, p.fail("dangling escape")
	}
	p.pos++
	switch r {
	case 'd':
		return charClass{ranges: []runeRange{{'0', '9'}}}, nil
	case 'w':
		return charClass{ranges: wordRanges()}, nil
	case 's':
		return charClass{ranges: spaceRanges()}, nil
	case 'D':
		return charClass{neg: true, ranges: []runeRange{{'0', '9'}}}, nil
	case 'W':
		return charClass{neg: true, ranges: wordRanges()}, nil
	case 'S':
		return charClass{neg: true, ranges: spaceRanges()}, nil
	case 'x':
		return p.hexEscape(2)
	case 'u':
		return p.hexEscape(4)
	}
	if r >= '1' && r <= '9' {
		return charClass{}, p.fail("backreferences are not supported")
	}
	if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '0' {
		// An unknown letter or digit escape is not the character it names:
		// \n is a newline, not "n", and silently compiling the letter would
		// weaken the grammar. Only punctuation escapes are literals.
		return charClass{}, p.fail("unsupported escape \\%c", r)
	}
	if err := checkRawRune(r); err != nil {
		return charClass{}, p.fail("%v", err)
	}
	return charClass{ranges: []runeRange{{r, r}}}, nil
}

func (c *compiler) renderPattern(node *reNode) (string, error) {
	switch node.kind {
	case reLiteral:
		return lit(string(node.char)), nil
	case reClass:
		return c.renderClass(node.class)
	case reSequence:
		if len(node.subs) == 0 {
			return `""`, nil
		}
		parts := make([]string, len(node.subs))
		for i, sub := range node.subs {
			p, err := c.renderPattern(sub)
			if err != nil {
				return "", err
			}
			parts[i] = p
		}
		return c.ruleNamed("re", strings.Join(parts, " ")), nil
	case reAlternation:
		parts := make([]string, len(node.subs))
		for i, sub := range node.subs {
			p, err := c.renderPattern(sub)
			if err != nil {
				return "", err
			}
			parts[i] = p
		}
		return c.ruleNamed("re", strings.Join(parts, " | ")), nil
	default: // reRepeat
		base, err := c.renderPattern(node.subs[0])
		if err != nil {
			return "", err
		}
		switch {
		case base == `""`, node.min == 0 && node.max == 0:
			return `""`, nil
		case node.min == 0 && node.max < 0:
			return base + "*", nil
		case node.min == 1 && node.max < 0:
			return base + "+", nil
		case node.min == 0 && node.max == 1:
			return base + "?", nil
		case node.max < 0:
			return fmt.Sprintf("%s{%d,}", base, node.min), nil
		case node.min == node.max:
			return fmt.Sprintf("%s{%d}", base, node.min), nil
		default:
			return fmt.Sprintf("%s{%d,%d}", base, node.min, node.max), nil
		}
	}
}

// jsonForbidden is the set of characters a JSON string cannot contain raw.
var jsonForbidden = []runeRange{{0x00, 0x1F}, {'"', '"'}, {'\\', '\\'}, {0x7F, 0x7F}}

func (c *compiler) renderClass(class charClass) (string, error) {
	ranges := normalizeRanges(class.ranges)
	if !class.neg {
		ranges = subtractRanges(ranges, jsonForbidden)
		if len(ranges) == 0 {
			return "", fmt.Errorf(`"pattern" only matches characters a JSON string cannot hold unescaped`)
		}
		return renderClassBody(false, ranges), nil
	}
	// A negated class excludes the pattern's runes and the characters JSON
	// cannot hold raw; it must stay negated, or the grammar would admit
	// exactly the complement of what the pattern means.
	return renderClassBody(true, normalizeRanges(append(ranges, jsonForbidden...))), nil
}

func renderClassBody(negated bool, ranges []runeRange) string {
	var b strings.Builder
	b.WriteByte('[')
	if negated {
		b.WriteByte('^')
	}
	for _, r := range ranges {
		writeClassRune(&b, r.lo)
		if r.hi != r.lo {
			b.WriteByte('-')
			writeClassRune(&b, r.hi)
		}
	}
	b.WriteByte(']')
	return b.String()
}

func writeClassRune(b *strings.Builder, r rune) {
	switch r {
	case '\\':
		b.WriteString(`\\`)
	case ']':
		b.WriteString(`\]`)
	case '-':
		b.WriteString(`\-`)
	case '^':
		b.WriteString(`\x5E`)
	default:
		if r < 0x20 || r == 0x7F {
			fmt.Fprintf(b, `\x%02X`, r)
		} else {
			b.WriteRune(r)
		}
	}
}

func wordRanges() []runeRange {
	return []runeRange{{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}}
}

func spaceRanges() []runeRange {
	return []runeRange{{0x09, 0x0D}, {0x20, 0x20}}
}

// checkRawRune rejects a character that cannot appear unescaped in JSON.
func checkRawRune(r rune) error {
	switch {
	case r == '"':
		return fmt.Errorf(`literal quote is not supported`)
	case r == '\\':
		return fmt.Errorf(`literal backslash is not supported`)
	case r < 0x20 || r == 0x7F:
		return fmt.Errorf("control character is not supported")
	}
	return nil
}

func normalizeRanges(ranges []runeRange) []runeRange {
	out := make([]runeRange, 0, len(ranges))
	for _, r := range ranges {
		if r.lo <= r.hi {
			out = append(out, r)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].lo < out[j].lo })
	merged := out[:0]
	for _, r := range out {
		if n := len(merged); n > 0 && r.lo <= merged[n-1].hi+1 {
			if r.hi > merged[n-1].hi {
				merged[n-1].hi = r.hi
			}
			continue
		}
		merged = append(merged, r)
	}
	return merged
}

// subtractRanges removes the cut ranges from src; both must be normalized.
func subtractRanges(src, cut []runeRange) []runeRange {
	var out []runeRange
	for _, s := range src {
		lo, hi := s.lo, s.hi
		for _, c := range cut {
			if c.hi < lo || c.lo > hi {
				continue
			}
			if c.lo > lo {
				out = append(out, runeRange{lo, c.lo - 1})
			}
			if c.hi >= hi {
				lo = hi + 1
				break
			}
			lo = c.hi + 1
		}
		if lo <= hi {
			out = append(out, runeRange{lo, hi})
		}
	}
	return out
}
