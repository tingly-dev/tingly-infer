// Package grammar runs GBNF grammars in Go for constrained decoding.
//
// The same GBNF text internal/gbnf produces for llama.cpp's native grammar
// sampler is parsed here and executed as an incremental byte-level recognizer,
// so a backend without a native grammar sampler (MLX, or any backend for
// response_format) enforces exactly the language the native path does.
//
// The recognizer follows llama.cpp's design (src/llama-grammar.cpp, MIT
// License, Copyright (c) 2023-2026 The ggml authors): a grammar compiles to
// flat element sequences, and a parse state is a set of stacks whose tops are
// the character classes that may come next. Stacks are interned linked lists
// and state sets are interned into a lazily built DFA over bytes, so a token
// mask walks a vocabulary trie with one cached transition per trie node and
// recurring states reuse their whole mask.
package grammar

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"
)

// maxRepeat bounds an explicit {m,n} count. Each repetition is expanded into
// rules; maxElems bounds the expansion as a whole.
const maxRepeat = 1024

// item is one parsed GBNF term before lowering.
type item struct {
	kind     itemKind
	text     []rune    // itemLiteral
	ranges   []rng     // itemClass
	negated  bool      // itemClass
	name     string    // itemRef
	alts     [][]*item // itemGroup
	sub      *item     // itemRepeat
	min, max int       // itemRepeat; max < 0 is unbounded
}

type itemKind uint8

const (
	itemLiteral itemKind = iota
	itemClass
	itemAny
	itemRef
	itemGroup
	itemRepeat
)

type parser struct {
	src string
	pos int
}

func (p *parser) errorf(format string, args ...any) error {
	line := 1 + strings.Count(p.src[:p.pos], "\n")
	return fmt.Errorf("grammar: line %d: %s", line, fmt.Sprintf(format, args...))
}

// space skips blanks and comments. Newlines end a rule unless nested inside
// parentheses or followed by a continuation line, as in llama.cpp.
func (p *parser) space(newlines bool) {
	for p.pos < len(p.src) {
		c := p.src[p.pos]
		switch {
		case c == ' ' || c == '\t':
			p.pos++
		case c == '#':
			for p.pos < len(p.src) && p.src[p.pos] != '\n' {
				p.pos++
			}
		case (c == '\n' || c == '\r') && newlines:
			p.pos++
		default:
			return
		}
	}
}

func isNameByte(c byte) bool {
	return c == '-' || c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
}

func (p *parser) name() string {
	start := p.pos
	for p.pos < len(p.src) && isNameByte(p.src[p.pos]) {
		p.pos++
	}
	return p.src[start:p.pos]
}

// parse reads every rule. Rule order is kept so errors are stable.
func parse(src string) (names []string, rules map[string][][]*item, err error) {
	p := &parser{src: src}
	rules = map[string][][]*item{}
	for {
		p.space(true)
		if p.pos >= len(p.src) {
			break
		}
		name := p.name()
		if name == "" {
			return nil, nil, p.errorf("expected a rule name")
		}
		p.space(false)
		if !strings.HasPrefix(p.src[p.pos:], "::=") {
			return nil, nil, p.errorf("expected ::= after %q", name)
		}
		p.pos += 3
		p.space(true)
		alts, err := p.alternatives(false)
		if err != nil {
			return nil, nil, err
		}
		if _, dup := rules[name]; dup {
			return nil, nil, p.errorf("rule %q is defined twice", name)
		}
		rules[name] = alts
		names = append(names, name)
		if p.pos < len(p.src) && p.src[p.pos] != '\n' && p.src[p.pos] != '\r' {
			return nil, nil, p.errorf("unexpected %q", p.src[p.pos])
		}
	}
	return names, rules, nil
}

func (p *parser) alternatives(nested bool) ([][]*item, error) {
	var alts [][]*item
	for {
		seq, err := p.sequence(nested)
		if err != nil {
			return nil, err
		}
		alts = append(alts, seq)
		p.space(nested)
		if p.pos < len(p.src) && p.src[p.pos] == '|' {
			p.pos++
			continue
		}
		return alts, nil
	}
}

func (p *parser) sequence(nested bool) ([]*item, error) {
	var seq []*item
	for {
		p.space(nested)
		// A newline followed by indentation or a '|' continues the rule.
		if !nested && p.pos < len(p.src) && (p.src[p.pos] == '\n' || p.src[p.pos] == '\r') {
			save := p.pos
			p.space(true)
			if p.pos >= len(p.src) || p.src[p.pos] != '|' {
				p.pos = save
			}
			return seq, nil
		}
		if p.pos >= len(p.src) {
			return seq, nil
		}
		c := p.src[p.pos]
		var it *item
		var err error
		switch {
		case c == '"':
			p.pos++
			var text []rune
			for p.pos < len(p.src) && p.src[p.pos] != '"' {
				r, err := p.char()
				if err != nil {
					return nil, err
				}
				text = append(text, r)
			}
			if p.pos >= len(p.src) {
				return nil, p.errorf("unterminated string literal")
			}
			p.pos++
			it = &item{kind: itemLiteral, text: text}
		case c == '[':
			if it, err = p.class(); err != nil {
				return nil, err
			}
		case c == '.':
			p.pos++
			it = &item{kind: itemAny}
		case c == '(':
			p.pos++
			alts, err := p.alternatives(true)
			if err != nil {
				return nil, err
			}
			p.space(true)
			if p.pos >= len(p.src) || p.src[p.pos] != ')' {
				return nil, p.errorf("expected )")
			}
			p.pos++
			it = &item{kind: itemGroup, alts: alts}
		case isNameByte(c):
			start := p.pos
			name := p.name()
			// The next rule starts here when this name is followed by ::=.
			save := p.pos
			p.space(false)
			if strings.HasPrefix(p.src[p.pos:], "::=") {
				p.pos = start
				return seq, nil
			}
			p.pos = save
			it = &item{kind: itemRef, name: name}
		case c == '*' || c == '+' || c == '?' || c == '{':
			if len(seq) == 0 {
				return nil, p.errorf("repetition %q without a preceding term", c)
			}
			last := seq[len(seq)-1]
			lo, hi, err := p.repeat()
			if err != nil {
				return nil, err
			}
			seq[len(seq)-1] = &item{kind: itemRepeat, sub: last, min: lo, max: hi}
			continue
		default:
			return seq, nil
		}
		seq = append(seq, it)
	}
}

func (p *parser) repeat() (int, int, error) {
	c := p.src[p.pos]
	p.pos++
	switch c {
	case '*':
		return 0, -1, nil
	case '+':
		return 1, -1, nil
	case '?':
		return 0, 1, nil
	}
	end := strings.IndexByte(p.src[p.pos:], '}')
	if end < 0 {
		return 0, 0, p.errorf("unterminated {")
	}
	body := strings.ReplaceAll(p.src[p.pos:p.pos+end], " ", "")
	p.pos += end + 1
	lo, hi, hasComma := body, body, false
	if i := strings.IndexByte(body, ','); i >= 0 {
		lo, hi, hasComma = body[:i], body[i+1:], true
	}
	minimum, err := strconv.Atoi(lo)
	if err != nil || minimum < 0 || minimum > maxRepeat {
		return 0, 0, p.errorf("invalid repetition {%s}", body)
	}
	if hasComma && hi == "" {
		return minimum, -1, nil
	}
	maximum, err := strconv.Atoi(hi)
	if err != nil || maximum < minimum || maximum > maxRepeat {
		return 0, 0, p.errorf("invalid repetition {%s}", body)
	}
	return minimum, maximum, nil
}

func (p *parser) class() (*item, error) {
	p.pos++ // [
	it := &item{kind: itemClass}
	if p.pos < len(p.src) && p.src[p.pos] == '^' {
		it.negated = true
		p.pos++
	}
	for {
		if p.pos >= len(p.src) {
			return nil, p.errorf("unterminated character class")
		}
		if p.src[p.pos] == ']' {
			p.pos++
			it.ranges = normalize(it.ranges)
			return it, nil
		}
		lo, err := p.char()
		if err != nil {
			return nil, err
		}
		hi := lo
		if p.pos+1 < len(p.src) && p.src[p.pos] == '-' && p.src[p.pos+1] != ']' {
			p.pos++
			if hi, err = p.char(); err != nil {
				return nil, err
			}
			if hi < lo {
				return nil, p.errorf("inverted range in character class")
			}
		}
		it.ranges = append(it.ranges, rng{lo, hi})
	}
}

// char reads one possibly escaped character of a literal or class.
func (p *parser) char() (rune, error) {
	c := p.src[p.pos]
	if c != '\\' {
		r, size := utf8.DecodeRuneInString(p.src[p.pos:])
		if r == utf8.RuneError && size <= 1 {
			return 0, p.errorf("invalid UTF-8")
		}
		p.pos += size
		return r, nil
	}
	p.pos++
	if p.pos >= len(p.src) {
		return 0, p.errorf("dangling escape")
	}
	c = p.src[p.pos]
	p.pos++
	switch c {
	case 'x':
		return p.hex(2)
	case 'u':
		return p.hex(4)
	case 'U':
		return p.hex(8)
	case 't':
		return '\t', nil
	case 'r':
		return '\r', nil
	case 'n':
		return '\n', nil
	case '\\', '"', '[', ']', '-', '^', '/':
		return rune(c), nil
	}
	return 0, p.errorf("unknown escape \\%c", c)
}

func (p *parser) hex(n int) (rune, error) {
	if p.pos+n > len(p.src) {
		return 0, p.errorf("short hex escape")
	}
	v, err := strconv.ParseUint(p.src[p.pos:p.pos+n], 16, 32)
	if err != nil || v > utf8.MaxRune {
		return 0, p.errorf("invalid hex escape")
	}
	p.pos += n
	return rune(v), nil
}

var errNoRoot = errors.New(`grammar: no "root" rule`)
