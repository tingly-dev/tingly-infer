package grammar

import (
	"fmt"
	"sort"
	"unicode/utf8"
)

// rng is an inclusive range of code points.
type rng struct{ lo, hi rune }

type elemKind uint8

const (
	elemEnd  elemKind = iota // end of an alternative
	elemChar                 // one code point from a class
	elemRef                  // a rule reference
)

type elem struct {
	kind    elemKind
	negated bool
	ref     int32
	ranges  []rng
}

// matches reports whether code point r is in the class.
func (e *elem) matches(r rune) bool {
	in := false
	for _, x := range e.ranges {
		if r < x.lo {
			break
		}
		if r <= x.hi {
			in = true
			break
		}
	}
	return in != e.negated
}

// overlaps reports whether any code point in [lo,hi] is in the class.
func (e *elem) overlaps(lo, hi rune) bool {
	if !e.negated {
		for _, x := range e.ranges {
			if x.lo <= hi && lo <= x.hi {
				return true
			}
		}
		return false
	}
	// Negated: some point of [lo,hi] is outside every range.
	next := lo
	for _, x := range e.ranges {
		if x.hi < next {
			continue
		}
		if x.lo > next {
			return true
		}
		next = x.hi + 1
		if next > hi {
			return false
		}
	}
	return next <= hi
}

func normalize(rs []rng) []rng {
	sort.Slice(rs, func(i, j int) bool { return rs[i].lo < rs[j].lo })
	out := rs[:0]
	for _, r := range rs {
		if n := len(out); n > 0 && r.lo <= out[n-1].hi+1 {
			out[n-1].hi = max(out[n-1].hi, r.hi)
			continue
		}
		out = append(out, r)
	}
	return out
}

// Grammar is a compiled GBNF grammar. It is immutable and safe to share
// between goroutines; per-sequence state lives in a Matcher or Masker.
type Grammar struct {
	code  []elem    // all alternatives, each closed by elemEnd
	rules [][]int32 // rule id -> start offsets of its alternatives
	root  int32
}

// maxElems bounds the lowered grammar. Stacked repetitions multiply
// (x{1024}{1024}), so each count's own bound is not enough.
const maxElems = 1 << 20

type lowerer struct {
	elems int
	g     *Grammar
	ids   map[string]int32
	alts  [][][]elem // rule id -> alternatives under construction
	names []string
}

// Parse compiles GBNF text whose start rule is "root".
func Parse(src string) (*Grammar, error) {
	names, rules, err := parse(src)
	if err != nil {
		return nil, err
	}
	if _, ok := rules["root"]; !ok {
		return nil, errNoRoot
	}
	l := &lowerer{g: &Grammar{}, ids: map[string]int32{}}
	for _, n := range names {
		l.newRule(n)
	}
	for _, n := range names {
		id := l.ids[n]
		for _, seq := range rules[n] {
			body, err := l.sequence(seq)
			if err != nil {
				return nil, err
			}
			l.alts[id] = append(l.alts[id], body)
		}
	}
	for id, alts := range l.alts {
		starts := make([]int32, 0, len(alts))
		for _, a := range alts {
			starts = append(starts, int32(len(l.g.code)))
			l.g.code = append(l.g.code, a...)
			l.g.code = append(l.g.code, elem{kind: elemEnd})
		}
		l.g.rules = append(l.g.rules, starts)
		_ = id
	}
	l.g.root = l.ids["root"]
	if err := l.checkLeftRecursion(); err != nil {
		return nil, err
	}
	return l.g, nil
}

func (l *lowerer) newRule(name string) int32 {
	id := int32(len(l.alts))
	l.alts = append(l.alts, nil)
	l.names = append(l.names, name)
	if name != "" {
		l.ids[name] = id
	}
	return id
}

func (l *lowerer) sequence(seq []*item) ([]elem, error) {
	var out []elem
	for _, it := range seq {
		es, err := l.item(it)
		if err != nil {
			return nil, err
		}
		out = append(out, es...)
	}
	return out, nil
}

// item lowers one term to the elements that match it inline.
func (l *lowerer) item(it *item) ([]elem, error) {
	switch it.kind {
	case itemLiteral:
		out := make([]elem, len(it.text))
		for i, r := range it.text {
			out[i] = elem{kind: elemChar, ranges: []rng{{r, r}}}
		}
		return out, nil
	case itemClass:
		return []elem{{kind: elemChar, negated: it.negated, ranges: it.ranges}}, nil
	case itemAny:
		return []elem{{kind: elemChar, ranges: []rng{{0, utf8.MaxRune}}}}, nil
	case itemRef:
		id, ok := l.ids[it.name]
		if !ok {
			return nil, fmt.Errorf("grammar: undefined rule %q", it.name)
		}
		return []elem{{kind: elemRef, ref: id}}, nil
	case itemGroup:
		id := l.newRule("")
		for _, seq := range it.alts {
			body, err := l.sequence(seq)
			if err != nil {
				return nil, err
			}
			l.alts[id] = append(l.alts[id], body)
		}
		return []elem{{kind: elemRef, ref: id}}, nil
	case itemRepeat:
		return l.repeat(it)
	}
	return nil, fmt.Errorf("grammar: unknown term")
}

// repeat expands x{min,max} into min copies followed by right-recursive
// rules, the same rewrite llama.cpp applies.
func (l *lowerer) repeat(it *item) ([]elem, error) {
	sub, err := l.item(it.sub)
	if err != nil {
		return nil, err
	}
	copies := it.min + 1
	if it.max > it.min {
		copies = it.max + 1
	}
	if l.elems += len(sub) * copies; l.elems > maxElems {
		return nil, fmt.Errorf("grammar: repetitions expand past %d elements", maxElems)
	}
	var out []elem
	for range it.min {
		out = append(out, sub...)
	}
	if it.max < 0 {
		// star ::= sub star | ε
		id := l.newRule("")
		body := append(append([]elem{}, sub...), elem{kind: elemRef, ref: id})
		l.alts[id] = [][]elem{body, nil}
		return append(out, elem{kind: elemRef, ref: id}), nil
	}
	// opt_k ::= sub opt_{k+1} | ε, nested max-min deep.
	var next []elem
	for range it.max - it.min {
		id := l.newRule("")
		body := append(append([]elem{}, sub...), next...)
		l.alts[id] = [][]elem{body, nil}
		next = []elem{{kind: elemRef, ref: id}}
	}
	return append(out, next...), nil
}

// checkLeftRecursion rejects a rule that can reach itself without consuming
// input. The recognizer expands references eagerly, so such a grammar would
// never terminate.
func (l *lowerer) checkLeftRecursion() error {
	g := l.g
	nullable := make([]bool, len(g.rules))
	for changed := true; changed; {
		changed = false
		for id, starts := range g.rules {
			if nullable[id] {
				continue
			}
			for _, s := range starts {
				if g.nullableFrom(s, nullable) {
					nullable[id], changed = true, true
					break
				}
			}
		}
	}
	// state: 0 unvisited, 1 on the path, 2 done.
	state := make([]uint8, len(g.rules))
	var visit func(id int32) error
	visit = func(id int32) error {
		switch state[id] {
		case 1:
			name := l.names[id]
			if name == "" {
				name = "(anonymous)"
			}
			return fmt.Errorf("grammar: rule %s is left-recursive", name)
		case 2:
			return nil
		}
		state[id] = 1
		for _, s := range g.rules[id] {
			for p := s; g.code[p].kind != elemEnd; p++ {
				e := g.code[p]
				if e.kind == elemChar {
					break
				}
				if err := visit(e.ref); err != nil {
					return err
				}
				if !nullable[e.ref] {
					break
				}
			}
		}
		state[id] = 2
		return nil
	}
	for id := range g.rules {
		if err := visit(int32(id)); err != nil {
			return err
		}
	}
	return nil
}

func (g *Grammar) nullableFrom(p int32, nullable []bool) bool {
	for ; g.code[p].kind != elemEnd; p++ {
		e := g.code[p]
		if e.kind == elemChar || !nullable[e.ref] {
			return false
		}
	}
	return true
}
