package grammar

import (
	"encoding/binary"
	"slices"
	"unicode/utf8"
)

// node is one frame of an interned parse stack: pos is the element to match
// (a character class at the top, a continuation below), parent the frame to
// resume after the current alternative ends. A nil stack is a complete parse.
type node struct {
	pos    int32
	id     uint32
	parent *node
}

type nodeKey struct {
	pos    int32
	parent *node
}

// state is one DFA state: a set of stacks plus the bytes of a code point
// that is not complete yet.
type state struct {
	stacks  []*node
	partial []byte
	canEnd  bool
	// next is filled lazily: 0 unknown, -1 dead, otherwise id+1.
	next *[256]int32
}

const dead int32 = -1

// maxStates bounds the DFA before its caches are flushed. A walk may add
// states past the bound; the flush happens between walks.
const maxStates = 1 << 14

// engine is the lazily built DFA for one grammar. It is not safe for
// concurrent use.
type engine struct {
	g      *Grammar
	nodes  map[nodeKey]*node
	nextID uint32
	states []*state
	index  map[string]int32
	// scratch for expansion
	seen map[*node]struct{}
	key  []byte
}

func newEngine(g *Grammar) *engine {
	e := &engine{g: g}
	e.reset()
	return e
}

func (e *engine) reset() {
	e.nodes = map[nodeKey]*node{}
	e.states = e.states[:0]
	e.index = map[string]int32{}
	e.seen = map[*node]struct{}{}
}

func (e *engine) intern(pos int32, parent *node) *node {
	k := nodeKey{pos, parent}
	if n, ok := e.nodes[k]; ok {
		return n
	}
	e.nextID++
	n := &node{pos: pos, id: e.nextID, parent: parent}
	e.nodes[k] = n
	return n
}

// expand appends every stack reachable from matching position pos with the
// given continuation, until each top is a character class or the stack is
// empty.
func (e *engine) expand(pos int32, parent *node, out []*node) []*node {
	el := &e.g.code[pos]
	switch el.kind {
	case elemEnd:
		if parent == nil {
			return e.add(nil, out)
		}
		return e.expand(parent.pos, parent.parent, out)
	case elemChar:
		return e.add(e.intern(pos, parent), out)
	}
	// A reference that ends its alternative resumes the parent directly, as
	// llama.cpp does: right recursion (x*, x+) then keeps a constant stack
	// instead of one frame per repetition.
	cont := parent
	if e.g.code[pos+1].kind != elemEnd {
		cont = e.intern(pos+1, parent)
	}
	for _, start := range e.g.rules[el.ref] {
		out = e.expand(start, cont, out)
	}
	return out
}

func (e *engine) add(n *node, out []*node) []*node {
	if _, ok := e.seen[n]; ok {
		return out
	}
	e.seen[n] = struct{}{}
	return append(out, n)
}

// intern returns the id of the state with these stacks, creating it.
func (e *engine) state(stacks []*node, partial []byte) int32 {
	clear(e.seen)
	if len(stacks) == 0 {
		return dead
	}
	slices.SortFunc(stacks, func(a, b *node) int { return int(nodeID(a)) - int(nodeID(b)) })
	k := append(e.key[:0], partial...)
	k = append(k, byte(len(partial)))
	for _, n := range stacks {
		k = binary.LittleEndian.AppendUint32(k, nodeID(n))
	}
	e.key = k
	if id, ok := e.index[string(k)]; ok {
		return id
	}
	s := &state{stacks: stacks, partial: slices.Clone(partial)}
	if len(partial) == 0 {
		for _, n := range stacks {
			if n == nil {
				s.canEnd = true
			}
		}
	}
	id := int32(len(e.states))
	e.states = append(e.states, s)
	e.index[string(k)] = id
	return id
}

func nodeID(n *node) uint32 {
	if n == nil {
		return 0
	}
	return n.id
}

func (e *engine) start() int32 {
	var out []*node
	for _, s := range e.g.rules[e.g.root] {
		out = e.expand(s, nil, out)
	}
	return e.state(out, nil)
}

// step returns the state after byte b, or dead.
func (e *engine) step(id int32, b byte) int32 {
	s := e.states[id]
	if s.next != nil {
		if n := s.next[b]; n != 0 {
			if n < 0 {
				return dead
			}
			return n - 1
		}
	}
	n := e.compute(s, b)
	s = e.states[id]
	if s.next == nil {
		s.next = new([256]int32)
	}
	if n < 0 {
		s.next[b] = dead
	} else {
		s.next[b] = n + 1
	}
	return n
}

func (e *engine) compute(s *state, b byte) int32 {
	var buf [utf8.UTFMax]byte
	n := copy(buf[:], s.partial)
	if n >= utf8.UTFMax {
		return dead
	}
	buf[n] = b
	seq := buf[:n+1]
	if !utf8.FullRune(seq) {
		lo, hi, ok := partialRange(seq)
		if !ok {
			return dead
		}
		var keep []*node
		for _, st := range s.stacks {
			if st != nil && e.g.code[st.pos].overlaps(lo, hi) {
				keep = append(keep, st)
			}
		}
		return e.state(keep, seq)
	}
	r, size := utf8.DecodeRune(seq)
	if size != len(seq) || (r == utf8.RuneError && size == 1) {
		return dead
	}
	var out []*node
	for _, st := range s.stacks {
		if st == nil || !e.g.code[st.pos].matches(r) {
			continue
		}
		out = e.expand(st.pos+1, st.parent, out)
	}
	return e.state(out, nil)
}

// partialRange returns the code points an incomplete UTF-8 prefix can still
// become, rejecting prefixes no valid encoding starts with.
func partialRange(p []byte) (rune, rune, bool) {
	lead := p[0]
	var need int
	var lo rune
	switch {
	case lead&0xE0 == 0xC0:
		need, lo = 2, rune(lead&0x1F)
	case lead&0xF0 == 0xE0:
		need, lo = 3, rune(lead&0x0F)
	case lead&0xF8 == 0xF0:
		need, lo = 4, rune(lead&0x07)
	default:
		return 0, 0, false
	}
	for _, c := range p[1:] {
		if c&0xC0 != 0x80 {
			return 0, 0, false
		}
		lo = lo<<6 | rune(c&0x3F)
	}
	rest := need - len(p)
	hi := lo<<(6*rest) | (1<<(6*rest) - 1)
	lo <<= 6 * rest
	// Clamp to what an encoding of this length may hold (no overlongs,
	// surrogates or values past U+10FFFF).
	minFor := [...]rune{0, 0, 0x80, 0x800, 0x10000}[need]
	lo = max(lo, minFor)
	hi = min(hi, utf8.MaxRune)
	if need == 3 && lo >= 0xD800 && hi <= 0xDFFF {
		return 0, 0, false
	}
	if lo > hi {
		return 0, 0, false
	}
	return lo, hi, true
}

// walk advances id over bs, returning dead at the first rejected byte.
func (e *engine) walk(id int32, bs []byte) int32 {
	for _, b := range bs {
		if id = e.step(id, b); id < 0 {
			return dead
		}
	}
	return id
}

// flush drops the DFA when it grew past maxStates, keeping the current
// state. It returns the current state's new id and whether every other id
// was invalidated.
func (e *engine) flush(cur int32) (int32, bool) {
	if len(e.states) <= maxStates || cur < 0 {
		return cur, false
	}
	old := e.states[cur]
	e.reset()
	memo := map[*node]*node{}
	var copyNode func(n *node) *node
	copyNode = func(n *node) *node {
		if n == nil {
			return nil
		}
		if c, ok := memo[n]; ok {
			return c
		}
		c := e.intern(n.pos, copyNode(n.parent))
		memo[n] = c
		return c
	}
	stacks := make([]*node, len(old.stacks))
	for i, n := range old.stacks {
		stacks[i] = copyNode(n)
	}
	return e.state(stacks, old.partial), true
}

// Matcher is an incremental recognizer over one grammar.
type Matcher struct {
	e   *engine
	cur int32
}

// NewMatcher returns a matcher at the start of the grammar.
func (g *Grammar) NewMatcher() *Matcher {
	e := newEngine(g)
	return &Matcher{e: e, cur: e.start()}
}

// Try reports whether bs keeps the input a valid prefix, without advancing.
func (m *Matcher) Try(bs []byte) bool {
	return m.cur >= 0 && m.e.walk(m.cur, bs) >= 0
}

// Accept advances over bs and reports whether it was accepted. A rejected
// input leaves the matcher unchanged.
func (m *Matcher) Accept(bs []byte) bool {
	if m.cur < 0 {
		return false
	}
	next := m.e.walk(m.cur, bs)
	if next < 0 {
		return false
	}
	m.cur, _ = m.e.flush(next)
	return true
}

// CanEnd reports whether the input so far is a complete sentence.
func (m *Matcher) CanEnd() bool { return m.cur >= 0 && m.e.states[m.cur].canEnd }

// Reset returns the matcher to the start of the grammar, keeping the
// transitions it has already built.
func (m *Matcher) Reset() { m.cur, _ = m.e.flush(m.e.start()) }

// Match reports whether doc is a complete sentence of the grammar.
func (g *Grammar) Match(doc []byte) bool {
	m := g.NewMatcher()
	return m.Accept(doc) && m.CanEnd()
}
