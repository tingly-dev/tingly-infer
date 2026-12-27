package grammar

import (
	"bytes"
	"math"
	"slices"
)

// Vocab is a token vocabulary prepared for masking: each id's surface bytes
// and a byte trie over them in preorder. Build it once per model and share
// it; it is immutable.
type Vocab struct {
	tokens [][]byte
	// Trie in preorder. Node i is reached by the byte label[i] from the
	// nearest earlier node at depth[i]-1; end[i] is one past its subtree.
	label []byte
	depth []uint16
	end   []int32
	// ids[off[i]:off[i+1]] are the tokens whose bytes end at node i.
	off     []int32
	ids     []int32
	maxLen  int
	wsOnly  []uint64 // tokens made only of JSON whitespace
	nonzero int      // tokens with surface bytes
}

// maxTokenLen bounds a token's bytes for the trie's depth field.
const maxTokenLen = math.MaxUint16

// NewVocab builds a vocabulary from per-id surface bytes. Ids with no bytes
// (control tokens, padding) are never admitted by a mask.
func NewVocab(tokens [][]byte) *Vocab {
	v := &Vocab{tokens: tokens, wsOnly: make([]uint64, (len(tokens)+63)/64)}
	order := make([]int32, 0, len(tokens))
	for id, b := range tokens {
		if len(b) == 0 || len(b) > maxTokenLen {
			continue
		}
		order = append(order, int32(id))
		v.maxLen = max(v.maxLen, len(b))
		if allSpace(b) {
			v.wsOnly[id/64] |= 1 << (id % 64)
		}
	}
	v.nonzero = len(order)
	slices.SortStableFunc(order, func(a, b int32) int { return bytes.Compare(tokens[a], tokens[b]) })
	var path []int32 // node index per depth-1
	var prev []byte
	closeTo := func(d int) {
		for len(path) > d {
			v.end[path[len(path)-1]] = int32(len(v.label))
			path = path[:len(path)-1]
		}
	}
	for _, id := range order {
		b := tokens[id]
		lcp := 0
		for lcp < len(prev) && lcp < len(b) && prev[lcp] == b[lcp] {
			lcp++
		}
		closeTo(lcp)
		for d := lcp; d < len(b); d++ {
			path = append(path, int32(len(v.label)))
			v.label = append(v.label, b[d])
			v.depth = append(v.depth, uint16(d+1))
			v.end = append(v.end, 0)
			v.off = append(v.off, int32(len(v.ids)))
		}
		// Ids are appended in node order because tokens are sorted, so
		// node i's ids are contiguous and start at off[i].
		v.ids = append(v.ids, id)
		prev = b
	}
	closeTo(0)
	v.off = append(v.off, int32(len(v.ids)))
	return v
}

// Len is the number of ids in the vocabulary.
func (v *Vocab) Len() int { return len(v.tokens) }

// Bytes returns token id's surface bytes, or nil outside the vocabulary.
func (v *Vocab) Bytes(id int) []byte {
	if id < 0 || id >= len(v.tokens) {
		return nil
	}
	return v.tokens[id]
}

func allSpace(b []byte) bool {
	for _, c := range b {
		if c != ' ' && c != '\t' && c != '\n' && c != '\r' {
			return false
		}
	}
	return len(b) > 0
}

// maxMasks bounds the per-state mask cache.
const maxMasks = 64

// Masker masks logits to the tokens a grammar admits. Its Process method has
// the decoder's LogitProcessor shape. A Masker follows one sequence and is not
// safe for concurrent use.
type Masker struct {
	g         *Grammar
	v         *Vocab
	e         *engine
	cur       int32
	committed int
	isStop    []bool
	stopAtEnd bool
	masks     map[int32][]uint64
	scratch   []int32 // walk state per trie depth
}

// NewMasker returns a masker at the start of g. stopIDs are end tokens: they
// are admitted only once the output is a complete sentence.
func NewMasker(g *Grammar, v *Vocab, stopIDs []int) *Masker {
	m := &Masker{g: g, v: v, e: newEngine(g), masks: map[int32][]uint64{}, scratch: make([]int32, v.maxLen+1)}
	n := v.Len()
	for _, id := range stopIDs {
		n = max(n, id+1)
	}
	m.isStop = make([]bool, n)
	for _, id := range stopIDs {
		if id >= 0 {
			m.isStop[id] = true
		}
	}
	m.cur = m.e.start()
	return m
}

// StopWhenComplete also masks whitespace-only tokens once the output is
// complete, so a finished document ends with a stop token instead of padding.
// Tokens that extend the sentence stay admitted: complete means the output
// may end, not that it must.
func (m *Masker) StopWhenComplete() *Masker { m.stopAtEnd = true; return m }

// CanEnd reports whether the committed output is a complete sentence.
func (m *Masker) CanEnd() bool { return m.cur >= 0 && m.e.states[m.cur].canEnd }

// Failed reports whether a committed token was outside the grammar, for
// example a token another processor forced. A failed masker admits only
// stop tokens.
func (m *Masker) Failed() bool { return m.cur < 0 }

// Commit advances over one generated token.
func (m *Masker) Commit(id int) {
	if m.cur < 0 || m.stop(id) {
		return
	}
	m.cur = m.e.walk(m.cur, m.v.Bytes(id))
}

func (m *Masker) stop(id int) bool { return id >= 0 && id < len(m.isStop) && m.isStop[id] }

// Process folds newly generated tokens into the grammar, then sets every
// logit the grammar does not admit to -Inf.
func (m *Masker) Process(generated []int, logits []float32) {
	for ; m.committed < len(generated); m.committed++ {
		m.Commit(generated[m.committed])
	}
	if m.cur >= 0 {
		var flushed bool
		if m.cur, flushed = m.e.flush(m.cur); flushed {
			clear(m.masks)
		}
	}
	neg := float32(math.Inf(-1))
	if m.cur < 0 {
		for id := range logits {
			if !m.stop(id) {
				logits[id] = neg
			}
		}
		return
	}
	allowed := m.mask(m.cur)
	canEnd := m.e.states[m.cur].canEnd
	dropSpace := canEnd && m.stopAtEnd
	for id := range logits {
		if m.stop(id) {
			if !canEnd {
				logits[id] = neg
			}
			continue
		}
		if id >= m.v.Len() || allowed[id/64]&(1<<(id%64)) == 0 ||
			(dropSpace && m.v.wsOnly[id/64]&(1<<(id%64)) != 0) {
			logits[id] = neg
		}
	}
}

// Allowed returns the ids the grammar admits next, ignoring stop handling.
func (m *Masker) Allowed() []int {
	if m.cur < 0 {
		return nil
	}
	bits := m.mask(m.cur)
	var out []int
	for id := range m.v.Len() {
		if bits[id/64]&(1<<(id%64)) != 0 && !m.stop(id) {
			out = append(out, id)
		}
	}
	return out
}

// mask returns the admitted-token bitset for state id, walking the trie once
// per state.
func (m *Masker) mask(id int32) []uint64 {
	if bits, ok := m.masks[id]; ok {
		return bits
	}
	v := m.v
	bits := make([]uint64, (v.Len()+63)/64)
	at := m.scratch
	at[0] = id
	for i := 0; i < len(v.label); {
		d := v.depth[i]
		s := m.e.step(at[d-1], v.label[i])
		if s < 0 {
			i = int(v.end[i])
			continue
		}
		at[d] = s
		for _, tok := range v.ids[v.off[i]:v.off[i+1]] {
			bits[tok/64] |= 1 << (tok % 64)
		}
		i++
	}
	if len(m.masks) >= maxMasks {
		clear(m.masks)
	}
	m.masks[id] = bits
	return bits
}
