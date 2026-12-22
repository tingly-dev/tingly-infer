package tokenizer

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
	"unicode/utf8"
)

// Byte-level BPE: the GPT-2 / Llama-3 / Qwen / SmolLM2 family.

// buildByteLevelTables reproduces GPT-2's bytes_to_unicode mapping: printable
// byte ranges map to themselves; every other byte gets a fresh codepoint from
// U+0100 upward in ascending byte order (space 0x20 -> U+0120 'Ġ', newline
// 0x0A -> U+010A 'Ċ').
func buildByteLevelTables() ([256]rune, map[rune]byte) {
	var enc [256]rune
	dec := make(map[rune]byte, 256)
	printable := func(b int) bool {
		return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
	}
	n := 0
	for b := range 256 {
		r := rune(b)
		if !printable(b) {
			r = rune(256 + n)
			n++
		}
		enc[b] = r
		dec[r] = byte(b)
	}
	return enc, dec
}

var byteLevelSyms = func() (syms [256]string) {
	enc, _ := buildByteLevelTables()
	for b, r := range enc {
		syms[b] = string(r)
	}
	return syms
}()

// bigram is a merge pair by text for pieces outside the vocabulary.
type bigram struct{ left, right string }

// mergeTable holds BPE merge ranks (lower merges first). Pairs of vocabulary
// pieces are keyed by packed ids; a pair containing a piece outside the vocab
// is keyed by text.
type mergeTable struct {
	byID  map[uint64]int32
	byStr map[bigram]int32
}

func newMergeTable(n int) mergeTable {
	return mergeTable{byID: make(map[uint64]int32, n)}
}

func (m *mergeTable) len() int { return len(m.byID) + len(m.byStr) }

// add records (left, right) at rank; a later duplicate replaces earlier, as
// list order does.
func (m *mergeTable) add(t *Tokenizer, left, right string, rank int32) {
	li, ri := t.pieceID(left), t.pieceID(right)
	if li < 0 || ri < 0 {
		if m.byStr == nil {
			m.byStr = map[bigram]int32{}
		}
		m.byStr[bigram{left, right}] = rank
		return
	}
	if m.byID == nil {
		m.byID = map[uint64]int32{}
	}
	m.byID[uint64(uint32(li))<<32|uint64(uint32(ri))] = rank
}

func (m *mergeTable) rank(li, ri int32, left, right string) (int32, bool) {
	if li >= 0 && ri >= 0 {
		r, ok := m.byID[uint64(uint32(li))<<32|uint64(uint32(ri))]
		return r, ok
	}
	if m.byStr == nil {
		return 0, false
	}
	r, ok := m.byStr[bigram{left, right}]
	return r, ok
}

// buildScoreRank turns SentencePiece token scores into a merge priority where
// rank 0 is the highest score; equal scores share a rank so the leftmost merge
// wins deterministically.
func buildScoreRank(scores []float32) []int32 {
	order := make([]int32, len(scores))
	for i := range order {
		order[i] = int32(i)
	}
	slices.SortFunc(order, func(a, b int32) int {
		return cmp.Or(cmp.Compare(scores[b], scores[a]), cmp.Compare(a, b))
	})
	rank := make([]int32, len(scores))
	for r, id := range order {
		if r > 0 && scores[id] == scores[order[r-1]] && !math.IsNaN(float64(scores[id])) {
			rank[id] = rank[order[r-1]]
		} else {
			rank[id] = int32(r)
		}
	}
	return rank
}

type mergeCand struct {
	key         int64
	left, right int32
}

type mergeNode struct {
	start, end int
	id         int32
	prev, next int32
	alive      bool
}

// mergeScratch is per-encode working memory, reused across pre-tokens so a
// prompt's thousands of short pieces do not each allocate it. One call owns it.
type mergeScratch struct {
	syms  []string
	nodes []mergeNode
	heap  []mergeCand
}

func pushCand(h []mergeCand, c mergeCand) []mergeCand {
	h = append(h, c)
	for j := len(h) - 1; ; {
		i := (j - 1) / 2
		if i == j || h[j].key >= h[i].key {
			break
		}
		h[i], h[j] = h[j], h[i]
		j = i
	}
	return h
}

func popCand(h []mergeCand) ([]mergeCand, mergeCand) {
	n := len(h) - 1
	h[0], h[n] = h[n], h[0]
	for i := 0; ; {
		j := 2*i + 1
		if j >= n {
			break
		}
		if r := j + 1; r < n && h[r].key < h[j].key {
			j = r
		}
		if h[j].key >= h[i].key {
			break
		}
		h[i], h[j] = h[j], h[i]
		i = j
	}
	return h[:n], h[n]
}

// mergeSymbols applies BPE merges to syms in ascending rank order, leftmost
// first on a tie, until no adjacent pair has a known rank. It runs in
// O(n log n) via a min-heap over a doubly-linked list rather than rescanning
// for the best pair after every merge.
func (t *Tokenizer) mergeSymbols(syms []string, sc *mergeScratch) []string {
	n := len(syms)
	if n < 2 {
		return syms
	}
	if cap(sc.nodes) < n {
		sc.nodes = make([]mergeNode, n)
	}
	nodes := sc.nodes[:n]

	size := 0
	for _, s := range syms {
		size += len(s)
	}
	var b strings.Builder
	b.Grow(size)
	for i, s := range syms {
		nodes[i] = mergeNode{
			start: b.Len(), end: b.Len() + len(s), id: t.pieceID(s),
			prev: int32(i - 1), next: int32(i + 1), alive: true,
		}
		b.WriteString(s)
	}
	nodes[n-1].next = -1
	joined := b.String()

	rankPair := func(l, r int32) (int32, bool) {
		ln, rn := &nodes[l], &nodes[r]
		return t.mergeRank(ln.id, rn.id, joined[ln.start:ln.end], joined[rn.start:rn.end], joined[ln.start:rn.end])
	}
	h := sc.heap[:0]
	pushPair := func(left int32) {
		if left < 0 {
			return
		}
		r := nodes[left].next
		if r < 0 {
			return
		}
		if rk, ok := rankPair(left, r); ok {
			h = pushCand(h, mergeCand{key: int64(rk)<<32 | int64(left), left: left, right: r})
		}
	}
	for i := int32(0); i+1 < int32(n); i++ {
		pushPair(i)
	}
	for len(h) > 0 {
		var c mergeCand
		h, c = popCand(h)
		left, right := &nodes[c.left], &nodes[c.right]
		if !left.alive || !right.alive || left.next != c.right {
			continue
		}
		if rk, ok := rankPair(c.left, c.right); !ok || int64(rk)<<32|int64(c.left) != c.key {
			continue
		}
		left.end = right.end
		left.id = t.pieceID(joined[left.start:left.end])
		right.alive = false
		left.next = right.next
		if right.next >= 0 {
			nodes[right.next].prev = c.left
		}
		pushPair(left.prev)
		pushPair(c.left)
	}
	sc.heap = h
	out := syms[:0]
	for i := int32(0); i >= 0; i = nodes[i].next {
		out = append(out, joined[nodes[i].start:nodes[i].end])
	}
	return out
}

// mergeRank returns the merge priority of the adjacent pair. In BPE mode it is
// the merge table rank; in SPM score mode it is the score rank of the
// concatenated token.
func (t *Tokenizer) mergeRank(li, ri int32, left, right, both string) (int32, bool) {
	if t.scoreRank != nil {
		id, ok := t.vocab[both]
		if !ok || int(id) >= len(t.scoreRank) {
			return 0, false
		}
		if t.mergeable != nil && (int(id) >= len(t.mergeable) || !t.mergeable[id]) {
			return 0, false
		}
		return t.scoreRank[id], true
	}
	return t.merges.rank(li, ri, left, right)
}

// textPiece reports whether a score-ranked vocab id may stand for content
// text. Control, unknown, unused and byte pieces are excluded so neither a
// merge nor a single-rune lookup can turn user text into a marker or byte id;
// those ids stay reachable through the added-token and byte-fallback paths.
func (t *Tokenizer) textPiece(id int32) bool {
	if t.mergeable == nil {
		return true
	}
	return int(id) < len(t.mergeable) && t.mergeable[id]
}

// appendByteLevel appends one pretoken's ids: honor ignore_merges (a whole
// pretoken that is itself a vocab entry wins before merging), then run the
// merge loop over per-byte symbols.
func (t *Tokenizer) appendByteLevel(out []int, piece string, sc *mergeScratch) ([]int, error) {
	if piece == "" {
		return out, nil
	}
	if t.ignoreMerges {
		var stack [128]byte
		enc := stack[:0]
		for i := range len(piece) {
			enc = utf8.AppendRune(enc, t.byteEncoder[piece[i]])
		}
		if id, ok := t.vocab[string(enc)]; ok {
			return append(out, int(id)), nil
		}
	}
	sc.syms = sc.syms[:0]
	for i := range len(piece) {
		sc.syms = append(sc.syms, byteLevelSyms[piece[i]])
	}
	for _, sym := range t.mergeSymbols(sc.syms, sc) {
		id, ok := t.vocab[sym]
		if !ok {
			return out, fmt.Errorf("tokenizer: byte-level symbol %q not in vocab", sym)
		}
		out = append(out, int(id))
	}
	return out, nil
}
