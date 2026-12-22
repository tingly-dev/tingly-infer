package tokenizer

import (
	"slices"
	"strings"
	"unicode"
)

// addedTrie matches added/special token surface forms against raw text by
// leftmost-longest match at each byte position. It is keyed by byte so matching
// never decodes UTF-8.
type addedTrie struct {
	root *trieNode
}

type trieNode struct {
	next map[byte]*trieNode
	id   int32
	end  bool
}

func newAddedTrie() *addedTrie {
	return &addedTrie{root: &trieNode{next: map[byte]*trieNode{}}}
}

func (t *addedTrie) add(content string, id int32) {
	if content == "" {
		return
	}
	n := t.root
	for i := 0; i < len(content); i++ {
		c := content[i]
		child, ok := n.next[c]
		if !ok {
			child = &trieNode{next: map[byte]*trieNode{}}
			n.next[c] = child
		}
		n = child
	}
	n.end = true
	n.id = id
}

// match returns the id and byte length of the longest added token matching
// text starting at pos, or (0, 0) if none.
func (t *addedTrie) match(text string, pos int) (int32, int) {
	if t == nil {
		return 0, 0
	}
	n := t.root
	bestID := int32(0)
	bestLen := 0
	for i := pos; i < len(text); i++ {
		child, ok := n.next[text[i]]
		if !ok {
			break
		}
		n = child
		if n.end {
			bestID = n.id
			bestLen = i - pos + 1
		}
	}
	return bestID, bestLen
}

// addedToken is one added_tokens entry. raw is the surface as written; norm is
// the surface matched after normalization (equal to raw unless normalized is
// set). normalized selects which encoding stage matches it.
type addedToken struct {
	raw        string
	norm       string
	id         int32
	normalized bool
}

// contentVocab is the added vocabulary a content segment is matched against.
// Its zero value matches nothing; SetContentMarkers fills it.
type contentVocab struct {
	plain []addedToken    // non-special added tokens
	raw   *addedTrie      // plain minus markers, matched before normalization
	norm  *addedTrie      // plain minus markers, matched after normalization
	ids   map[int32]bool  // ids present in raw or norm
	kept  map[string]bool // markers left literal, for MarkersKept
}

func (c *contentVocab) matches(id int32) bool { return c.ids[id] }

// encTries returns the added-token tries encoding matches a segment against,
// split by whether the token is matched before or after normalization.
func (t *Tokenizer) encTries(special bool) (raw, norm *addedTrie) {
	if special {
		return t.addedRaw, t.addedNorm
	}
	return t.content.raw, t.content.norm
}

// markerTrie is the raw-surface union of every added token. It is used to
// detect template markers (which are written literally) and for the lstrip and
// rstrip boundary rules; normalized tokens are always strip-free.
func (t *Tokenizer) markerTrie(special bool) *addedTrie {
	if special {
		return t.added
	}
	return t.content.raw
}

// SetContentMarkers lets content segments (EncodeSegments' Special: false)
// match the tokenizer's non-special added tokens while keeping the template's
// own structural markers literal. sources is text the chat template emits as
// markup (its special segments, Jinja source, image/audio sentinels): every
// non-special added token found in it by the same longest-match scan encode
// uses is a marker, unless it is whitespace-only. Call it once per tokenizer,
// before sharing it between goroutines.
func (t *Tokenizer) SetContentMarkers(sources ...string) {
	markers := map[int32]bool{}
	for _, src := range sources {
		for i := 0; i < len(src); {
			if id, n := t.added.match(src, i); n > 0 {
				markers[id] = true
				i += n
				continue
			}
			i++
		}
	}
	c := &t.content
	c.raw, c.norm, c.ids, c.kept = newAddedTrie(), newAddedTrie(), map[int32]bool{}, map[string]bool{}
	for _, a := range c.plain {
		if markers[a.id] && strings.TrimFunc(a.raw, unicode.IsSpace) != "" {
			c.kept[a.raw] = true
			continue
		}
		if a.normalized {
			c.norm.add(a.norm, a.id)
		} else {
			c.raw.add(a.raw, a.id)
		}
		c.ids[a.id] = true
	}
}

// MarkersKept returns, sorted, the non-special added tokens SetContentMarkers
// left literal in content segments.
func (t *Tokenizer) MarkersKept() []string {
	out := make([]string, 0, len(t.content.kept))
	for m := range t.content.kept {
		out = append(out, m)
	}
	slices.Sort(out)
	return out
}
