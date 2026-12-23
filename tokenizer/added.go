package tokenizer

import (
	"errors"
	"slices"
	"strings"
	"unicode"
)

// Added-token tries match added/special token surface forms against raw text
// by leftmost-longest match at each byte position. They are keyed by byte so
// matching never decodes UTF-8.
//
// The trie is the untrusted-input boundary for tokenizer files: a few MB of
// added tokens used to allocate one Go map per byte (~300x live memory). Nodes
// now hold a small sorted child slice and are capped in count and token
// length, since real added tokens are short special forms and real trie sizes
// are far below the caps.
const (
	maxAddedTokenLen  = 256
	maxAddedTrieNodes = 1 << 21
)

var (
	errAddedTokenTooLong = errors.New("tokenizer: added token exceeds the supported length")
	errAddedTrieTooLarge = errors.New("tokenizer: added tokens exceed the supported trie size")
)

type addedTrie struct {
	root *trieNode
	size int
}

type trieNode struct {
	children []trieChild // sorted by ch
	id       int32       // token id + 1; 0 means no token ends here
}

type trieChild struct {
	ch   byte
	node *trieNode
}

func newAddedTrie() *addedTrie {
	return &addedTrie{root: &trieNode{}, size: 1}
}

func (n *trieNode) child(c byte) *trieNode {
	lo, hi := 0, len(n.children)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		switch {
		case n.children[mid].ch < c:
			lo = mid + 1
		case n.children[mid].ch > c:
			hi = mid
		default:
			return n.children[mid].node
		}
	}
	return nil
}

func (t *addedTrie) add(content string, id int32) error {
	if content == "" {
		return nil
	}
	if len(content) > maxAddedTokenLen {
		return errAddedTokenTooLong
	}
	n := t.root
	for i := 0; i < len(content); i++ {
		c := content[i]
		next := n.child(c)
		if next == nil {
			if t.size >= maxAddedTrieNodes {
				return errAddedTrieTooLarge
			}
			t.size++
			next = &trieNode{}
			pos, _ := slices.BinarySearchFunc(n.children, c, func(e trieChild, target byte) int {
				return int(e.ch) - int(target)
			})
			n.children = slices.Insert(n.children, pos, trieChild{ch: c, node: next})
		}
		n = next
	}
	n.id = id + 1
	return nil
}

// match returns the id and byte length of the longest added token matching
// text starting at pos, or (0, 0) if none.
func (t *addedTrie) match(text string, pos int) (int32, int) {
	if t == nil || t.root == nil {
		return 0, 0
	}
	n := t.root
	bestID := int32(0)
	bestLen := 0
	end := min(len(text), pos+maxAddedTokenLen)
	for i := pos; i < end; i++ {
		n = n.child(text[i])
		if n == nil {
			break
		}
		if n.id != 0 {
			bestID = n.id - 1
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
		// Every entry was already added to t.added/addedRaw during load with
		// the same limits, so a subset here cannot exceed them.
		if a.normalized {
			_ = c.norm.add(a.norm, a.id)
		} else {
			_ = c.raw.add(a.raw, a.id)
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
