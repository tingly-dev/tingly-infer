package tokenizer

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// maxTokenID bounds token ids read from tokenizer.json or GGUF metadata. Real
// vocabularies are well under 300k; the ceiling keeps a hostile file from
// making the id-to-piece table allocate unbounded memory.
const maxTokenID = 1 << 19

// maxTokenizerJSONDepth bounds recursive normalizer/pre-tokenizer nodes in
// tokenizer.json. Re-unmarshalling a nested RawMessage at each level was
// quadratic in depth; real tokenizers nest only a few levels.
const maxTokenizerJSONDepth = 64

// maxStripLeadingSpaces bounds the decoder Strip(" ", start=N) count. Real
// SentencePiece decoders use 1; a larger value is declined rather than trusted.
const maxStripLeadingSpaces = 64

// Version identifies this tokenizer implementation in benchmark and
// conformance metadata. Bump it when encode/decode behavior changes in a way
// that invalidates recorded tokenizer baselines.
const Version = "v1"

// ErrUnsupportedPreTokenizer is returned by Encode and EncodeSegments when the
// model's pre-tokenizer is not one the registry implements. PreTokenizerDecline
// gives the specific reason.
var ErrUnsupportedPreTokenizer = errors.New("tokenizer: unsupported pre-tokenizer")

// SpecialTokens holds the resolved special-token ids. -1 means the checkpoint
// does not declare that role.
type SpecialTokens struct {
	BOS         int
	EOS         int
	Pad         int
	Unk         int
	StartOfTurn int
	EndOfTurn   int
}

// Segment is one span of a rendered prompt. Special marks trusted template
// markup: only a Special segment may match special/control added tokens.
// Content segments match only the non-special added tokens allowed by
// SetContentMarkers, so user text cannot forge a turn boundary.
type Segment struct {
	Text    string
	Special bool
}

type tokenizerMode uint8

const (
	modeByteLevel tokenizerMode = iota
	modeSPM
)

// Tokenizer is a loaded BPE tokenizer. It is safe for concurrent use by
// multiple goroutines once SetContentMarkers has finished (which callers do
// once at load time, before sharing it).
type Tokenizer struct {
	mode tokenizerMode

	vocab     map[string]int32 // piece -> id (first id wins on a duplicate)
	idToPiece []string         // id -> piece, len == max id + 1
	merges    mergeTable       // BPE merge ranks
	scoreRank []int32          // SPM score-based merge priority when no merges list
	// mergeable marks the ids a score-ranked merge may produce. Control,
	// unknown, unused and byte pieces are excluded so content text can never
	// be merged into a special-marker id; nil accepts every vocab piece.
	mergeable []bool

	// Byte-level pipeline.
	byteEncoder  [256]rune
	byteDecoder  map[rune]byte
	normForm     norm.Form
	normOn       bool
	ignoreMerges bool
	maxDigits    int
	splitDigits  bool
	preShape     splitShape
	preName      string
	preDecline   string
	seqSplits    []*regexp.Regexp // compiled stages for a multi-stage pre-tokenizer
	seqDigits    bool             // shapeDeepSeek splits each digit individually

	// SentencePiece byte-fallback pipeline.
	byteFallback      bool
	bytePiece         [256]string
	byteToVal         map[int32]byte
	unkPiece          string
	unkID             int32
	prependSpace      bool
	stripLeadingSpace int // leading spaces the decoder strips from the whole sequence
	metaspace         metaspace
	spaceToMarker     bool // normalizer maps the literal space to ▁
	spmGreedy         bool // all non-special pieces are USER_DEFINED: greedy longest match
	greedy            *addedTrie

	special      SpecialTokens
	added        *addedTrie // every added token by its raw surface (marker scan)
	addedRaw     *addedTrie // added tokens matched before normalization
	addedNorm    *addedTrie // added tokens matched after normalization (normalized surface)
	rstrip       map[int32]bool
	lstrip       map[int32]bool
	isAdded      []bool
	content      contentVocab
	chatTemplate string
}

// Load loads a tokenizer from path. A directory is read as tokenizer.json
// (plus its sibling tokenizer_config.json) when present, otherwise as a
// SentencePiece/tiktoken tokenizer.model. A file starting with the GGUF magic
// is read as a GGUF checkpoint's embedded tokenizer metadata; a JSON file is
// read as tokenizer.json; any other file is read as a tokenizer.model.
func Load(path string) (*Tokenizer, error) {
	st, err := os.Stat(path)
	if err == nil && st.IsDir() {
		if _, err := os.Stat(filepath.Join(path, "tokenizer.json")); err == nil {
			return LoadJSON(path)
		}
		return LoadModel(path)
	}
	if err == nil && st.Mode().IsRegular() {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		var head [64]byte
		n, readErr := io.ReadFull(f, head[:])
		f.Close()
		if readErr == nil || errors.Is(readErr, io.ErrUnexpectedEOF) || errors.Is(readErr, io.EOF) {
			buf := head[:n]
			if bytes.HasPrefix(buf, []byte("GGUF")) {
				return LoadGGUF(path)
			}
			if trimmed := bytes.TrimLeft(buf, " \t\r\n"); len(trimmed) > 0 && trimmed[0] == '{' {
				return LoadJSON(path)
			}
		}
	}
	return LoadModel(path)
}

// LoadJSON reads tokenizer.json at path (or path/tokenizer.json for a
// directory) and, when present, the sibling tokenizer_config.json for special
// token ids and the chat template.
func LoadJSON(path string) (*Tokenizer, error) {
	jsonPath := path
	if st, err := os.Stat(path); err == nil && st.IsDir() {
		jsonPath = filepath.Join(path, "tokenizer.json")
	}
	raw, err := readFileBounded(jsonPath, 256<<20)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadJSON: %w", err)
	}
	return parseTokenizerJSON(raw, jsonPath, filepath.Dir(jsonPath))
}

// LoadJSONBytes parses a tokenizer.json from raw bytes without reading any
// sibling files. Special token ids and the chat template are therefore absent
// unless they are part of the tokenizer.json itself; use LoadJSON for a model
// directory.
func LoadJSONBytes(raw []byte) (*Tokenizer, error) {
	return parseTokenizerJSON(raw, "tokenizer.json", "")
}

func readFileBounded(path string, limit int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("expected a regular file: %s", path)
	}
	if st.Size() > limit {
		return nil, fmt.Errorf("%s exceeds %d bytes", path, limit)
	}
	raw, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) > limit {
		return nil, fmt.Errorf("%s exceeds %d bytes", path, limit)
	}
	return raw, nil
}

// Size is the number of ids the tokenizer can decode: every id in [0, Size())
// has a piece (possibly an empty padding entry).
func (t *Tokenizer) Size() int { return len(t.idToPiece) }

// ChatTemplate returns the model's raw chat-template string (GGUF
// tokenizer.chat_template or the sibling tokenizer_config.json), or "" if the
// checkpoint carries none.
func (t *Tokenizer) ChatTemplate() string { return t.chatTemplate }

// Has reports whether the piece exists in the vocabulary, including added
// tokens folded into it.
func (t *Tokenizer) Has(piece string) bool { _, ok := t.vocab[piece]; return ok }

// TokenID returns the id of a vocab piece and whether it exists.
func (t *Tokenizer) TokenID(piece string) (int, bool) {
	id, ok := t.vocab[piece]
	return int(id), ok
}

// Special returns the resolved special-token ids.
func (t *Tokenizer) Special() SpecialTokens { return t.special }

// IsAdded reports whether id is an added/special token.
func (t *Tokenizer) IsAdded(id int) bool {
	return id >= 0 && id < len(t.isAdded) && t.isAdded[id]
}

// IsMarker reports whether id is an added token that encoding a content
// segment can never produce after SetContentMarkers.
func (t *Tokenizer) IsMarker(id int) bool {
	return t.IsAdded(id) && !t.content.matches(int32(id))
}

// PreTokenizerName is the resolved pre-tokenizer family name: the GGUF
// tokenizer.ggml.pre value or the classified tokenizer.json shape name.
// SentencePiece vocabularies report "llama" (or "").
func (t *Tokenizer) PreTokenizerName() string { return t.preName }

// PreTokenizerDecline reports why this tokenizer's pre-tokenizer is not one
// the registry reproduces, or "" when it is supported. A declined tokenizer
// still loads and decodes, but Encode and EncodeSegments fail rather than
// silently producing an id stream that differs from the reference tokenizer.
func (t *Tokenizer) PreTokenizerDecline() string { return t.preDecline }

func (t *Tokenizer) pieceID(s string) int32 {
	id, ok := t.vocab[s]
	if !ok || int(id) >= len(t.idToPiece) || t.idToPiece[id] != s {
		return -1
	}
	return id
}

func (t *Tokenizer) markAdded(id int) {
	if id < 0 {
		return
	}
	if id >= len(t.isAdded) {
		// Grow geometrically: ascending token ids used to reallocate and copy
		// the flag slice on every call, which made loading a vocabulary with
		// many ids quadratic (O(N^2) bool copies).
		n := max(len(t.isAdded)*2, 16)
		if n <= id {
			n = id + 1
		}
		grown := make([]bool, n)
		copy(grown, t.isAdded)
		t.isAdded = grown
	}
	t.isAdded[id] = true
}

func (t *Tokenizer) setRstrip(id int32, on bool) {
	if t.rstrip == nil {
		t.rstrip = map[int32]bool{}
	}
	t.rstrip[id] = on
}

func (t *Tokenizer) setLstrip(id int32, on bool) {
	if t.lstrip == nil {
		t.lstrip = map[int32]bool{}
	}
	t.lstrip[id] = on
}

// decline records the first reason this tokenizer cannot encode faithfully.
func (t *Tokenizer) decline(reason string) {
	if t.preDecline == "" {
		t.preDecline = reason
	}
}

func (t *Tokenizer) resolveTurnMarkers() {
	t.special.StartOfTurn, t.special.EndOfTurn = -1, -1
	for _, p := range []string{"<start_of_turn>", "<|turn>", "<|im_start|>"} {
		if id, ok := t.vocab[p]; ok {
			t.special.StartOfTurn = int(id)
			break
		}
	}
	for _, p := range []string{"<end_of_turn>", "<turn|>", "<|im_end|>"} {
		if id, ok := t.vocab[p]; ok {
			t.special.EndOfTurn = int(id)
			break
		}
	}
}

// afterAdded returns where encoding resumes after added token id matched text
// up to end: past any whitespace the token swallows (rstrip), else end.
func (t *Tokenizer) afterAdded(text string, id int32, end int) int {
	if !t.rstrip[id] {
		return end
	}
	return end + len(text[end:]) - len(strings.TrimLeftFunc(text[end:], unicode.IsSpace))
}

// endsInRstrip reports whether text's last added-token match against trie is an
// rstrip token that reaches the end of the text.
func (t *Tokenizer) endsInRstrip(text string, trie *addedTrie) bool {
	if len(t.rstrip) == 0 || trie == nil {
		return false
	}
	last := false
	for i := 0; i < len(text); {
		if id, n := trie.match(text, i); n > 0 {
			i = t.afterAdded(text, id, i+n)
			last = t.rstrip[id] && i == len(text)
			continue
		}
		_, sz := decodeRuneSize(text[i:])
		i += sz
		last = false
	}
	return last
}

// trimmedGapEnd returns end reduced by any trailing whitespace inside
// text[start:end] when the added token id carries lstrip, else end.
func (t *Tokenizer) trimmedGapEnd(text string, start, end int, id int32) int {
	if !t.lstrip[id] || end <= start {
		return end
	}
	trimmed := strings.TrimRightFunc(text[start:end], unicode.IsSpace)
	return start + len(trimmed)
}
