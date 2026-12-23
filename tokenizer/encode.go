package tokenizer

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

const spaceMarker = "▁"

// Encode turns text into token ids. Added/special tokens written literally in
// text are recognized and emitted as their own ids; callers encoding untrusted
// user or tool content should use EncodeSegments instead so injected marker
// strings stay literal. If addBOS is true and the checkpoint declares a BOS
// token, it is prepended.
func (t *Tokenizer) Encode(text string, addBOS bool) ([]int, error) {
	return t.encodeAt(text, addBOS, true, true)
}

// EncodeSegments tokenizes a rendered prompt from its segments. A Special
// segment matches every added token; a content segment matches only the
// non-special added tokens SetContentMarkers allows. addBOS is applied once up
// front. On legitimate rendered prompts the result equals Encode of the
// concatenated text.
func (t *Tokenizer) EncodeSegments(segs []Segment, addBOS bool) ([]int, error) {
	if t.preDecline != "" {
		return nil, fmt.Errorf("%w: %s", ErrUnsupportedPreTokenizer, t.preDecline)
	}
	var out []int
	if addBOS && t.special.BOS >= 0 {
		out = append(out, t.special.BOS)
	}
	texts := t.trimLstripBoundaries(segs)
	stripNext := false
	pos := 0
	for i, seg := range segs {
		text := texts[i]
		atStart := pos == 0
		pos += len(seg.Text)
		if stripNext {
			text = strings.TrimLeftFunc(text, unicode.IsSpace)
		}
		ids, err := t.encodeAt(text, false, seg.Special, atStart)
		if err != nil {
			return nil, err
		}
		out = append(out, ids...)
		stripNext = t.endsInRstrip(text, t.markerTrie(seg.Special)) || stripNext && text == ""
	}
	return out, nil
}

// trimLstripBoundaries returns the segment texts with whitespace that an
// lstrip added token swallows trimmed even when that whitespace lives in a
// previous segment. Within-segment lstrip is handled by encodeAt; this keeps
// EncodeSegments equal to Encode of the concatenated text when a rendered
// boundary falls inside the whitespace run.
func (t *Tokenizer) trimLstripBoundaries(segs []Segment) []string {
	texts := make([]string, len(segs))
	for i, seg := range segs {
		texts[i] = seg.Text
	}
	if len(t.lstrip) == 0 {
		return texts
	}
	for k := range segs {
		trie := t.markerTrie(segs[k].Special)
		if trie == nil {
			continue
		}
		text := texts[k]
		for i := 0; i < len(text); {
			if id, n := trie.match(text, i); n > 0 {
				if t.lstrip[id] && strings.TrimFunc(text[:i], unicode.IsSpace) == "" {
					trimTrailingWhitespace(texts, k)
				}
				break
			}
			_, sz := decodeRuneSize(text[i:])
			i += sz
		}
	}
	return texts
}

// trimTrailingWhitespace removes trailing whitespace from texts[k-1], k-2, ...
// until a non-whitespace byte is reached.
func trimTrailingWhitespace(texts []string, before int) {
	for j := before - 1; j >= 0; j-- {
		if texts[j] == "" {
			continue
		}
		trimmed := strings.TrimRightFunc(texts[j], unicode.IsSpace)
		texts[j] = trimmed
		if trimmed != "" {
			return
		}
	}
}

func (t *Tokenizer) encodeAt(text string, addBOS, parseSpecial, atStart bool) ([]int, error) {
	if t.vocab == nil {
		return nil, errors.New("tokenizer: tokenizer not loaded")
	}
	if t.preDecline != "" {
		return nil, fmt.Errorf("%w: %s", ErrUnsupportedPreTokenizer, t.preDecline)
	}
	if t.merges.len() == 0 && t.scoreRank == nil {
		return nil, errors.New("tokenizer: vocabulary has no merge ranks or scores (decode-only); cannot encode")
	}
	if t.mode == modeByteLevel {
		return t.encodeByteLevel(text, addBOS, parseSpecial)
	}
	return t.encodeSPM(text, addBOS, parseSpecial, atStart)
}

// encodePart is either an added token (id >= 0) or an already-normalized gap
// of text (id < 0).
type encodePart struct {
	id   int32
	text string
}

// splitAdded mirrors Hugging Face's AddedVocabulary: tokens with
// normalized=false are matched in the raw text, each surviving chunk is
// normalized, and tokens with normalized=true are matched in the normalized
// chunk afterwards. Gap texts come back already normalized, so callers must
// not normalize again. atStart reports whether text begins at the start of the
// whole prompt, which drives the Metaspace "first" prepend rule.
func (t *Tokenizer) splitAdded(text string, special, atStart bool) []encodePart {
	rawTrie, normTrie := t.encTries(special)
	var parts []encodePart
	gapStart := 0
	first := atStart
	i := 0
	for rawTrie != nil && i < len(text) {
		id, n := rawTrie.match(text, i)
		if n == 0 {
			_, sz := decodeRuneSize(text[i:])
			i += sz
			continue
		}
		end := t.trimmedGapEnd(text, gapStart, i, id)
		t.appendGap(&parts, text[gapStart:end], first, normTrie)
		parts = append(parts, encodePart{id: id})
		i = t.afterAdded(text, id, i+n)
		gapStart = i
		first = false
	}
	t.appendGap(&parts, text[gapStart:], first, normTrie)
	return parts
}

// appendGap normalizes one raw chunk with the model's normalizer, then matches
// normalized=true added tokens in it and applies the SPM Metaspace transform to
// the remaining text gaps. normTrie is nil when the tokenizer has no
// normalized=true added tokens, so the second scan is skipped.
func (t *Tokenizer) appendGap(parts *[]encodePart, raw string, atStart bool, normTrie *addedTrie) {
	if raw == "" {
		return
	}
	norm := t.normalizeNormalizer(raw)
	firstGap := atStart
	emitGap := func(gap string) {
		if t.mode == modeSPM {
			gap = t.applyMetaspace(gap, firstGap)
		}
		firstGap = false
		if gap != "" {
			*parts = append(*parts, encodePart{id: -1, text: gap})
		}
	}
	start := 0
	i := 0
	for normTrie != nil && i < len(norm) {
		id, n := normTrie.match(norm, i)
		if n == 0 {
			_, sz := decodeRuneSize(norm[i:])
			i += sz
			continue
		}
		if i > start {
			emitGap(norm[start:i])
		}
		*parts = append(*parts, encodePart{id: id})
		firstGap = false
		i += n
		start = i
	}
	emitGap(norm[start:])
}

// encodeByteLevel splits text on added tokens, then pre-tokenizes and
// byte-level-BPEs each gap.
func (t *Tokenizer) encodeByteLevel(text string, addBOS, parseSpecial bool) ([]int, error) {
	var out []int
	if addBOS && t.special.BOS >= 0 {
		out = append(out, t.special.BOS)
	}
	sc := &mergeScratch{}
	for _, part := range t.splitAdded(text, parseSpecial, true) {
		if part.id >= 0 {
			out = append(out, int(part.id))
			continue
		}
		for _, seg := range t.digitSegments(part.text) {
			for _, piece := range t.splitPre(seg) {
				var err error
				out, err = t.appendByteLevel(out, piece, sc)
				if err != nil {
					return nil, err
				}
			}
		}
	}
	return out, nil
}

// digitSegments splits s the way HF's Digits{individual_digits:true}
// pre-tokenizer does: each numeric rune becomes its own segment and maximal
// non-numeric runs stay together.
func (t *Tokenizer) digitSegments(s string) []string {
	if !t.splitDigits || s == "" {
		return []string{s}
	}
	var segs []string
	runStart, inRun := 0, false
	flush := func(end int) {
		if end > runStart {
			segs = append(segs, s[runStart:end])
		}
	}
	for i, r := range s {
		_, size := utf8.DecodeRuneInString(s[i:])
		if unicode.IsNumber(r) {
			flush(i)
			segs = append(segs, s[i:i+size])
			runStart, inRun = i+size, false
		} else if !inRun {
			runStart, inRun = i, true
		}
	}
	flush(len(s))
	return segs
}

// encodeSPM is the SentencePiece byte-fallback pipeline: split on added
// tokens, normalize spaces to ▁ with the optional dummy prefix, merge by BPE
// rank or score rank.
func (t *Tokenizer) encodeSPM(text string, addBOS, parseSpecial, atStart bool) ([]int, error) {
	var out []int
	if addBOS && t.special.BOS >= 0 {
		out = append(out, t.special.BOS)
	}
	sc := &mergeScratch{}
	for _, part := range t.splitAdded(text, parseSpecial, atStart) {
		if part.id >= 0 {
			out = append(out, int(part.id))
			continue
		}
		out = t.appendSPMGap(out, part.text, sc)
	}
	return out, nil
}

// greedyBPE encodes a gap whose vocabulary is entirely USER_DEFINED pieces:
// SentencePiece matches the longest user-defined piece at each position, with
// byte fallback for a rune that no piece covers.
func (t *Tokenizer) greedyBPE(gap string) []int {
	var ids []int
	for i := 0; i < len(gap); {
		if id, n := t.greedy.match(gap, i); n > 0 {
			ids = append(ids, int(id))
			i += n
			continue
		}
		_, size := utf8.DecodeRuneInString(gap[i:])
		if size == 0 {
			size = 1
		}
		piece := gap[i : i+size]
		if id, ok := t.vocab[piece]; ok {
			ids = append(ids, int(id))
		} else if t.byteFallback {
			for _, b := range []byte(piece) {
				id, ok := t.vocab[t.bytePiece[b]]
				if !ok {
					id = t.unkID
				}
				ids = append(ids, int(id))
			}
		} else {
			ids = append(ids, int(t.unkID))
		}
		i += size
	}
	return ids
}

// appendSPMGap BPEs one already-normalized SPM gap. When the Metaspace
// pre-tokenizer splits, each ▁-delimited run is BPE'd separately.
func (t *Tokenizer) appendSPMGap(out []int, gap string, sc *mergeScratch) []int {
	if !t.metaspace.split {
		return append(out, t.bpe(gap, sc)...)
	}
	for len(gap) > 0 {
		n := strings.Index(gap[1:], spaceMarker) + 1
		if n == 0 {
			n = len(gap)
		}
		out = append(out, t.bpe(gap[:n], sc)...)
		gap = gap[n:]
	}
	return out
}

// normalizeNormalizer applies only the model's normalizer: the Unicode form, a
// normalizer Replace space -> ▁, and a normalizer Prepend ▁. The Metaspace
// pre-tokenizer transform is separate (applyMetaspace) because Hugging Face
// matches normalized=true added tokens before the pre-tokenizer runs.
func (t *Tokenizer) normalizeNormalizer(s string) string {
	if t.normOn {
		s = t.normForm.String(s)
	}
	if t.mode == modeSPM {
		if t.spaceToMarker {
			s = strings.ReplaceAll(s, " ", spaceMarker)
		}
		if t.prependSpace {
			s = spaceMarker + s
		}
	}
	return s
}

// applyMetaspace applies the SentencePiece ▁ space rule and the Metaspace
// prepend scheme to one gap. first reports whether this gap is the first chunk
// of the whole text, which drives prepend_scheme "first".
func (t *Tokenizer) applyMetaspace(s string, first bool) string {
	s = strings.ReplaceAll(s, " ", spaceMarker)
	switch {
	case strings.HasPrefix(s, spaceMarker):
	case t.metaspace.prepend == metaspaceAlways, t.metaspace.prepend == metaspaceFirst && first:
		s = spaceMarker + s
	}
	return s
}

func runeAt(s string, i int, r rune) string {
	if r == utf8.RuneError {
		return "�"
	}
	return s[i : i+utf8.RuneLen(r)]
}

// bpe turns one normalized SPM gap into ids: per-rune initial symbols (with
// byte fallback for out-of-vocab runes), then the merge core. A model whose
// pieces are all USER_DEFINED (InternLM3) is encoded by SentencePiece as a
// greedy longest match instead.
func (t *Tokenizer) bpe(gap string, sc *mergeScratch) []int {
	if gap == "" {
		return nil
	}
	if t.spmGreedy {
		return t.greedyBPE(gap)
	}
	syms := make([]string, 0, len(gap))
	for i, r := range gap {
		s := runeAt(gap, i, r)
		if id, ok := t.vocab[s]; ok && t.textPiece(id) {
			syms = append(syms, s)
			continue
		}
		if t.byteFallback {
			for _, b := range []byte(s) {
				syms = append(syms, t.bytePiece[b])
			}
			continue
		}
		syms = append(syms, t.unkPiece)
	}
	syms = t.mergeSymbols(syms, sc)
	ids := make([]int, len(syms))
	for k, s := range syms {
		if id, ok := t.vocab[s]; ok {
			ids[k] = int(id)
		} else {
			ids[k] = int(t.unkID)
		}
	}
	return ids
}

type metaspacePrepend uint8

const (
	metaspaceNever metaspacePrepend = iota
	metaspaceFirst
	metaspaceAlways
)

type metaspace struct {
	prepend metaspacePrepend
	split   bool
}

// parseMetaspace reads a tokenizer.json SentencePiece pre-tokenizer. It
// accepts the Metaspace shapes the SPM pipeline reproduces and Gemma's Split
// on a literal space with MergedWithPrevious when the normalizer maps a space
// to ▁ (after that normalizer no literal spaces remain, so the split is a
// no-op). Other SPM pre-tokenizer shapes and a Gemma Split without that
// normalizer are reported as errors so unsupported SPM pipelines decline
// instead of encoding with the wrong pretoken boundaries.
func parseMetaspace(raw []byte, spaceToMarker bool) (m metaspace, ok bool, err error) {
	return parseMetaspaceDepth(raw, spaceToMarker, 0)
}

func parseMetaspaceDepth(raw []byte, spaceToMarker bool, depth int) (m metaspace, ok bool, err error) {
	if depth > maxTokenizerJSONDepth {
		return metaspace{}, false, fmt.Errorf("tokenizer: pre-tokenizer nesting exceeds %d levels", maxTokenizerJSONDepth)
	}
	if len(raw) == 0 || string(raw) == "null" {
		return metaspace{}, false, nil
	}
	var node struct {
		Type           string            `json:"type"`
		Pattern        json.RawMessage   `json:"pattern"`
		Behavior       string            `json:"behavior"`
		Invert         bool              `json:"invert"`
		Replacement    string            `json:"replacement"`
		PrependScheme  string            `json:"prepend_scheme"`
		AddPrefixSpace *bool             `json:"add_prefix_space"`
		Split          *bool             `json:"split"`
		PreTokenizers  []json.RawMessage `json:"pretokenizers"`
	}
	if err := json.Unmarshal(raw, &node); err != nil {
		return metaspace{}, false, errors.New("tokenizer: malformed SPM pre-tokenizer")
	}
	switch node.Type {
	case "Sequence":
		for _, p := range node.PreTokenizers {
			if _, inner, perr := parseMetaspaceDepth(p, spaceToMarker, depth+1); perr != nil {
				return metaspace{}, false, perr
			} else if inner {
				return metaspace{}, false, errors.New("tokenizer: a Metaspace pre-tokenizer inside a Sequence is not supported")
			}
		}
		return metaspace{}, false, nil
	case "Split":
		if !spaceToMarker {
			return metaspace{}, false, errors.New("tokenizer: SPM Split pre-tokenizer requires a space -> ▁ normalizer")
		}
		if node.Invert {
			return metaspace{}, false, errors.New("tokenizer: inverted Split pre-tokenizer is not supported for SPM")
		}
		if node.Behavior != "MergedWithPrevious" {
			return metaspace{}, false, fmt.Errorf("tokenizer: Split behavior %q is not supported for SPM (want MergedWithPrevious)", node.Behavior)
		}
		var pat struct {
			String string `json:"String"`
			Regex  string `json:"Regex"`
		}
		if len(node.Pattern) == 0 || string(node.Pattern) == "null" {
			return metaspace{}, false, errors.New("tokenizer: Split pre-tokenizer without a pattern")
		}
		if err := json.Unmarshal(node.Pattern, &pat); err == nil {
			if pat.String != " " || pat.Regex != "" {
				return metaspace{}, false, fmt.Errorf("tokenizer: SPM Split pattern %s is not supported (want a literal space)", string(node.Pattern))
			}
			return metaspace{}, false, nil
		}
		var lit string
		if err := json.Unmarshal(node.Pattern, &lit); err == nil && lit == " " {
			return metaspace{}, false, nil
		}
		return metaspace{}, false, fmt.Errorf("tokenizer: SPM Split pattern %s is not supported (want a literal space)", string(node.Pattern))
	case "Metaspace":
	default:
		return metaspace{}, false, fmt.Errorf("tokenizer: unsupported SPM pre-tokenizer node %q", node.Type)
	}
	if node.Replacement != spaceMarker {
		return metaspace{}, false, fmt.Errorf("tokenizer: Metaspace replacement %q is not supported (want %q)", node.Replacement, spaceMarker)
	}
	switch node.PrependScheme {
	case "always":
		m.prepend = metaspaceAlways
	case "first":
		m.prepend = metaspaceFirst
	case "never":
	case "":
		if node.AddPrefixSpace == nil || *node.AddPrefixSpace {
			m.prepend = metaspaceAlways
		}
	default:
		return metaspace{}, false, fmt.Errorf("tokenizer: Metaspace prepend_scheme %q is not supported", node.PrependScheme)
	}
	m.split = node.Split == nil || *node.Split
	return m, true, nil
}

// parseNormalizer reads tokenizer.json's normalizer. It returns the Unicode
// normalization form (if any), whether a ▁ Prepend marker is configured,
// whether a Replace normalizer maps the literal space to ▁, and an error for a
// normalizer this package would have to ignore.
func parseNormalizer(raw []byte) (form norm.Form, on, prepend, spaceToMarker bool, err error) {
	return parseNormalizerDepth(raw, 0)
}

func parseNormalizerDepth(raw []byte, depth int) (form norm.Form, on, prepend, spaceToMarker bool, err error) {
	if depth > maxTokenizerJSONDepth {
		return norm.NFC, false, false, false, fmt.Errorf("tokenizer: normalizer nesting exceeds %d levels", maxTokenizerJSONDepth)
	}
	if len(raw) == 0 || string(raw) == "null" {
		return norm.NFC, false, false, false, nil
	}
	var node struct {
		Type        string            `json:"type"`
		Prepend     string            `json:"prepend"`
		Pattern     json.RawMessage   `json:"pattern"`
		Content     string            `json:"content"`
		Normalizers []json.RawMessage `json:"normalizers"`
	}
	if json.Unmarshal(raw, &node) != nil {
		return norm.NFC, false, false, false, errors.New("tokenizer: malformed normalizer")
	}
	switch node.Type {
	case "", "NFC":
		if node.Type == "" {
			return norm.NFC, false, false, false, nil
		}
		return norm.NFC, true, false, false, nil
	case "NFKC":
		return norm.NFKC, true, false, false, nil
	case "NFD":
		return norm.NFD, true, false, false, nil
	case "NFKD":
		return norm.NFKD, true, false, false, nil
	case "Prepend":
		if node.Prepend != spaceMarker {
			return norm.NFC, false, false, false, fmt.Errorf("tokenizer: unsupported normalizer Prepend %q", node.Prepend)
		}
		return norm.NFC, false, true, false, nil
	case "Replace":
		// SentencePiece tokenizer.json exporters spell the space -> ▁
		// normalization as Replace; normalizeGap already performs it.
		if node.Content != spaceMarker {
			return norm.NFC, false, false, false, fmt.Errorf("tokenizer: unsupported normalizer Replace content %q", node.Content)
		}
		var pat struct {
			String string `json:"String"`
			Regex  string `json:"Regex"`
		}
		if len(node.Pattern) > 0 {
			if err := json.Unmarshal(node.Pattern, &pat); err != nil {
				return norm.NFC, false, false, false, errors.New("tokenizer: malformed normalizer Replace pattern")
			}
		}
		// Only the literal ASCII space is implemented: that is what
		// normalizeNormalizer and normalizeAddedSurface replace. A regex \s
		// pattern spans all Unicode whitespace, so it declines instead of
		// being silently applied to spaces only.
		if pat.String != " " && pat.Regex != " " {
			return norm.NFC, false, false, false, fmt.Errorf("tokenizer: unsupported normalizer Replace pattern %s", string(node.Pattern))
		}
		return norm.NFC, false, false, pat.String == " " || pat.Regex == " ", nil
	case "Sequence":
		form = norm.NFC
		for _, sub := range node.Normalizers {
			f, childOn, p, childSpace, err := parseNormalizerDepth(sub, depth+1)
			if err != nil {
				return norm.NFC, false, false, false, err
			}
			if p {
				prepend = true
			}
			if childSpace {
				spaceToMarker = true
			}
			if childOn && !on {
				form, on = f, true
			}
		}
		return form, on, prepend, spaceToMarker, nil
	}
	return norm.NFC, false, false, false, fmt.Errorf("tokenizer: unsupported normalizer type %q", node.Type)
}
