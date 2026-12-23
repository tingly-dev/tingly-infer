package tokenizer

import (
	"bytes"
	"encoding/base64"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"unicode"
)

// Tiktoken (GLM-4) loading. GLM-4 ships a "tokenizer.model" that is not a
// SentencePiece protobuf but a text file of "<base64 token> <rank>" lines. The
// model is byte-level BPE with the cl100k pretokenizer: a pair merges when the
// concatenated token exists, and the lower rank wins. That maps directly onto
// scoreRank (rank[id] = id), so the same cl100k + byte-level BPE core is used.

// LoadTiktoken loads a GLM-4-style tiktoken rank file (path may be the file or
// a directory containing tokenizer.model) plus its sibling config.
func LoadTiktoken(path string) (*Tokenizer, error) {
	modelPath, siblingDir := modelFilePath(path)
	raw, err := readFileBounded(modelPath, 256<<20)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadTiktoken: %w", err)
	}
	return parseTiktoken(raw, siblingDir)
}

func parseTiktoken(raw []byte, siblingDir string) (*Tokenizer, error) {
	type entry struct {
		piece string
		id    int32
	}
	var entries []entry
	maxVocabID := int32(-1)
	// Walk lines as sub-slices of raw instead of strings.Split(string(raw),
	// "\n") + strings.Fields: a hostile rank file made of newlines or one huge
	// whitespace-separated line would otherwise allocate a slice proportional
	// to the file's newline/field count (16 bytes per one-byte line), far past
	// the bounded read that admitted the file.
	for lineNo := 1; len(raw) > 0; lineNo++ {
		var line []byte
		if i := bytes.IndexByte(raw, '\n'); i >= 0 {
			line, raw = raw[:i], raw[i+1:]
		} else {
			line, raw = raw, nil
		}
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			continue
		}
		sep := bytes.IndexFunc(line, unicode.IsSpace)
		if sep < 0 {
			return nil, fmt.Errorf("tokenizer: tiktoken line %d has 1 field, want 2", lineNo)
		}
		tokenField := line[:sep]
		rankField := bytes.TrimLeftFunc(line[sep:], unicode.IsSpace)
		if bytes.IndexFunc(rankField, unicode.IsSpace) >= 0 {
			return nil, fmt.Errorf("tokenizer: tiktoken line %d has more than 2 fields, want 2", lineNo)
		}
		token, err := base64.StdEncoding.DecodeString(string(tokenField))
		if err != nil {
			return nil, fmt.Errorf("tokenizer: tiktoken line %d: %w", lineNo, err)
		}
		rank, err := strconv.ParseInt(string(rankField), 10, 32)
		if err != nil || rank < 0 || rank > maxTokenID {
			return nil, fmt.Errorf("tokenizer: tiktoken line %d has invalid rank %q", lineNo, rankField)
		}
		id := int32(rank)
		if id > maxVocabID {
			maxVocabID = id
		}
		entries = append(entries, entry{byteLevelString(token), id})
	}
	if len(entries) == 0 {
		return nil, errors.New("tokenizer: tiktoken vocabulary is empty")
	}
	cfg := readTokenizerConfig(siblingDir)
	maxID := maxVocabID
	for _, a := range cfg.AddedTokens {
		if a.ID > maxID {
			maxID = a.ID
		}
	}

	t := &Tokenizer{
		mode:         modeByteLevel,
		preName:      "tiktoken",
		preShape:     shapeCl100k,
		maxDigits:    3,
		vocab:        make(map[string]int32, len(entries)),
		idToPiece:    make([]string, int(maxID)+1),
		byteToVal:    make(map[int32]byte, 256),
		ignoreMerges: false,
	}
	t.byteEncoder, t.byteDecoder = buildByteLevelTables()
	// scoreRank is indexed by token id and carries the tiktoken rank. It is
	// built from the vocabulary entries only; added tokens sit above it.
	t.scoreRank = make([]int32, int(maxVocabID)+1)
	seen := make(map[int32]bool, len(entries))
	for _, e := range entries {
		if seen[e.id] {
			return nil, fmt.Errorf("tokenizer: duplicate tiktoken rank %d", e.id)
		}
		seen[e.id] = true
		t.vocab[e.piece] = e.id
		t.idToPiece[e.id] = e.piece
		t.scoreRank[e.id] = e.id
	}

	t.added = newAddedTrie()
	t.addedRaw = newAddedTrie()
	t.addedNorm = newAddedTrie()
	for _, a := range cfg.AddedTokens {
		if a.SingleWord {
			return nil, fmt.Errorf("tokenizer: added token %q uses single_word, which is not supported", a.Content)
		}
		if a.Normalized {
			// The cl100k pipeline has no normalizer here; matching raw text is
			// exact. Reject strip flags, whose offsets refer to raw text.
			if a.LStrip || a.RStrip {
				return nil, fmt.Errorf("tokenizer: added token %q combines normalized with lstrip/rstrip, which is not supported", a.Content)
			}
		}
		if err := t.added.add(a.Content, a.ID); err != nil {
			return nil, fmt.Errorf("tokenizer: added token %q: %w", a.Content, err)
		}
		if a.Normalized {
			if err := t.addedNorm.add(a.Content, a.ID); err != nil {
				return nil, fmt.Errorf("tokenizer: added token %q: %w", a.Content, err)
			}
		} else {
			if err := t.addedRaw.add(a.Content, a.ID); err != nil {
				return nil, fmt.Errorf("tokenizer: added token %q: %w", a.Content, err)
			}
		}
		t.idToPiece[a.ID] = a.Content
		t.vocab[a.Content] = a.ID
		t.markAdded(int(a.ID))
		if !a.Special {
			t.content.plain = append(t.content.plain, addedToken{raw: a.Content, norm: a.Content, id: a.ID, normalized: a.Normalized})
		}
		if a.RStrip {
			t.setRstrip(a.ID, true)
		}
		if a.LStrip {
			t.setLstrip(a.ID, true)
		}
	}

	lookup := func(piece string) int {
		if piece == "" {
			return -1
		}
		if id, ok := t.vocab[piece]; ok {
			return int(id)
		}
		return -1
	}
	t.special = SpecialTokens{
		BOS: lookup(cfg.BosToken), EOS: lookup(cfg.EosToken),
		Pad: lookup(cfg.PadToken), Unk: lookup(cfg.UnkToken),
		StartOfTurn: -1, EndOfTurn: -1,
	}
	t.resolveTurnMarkers()
	t.chatTemplate = cfg.ChatTemplate
	return t, nil
}

// byteLevelString maps a token's raw bytes to the GPT-2 byte-level surface the
// BPE core merges and looks up.
func byteLevelString(raw []byte) string {
	var b strings.Builder
	b.Grow(len(raw))
	for _, c := range raw {
		b.WriteString(byteLevelSyms[c])
	}
	return b.String()
}
