package tokenizer

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

// Decode turns token ids back into text. Byte-level pieces are inverted
// through the byte table and interpreted as UTF-8; SentencePiece byte-fallback
// runs are fused back into raw bytes and ▁ becomes a space. Added tokens render
// as their literal surface. A SentencePiece dummy-prefix leading space is
// stripped once for the whole sequence.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	return t.decode(ids, t.stripLeadingSpace)
}

// DecodeContinuation decodes ids that continue an existing sequence, so the
// whole-sequence leading-space strip does not apply.
func (t *Tokenizer) DecodeContinuation(ids []int) (string, error) {
	return t.decode(ids, 0)
}

// DecodePiece decodes one id without sequence-level leading-space handling.
func (t *Tokenizer) DecodePiece(id int) (string, error) {
	return t.decode([]int{id}, 0)
}

func (t *Tokenizer) decode(ids []int, stripLeading int) (string, error) {
	if t.mode == modeByteLevel {
		return t.decodeByteLevel(ids)
	}
	var sb strings.Builder
	var pending []byte
	flush := func() {
		if len(pending) > 0 {
			sb.Write(pending)
			pending = pending[:0]
		}
	}
	for _, id := range ids {
		if id < 0 || id >= len(t.idToPiece) {
			return "", fmt.Errorf("tokenizer.Decode: id %d out of range [0,%d)", id, len(t.idToPiece))
		}
		if b, ok := t.byteToVal[int32(id)]; ok {
			pending = append(pending, b)
			continue
		}
		flush()
		sb.WriteString(strings.ReplaceAll(t.idToPiece[id], spaceMarker, " "))
	}
	flush()
	out := sb.String()
	// HF's Strip removes up to start occurrences of the content, not exactly
	// start: a single leading space under start:2 is removed.
	for n := 0; n < stripLeading && strings.HasPrefix(out, " "); n++ {
		out = out[1:]
	}
	return out, nil
}

func (t *Tokenizer) decodeByteLevel(ids []int) (string, error) {
	var buf []byte
	for _, id := range ids {
		if id < 0 || id >= len(t.idToPiece) {
			return "", fmt.Errorf("tokenizer.Decode: id %d out of range [0,%d)", id, len(t.idToPiece))
		}
		if id < len(t.isAdded) && t.isAdded[id] {
			buf = append(buf, t.idToPiece[id]...)
			continue
		}
		for _, r := range t.idToPiece[id] {
			if b, ok := t.byteDecoder[r]; ok {
				buf = append(buf, b)
			} else {
				buf = utf8.AppendRune(buf, r)
			}
		}
	}
	return string(buf), nil
}

// TokenText returns the raw surface bytes one token id contributes when
// decoded: the per-token building block for byte-level constrained decoding
// and logprob byte accounting. Unlike Decode it applies no whole-sequence
// post-processing. An out-of-range id returns nil.
func (t *Tokenizer) TokenText(id int) []byte {
	if id < 0 || id >= len(t.idToPiece) {
		return nil
	}
	if t.mode == modeByteLevel {
		if id < len(t.isAdded) && t.isAdded[id] {
			return []byte(t.idToPiece[id])
		}
		var buf []byte
		for _, r := range t.idToPiece[id] {
			if b, ok := t.byteDecoder[r]; ok {
				buf = append(buf, b)
			} else {
				buf = utf8.AppendRune(buf, r)
			}
		}
		return buf
	}
	if b, ok := t.byteToVal[int32(id)]; ok {
		return []byte{b}
	}
	return []byte(strings.ReplaceAll(t.idToPiece[id], spaceMarker, " "))
}

// Stream decodes generated token ids incrementally. It appends each id's
// piece, holds back an incomplete trailing UTF-8 sequence until the next id
// completes it, and strips one leading SentencePiece space on the first
// non-empty text, so the concatenated output equals Decode of all ids. A
// Stream is for one generation and is not safe for concurrent use.
type Stream struct {
	t            *Tokenizer
	held         []byte
	pendingStrip int // leading spaces still to strip, from stripLeadingSpace
}

// NewStream starts a streaming decode of one generation's ids.
func (t *Tokenizer) NewStream() *Stream {
	return &Stream{t: t, pendingStrip: t.stripLeadingSpace}
}

// Write adds one generated id and returns the text that is now complete.
func (s *Stream) Write(id int) (string, error) {
	piece, err := s.t.DecodePiece(id)
	if err != nil {
		return "", err
	}
	s.held = append(s.held, piece...)
	end := 0
	for end < len(s.held) && utf8.FullRune(s.held[end:]) {
		_, size := utf8.DecodeRune(s.held[end:])
		end += size
	}
	out := string(s.held[:end])
	s.held = append(s.held[:0], s.held[end:]...)
	return s.emit(out), nil
}

// Flush returns bytes Write is still holding (an incomplete trailing
// character at the end of generation), matching whole-sequence Decode.
func (s *Stream) Flush() string {
	out := string(s.held)
	s.held = s.held[:0]
	return s.emit(out)
}

func (s *Stream) emit(text string) string {
	if text == "" {
		return ""
	}
	if s.pendingStrip > 0 {
		trimmed := strings.TrimLeft(text, " ")
		removed := len(text) - len(trimmed)
		if removed >= s.pendingStrip {
			// Drop exactly the pending count; trailing spaces belong to the
			// piece and Decode keeps them.
			text = text[s.pendingStrip:]
			s.pendingStrip = 0
		} else {
			s.pendingStrip -= removed
			text = trimmed
		}
	}
	return text
}
