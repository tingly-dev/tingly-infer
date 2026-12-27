package chat

import "strings"

// segBuf accumulates segments for a renderer whose markers are always tokens.
// sp must only receive a genuine special token of the family; everything
// else goes through ct, so segment boundaries land on real token breaks.
type segBuf struct{ segs []Segment }

func (b *segBuf) sp(text string) { b.segs = append(b.segs, Segment{Text: text, Special: true}) }

func (b *segBuf) ct(text string) {
	if text != "" {
		b.segs = append(b.segs, Segment{Text: text})
	}
}

// markBuf builds segments for a family whose markers may or may not be tokens
// of a given vocabulary. Plain text between two special spans merges into one
// gap, which is what the whole-string encoder would form.
type markBuf struct {
	segs  []Segment
	gap   strings.Builder
	has   func(string) bool
	marks []string
}

// newMarkBuf returns a builder whose control markers are marks. A nil has
// treats every marker as a token.
func newMarkBuf(has func(string) bool, marks ...string) *markBuf {
	if has == nil {
		has = func(string) bool { return true }
	}
	return &markBuf{has: has, marks: marks}
}

func (b *markBuf) flush() {
	if b.gap.Len() > 0 {
		b.segs = append(b.segs, Segment{Text: b.gap.String()})
		b.gap.Reset()
	}
}

// out returns the finished segments.
func (b *markBuf) out() []Segment {
	b.flush()
	return b.segs
}

// sp appends a special span.
func (b *markBuf) sp(s string) {
	b.flush()
	b.segs = append(b.segs, Segment{Text: s, Special: true})
}

// txt appends plain text to the open gap.
func (b *markBuf) txt(s string) { b.gap.WriteString(s) }

// mark appends s as a special span when the vocabulary holds it, else as text.
func (b *markBuf) mark(s string) {
	if b.has(s) {
		b.sp(s)
		return
	}
	b.txt(s)
}

// lit appends trusted template text, turning each declared marker into a mark.
func (b *markBuf) lit(s string) { b.litMarks(s, b.marks) }

// litMarks is lit restricted to marks. At equal positions the longer marker wins.
func (b *markBuf) litMarks(s string, marks []string) {
	for s != "" {
		at, mk := -1, ""
		for _, m := range marks {
			if i := strings.Index(s, m); i >= 0 && (at < 0 || i < at || i == at && len(m) > len(mk)) {
				at, mk = i, m
			}
		}
		if at < 0 {
			b.txt(s)
			return
		}
		b.txt(s[:at])
		b.mark(mk)
		s = s[at+len(mk):]
	}
}

func joinSegments(segs []Segment) string {
	var b strings.Builder
	for _, s := range segs {
		b.WriteString(s.Text)
	}
	return b.String()
}
