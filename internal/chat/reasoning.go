package chat

import (
	"strings"
	"unicode/utf8"
)

// Reasoning describes a checkpoint's thinking protocol: the delimiters a reply
// puts around its reasoning, the generation-prompt suffix for each mode and
// the history rule.
type Reasoning struct {
	open, close       string
	openTok, closeTok string
	defaultOn         bool
	hist              histKind
	onSuffix          []Segment
	offSuffix         []Segment
	onOpens           bool
	gemma4            bool
	oldGemma4         bool
	bareOff           bool
	// budgetClose is what a reasoning budget forces before the close token.
	budgetClose BudgetClose
}

// Open is the text that opens a reply's reasoning.
func (r *Reasoning) Open() string { return r.open }

// Close is the text that closes a reply's reasoning.
func (r *Reasoning) Close() string { return r.close }

// OpenToken is the single token that opens the reasoning block.
func (r *Reasoning) OpenToken() string { return r.openTok }

// CloseToken is the single token that closes the reasoning block.
func (r *Reasoning) CloseToken() string { return r.closeTok }

// DefaultOn reports whether the template thinks when enable_thinking is unset.
func (r *Reasoning) DefaultOn() bool { return r.defaultOn }

// effectiveOn resolves m to on/off; ok is false for ThinkAsIs.
func (r *Reasoning) effectiveOn(m ThinkMode) (on, ok bool) {
	switch m {
	case ThinkOn:
		return true, true
	case ThinkOff:
		return false, true
	case ThinkTemplate:
		return r.defaultOn, true
	}
	return false, false
}

// suffix is the generation-prompt tail a ChatML family appends for m.
func (r *Reasoning) suffix(m ThinkMode) []Segment {
	on, ok := r.effectiveOn(m)
	switch {
	case !ok:
		return nil
	case on:
		return r.onSuffix
	}
	return r.offSuffix
}

// offScaffold reports whether a Gemma 4 thinking-off prompt carries the closed
// thought channel.
func (r *Reasoning) offScaffold() bool { return r == nil || !r.oldGemma4 && !r.bareOff }

func thinkTags() *Reasoning {
	return &Reasoning{open: "<think>", close: "</think>", openTok: "<think>", closeTok: "</think>", budgetClose: thinkBudgetClose}
}

var (
	closedThink = []Segment{{Text: "<think>", Special: true}, {Text: "\n\n"}, {Text: "</think>", Special: true}, {Text: "\n\n"}}
	openThink   = []Segment{{Text: "<think>", Special: true}, {Text: "\n"}}
)

// detectChatMLReasoning reads a ChatML template's generation-prompt block and
// returns its thinking protocol, or nil when the template has no recognised
// enable_thinking switch.
func detectChatMLReasoning(tmpl string) *Reasoning {
	i := strings.LastIndex(tmpl, "add_generation_prompt")
	if i < 0 {
		return nil
	}
	tail := tmpl[i:]
	if !strings.Contains(tail, "enable_thinking") {
		return nil
	}
	hasClosed := strings.Contains(tail, `'<think>\n\n</think>\n\n'`)
	hasOpen := strings.Contains(tail, `'<think>\n'`)
	isFalse := strings.Contains(tail, "enable_thinking is defined and enable_thinking is false")
	isTrue := strings.Contains(tail, "enable_thinking is defined and enable_thinking is true")
	r := thinkTags()
	switch {
	case isFalse && hasClosed && !hasOpen && !isTrue:
		// Qwen3: thinking by default, the closed block switches it off.
		r.defaultOn, r.offSuffix = true, closedThink
	case isTrue && hasClosed && hasOpen && !isFalse:
		r.onSuffix, r.offSuffix, r.onOpens = openThink, closedThink, true
	case isFalse && hasClosed && hasOpen && !isTrue:
		// Qwen3.5: the prompt opens the block itself.
		r.defaultOn, r.onSuffix, r.offSuffix, r.onOpens = true, openThink, closedThink, true
	default:
		return nil
	}
	r.hist = detectHistory(tmpl)
	return r
}

func gemma4Channel() *Reasoning {
	return &Reasoning{open: "<|channel>thought\n", close: "<channel|>", openTok: "<|channel>", closeTok: "<channel|>", gemma4: true}
}

// detectGemma4Reasoning returns a Gemma 4 template's thinking protocol, or nil.
func detectGemma4Reasoning(tmpl string) *Reasoning {
	if !strings.Contains(tmpl, "<|think|>") {
		return nil
	}
	// The first Gemma 4 template: no default(false), and a generation prompt
	// without the closed channel.
	if g := strings.LastIndex(tmpl, "add_generation_prompt"); g >= 0 &&
		strings.Contains(tmpl, "enable_thinking is defined and enable_thinking") &&
		!strings.Contains(tmpl, "default(false)") && !strings.Contains(tmpl[g:], "<channel|>") {
		r := gemma4Channel()
		r.oldGemma4 = true
		return r
	}
	if !strings.Contains(tmpl, "enable_thinking | default(false)") {
		return nil
	}
	hist := detectGemma4History(tmpl)
	scaffold := strings.Contains(tmpl, `<|channel>thought\n<channel|>`)
	if !scaffold && hist != histGemma4 {
		return nil
	}
	r := gemma4Channel()
	r.hist, r.bareOff = hist, !scaffold
	return r
}

func flintReasoning() *Reasoning {
	r := thinkTags()
	r.defaultOn = true
	return r
}

type splitState uint8

const (
	stUndecided splitState = iota
	stReasoning
	stAfterClose
	stContent
)

// thinkSplitter separates a streamed reply delimited by open and close
// markers into reasoning and content. It holds back a partial delimiter.
type thinkSplitter struct {
	open, close string
	state       splitState
	lead        bool
	buf         string
}

func newThinkSplitter(open, close string, forcedOpen bool) *thinkSplitter {
	s := &thinkSplitter{open: open, close: close}
	if forcedOpen {
		s.state, s.lead = stReasoning, true
	}
	return s
}

func (s *thinkSplitter) InReasoning() bool { return s.state == stReasoning }

// holdLen is how much of pending may be released: everything before delim,
// minus a trailing prefix of delim.
func holdLen(pending, delim string) int {
	if delim == "" {
		return len(pending)
	}
	if i := strings.Index(pending, delim); i >= 0 {
		return i
	}
	for k := min(len(delim)-1, len(pending)); k > 0; k-- {
		if strings.HasSuffix(pending, delim[:k]) {
			return len(pending) - k
		}
	}
	return len(pending)
}

// isPrefixOf reports a non-empty s that could still grow into delim.
func isPrefixOf(s, delim string) bool { return len(s) < len(delim) && strings.HasPrefix(delim, s) }

func (s *thinkSplitter) Push(chunk string) (string, string) {
	s.buf += chunk
	var r, c strings.Builder
	for {
		switch s.state {
		case stUndecided:
			tr := strings.TrimLeft(s.buf, " \t\r\n")
			switch {
			case tr == "" || isPrefixOf(tr, s.open):
				return r.String(), c.String()
			case strings.HasPrefix(tr, s.open):
				s.buf, s.state, s.lead = tr[len(s.open):], stReasoning, true
			default:
				s.state = stContent
			}
		case stReasoning:
			if s.lead {
				// A forced-open prompt may still see the model write the
				// opener itself; drop it with the leading newlines.
				s.buf = strings.TrimLeft(s.buf, "\r\n")
				if s.buf == "" || isPrefixOf(s.buf, s.open) {
					return r.String(), c.String()
				}
				if strings.HasPrefix(s.buf, s.open) {
					s.buf = s.buf[len(s.open):]
					continue
				}
				s.lead = false
			}
			if before, after, ok := strings.Cut(s.buf, s.close); ok {
				r.WriteString(strings.TrimRight(before, "\r\n"))
				s.buf, s.state = after, stAfterClose
				continue
			}
			safe := strings.TrimRight(s.buf[:holdLen(s.buf, s.close)], "\r\n")
			r.WriteString(safe)
			s.buf = s.buf[len(safe):]
			return r.String(), c.String()
		case stAfterClose:
			s.buf = strings.TrimLeft(s.buf, "\r\n")
			if s.buf == "" {
				return r.String(), c.String()
			}
			s.state = stContent
		default:
			// A stray close marker in the answer is dropped.
			for {
				before, after, ok := strings.Cut(s.buf, s.close)
				if !ok {
					break
				}
				c.WriteString(before)
				s.buf = after
			}
			n := holdLen(s.buf, s.close)
			c.WriteString(s.buf[:n])
			s.buf = s.buf[n:]
			return r.String(), c.String()
		}
	}
}

func (s *thinkSplitter) Flush() (string, string) {
	b := s.buf
	s.buf = ""
	switch s.state {
	case stReasoning:
		return strings.TrimRight(b, "\r\n"), ""
	case stUndecided, stContent:
		s.state = stContent
		return "", b
	}
	return "", ""
}

// replyCore is a stream splitter ReplySplitter wraps.
type replyCore interface {
	Push(chunk string) (reasoning, content string)
	Flush() (reasoning, content string)
	InReasoning() bool
}

// callSource is a replyCore that also collects protocol tool calls.
type callSource interface {
	ToolCalls() []ToolCall
}

// ReplySplitter separates a streamed reply into reasoning, emitted only on
// complete UTF-8 runes, raw answer text and protocol tool calls.
type ReplySplitter struct {
	core  replyCore
	carry []byte
}

func newReplySplitter(core replyCore) *ReplySplitter { return &ReplySplitter{core: core} }

// Push feeds the next decoded fragment.
func (r *ReplySplitter) Push(fragment string) (reasoning, answer string) {
	rs, a := r.core.Push(fragment)
	return r.complete(rs), a
}

// Finish ends the reply; truncated reports a reasoning block left open.
func (r *ReplySplitter) Finish() (reasoning, answer string, truncated bool) {
	truncated = r.core.InReasoning()
	rs, a := r.core.Flush()
	out := string(r.carry) + rs
	r.carry = nil
	return out, a, truncated
}

// ToolCalls returns the calls a Harmony or Inkling 2 reply carried in its
// protocol channels. It is nil for other families and for a nil splitter.
func (r *ReplySplitter) ToolCalls() []ToolCall {
	if r == nil {
		return nil
	}
	if cs, ok := r.core.(callSource); ok {
		return cs.ToolCalls()
	}
	return nil
}

func (r *ReplySplitter) complete(s string) string {
	if s == "" && len(r.carry) == 0 {
		return ""
	}
	buf := append(r.carry, s...)
	end := 0
	for end < len(buf) && utf8.FullRune(buf[end:]) {
		_, size := utf8.DecodeRune(buf[end:])
		end += size
	}
	out := string(buf[:end])
	r.carry = append(r.carry[:0], buf[end:]...)
	return out
}

// partialRune is the length of an incomplete UTF-8 sequence ending s.
func partialRune(s string) int {
	for k := 1; k <= min(utf8.UTFMax-1, len(s)); k++ {
		if utf8.RuneStart(s[len(s)-k]) {
			if !utf8.FullRuneInString(s[len(s)-k:]) {
				return k
			}
			return 0
		}
	}
	return 0
}
