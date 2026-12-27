package chat

import (
	"bytes"
	"encoding/json"
	"strings"
)

const (
	hmStartTok     = "<|start|>"
	hmChannelTok   = "<|channel|>"
	hmMessageTok   = "<|message|>"
	hmConstrainTok = "<|constrain|>"
	hmEndTok       = "<|end|>"
	hmReturnTok    = "<|return|>"
	hmCallTok      = "<|call|>"

	hmMaxHeader = 512
)

var (
	hmTopMarkers  = []string{hmStartTok, hmChannelTok, hmEndTok, hmReturnTok, hmCallTok}
	hmBodyMarkers = []string{hmEndTok, hmReturnTok, hmCallTok}
)

type hmState uint8

const (
	hmTop hmState = iota
	hmHeader
	hmBody
)

type hmRoute uint8

const (
	hmToContent hmRoute = iota
	hmToReasoning
	hmToCall
)

// hmCall is a channel message addressed to a recipient.
type hmCall struct {
	channel, recipient, constrain string
	args                          string
}

// harmonySplitter incrementally separates a streamed Harmony reply into
// reasoning, content and recipient calls.
type harmonySplitter struct {
	state  hmState
	buf    string
	header string

	route   hmRoute
	started bool
	stray   bool

	emitted   [3]bool
	sawReason bool
	answered  bool

	calls       []hmCall
	curCallArgs strings.Builder
}

func newHarmonySplitter() replyCore { return &harmonySplitter{} }

// ToolCalls converts the collected functions.* recipient messages.
func (s *harmonySplitter) ToolCalls() []ToolCall { return hmToolCalls(s.calls) }

// InReasoning reports whether the reply entered analysis without yet
// emitting answer content.
func (s *harmonySplitter) InReasoning() bool {
	if s.state == hmBody && s.route == hmToContent {
		return false
	}
	return s.sawReason && !s.answered
}

// Push feeds the next chunk and returns the reasoning and content that are
// safe to emit now.
func (s *harmonySplitter) Push(chunk string) (reasoning, content string) {
	s.buf += chunk
	var out [3]strings.Builder
	emit := func(r hmRoute, text string) {
		if text == "" {
			return
		}
		if !s.started {
			s.started = true
			if s.emitted[r] {
				text = "\n\n" + text
			}
			s.emitted[r] = true
		}
		if r == hmToContent {
			s.answered = true
		}
		out[r].WriteString(text)
	}
	strayText := func(text string) {
		if !s.stray {
			s.stray, s.route, s.started = true, hmToContent, false
		}
		emit(hmToContent, text)
	}
	for {
		switch s.state {
		case hmTop:
			tr := strings.TrimLeft(s.buf, " \t\r\n")
			if tr == "" {
				return out[hmToReasoning].String(), out[hmToContent].String()
			}
			i, which, hold := hmScan(s.buf, hmTopMarkers)
			if i < 0 {
				if !strings.HasPrefix(tr, "<") || hold == 0 {
					keep := len(strings.TrimRight(s.buf[:len(s.buf)-hold], " \t\r\n"))
					strayText(s.buf[:keep])
					s.buf = s.buf[keep:]
				}
				return out[hmToReasoning].String(), out[hmToContent].String()
			}
			if lead := strings.TrimRight(s.buf[:i], " \t\r\n"); strings.TrimSpace(lead) != "" {
				strayText(lead)
			}
			s.stray = false
			s.buf = s.buf[i+len(which):]
			switch which {
			case hmStartTok:
				s.state, s.header = hmHeader, ""
			case hmChannelTok:
				s.state, s.header = hmHeader, hmChannelTok
			}
		case hmHeader:
			i := strings.Index(s.buf, hmMessageTok)
			if i < 0 {
				if len(s.header)+len(s.buf) > hmMaxHeader {
					s.stray = false
					strayText(s.header + s.buf)
					s.header, s.buf, s.state = "", "", hmTop
					continue
				}
				_, _, hold := hmScan(s.buf, []string{hmMessageTok})
				s.header += s.buf[:len(s.buf)-hold]
				s.buf = s.buf[len(s.buf)-hold:]
				return out[hmToReasoning].String(), out[hmToContent].String()
			}
			s.header += s.buf[:i]
			s.buf = s.buf[i+len(hmMessageTok):]
			s.openMessage()
		case hmBody:
			i, which, hold := hmScan(s.buf, hmBodyMarkers)
			if i < 0 {
				s.body(s.buf[:len(s.buf)-hold], emit)
				s.buf = s.buf[len(s.buf)-hold:]
				return out[hmToReasoning].String(), out[hmToContent].String()
			}
			s.body(s.buf[:i], emit)
			if s.route == hmToCall && len(s.calls) > 0 {
				s.calls[len(s.calls)-1].args = s.curCallArgs.String()
				s.curCallArgs.Reset()
			}
			s.buf = s.buf[i+len(which):]
			s.state = hmTop
		}
	}
}

func (s *harmonySplitter) body(text string, emit func(hmRoute, string)) {
	if text == "" {
		return
	}
	if s.route == hmToCall {
		s.curCallArgs.WriteString(text)
		return
	}
	emit(s.route, text)
}

func (s *harmonySplitter) openMessage() {
	channel, recipient, constrain := hmParseHeader(s.header)
	s.header = ""
	s.state, s.started, s.stray = hmBody, false, false
	switch {
	case recipient != "":
		s.route = hmToCall
		s.curCallArgs.Reset()
		s.calls = append(s.calls, hmCall{channel: channel, recipient: recipient, constrain: constrain})
	case channel == "analysis":
		s.route, s.sawReason = hmToReasoning, true
	default:
		s.route = hmToContent
	}
}

// Flush ends the reply and returns any held-back tail.
func (s *harmonySplitter) Flush() (reasoning, content string) {
	defer func() { s.buf, s.header = "", "" }()
	if s.state == hmBody && s.route == hmToCall && len(s.calls) > 0 {
		if strings.TrimSpace(s.buf) != "" {
			s.curCallArgs.WriteString(s.buf)
		}
		s.calls[len(s.calls)-1].args = s.curCallArgs.String()
		s.curCallArgs.Reset()
		return "", ""
	}
	if s.state != hmBody && s.state != hmTop {
		return "", ""
	}
	if strings.TrimSpace(s.buf) == "" && !(s.state == hmTop && s.stray) {
		return "", ""
	}
	route := s.route
	if s.state == hmTop {
		route = hmToContent
		if !s.stray {
			s.stray, s.started = true, false
		}
	}
	text := s.buf
	if !s.started {
		s.started = true
		if s.emitted[route] {
			text = "\n\n" + text
		}
		s.emitted[route] = true
	}
	if route == hmToReasoning {
		return text, ""
	}
	s.answered = true
	return "", text
}

func hmParseHeader(h string) (channel, recipient, constrain string) {
	if before, after, ok := strings.Cut(h, hmConstrainTok); ok {
		constrain = hmField(after)
		h = before
	}
	if _, after, ok := strings.Cut(h, hmChannelTok); ok {
		channel = hmField(after)
	}
	if _, after, ok := strings.Cut(h, "to="); ok {
		recipient = hmField(after)
	}
	return channel, recipient, constrain
}

func hmField(s string) string {
	if i := strings.IndexAny(s, " \t\r\n<"); i >= 0 {
		s = s[:i]
	}
	return s
}

// hmScan finds the earliest marker in s. With none, hold is the length of the
// longest suffix of s that is a proper prefix of a marker.
func hmScan(s string, markers []string) (idx int, which string, hold int) {
	idx = -1
	for _, m := range markers {
		if i := strings.Index(s, m); i >= 0 && (idx < 0 || i < idx) {
			idx, which = i, m
		}
	}
	if idx >= 0 {
		return idx, which, 0
	}
	for _, m := range markers {
		for k := min(len(m)-1, len(s)); k > hold; k-- {
			if strings.HasSuffix(s, m[:k]) {
				hold = k
				break
			}
		}
	}
	return -1, "", hold
}

// hmToolCalls converts functions.* recipient messages with a JSON object body.
func hmToolCalls(calls []hmCall) []ToolCall {
	var out []ToolCall
	for _, c := range calls {
		name, ok := strings.CutPrefix(c.recipient, "functions.")
		if !ok || name == "" {
			continue
		}
		args := bytes.TrimSpace([]byte(c.args))
		if len(args) == 0 {
			args = []byte("{}")
		}
		var obj map[string]json.RawMessage
		if json.Unmarshal(args, &obj) != nil || obj == nil {
			continue
		}
		var compact bytes.Buffer
		if json.Compact(&compact, args) != nil {
			continue
		}
		out = append(out, ToolCall{Name: name, Arguments: json.RawMessage(compact.Bytes())})
	}
	return out
}

// parseHarmonyTools parses a complete reply into tool calls and leading prose.
func parseHarmonyTools(out string) ([]ToolCall, string) {
	sp := &harmonySplitter{}
	_, c1 := sp.Push(out)
	_, c2 := sp.Flush()
	calls := sp.ToolCalls()
	if len(calls) == 0 {
		return nil, out
	}
	return calls, strings.TrimSpace(c1 + c2)
}
