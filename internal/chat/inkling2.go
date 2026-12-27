package chat

import (
	"bytes"
	"encoding/json"
	"io"
	"sort"
	"strconv"
	"strings"
)

// Inkling 2 message and content control markers.
const (
	ikUser     = "<|message_user|>"
	ikModel    = "<|message_model|>"
	ikSystem   = "<|message_system|>"
	ikTool     = "<|message_tool|>"
	ikText     = "<|content_text|>"
	ikThinking = "<|content_thinking|>"
	ikXML      = "<|content_xml|>"
	ikCallJSON = "<|content_invoke_tool_json|>"
	ikCallText = "<|content_invoke_tool_text|>"
	ikEnd      = "<|end_message|>"
	ikEOS      = "<|content_model_end_sampling|>"
)

// inklingEfforts maps a named reasoning effort to the level written into the
// prompt.
var inklingEfforts = map[string]float64{
	"none":    0,
	"minimal": 0.1,
	"low":     0.2,
	"medium":  0.7,
	"high":    0.9,
	"xhigh":   0.99,
	"max":     0.99,
}

// Inkling2 is Inkling 2's template with its default reasoning effort, 0.9.
func Inkling2() *Template {
	return newTemplate("inkling2", []string{ikEOS}, func(t *Template, system string, turns []Turn) []Segment {
		return inkling2Segments(t.inklingEffort(), system, turns, nil)
	})
}

func (t *Template) inklingEffort() string {
	switch {
	case t.think == ThinkOff:
		return "0"
	case t.effort != "":
		return t.effort
	}
	return "0.9"
}

// inkling2Segments renders tool declarations, system prompt, effort line and
// turns.
func inkling2Segments(effort, system string, turns []Turn, tools []Tool) []Segment {
	var b segBuf
	if len(tools) > 0 {
		b.sp(ikSystem)
		b.ct("tool_declare")
		b.sp(ikXML)
		b.ct(inklingDecls(tools))
		b.sp(ikEnd)
	}
	if system != "" {
		b.sp(ikSystem + ikText)
		b.ct(system)
		b.sp(ikEnd)
	}
	b.sp(ikSystem + ikText)
	b.ct("Thinking effort level: " + effort)
	b.sp(ikEnd)
	for _, tr := range turns {
		switch tr.Role {
		case "assistant":
			if tr.Reasoning != "" {
				b.sp(ikModel + ikThinking)
				b.ct(tr.Reasoning)
				b.sp(ikEnd)
			}
			if tr.Content != "" || (len(tr.ToolCalls) == 0 && tr.Reasoning == "") {
				b.sp(ikModel + ikText)
				b.ct(tr.Content)
				b.sp(ikEnd)
			}
			for _, c := range tr.ToolCalls {
				b.sp(ikModel)
				b.ct(c.Name)
				b.sp(ikCallJSON)
				b.ct(inklingCallJSON(c))
				b.sp(ikEnd)
			}
			b.sp(ikEOS)
		case "tool":
			b.sp(ikTool)
			b.ct(tr.ToolName)
			b.sp(ikText)
			b.ct(tr.Content)
			b.sp(ikEnd)
		default:
			b.sp(ikUser + ikText)
			b.ct(tr.Content)
			b.sp(ikEnd)
		}
	}
	return b.segs
}

// inklingJSON re-encodes raw as transformers' tojson does: Python's
// json.dumps(ensure_ascii=False, separators=(",", ":")) of the decoded value.
// Key order is kept, or sorted with sortKeys; a number keeps its literal text;
// an input's own escapes come out as characters. Input that is not exactly one
// JSON value is returned unchanged.
func inklingJSON(raw json.RawMessage, sortKeys bool) string {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var b strings.Builder
	if len(bytes.TrimSpace(raw)) == 0 || inklingWrite(&b, dec, sortKeys) != nil {
		return string(raw)
	}
	if _, err := dec.Token(); err != io.EOF {
		return string(raw)
	}
	return b.String()
}

func inklingWrite(b *strings.Builder, dec *json.Decoder, sortKeys bool) error {
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	switch v := tok.(type) {
	case json.Delim:
		switch v {
		case '[':
			b.WriteByte('[')
			for i := 0; dec.More(); i++ {
				if i > 0 {
					b.WriteByte(',')
				}
				if err := inklingWrite(b, dec, sortKeys); err != nil {
					return err
				}
			}
			b.WriteByte(']')
		case '{':
			type member struct{ key, val string }
			var ms []member
			for dec.More() {
				kt, err := dec.Token()
				if err != nil {
					return err
				}
				key, _ := kt.(string)
				var vb strings.Builder
				if err := inklingWrite(&vb, dec, sortKeys); err != nil {
					return err
				}
				ms = append(ms, member{key, vb.String()})
			}
			if sortKeys {
				sort.SliceStable(ms, func(i, j int) bool { return ms[i].key < ms[j].key })
			}
			b.WriteByte('{')
			for i, m := range ms {
				if i > 0 {
					b.WriteByte(',')
				}
				b.WriteString(pyQuote(m.key))
				b.WriteByte(':')
				b.WriteString(m.val)
			}
			b.WriteByte('}')
		}
		_, err = dec.Token()
		return err
	case string:
		b.WriteString(pyQuote(v))
	case json.Number:
		b.WriteString(v.String())
	case bool:
		b.WriteString(strconv.FormatBool(v))
	case nil:
		b.WriteString("null")
	}
	return nil
}

func inklingDecls(tools []Tool) string {
	specs := make([]map[string]json.RawMessage, len(tools))
	for i, tl := range tools {
		params := tl.Parameters
		if p := bytes.TrimSpace(params); len(p) == 0 || string(p) == "null" {
			params = json.RawMessage("{}")
		}
		d, _ := json.Marshal(tl.Description)
		n, _ := json.Marshal(tl.Name)
		specs[i] = map[string]json.RawMessage{"description": d, "name": n, "parameters": params, "type": json.RawMessage(`"function"`)}
	}
	raw, _ := json.Marshal(specs)
	return inklingJSON(raw, true)
}

func inklingCallJSON(c ToolCall) string {
	var args map[string]json.RawMessage
	dec := json.NewDecoder(bytes.NewReader(c.Arguments))
	dec.UseNumber()
	_ = dec.Decode(&args)
	keys := make([]string, 0, len(args))
	for k := range args {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	b.WriteString(`{"name":` + pyQuote(c.Name) + `,"args":{`)
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(pyQuote(k) + ":" + inklingJSON(args[k], false))
	}
	b.WriteString("}}")
	return b.String()
}

type inklingRoute uint8

const (
	rtContent inklingRoute = iota
	rtReasoning
	rtCall
)

// Splitter states: between messages, in a header, in a content body.
const (
	ikIdle = iota
	ikHeader
	ikBody
)

// inklingCall is a raw tool-invocation message of a reply.
type inklingCall struct{ name, body string }

// inklingSplitter separates a streamed Inkling 2 reply into reasoning,
// content and tool calls.
type inklingSplitter struct {
	buf      string
	state    uint8
	header   string
	route    inklingRoute
	emitted  [3]bool
	started  bool
	reasoned bool
	answered bool
	done     bool
	calls    []inklingCall
	callBody strings.Builder
}

func newInklingSplitter() replyCore { return &inklingSplitter{} }

// ToolCalls converts the collected invocation messages into calls.
func (s *inklingSplitter) ToolCalls() []ToolCall { return inklingToolCalls(s.calls) }

var inklingMarkers = []string{ikModel, ikText, ikThinking, ikCallJSON, ikCallText, ikEnd, ikEOS, ikUser, ikSystem, ikTool}

// inklingHold is the length of a trailing partial marker to hold back.
func inklingHold(s string) int {
	i := strings.LastIndexByte(s, '<')
	if i < 0 {
		return 0
	}
	tail := s[i:]
	for _, m := range inklingMarkers {
		if len(tail) < len(m) && strings.HasPrefix(m, tail) {
			return len(tail)
		}
	}
	return 0
}

// InReasoning reports a thinking message seen with no answer content yet.
func (s *inklingSplitter) InReasoning() bool {
	if s.state == ikBody && s.route == rtContent {
		return false
	}
	return s.reasoned && !s.answered
}

func (s *inklingSplitter) Push(chunk string) (reasoning, content string) {
	if s.done {
		return "", ""
	}
	s.buf += chunk
	var out [3]strings.Builder
	emit := func(r inklingRoute, text string) {
		if text == "" {
			return
		}
		if r == rtCall {
			s.callBody.WriteString(text)
			return
		}
		if !s.started {
			s.started = true
			if s.emitted[r] {
				text = "\n\n" + text
			}
			s.emitted[r] = true
		}
		if r == rtContent {
			s.answered = true
		}
		out[r].WriteString(text)
	}
	// place routes the text before a marker by the current state.
	place := func(text string) {
		switch s.state {
		case ikIdle:
			// Stray text outside a message is content; whitespace alone is
			// dropped until such text has started.
			if strings.TrimSpace(text) != "" || s.started && s.route == rtContent {
				s.route = rtContent
				emit(rtContent, text)
			}
		case ikHeader:
			s.header += text
		default:
			emit(s.route, text)
		}
	}
	for !s.done {
		i, m := firstInklingMarker(s.buf)
		if i < 0 {
			keep := max(inklingHold(s.buf), partialRune(s.buf))
			text := s.buf[:len(s.buf)-keep]
			if s.state == ikIdle && !s.started && strings.TrimSpace(text) == "" {
				// Whitespace outside a message is dropped only before a
				// marker; hold it until the reply shows which, so the split
				// does not depend on chunking.
				break
			}
			s.buf = s.buf[len(s.buf)-keep:]
			place(text)
			break
		}
		text := s.buf[:i]
		s.buf = s.buf[i+len(m):]
		place(text)
		switch m {
		case ikModel:
			s.closeMessage()
			s.state, s.header = ikHeader, ""
		case ikThinking, ikText, ikCallJSON, ikCallText:
			if s.state != ikHeader {
				s.closeMessage()
			}
			s.state, s.started = ikBody, false
			switch m {
			case ikThinking:
				s.route, s.reasoned = rtReasoning, true
			case ikText:
				s.route = rtContent
			default:
				s.route = rtCall
				s.callBody.Reset()
			}
		case ikEnd:
			s.closeMessage()
		case ikEOS, ikUser, ikSystem, ikTool:
			s.closeMessage()
			s.done = true
		}
	}
	return out[rtReasoning].String(), out[rtContent].String()
}

func (s *inklingSplitter) closeMessage() {
	if s.state == ikBody && s.route == rtCall {
		s.calls = append(s.calls, inklingCall{strings.TrimSpace(s.header), s.callBody.String()})
		s.callBody.Reset()
	}
	s.state, s.started, s.route = ikIdle, false, rtContent
}

func firstInklingMarker(s string) (int, string) {
	best, bm := -1, ""
	for _, m := range inklingMarkers {
		if i := strings.Index(s, m); i >= 0 && (best < 0 || i < best) {
			best, bm = i, m
		}
	}
	return best, bm
}

func (s *inklingSplitter) Flush() (reasoning, content string) {
	rest := s.buf
	s.buf = ""
	if s.done || rest == "" {
		if !s.done {
			s.closeMessage()
		}
		return "", ""
	}
	var r, c string
	switch {
	case s.state == ikBody && s.route == rtReasoning:
		r = rest
	case s.state == ikBody && s.route == rtCall:
		s.callBody.WriteString(rest)
	case s.state == ikHeader:
	default:
		if strings.TrimSpace(rest) != "" || s.state == ikBody {
			c = rest
			s.answered = true
		}
	}
	s.closeMessage()
	return r, c
}

// inklingToolCalls turns invocation messages into calls, skipping any whose
// body is not JSON, whose args are not an object, or that have no name.
func inklingToolCalls(calls []inklingCall) []ToolCall {
	var out []ToolCall
	for _, c := range calls {
		var body struct {
			Name string          `json:"name"`
			Args json.RawMessage `json:"args"`
		}
		if json.Unmarshal(bytes.TrimSpace([]byte(c.body)), &body) != nil {
			continue
		}
		args := body.Args
		if len(args) == 0 {
			args = json.RawMessage("{}")
		}
		var obj map[string]json.RawMessage
		var compact bytes.Buffer
		if json.Unmarshal(args, &obj) != nil || obj == nil || json.Compact(&compact, args) != nil {
			continue
		}
		name := c.name
		if name == "" {
			name = body.Name
		}
		if name == "" {
			continue
		}
		out = append(out, ToolCall{Name: name, Arguments: json.RawMessage(compact.Bytes())})
	}
	return out
}

// parseInklingTools parses a complete reply into calls and the answer prose.
func parseInklingTools(out string) ([]ToolCall, string) {
	sp := &inklingSplitter{}
	_, c1 := sp.Push(out)
	_, c2 := sp.Flush()
	calls := sp.ToolCalls()
	if len(calls) == 0 {
		return nil, out
	}
	return calls, strings.TrimSpace(c1 + c2)
}
