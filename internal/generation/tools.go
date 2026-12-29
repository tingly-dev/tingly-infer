package generation

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/gbnf"
	"github.com/tingly-dev/tingly-infer/internal/grammar"
	"github.com/tingly-dev/tingly-infer/internal/media"
)

var functionName = regexp.MustCompile("^[a-zA-Z0-9_-]{1,64}$")

// MediaMarker stands for one image or audio block in a rendered user turn.
// The llama backend splits the marker out and evaluates the media as an mtmd
// chunk, so it keeps its position between text parts. Trusted templates render
// user content verbatim; the marker survives the mask-based segment split.
const MediaMarker = "<__tingly_media__>"

func object(raw []byte) bool {
	raw = bytes.TrimSpace(raw)
	return len(raw) > 0 && raw[0] == '{' && json.Valid(raw)
}

// objectSchema reports a parameter document that describes an object, either
// directly, through a type array, or through a top-level "$ref" the grammar
// compiler resolves.
func objectSchema(raw []byte) bool {
	var doc struct {
		Type json.RawMessage `json:"type"`
		Ref  string          `json:"$ref"`
	}
	if json.Unmarshal(raw, &doc) != nil {
		return false
	}
	if doc.Ref != "" {
		return true
	}
	if len(doc.Type) == 0 {
		return true
	}
	var single string
	if json.Unmarshal(doc.Type, &single) == nil {
		return single == "object"
	}
	var many []string
	if json.Unmarshal(doc.Type, &many) == nil {
		for _, typ := range many {
			if typ == "object" {
				return true
			}
		}
	}
	return false
}

type toolPlan struct {
	tools   []chat.Tool
	allowed map[string]bool
	// strict holds the arguments grammar of each strict tool; a call is
	// validated by matching its canonical arguments.
	strict   map[string]*grammar.Grammar
	prune    map[string]*schemaNode
	required bool
	// auto is true when the model may choose whether to call a tool. It is
	// the case a lazy grammar constrains once the model opens a call.
	auto   bool
	single bool
}

func planTools(opt contracts.ChatOptions) (toolPlan, error) {
	var p toolPlan
	if len(opt.Tools) > 64 {
		return p, errors.New("too many tools")
	}
	p.allowed = map[string]bool{}
	p.strict = map[string]*grammar.Grammar{}
	p.prune = map[string]*schemaNode{}
	for _, def := range opt.Tools {
		f := def.Function
		if def.Type != "function" || !functionName.MatchString(f.Name) || p.allowed[f.Name] {
			return p, errors.New("expected unique function tools")
		}
		declared := f.Parameters
		if len(f.Parameters) == 0 {
			f.Parameters = json.RawMessage(`{"type":"object","properties":{},"additionalProperties":false}`)
		}
		if !object(f.Parameters) || !objectSchema(f.Parameters) {
			return p, errors.New("tool parameters must be an object schema")
		}
		if f.Strict {
			src, err := gbnf.Arguments(gbnf.Tool{Name: f.Name, Parameters: f.Parameters})
			if err != nil {
				return p, fmt.Errorf("unsupported strict schema for %s: %w", f.Name, err)
			}
			g, err := grammar.Parse(src)
			if err != nil {
				return p, fmt.Errorf("%w: strict grammar for %s: %v", contracts.ErrBackend, f.Name, err)
			}
			p.strict[f.Name] = g
		}
		// The injected no-parameters default is a grammar convention, not a
		// client-declared closed schema: a schemaless tool keeps forwarding
		// whatever arguments the model produced.
		p.prune[f.Name] = compileSchema(declared)
		p.allowed[f.Name] = true
		p.tools = append(p.tools, chat.Tool{Name: f.Name, Description: f.Description, Parameters: f.Parameters})
	}
	p.single = opt.ParallelToolCalls != nil && !*opt.ParallelToolCalls
	p.auto = len(p.tools) > 0
	choice := bytes.TrimSpace(opt.ToolChoice)
	if len(choice) == 0 || string(choice) == "null" {
		return p, nil
	}
	if choice[0] == '{' {
		var force struct {
			Type     string
			Function struct{ Name string }
		}
		if json.Unmarshal(choice, &force) != nil || force.Type != "function" || !p.allowed[force.Function.Name] {
			return p, errors.New("tool_choice must name a declared function")
		}
		p.allowed = map[string]bool{force.Function.Name: true}
		p.required, p.auto = true, false
	} else {
		var mode string
		if json.Unmarshal(choice, &mode) != nil {
			return p, errors.New("invalid tool_choice")
		}
		switch mode {
		case "auto":
		case "none":
			p.tools = nil
			p.allowed = nil
			p.auto = false
		case "required":
			p.required, p.auto = true, false
		default:
			return p, errors.New("unsupported tool_choice")
		}
	}
	if p.required && (len(p.tools) == 0 || opt.EnableThinking) {
		return p, errors.New("forced tool calls require tools and thinking disabled")
	}
	return p, nil
}

func (p toolPlan) constrain(m *Model, t *chat.Template, s *Sampling) error {
	if m.DisableToolGrammar || len(p.tools) == 0 {
		return nil
	}
	prefix, suffix, key, array, ok := m.ToolCallWrapper(t)
	if p.required {
		if !ok {
			return errors.New("template cannot constrain required tools")
		}
		var specs []gbnf.Tool
		for _, tool := range p.tools {
			if p.allowed[tool.Name] {
				specs = append(specs, gbnf.Tool{Name: tool.Name, Parameters: tool.Parameters})
			}
		}
		// A model may call several tools in one turn, but only when the
		// template envelopes each call: without a wrapper there is no
		// separator to read. The Go masker stops at the first complete
		// call (StopWhenComplete), so it keeps to one, as before.
		multiple := m.NativeGrammar && !p.single && (array || (prefix != "" && suffix != ""))
		// The Go masker admits the formatting whitespace the model was
		// trained to write, as the GoInfer masker it replaced did: a
		// compact-only call pushes the model off its spelling at every
		// separator (MLX TestEngineToolCallQwen). llama.cpp keeps the
		// compact grammar its tool baselines were recorded with.
		compile := gbnf.SpacedToolCalls
		if m.NativeGrammar {
			compile = gbnf.ToolCalls
		}
		src, err := compile(prefix, suffix, key, array, multiple, specs)
		if err != nil {
			// The declared schema is outside the enforced subset. A silently
			// weakened grammar would let an invalid call through, so this is
			// a client error naming the keyword, not a fallback.
			return fmt.Errorf("unsupported tool schema: %w", err)
		}
		if m.NativeGrammar {
			s.Grammar = src
			return nil
		}
		return m.mask(src, &s.Params)
	}
	if !p.auto || !m.NativeGrammar || !ok {
		// Auto stays unconstrained where no native grammar exists, and a
		// template whose calls carry no marker has nothing to trigger on.
		return nil
	}
	trigger := m.ToolCallTrigger(t)
	if trigger == "" {
		return nil
	}
	// The marker keys the lazy grammar: text before it is untouched, and the
	// call the model starts must be complete and schema-valid. A second call
	// in the same answer is accepted only when the template envelopes it.
	multiple := !p.single && (array || (prefix != "" && suffix != ""))
	specs := make([]gbnf.Tool, 0, len(p.tools))
	for _, tool := range p.tools {
		specs = append(specs, gbnf.Tool{Name: tool.Name, Parameters: tool.Parameters})
	}
	src, err := gbnf.ToolCalls(prefix, suffix, key, array, multiple, specs)
	if err != nil {
		return fmt.Errorf("unsupported tool schema: %w", err)
	}
	s.Grammar = src
	s.Triggers = []string{regexp.QuoteMeta(trigger)}
	return nil
}

// entry is one message after content blocks are flattened into the fields
// the templates render.
type entry struct {
	contracts.Message
	reasoning string
	toolLoop  bool
	// images and audios are the resolved media blocks of a user entry, in
	// prompt order.
	images []media.Image
	audios []media.Audio
}

// expand flattens block messages. A user message becomes its tool results
// followed by one user turn with its text (marked as part of the tool loop
// when it follows results); an assistant message keeps its reasoning, text
// and calls. Consecutive block messages of one role merge, as Anthropic does.
func expand(messages []contracts.Message) ([]entry, error) {
	out := make([]entry, 0, len(messages))
	for i := 0; i < len(messages); i++ {
		msg, first := messages[i], i
		if len(msg.Blocks) == 0 {
			if strings.Contains(msg.Content, MediaMarker) {
				return nil, fmt.Errorf("message %d: text contains the reserved media marker", i+1)
			}
			out = append(out, entry{Message: msg})
			continue
		}
		if msg.Content != "" || len(msg.ToolCalls) > 0 || msg.ToolCallID != "" {
			return nil, fmt.Errorf("message %d mixes content blocks with content or tool fields", i+1)
		}
		blocks := msg.Blocks
		for i+1 < len(messages) && len(messages[i+1].Blocks) > 0 && messages[i+1].Role == msg.Role {
			i++
			if m := messages[i]; m.Content != "" || len(m.ToolCalls) > 0 || m.ToolCallID != "" {
				return nil, fmt.Errorf("message %d mixes content blocks with content or tool fields", i+1)
			}
			blocks = append(slices.Clone(blocks), messages[i].Blocks...)
		}
		var err error
		switch msg.Role {
		case "user":
			out, err = expandUser(out, blocks)
		case "assistant":
			out, err = expandAssistant(out, blocks)
		default:
			err = errors.New("content blocks need role user or assistant; pass the system prompt in ChatOptions.System")
		}
		if err != nil {
			return nil, fmt.Errorf("message %d: %w", first+1, err)
		}
	}
	return out, nil
}

func expandUser(out []entry, blocks []contracts.Block) ([]entry, error) {
	var pieces []string
	var images []media.Image
	var audios []media.Audio
	results := 0
	for _, b := range blocks {
		switch b.Type {
		case contracts.BlockToolResult:
			if len(pieces) > 0 {
				return nil, errors.New("tool_result blocks must precede text and media")
			}
			var parts []string
			for _, c := range b.Content {
				if c.Type != contracts.BlockText {
					return nil, errors.New("tool_result content supports text blocks only")
				}
				if strings.Contains(c.Text, MediaMarker) {
					return nil, errors.New("tool_result text contains the reserved media marker")
				}
				parts = append(parts, c.Text)
			}
			content := strings.Join(parts, "\n")
			// No template can read an error flag: chat.Turn
			// has none, and the Jinja path renders no tool turns.
			// The prefix is the only signal the model gets that the call
			// failed.
			content = contracts.ToolResultContent(content, b.IsError)
			out = append(out, entry{Message: contracts.Message{Role: "tool", ToolCallID: b.ToolUseID, Content: content}})
			results++
		case contracts.BlockText:
			if strings.Contains(b.Text, MediaMarker) {
				return nil, errors.New("user text contains the reserved media marker")
			}
			pieces = append(pieces, b.Text)
		case contracts.BlockImage:
			if len(images) >= media.DefaultMaxImages {
				return nil, fmt.Errorf("at most %d images per request", media.DefaultMaxImages)
			}
			img, err := media.Resolve(b.Source, media.DefaultPolicy())
			if err != nil {
				return nil, fmt.Errorf("image %d: %w", len(images)+1, err)
			}
			images = append(images, img)
			pieces = append(pieces, MediaMarker)
		case contracts.BlockAudio:
			if len(audios) >= media.DefaultMaxAudios {
				return nil, fmt.Errorf("at most %d audio clips per request", media.DefaultMaxAudios)
			}
			audio, err := media.ResolveAudio(b.Source, media.DefaultPolicy())
			if err != nil {
				return nil, fmt.Errorf("audio %d: %w", len(audios)+1, err)
			}
			audios = append(audios, audio)
			pieces = append(pieces, MediaMarker)
		default:
			return nil, fmt.Errorf("unsupported user block %q", b.Type)
		}
	}
	if len(pieces) > 0 {
		out = append(out, entry{Message: contracts.Message{Role: "user", Content: strings.Join(pieces, "\n")}, toolLoop: results > 0, images: images, audios: audios})
	}
	return out, nil
}

func expandAssistant(out []entry, blocks []contracts.Block) ([]entry, error) {
	var text, reasoning []string
	e := entry{Message: contracts.Message{Role: "assistant"}}
	for _, b := range blocks {
		switch b.Type {
		case contracts.BlockText:
			if strings.Contains(b.Text, MediaMarker) {
				return nil, errors.New("text contains the reserved media marker")
			}
			text = append(text, b.Text)
		case contracts.BlockThinking:
			if strings.Contains(b.Thinking, MediaMarker) {
				return nil, errors.New("thinking contains the reserved media marker")
			}
			reasoning = append(reasoning, b.Thinking)
		case contracts.BlockRedactedThinking:
			// Encrypted by another provider; nothing a local model can read.
		case contracts.BlockToolUse:
			if strings.Contains(string(b.Input), MediaMarker) || strings.Contains(b.Name, MediaMarker) {
				return nil, errors.New("tool_use contains the reserved media marker")
			}
			call := contracts.ToolCall{ID: b.ID, Type: "function"}
			call.Function.Name = b.Name
			call.Function.Arguments = string(b.Input)
			if len(bytes.TrimSpace(b.Input)) == 0 {
				call.Function.Arguments = "{}"
			}
			e.ToolCalls = append(e.ToolCalls, call)
		case contracts.BlockImage:
			return nil, errors.New("images are only supported in user messages")
		case contracts.BlockAudio:
			return nil, errors.New("audio is only supported in user messages")
		default:
			return nil, fmt.Errorf("unsupported assistant block %q", b.Type)
		}
	}
	e.Content = strings.Join(text, "\n")
	e.reasoning = strings.Join(reasoning, "\n")
	return append(out, e), nil
}

func conversation(messages []contracts.Message, system string) (string, []chat.Turn, []media.Image, []media.Audio, error) {
	if len(messages) > 0 && messages[0].Role == "system" {
		msg := messages[0]
		if system != "" {
			return "", nil, nil, nil, errors.New("give the system prompt either as ChatOptions.System or as a system message")
		}
		if msg.Content == "" || len(msg.ToolCalls) > 0 || msg.ToolCallID != "" || len(msg.Blocks) > 0 {
			return "", nil, nil, nil, errors.New("invalid system message")
		}
		system = msg.Content
		messages = messages[1:]
	}
	entries, err := expand(messages)
	if err != nil {
		return "", nil, nil, nil, err
	}
	pending := map[string]string{}
	seen := map[string]bool{}
	want := "user"
	results := false
	var turns []chat.Turn
	var images []media.Image
	var audios []media.Audio
	for i, msg := range entries {
		if msg.toolLoop {
			// Text sent with tool results continues the tool loop.
			if want != "assistant" || !results {
				return "", nil, nil, nil, fmt.Errorf("expected %s at turn %d", want, i+1)
			}
			turns = append(turns, chat.Turn{Role: "user", Content: msg.Content, ToolLoop: true})
			images = append(images, msg.images...)
			audios = append(audios, msg.audios...)
			results = false
			continue
		}
		if msg.Role != want || (msg.Role != "assistant" && len(msg.ToolCalls) > 0) || (msg.Role != "tool" && msg.ToolCallID != "") || (msg.Content == "" && len(msg.ToolCalls) == 0 && msg.Role != "tool") {
			return "", nil, nil, nil, fmt.Errorf("expected %s at turn %d", want, i+1)
		}
		results = false
		tr := chat.Turn{Role: msg.Role, Content: msg.Content, Reasoning: msg.reasoning}
		switch msg.Role {
		case "user":
			images = append(images, msg.images...)
			audios = append(audios, msg.audios...)
			want = "assistant"
		case "assistant":
			want = "user"
			for _, c := range msg.ToolCalls {
				if c.Type != "function" || c.ID == "" || seen[c.ID] || !functionName.MatchString(c.Function.Name) || !object([]byte(c.Function.Arguments)) {
					return "", nil, nil, nil, errors.New("invalid assistant tool call")
				}
				seen[c.ID] = true
				pending[c.ID] = c.Function.Name
				tr.ToolCalls = append(tr.ToolCalls, chat.ToolCall{ID: c.ID, Name: c.Function.Name, Arguments: []byte(c.Function.Arguments)})
				want = "tool"
			}
		case "tool":
			tr.ToolCallID = msg.ToolCallID
			tr.ToolName = pending[msg.ToolCallID]
			if tr.ToolName == "" {
				return "", nil, nil, nil, errors.New("unexpected tool_call_id")
			}
			delete(pending, msg.ToolCallID)
			if len(pending) == 0 {
				want = "assistant"
				results = true
			}
		}
		turns = append(turns, tr)
	}
	if want != "assistant" {
		return "", nil, nil, nil, errors.New("expected user or all tool results before generation")
	}
	// expandUser bounds one message; a multi-turn history must not exceed the
	// documented per-request limits either.
	if len(images) > media.DefaultMaxImages {
		return "", nil, nil, nil, fmt.Errorf("at most %d images per request", media.DefaultMaxImages)
	}
	if len(audios) > media.DefaultMaxAudios {
		return "", nil, nil, nil, fmt.Errorf("at most %d audio clips per request", media.DefaultMaxAudios)
	}
	return system, turns, images, audios, nil
}

// toolReply keeps tool syntax out of visible text. The template owns the
// language (Hermes JSON, Qwen XML or Inkling channels). A call becomes
// executable only after its entire envelope and arguments are available.
type toolReply struct {
	template *chat.Template
	plan     toolPlan
	prose    *chat.ProseStreamer
	raw      strings.Builder
	sent     int
	calls    []contracts.ToolCall
	text     func(string) error
	emit     func(int, contracts.ToolCall) error
	// fail counts a generated invocation that the parser rejected. repaired
	// counts each call recovered without the grammar.
	fail     func()
	repaired func()
}

// reject counts a malformed or out-of-schema invocation before failing it.
func (r *toolReply) reject(err error) error {
	if r.fail != nil {
		r.fail()
	}
	return err
}

func (r *toolReply) publish(c chat.ToolCall) error {
	if !r.plan.allowed[c.Name] || !object(c.Arguments) || (r.plan.single && len(r.calls) > 0) {
		return r.reject(fmt.Errorf("%w: invalid tool invocation", contracts.ErrBackend))
	}
	args := c.Arguments
	if r.plan.strict[c.Name] == nil {
		// Small models decoded through the prompt parser can echo schema
		// keywords or another tool's fields into arguments. A schema that
		// forbids extra properties is authoritative: drop anything undeclared
		// before the call leaves the runtime. Strict calls are validated and
		// rejected instead, never rewritten.
		if pruned, changed := pruneArguments(r.plan.prune[c.Name], args); changed {
			args = pruned
		}
	}
	if g := r.plan.strict[c.Name]; g != nil {
		// The grammar fixes one formatting; compare values, not bytes.
		canon, err := gbnf.Canonical(args)
		if err != nil || !g.Match(canon) {
			return r.reject(fmt.Errorf("%w: arguments violate tool schema", contracts.ErrBackend))
		}
	}
	call := contracts.ToolCall{ID: "call_" + rand.Text(), Type: "function"}
	call.Function.Name = c.Name
	call.Function.Arguments = string(args)
	r.calls = append(r.calls, call)
	if r.repaired != nil {
		r.repaired()
	}
	if r.emit != nil {
		return r.emit(len(r.calls)-1, call)
	}
	return nil
}

func (r *toolReply) push(piece string) error {
	if r.prose == nil {
		return r.text(piece)
	}
	r.raw.WriteString(piece)
	if lead := r.prose.Push(piece); lead != "" {
		r.sent += len(lead)
		if err := r.text(lead); err != nil {
			return err
		}
	}
	// Parse only complete envelopes. Re-scan at a close marker, never
	// on each argument token. Keep incomplete calls private on cancellation.
	if !strings.Contains(piece, ">") {
		return nil
	}
	return r.complete()
}

func (r *toolReply) complete() error {
	const closeTag = "</tool_call>"
	for {
		data := r.raw.String()
		start, ok := r.template.ToolCallOpener()
		if !ok {
			return nil
		}
		before, rest, found := strings.Cut(data, start)
		if !found {
			return nil
		}
		body, tail, closed := strings.Cut(rest, closeTag)
		if !closed {
			return nil
		}
		if len(r.calls) > 0 && strings.TrimSpace(before) != "" {
			return r.reject(contracts.ErrBackend)
		}
		body = strings.TrimSpace(body)
		if strings.HasPrefix(body, "<function=") {
			if !strings.HasSuffix(body, "</function>") || strings.Count(body, "<function=") != 1 {
				return r.reject(contracts.ErrBackend)
			}
		} else if !object([]byte(body)) {
			return r.reject(contracts.ErrBackend)
		}
		calls, lead := r.template.ParseToolCallsFor(data[:len(data)-len(tail)], r.plan.tools)
		if len(calls) != 1 || len(lead) < r.sent {
			return r.reject(contracts.ErrBackend)
		}
		if err := r.text(lead[r.sent:]); err != nil {
			return err
		}
		if err := r.publish(calls[0]); err != nil {
			return err
		}
		r.raw.Reset()
		r.raw.WriteString(tail)
		r.sent = 0
	}
}

func (r *toolReply) finish(truncated bool, channel []chat.ToolCall) error {
	if r.prose == nil {
		if !truncated && r.plan.required && len(channel) == 0 {
			return r.reject(contracts.ErrBackend)
		}
		if !truncated {
			for _, call := range channel {
				if err := r.publish(call); err != nil {
					return err
				}
			}
		}
		return nil
	}
	data := r.raw.String()
	opener, _ := r.template.ToolCallOpener()
	if strings.Contains(data, opener) || (truncated && chat.StreamableLen(data, opener) < len(data)) {
		if truncated {
			return nil
		}
		return r.reject(contracts.ErrBackend)
	}
	if len(r.calls) > 0 {
		if strings.TrimSpace(data) != "" {
			return r.reject(contracts.ErrBackend)
		}
		return nil
	}
	if !truncated {
		calls, _ := r.template.ParseToolCallsFor(data, r.plan.tools)
		if len(calls) == 1 && r.sent == 0 && object([]byte(data)) {
			return r.publish(calls[0])
		}
		if r.plan.required {
			return r.reject(contracts.ErrBackend)
		}
	}
	if truncated && (r.plan.required || strings.HasPrefix(strings.TrimSpace(data), "{")) {
		return nil
	}
	// The upstream prose gate trims leading whitespace and holds trailing
	// whitespace. Match that prefix for the non-streaming response too.
	data = strings.TrimLeft(data, " \t\r\n")
	if len(data) < r.sent {
		return r.reject(contracts.ErrBackend)
	}
	return r.text(data[r.sent:])
}
