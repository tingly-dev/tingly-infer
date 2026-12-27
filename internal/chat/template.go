package chat

import (
	"errors"
	"slices"
	"strconv"
	"strings"
	"time"
)

// ErrUnknownTemplate means neither the chat-template string nor the
// vocabulary matched a known family.
var ErrUnknownTemplate = errors.New("chat: unrecognized chat template")

// timeNow is the clock the Llama 3 and Harmony date lines read; tests pin it.
var timeNow = time.Now

// renderFunc renders a conversation, ending with the generation prompt.
type renderFunc func(t *Template, system string, turns []Turn) []Segment

// Template renders a conversation into one family's prompt and reads replies
// to it. A Template is immutable: the With methods return a modified copy.
type Template struct {
	name          string
	render        renderFunc
	stops         []string
	bos           string
	defaultSystem string

	reason *Reasoning
	think  ThinkMode
	effort string

	// nativeTools: the checkpoint's template declares a native tool form
	// (Qwen3.5 XML, Gemma 4's), selected by toolFormat or nativeByDefault.
	nativeTools        bool
	nativeByDefault    bool
	toolFormat         ToolFormat
	contentBeforeCalls bool
	groupsToolResults  bool

	// has reports whether a marker is a token of the checkpoint's vocabulary.
	has func(string) bool
}

func newTemplate(name string, stops []string, render renderFunc) *Template {
	return &Template{name: name, stops: stops, render: render}
}

// Name is the family identifier, e.g. "chatml", "llama3" or "gemma4".
func (t *Template) Name() string { return t.name }

// Stops returns the turn-stop marker strings for this family.
func (t *Template) Stops() Stops { return Stops{Strings: slices.Clone(t.stops)} }

// Reasoning returns the checkpoint's thinking protocol, or nil when unmanaged.
func (t *Template) Reasoning() *Reasoning {
	if t == nil {
		return nil
	}
	return t.reason
}

// ThinkMode returns the thinking mode t renders.
func (t *Template) ThinkMode() ThinkMode {
	if t == nil {
		return ThinkAsIs
	}
	return t.think
}

// WithThinking returns a copy of t rendering thinking mode m, or t when the
// family has no thinking protocol.
func (t *Template) WithThinking(m ThinkMode) *Template {
	if t == nil || m == t.think {
		return t
	}
	if t.name == "inkling2" {
		c := *t
		c.think = m
		return &c
	}
	if t.reason == nil {
		return t
	}
	c := *t
	c.think = m
	return &c
}

// WithToolFormat returns a copy of t rendering tools in format f. Only a
// template that declares a native tool form has a choice.
func (t *Template) WithToolFormat(f ToolFormat) *Template {
	if t == nil || !t.nativeTools || t.toolFormat == f {
		return t
	}
	c := *t
	c.toolFormat = f
	return &c
}

// WithReasoningEffort returns a copy of t with a reasoning effort: low,
// medium or high on Harmony's Reasoning line, or Inkling 2's effort level.
// Every other family, and an unrecognised effort, returns t unchanged.
func (t *Template) WithReasoningEffort(effort string) *Template {
	if t == nil {
		return t
	}
	var e string
	switch t.name {
	case "inkling2":
		lv, ok := inklingEfforts[strings.ToLower(strings.TrimSpace(effort))]
		if !ok {
			return t
		}
		e = strconv.FormatFloat(lv, 'g', -1, 64)
	case "harmony":
		var ok bool
		if e, ok = NormalizeReasoningEffort(effort); !ok {
			return t
		}
	default:
		return t
	}
	c := *t
	c.effort = e
	return &c
}

// ToolFormat returns the selected tool format.
func (t *Template) ToolFormat() ToolFormat {
	if t == nil {
		return ToolFormatAuto
	}
	return t.toolFormat
}

// DeclaresNativeTools reports whether the checkpoint's template declares a
// native tool form this package renders.
func (t *Template) DeclaresNativeTools() bool { return t != nil && t.nativeTools }

// usesNativeTools reports whether tools render in the native form.
func (t *Template) usesNativeTools() bool {
	if t == nil || !t.nativeTools {
		return false
	}
	return t.toolFormat == ToolFormatTemplate || t.toolFormat == ToolFormatAuto && t.nativeByDefault && t.think != ThinkAsIs
}

func (t *Template) systemOr(system string) string {
	if system == "" {
		return t.defaultSystem
	}
	return system
}

// Render is the concatenation of RenderSegments.
func (t *Template) Render(system string, turns []Turn) string {
	return joinSegments(t.RenderSegments(system, turns))
}

// RenderSegments renders the prompt, including any BOS the family's template
// writes (encode without adding another), ending with the generation prompt.
func (t *Template) RenderSegments(system string, turns []Turn) []Segment {
	system = t.systemOr(system)
	var segs []Segment
	if t.reason != nil && t.think != ThinkAsIs {
		segs = t.renderThinking(system, turns)
	} else {
		segs = t.render(t, system, turns)
	}
	if t.bos != "" {
		segs = append([]Segment{{Text: t.bos, Special: true}}, segs...)
	}
	return segs
}

func (t *Template) renderThinking(system string, turns []Turn) []Segment {
	r := t.reason
	switch {
	case r.gemma4:
		on, _ := r.effectiveOn(t.think)
		return gemma4Segments(system, turns, gemma4Opts{think: on, hist: r.hist == histGemma4 || r.oldGemma4, old: r.oldGemma4, scaffold: r.offScaffold()})
	case t.name == "flint":
		return t.render(t, system, turns)
	}
	segs := chatMLSegments(system, turns, t.historyKind())
	return append(segs[:len(segs):len(segs)], r.suffix(t.think)...)
}

// historyKind is the history rule for t's thinking mode.
func (t *Template) historyKind() histKind {
	if t == nil || t.reason == nil || t.think == ThinkAsIs {
		return histNone
	}
	if t.reason.hist == histQwen3 {
		if on, ok := t.reason.effectiveOn(t.think); ok && on {
			return histQwen3Think
		}
	}
	return t.reason.hist
}

// thinkSuffix is the ChatML thinking suffix for t's mode.
func (t *Template) thinkSuffix() []Segment {
	if t.reason == nil || t.reason.gemma4 {
		return nil
	}
	return t.reason.suffix(t.think)
}

// gemma4Think reports a Gemma 4 template rendering with thinking on.
func (t *Template) gemma4Think() bool {
	if t.reason == nil || !t.reason.gemma4 {
		return false
	}
	on, ok := t.reason.effectiveOn(t.think)
	return ok && on
}

// PromptOpensThink reports whether the generation prompt ends inside an open
// think block.
func (t *Template) PromptOpensThink() bool {
	if t == nil || t.reason == nil {
		return false
	}
	on, ok := t.reason.effectiveOn(t.think)
	return ok && on && t.reason.onOpens
}

// PromptOpensThinkFor is PromptOpensThink for a prompt rendered from turns:
// a Gemma 4 prompt after a tool result also continues inside the thought.
func (t *Template) PromptOpensThinkFor(turns []Turn) bool {
	if t.PromptOpensThink() {
		return true
	}
	if t == nil || t.reason == nil || !t.reason.gemma4 || len(turns) == 0 || turns[len(turns)-1].Role != "tool" {
		return false
	}
	on, ok := t.reason.effectiveOn(t.think)
	return ok && on
}

// ThinkingPossible reports whether a reply may contain reasoning.
func (t *Template) ThinkingPossible() bool {
	switch {
	case t == nil:
		return false
	case t.name == "harmony":
		return true
	case t.name == "inkling2":
		return t.think != ThinkOff
	case t.reason == nil:
		return false
	}
	on, ok := t.reason.effectiveOn(t.think)
	return !ok || on
}

// NewReplySplitter returns a stream splitter for replies to a prompt rendered
// by t from turns, or nil when the family's replies carry no structure.
func (t *Template) NewReplySplitter(turns []Turn) *ReplySplitter {
	switch {
	case t == nil:
		return nil
	case t.name == "harmony":
		return newReplySplitter(newHarmonySplitter())
	case t.name == "inkling2":
		return newReplySplitter(newInklingSplitter())
	case t.reason == nil:
		return nil
	}
	return newReplySplitter(newThinkSplitter(t.reason.open, t.reason.close, t.PromptOpensThinkFor(turns)))
}

// Detect resolves the family for a checkpoint: from its chat-template string
// when it has one, else from the special tokens of its vocabulary.
func Detect(meta Meta) (*Template, error) {
	t, err := detect(meta)
	if t != nil {
		t.has = meta.HasToken
	}
	return t, err
}

func detect(meta Meta) (*Template, error) {
	tm := meta.ChatTemplate
	if tm == "" {
		return detectVocab(meta.HasToken)
	}
	has := func(s string) bool { return strings.Contains(tm, s) }
	// Order matters: a specific fingerprint is tested before its generic
	// sibling (Harmony before Gemma 4, Mellum2 before ChatML), and the
	// declined ChatML and [INST] look-alikes before ChatML and Mistral.
	switch {
	case has("<|start|>") && has("<|message|>"):
		return Harmony(), nil
	case has(ikModel) && has(ikText) && has(ikEnd):
		return Inkling2(), nil
	case has("<SPECIAL_10>System"):
		// Nemotron-Nano-9B-v2 opens the same way but adds thinking, tools
		// and another stop.
		if has("<SPECIAL_12>") {
			return nil, ErrUnknownTemplate
		}
		return NemotronH(), nil
	case has("<|turn>") || has("<|channel>"):
		g := Gemma4()
		g.reason = detectGemma4Reasoning(tm)
		// The canonical template, whose tool loop the native renderer ports.
		g.nativeTools = g.reason != nil && g.reason.hist == histGemma4
		g.nativeByDefault = g.nativeTools
		g.contentBeforeCalls = gemma4ContentBeforeCalls(tm)
		return g, nil
	case has("<start_of_turn>"):
		return Gemma3(), nil
	case has("<|start_header_id|>"):
		return Llama3(), nil
	case has("[gMASK]<sop>") && has("<|begin_of_image|>") && has("<|user|>"):
		// GLM-OCR only: GLM-4.5's text template opens the same way.
		return GlmOCR(), nil
	case has("<|observation|>") && has("<|developer|>") && has("<arg_key>"):
		return Flint(), nil
	case has("normalize_content") && has("<|im_start|>"):
		return chatMLFamily(Mellum2(), tm, nil), nil
	case has("## Metadata"):
		// SmolLM3: ChatML markers plus a system preamble the caller never sent.
		return nil, ErrUnknownTemplate
	case has("<function_calls>"):
		// Olmo 3: ChatML markers with an XML tool dialect.
		return nil, ErrUnknownTemplate
	case has("[SYSTEM_PROMPT]"):
		return Ministral(), nil
	case has("<|user|>") && has("<|end|>") && has("<|system|>"):
		return Phi3(), nil
	case has("<|user|>") && has("<|end|>") && has("bos_token"):
		return Phi3Orig(), nil
	case has("<|im_start|>"):
		return chatMLFamily(ChatML(), tm, meta.HasToken), nil
	case has("[INST]"):
		return Mistral(), nil
	}
	return nil, ErrUnknownTemplate
}

// chatMLFamily reads what a ChatML template adds to the generic renderer.
func chatMLFamily(c *Template, tm string, vocab func(string) bool) *Template {
	if vocab != nil {
		c.bos = chatMLBOS(tm, vocab)
	}
	c.defaultSystem = chatMLDefaultSystem(tm)
	c.reason = detectChatMLReasoning(tm)
	c.nativeTools = c.reason != nil && declaresQwen35XML(tm, c.reason.hist)
	c.groupsToolResults = groupsToolResults(tm)
	return c
}

// declaresQwen35XML reports Qwen3.5's XML tool-calling layout.
func declaresQwen35XML(tm string, hist histKind) bool {
	return hist == histQwen35 && strings.Contains(tm, "<function=") && strings.Contains(tm, "<parameter=")
}

// chatMLBOS is the BOS a ChatML template opens with when it can be named:
// the template starts with bos_token and the vocabulary holds LFM2's
// <|startoftext|>.
func chatMLBOS(tm string, has func(string) bool) string {
	s := strings.TrimLeft(tm, " \t\r\n")
	for _, p := range []string{"{{- bos_token", "{{bos_token", "{{ bos_token"} {
		if strings.HasPrefix(s, p) && has("<|startoftext|>") {
			return "<|startoftext|>"
		}
	}
	return ""
}

// detectVocab recognises a bare checkpoint from its special tokens.
func detectVocab(has func(string) bool) (*Template, error) {
	if has == nil {
		return nil, ErrUnknownTemplate
	}
	switch {
	case has("<|start|>") && has("<|message|>") && has("<|channel|>"):
		return Harmony(), nil
	case has("<|im_start|>"):
		return ChatML(), nil
	case has("<start_of_turn>"):
		return Gemma3(), nil
	case has("<|turn>"):
		return Gemma4(), nil
	case has("<|start_header_id|>"):
		return Llama3(), nil
	case has("[SYSTEM_PROMPT]") && has("[INST]"):
		// Ministral 3 ships no template; Mistral v0.3's vocabulary has no
		// [SYSTEM_PROMPT].
		return Ministral(), nil
	case has("<|observation|>") && has("<|developer|>") && has("<arg_key>"):
		return Flint(), nil
	case has(ikModel) && has(ikText) && has(ikEnd):
		return Inkling2(), nil
	}
	return nil, ErrUnknownTemplate
}
