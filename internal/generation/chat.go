package generation

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/grammar"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// Part is one ordered piece of a rendered prompt. Exactly one of Text, Image
// and Audio is set. Special marks trusted template text, never user text.
type Part struct {
	Image   *media.Image
	Audio   *media.Audio
	Text    string
	Special bool
}

// Sampling is one request's decoding control. Grammar is a GBNF document the
// llama.cpp backend installs as a native grammar sampler; backends without
// native grammar ignore it. The remaining parameters are the internal/sampling
// settings every backend already honours.
type Sampling struct {
	sampling.Params
	// Adapter selects one configured LoRA adapter for this request. Backends
	// without adapter support ignore it.
	Adapter Adapter
	// Grammar is a GBNF document a native-grammar backend installs. With
	// Triggers empty it constrains every token (a forced tool call); with
	// Triggers set it is lazy and constrains nothing until one of those
	// regular expressions appears in the generated text.
	Grammar  string
	Triggers []string
	// OnGrammarFallback, when set, is called by a backend that cannot install
	// Grammar and decodes the request through the prompt parser instead.
	OnGrammarFallback func()
}

// Adapter selects one configured LoRA adapter for a generation. An empty Name
// runs the base model. Scale is the adapter weight multiplier; zero is
// equivalent to the base model.
type Adapter struct {
	Name  string
	Scale float32
}

// MediaDecode generates from a prompt that contains images or audio. It
// receives the rendered parts in order, evaluates text and media chunks, and
// returns the prompt token count (including media tokens), the cached
// positions and the effective output limit after the context window was
// applied. It must handle the context window itself because media token
// counts are only known after mtmd tokenizes the prompt.
type MediaDecode func(context.Context, []Part, int, bool, cache.State, Sampling, func(sampling.Result) error) (promptTokens, cached, limit int, err error)

// Model owns prompt construction and token interpretation for all engines.
type Model struct {
	NativeRender tpl.Render
	encode       func([]tokenizer.Segment, bool) ([]int, error)
	// Decode reports each sampled token. Info carries log-probabilities only
	// when the backend sets Logprobs and the request asks for them. A callback
	// returning contracts.ErrHalt ends generation cleanly.
	Decode func(context.Context, []int, int, cache.State, Sampling, func(sampling.Result) error) (int, error)
	// MediaDecode is set by a backend with a multimodal projector. Vision and
	// Audio report which modalities it accepted. MediaProgram and MediaRender
	// are used only for media-bearing prompts, so text-only requests keep the
	// adapter's tool and reasoning rendering.
	MediaDecode  MediaDecode
	MediaProgram *tpl.Program
	MediaRender  tpl.Render
	// Vision is true when the loaded backend can evaluate image input.
	Vision bool
	// Audio is true when the loaded backend can evaluate audio input.
	Audio bool
	// NativeGrammar is set by a backend that installs Sampling.Grammar as a
	// llama.cpp grammar sampler. Without it, forced calls run the same GBNF
	// through the in-house Go masker and auto calls stay on prompt parsing.
	NativeGrammar bool
	// DisableToolGrammar decodes tool calls through the prompt parser: forced
	// calls lose their grammar and auto calls lose the lazy one. It is a
	// diagnostic and benchmark switch; correctness does not depend on it.
	DisableToolGrammar bool
	VocabSize          int
	// Logprobs reports whether Decode fills Result log-probabilities.
	Logprobs  bool
	vocabOnce sync.Once
	vocab     [][]byte
	trieOnce  sync.Once
	trie      *grammar.Vocab
	tool      toolCounters
	model.Spec
	Window int
}

func (m *Model) SupportsTools() bool {
	return m.Tools
}

func (m *Model) SupportsThinking() bool {
	return m.Thinking
}

// SupportsVision reports whether a projector-backed backend can take images.
func (m *Model) SupportsVision() bool {
	return m.Vision && m.MediaDecode != nil
}

// SupportsAudio reports whether a projector-backed backend can take audio.
func (m *Model) SupportsAudio() bool {
	return m.Audio && m.MediaDecode != nil
}

// Chat takes the complete history. emit receives decoded text as it becomes
// available. Returning an error stops generation before the request slot is released.
func (m *Model) Chat(ctx context.Context, messages []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
	if err := ctx.Err(); err != nil {
		return contracts.Result{}, err
	}
	if opt.FitContext {
		if opt.MaxTokens < 0 {
			return contracts.Result{}, errors.New("max_tokens must not be negative")
		}
		opt.MaxTokens = min(cmp.Or(opt.MaxTokens, contracts.DefaultOutputTokens), m.Window-1)
	}
	if opt.MaxTokens < 1 || opt.MaxTokens >= m.Window {
		return contracts.Result{}, fmt.Errorf("max_tokens must be between 1 and %d", m.Window-1)
	}
	if math.IsNaN(opt.Temperature) || opt.Temperature < 0 || opt.Temperature > 2 || math.IsNaN(opt.TopP) || opt.TopP < 0 || opt.TopP > 1 {
		return contracts.Result{}, errors.New("temperature must be in [0,2] and top_p in [0,1]")
	}
	if err := m.checkControls(opt); err != nil {
		return contracts.Result{}, err
	}
	if !m.SupportsTools() && len(opt.Tools) > 0 {
		return contracts.Result{}, errors.New("model supports text chat only")
	}
	probe, err := probeBreakpoints(messages, opt)
	if err != nil {
		return contracts.Result{}, err
	}
	system, err := systemPrompt(opt)
	if err != nil {
		return contracts.Result{}, err
	}
	system, turns, images, audios, err := conversation(messages, system)
	if err != nil {
		return contracts.Result{}, err
	}
	if strings.Contains(system, MediaMarker) {
		return contracts.Result{}, errors.New("system prompt contains the reserved media marker")
	}
	// Raw rendering is the legacy completion path: one user message goes to
	// the engine verbatim. Anything else would need template structure the
	// request does not supply, so reject it instead of dropping it. Tools are
	// rejected here too: with no template, tool planning would dereference a
	// nil *chat.Template.
	if opt.Raw {
		if system != "" || len(turns) != 1 || turns[0].Role != "user" ||
			turns[0].Reasoning != "" || len(turns[0].ToolCalls) > 0 {
			return contracts.Result{}, errors.New("raw prompt requires exactly one user message")
		}
		if len(opt.Tools) > 0 || len(opt.ToolChoice) > 0 || len(images) > 0 || len(audios) > 0 ||
			opt.EnableThinking || opt.ThinkingBudget != 0 || opt.ResponseFormat != nil {
			return contracts.Result{}, errors.New("raw prompt supports plain text decoding only")
		}
	}
	if len(images) > 0 && len(audios) > 0 {
		return contracts.Result{}, errors.New("images and audio cannot be combined in one request")
	}
	if len(images) > 0 {
		if !m.SupportsVision() {
			return contracts.Result{}, errors.New("model does not support image input")
		}
		if probe != nil {
			return contracts.Result{}, errors.New("cache_control cannot be combined with images")
		}
	}
	if len(audios) > 0 {
		if !m.SupportsAudio() {
			return contracts.Result{}, errors.New("model does not support audio input")
		}
		if probe != nil {
			return contracts.Result{}, errors.New("cache_control cannot be combined with audio")
		}
	}
	mediaInput := len(images) > 0 || len(audios) > 0
	plan, err := planTools(opt)
	if err != nil {
		return contracts.Result{}, err
	}
	// Media prompts use the checkpoint's own template, which renders only
	// roles and content. Reject combinations whose history it cannot carry
	// instead of silently dropping calls or reasoning.
	if mediaInput {
		if len(plan.tools) > 0 {
			return contracts.Result{}, errors.New("tools cannot be combined with images or audio")
		}
		if opt.EnableThinking {
			return contracts.Result{}, errors.New("thinking cannot be combined with images or audio")
		}
		if slices.ContainsFunc(turns, func(t chat.Turn) bool { return t.Reasoning != "" }) {
			return contracts.Result{}, errors.New("thinking history cannot be combined with images or audio")
		}
	}

	var template *chat.Template
	var answerStart string
	if !opt.Raw {
		template, answerStart, err = m.Prompt(opt.EnableThinking, len(plan.tools) > 0, plan.required, plan.allowed)
		if err != nil {
			return contracts.Result{}, err
		}
	}
	defs := plan.tools
	if len(defs) == 0 {
		for _, turn := range turns {
			if len(turn.ToolCalls) > 0 {
				return contracts.Result{}, errors.New("replay tool history with tools and tool_choice auto")
			}
		}
	}
	render := func(system string, turns []chat.Turn) ([]tokenizer.Segment, error) {
		if opt.Raw {
			return []tokenizer.Segment{{Text: turns[0].Content}}, nil
		}
		var segments []tokenizer.Segment
		program := m.Program
		native := m.NativeRender
		if mediaInput && m.MediaProgram != nil {
			program, native = m.MediaProgram, m.MediaRender
		}
		if program != nil {
			var input []tpl.Message
			if system != "" {
				input = append(input, tpl.Message{Role: "system", Content: system})
			}
			for _, turn := range turns {
				input = append(input, tpl.Message{Role: turn.Role, Content: turn.Content})
			}
			var err error
			if segments, err = program.Segments(input, native); err != nil {
				return nil, err
			}
		} else {
			segments = m.RenderPrompt(template, system, turns, defs)
		}
		if answerStart != "" {
			segments = append(segments, tokenizer.Segment{Text: answerStart, Special: true})
		}
		return segments, nil
	}
	// One prompt, one renderer: the same choice drives BOS handling and the
	// trace record. A media prompt may use the checkpoint's own native
	// template even when the text adapter is a Go structured template.
	renderer := "chat"
	switch {
	case opt.Raw:
		renderer = "raw"
	case mediaInput && m.MediaProgram != nil:
		renderer = m.MediaProgram.Renderer
	case m.Program != nil:
		renderer = m.Program.Renderer
	}
	segments, err := render(system, turns)
	if err != nil {
		return contracts.Result{}, err
	}
	var stops []int
	// A model rendered by its native/Jinja program has no Go template; end of
	// generation then comes from the tokenizer's end-of-generation tokens.
	if template != nil && (m.Program == nil || mediaInput) {
		stops = stopIDs(template, m.Tokens)
	}
	var ids []int
	var parts []Part
	truncatedTokens := 0
	if mediaInput {
		// Media prompts are tokenized by the multimodal backend, which applies
		// the context window itself. Their image and audio chunks cannot be
		// trimmed, so an over-long media prompt is always an error.
		if parts, err = splitParts(segments, images, audios); err != nil {
			return contracts.Result{}, err
		}
	} else {
		// Jinja and Go templates write their own BOS/special markers, so the
		// encoder must not add another one. Raw prompts need the BOS, and so do
		// llama.cpp built-in renderers: their output omits the leading BOS
		// that the model vocabulary declares (llama2-family even skips it
		// explicitly), matching llama.cpp's own server, which tokenizes chat
		// prompts with add_special.
		addSpecial := opt.Raw || renderer == "llama"
		ids, err = m.encode(segments, addSpecial)
		if err != nil {
			return contracts.Result{}, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		// An omitted limit (FitContext) is resized after the prompt is known,
		// so it only has to reserve one output token before that.
		reserve := opt.MaxTokens
		if opt.FitContext {
			reserve = 1
		}
		if len(ids)+reserve > m.Window {
			if contracts.OverflowPolicy(opt) != contracts.OverflowTruncate {
				return contracts.Result{}, &contracts.ContextOverflowError{PromptTokens: len(ids), Context: m.Window, MaxTokens: opt.MaxTokens}
			}
			count := func(system string, turns []chat.Turn) ([]int, error) {
				segments, err := render(system, turns)
				if err != nil {
					return nil, err
				}
				return m.encode(segments, addSpecial)
			}
			var dropped int
			system, turns, ids, dropped, err = trimToBudget(system, turns, m.Window, opt.MaxTokens, reserve, count)
			if err != nil {
				return contracts.Result{}, err
			}
			truncatedTokens = dropped
			if segments, err = render(system, turns); err != nil {
				return contracts.Result{}, err
			}
			// The client's cache_control breakpoints may point into turns that
			// were just dropped, so this request honours none of them.
			probe = nil
		}
		if opt.FitContext {
			if opt.MaxTokens = contracts.FitOutput(m.Window, len(ids), opt.MaxTokens); opt.MaxTokens < 1 {
				return contracts.Result{}, &contracts.ContextOverflowError{PromptTokens: len(ids), Context: m.Window, MaxTokens: opt.MaxTokens}
			}
		}
		if len(ids)+opt.MaxTokens > m.Window {
			// Both the truncate path and FitOutput guarantee this; keep the
			// check so a backend change cannot silently overrun the window.
			return contracts.Result{}, &contracts.ContextOverflowError{PromptTokens: len(ids), Context: m.Window, MaxTokens: opt.MaxTokens}
		}
	}
	params := Sampling{Adapter: Adapter{Name: opt.Adapter, Scale: opt.AdapterScale},
		Params: sampling.Params{Temperature: opt.Temperature, TopP: opt.TopP, TopK: opt.TopK, Seed: opt.Seed, StopIDs: stops,
			PresencePenalty: opt.PresencePenalty, FrequencyPenalty: opt.FrequencyPenalty, LogitBias: opt.LogitBias,
			Logprobs: opt.Logprobs, TopLogprobs: opt.TopLogprobs}}
	if err := plan.constrain(m, template, &params); err != nil {
		return contracts.Result{}, err
	}
	if err := m.structured(opt.ResponseFormat, &params.Params); err != nil {
		return contracts.Result{}, err
	}
	if err := m.thinkingBudget(template, turns, opt.ThinkingBudget, opt.MaxTokens, &params.Params); err != nil {
		return contracts.Result{}, err
	}
	var marks []cache.Breakpoint
	if probe != nil {
		marks = m.breakpoints(probe, segments, ids, func(system string, msgs []contracts.Message) ([]tokenizer.Segment, error) {
			system, turns, _, _, err := conversation(msgs, system)
			if err != nil {
				return nil, err
			}
			return render(system, turns)
		})
	}
	// Image prompts bypass the automatic prefix pool: a nil prompt cannot
	// match, so an image change can never hit a cached prefix. An explicit
	// session keeps its handle, but the media backend recomputes and does not
	// retain token-matching state, so a stale image prefix is never reused.
	session := contracts.Session(opt, ids, marks)
	stream := m.Tokens.NewStream()
	result := contracts.Result{PromptTokens: len(ids), FinishReason: "stop", TruncatedTokens: truncatedTokens}
	trace := observe.From(ctx)
	trace.Renderer(renderer)
	var text strings.Builder
	blocks := &blockStream{on: opt.OnBlock}
	filter := &stopFilter{stops: opt.Stop, out: func(piece string) error {
		if piece == "" {
			return nil
		}
		trace.Text()
		text.WriteString(piece)
		if err := blocks.delta(contracts.BlockText, piece); err != nil {
			return err
		}
		if emit != nil {
			return emit(piece)
		}
		return nil
	}}
	write := func(piece string) error {
		return filter.push(strings.ToValidUTF8(piece, "�"))
	}
	var grammarFailed atomic.Bool
	if params.Grammar != "" {
		params.OnGrammarFallback = func() { grammarFailed.Store(true) }
	}
	reply := toolReply{template: template, plan: plan, text: write, fail: m.noteParseFailure}
	// A forced call decoded without a grammar (masker failure, native install
	// failure or the diagnostic switch) is recovered by the parser; count it.
	if plan.required {
		fallback := params.Grammar == "" && params.LogitProcessor == nil
		reply.repaired = func() {
			if fallback || grammarFailed.Load() {
				m.noteRepaired()
			}
		}
	}
	// Text held for a possible stop sequence precedes the call.
	reply.emit = func(i int, c contracts.ToolCall) error {
		if err := filter.flush(); err != nil {
			return err
		}
		if err := blocks.tool(c); err != nil {
			return err
		}
		if opt.OnToolCall != nil {
			return opt.OnToolCall(i, c)
		}
		return nil
	}
	if len(plan.tools) > 0 {
		if opener, ok := template.ToolCallOpener(); ok {
			reply.prose = chat.NewBareAwareProseStreamer(opener)
		}
	}
	// Only visible answer text reaches the client. The generation budget
	// includes all generated tokens, even when a reasoning block is truncated.
	var splitter *chat.ReplySplitter
	if template != nil {
		splitter = template.NewReplySplitter(turns)
	}
	if answerStart != "" {
		splitter.Push(answerStart)
	}
	think := func(reasoning string) error {
		return blocks.delta(contracts.BlockThinking, strings.ToValidUTF8(reasoning, "�"))
	}
	push := func(piece string) error {
		if splitter != nil {
			var reasoning string
			reasoning, piece = splitter.Push(piece)
			if err := think(reasoning); err != nil {
				return err
			}
		}
		return reply.push(piece)
	}
	var logprobs []contracts.TokenLogprob
	consume := func(info sampling.Result) error {
		id := info.ID
		trace.Token()
		if result.CompletionTokens == 0 {
			if err := contracts.Start(opt); err != nil {
				return err
			}
		}
		result.CompletionTokens++
		if opt.Logprobs {
			entry := m.logprob(id, info.Logprob)
			entry.Top = make([]contracts.TokenLogprob, 0, len(info.Top))
			for _, alt := range info.Top {
				entry.Top = append(entry.Top, m.logprob(alt.ID, alt.Logprob))
			}
			logprobs = append(logprobs, entry)
		}
		piece, err := stream.Write(id)
		if err != nil {
			return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		return push(piece)
	}
	var cached int
	if len(parts) > 0 {
		var promptTokens, effective int
		promptTokens, cached, effective, err = m.MediaDecode(ctx, parts, opt.MaxTokens, opt.FitContext, session, params, consume)
		if err == nil {
			result.PromptTokens = promptTokens
			if effective > 0 {
				opt.MaxTokens = effective
			}
		}
	} else {
		trace.Begin(len(ids))
		cached, err = m.Decode(ctx, ids, opt.MaxTokens, session, params, consume)
	}
	// A backend without early-exit support passes ErrHalt through.
	if err != nil && !errors.Is(err, contracts.ErrHalt) {
		return contracts.Result{}, err
	}
	if err := ctx.Err(); err != nil {
		return contracts.Result{}, err
	}
	// After a stop match the filter discards the remaining text.
	if err := push(stream.Flush()); err != nil && !errors.Is(err, contracts.ErrHalt) {
		return contracts.Result{}, err
	}
	if splitter != nil {
		reasoning, tail, _ := splitter.Finish()
		if err := think(reasoning); err != nil {
			return contracts.Result{}, err
		}
		if err := reply.push(tail); err != nil && !errors.Is(err, contracts.ErrHalt) {
			return contracts.Result{}, err
		}
	}
	truncated := result.CompletionTokens == opt.MaxTokens && !filter.hit
	// A stop sequence ends the answer; a call it cut off is discarded with
	// the rest of the text, like any output after the match.
	if len(plan.tools) > 0 && !filter.hit {
		if err := filter.flush(); err != nil {
			return contracts.Result{}, err
		}
		if err := reply.finish(truncated, splitter.ToolCalls()); err != nil {
			return contracts.Result{}, err
		}
	}
	if err := filter.flush(); err != nil {
		return contracts.Result{}, err
	}
	if err := blocks.stop(); err != nil {
		return contracts.Result{}, err
	}
	result.ToolCalls = reply.calls
	result.Blocks = blocks.blocks
	switch {
	case truncated:
		result.FinishReason, result.StopReason = "length", contracts.StopMaxTokens
	case len(result.ToolCalls) > 0:
		result.FinishReason, result.StopReason = "tool_calls", contracts.StopToolUse
	case filter.hit:
		result.StopReason, result.StopSequence = contracts.StopSequence, filter.matched
	default:
		result.StopReason = contracts.StopEndTurn
	}
	result.CachedTokens = cached
	result.Text = text.String()
	if opt.Logprobs {
		result.Logprobs = visibleLogprobs(logprobs, len(result.Text))
	}
	return result, nil
}

// stopIDs resolves a template's stop markers through the model tokenizer:
// the end-of-sequence and end-of-turn ids, then each stop string that is a
// single token in the vocabulary, each id once in that order.
func stopIDs(t *chat.Template, tok *tokenizer.Tokenizer) []int {
	var ids []int
	add := func(id int) {
		if id >= 0 && !slices.Contains(ids, id) {
			ids = append(ids, id)
		}
	}
	sp := tok.Special()
	add(sp.EOS)
	add(sp.EndOfTurn)
	for _, s := range t.Stops().Strings {
		if id, ok := tok.TokenID(s); ok {
			add(id)
		}
	}
	return ids
}

// splitParts replaces each media marker in the rendered segments with an
// image or audio part, preserving the block order. A request carries one media
// kind, so either images or audios is non-empty, never both. Trusted template
// text keeps its special-token flag; user text never becomes special.
func splitParts(segments []tokenizer.Segment, images []media.Image, audios []media.Audio) ([]Part, error) {
	total, kind := len(images), "image"
	if len(audios) > 0 {
		total, kind = len(audios), "audio"
	}
	var parts []Part
	next := 0
	for _, s := range segments {
		text := s.Text
		for {
			i := strings.Index(text, MediaMarker)
			if i < 0 {
				if text != "" {
					parts = append(parts, Part{Text: text, Special: s.Special})
				}
				break
			}
			if i > 0 {
				parts = append(parts, Part{Text: text[:i], Special: s.Special})
			}
			if next >= total {
				return nil, fmt.Errorf("template rendered more media markers than %ss", kind)
			}
			if len(audios) > 0 {
				audio := audios[next]
				parts = append(parts, Part{Audio: &audio})
			} else {
				img := images[next]
				parts = append(parts, Part{Image: &img})
			}
			next++
			text = text[i+len(MediaMarker):]
		}
	}
	if next != total {
		return nil, fmt.Errorf("template did not preserve %d %s marker(s)", total-next, kind)
	}
	if len(parts) == 0 {
		return nil, errors.New("empty prompt")
	}
	return parts, nil
}

func Prepare(spec model.Spec, window int, encode func([]tokenizer.Segment, bool) ([]int, error)) *Model {
	if encode == nil {
		encode = spec.Tokens.EncodeSegments
	}
	return &Model{encode: encode, Spec: spec, Window: window}
}
