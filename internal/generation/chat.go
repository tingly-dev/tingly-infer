package generation

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Model owns prompt construction and token interpretation for all engines.
type Model struct {
	NativeRender tpl.Render
	encode       func([]tokenizer.Segment, bool) ([]int, error)
	// Decode reports each sampled token. Info carries log-probabilities only
	// when the backend sets Logprobs and the request asks for them. A callback
	// returning contracts.ErrHalt ends generation cleanly.
	Decode    func(context.Context, []int, int, cache.State, decoder.SamplingParams, func(decoder.SampleInfo) error) (int, error)
	VocabSize int
	// Logprobs reports whether Decode fills SampleInfo log-probabilities.
	Logprobs  bool
	vocabOnce sync.Once
	vocab     [][]byte
	model.Spec
	Window int
}

func (m *Model) SupportsTools() bool {
	return m.Tools
}

func (m *Model) SupportsThinking() bool {
	return m.Thinking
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
	system, turns, err := conversation(messages, system)
	if err != nil {
		return contracts.Result{}, err
	}
	plan, err := planTools(opt)
	if err != nil {
		return contracts.Result{}, err
	}

	template, answerStart, err := m.Prompt(opt.EnableThinking, len(plan.tools) > 0, plan.required, plan.allowed)
	if err != nil {
		return contracts.Result{}, err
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
		var segments []tokenizer.Segment
		if m.Program != nil {
			var input []tpl.Message
			if system != "" {
				input = append(input, tpl.Message{Role: "system", Content: system})
			}
			for _, turn := range turns {
				input = append(input, tpl.Message{Role: turn.Role, Content: turn.Content})
			}
			var err error
			if segments, err = m.Program.Segments(input, m.NativeRender); err != nil {
				return nil, err
			}
		} else {
			segments = template.RenderToolsSegments(system, turns, defs)
		}
		if answerStart != "" {
			segments = append(segments, tokenizer.Segment{Text: answerStart, Special: true})
		}
		return segments, nil
	}
	segments, err := render(system, turns)
	if err != nil {
		return contracts.Result{}, err
	}
	var stops []int
	if m.Program == nil {
		stops = template.StopIDs(m.Tokens)
	}
	ids, err := m.encode(segments, false)
	if err != nil {
		return contracts.Result{}, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	if opt.FitContext {
		if opt.MaxTokens = contracts.FitOutput(m.Window, len(ids), opt.MaxTokens); opt.MaxTokens < 1 {
			return contracts.Result{}, fmt.Errorf("conversation fills the %d-token context", m.Window)
		}
	}
	if len(ids)+opt.MaxTokens > m.Window {
		return contracts.Result{}, fmt.Errorf("conversation and generation exceed %d tokens", m.Window)
	}
	params := decoder.SamplingParams{Temperature: opt.Temperature, TopP: opt.TopP, TopK: opt.TopK, Seed: opt.Seed, StopIDs: stops,
		PresencePenalty: opt.PresencePenalty, FrequencyPenalty: opt.FrequencyPenalty, LogitBias: opt.LogitBias,
		Logprobs: opt.Logprobs, TopLogprobs: opt.TopLogprobs}
	if err := plan.constrain(m, template, &params); err != nil {
		return contracts.Result{}, err
	}
	if err := m.structured(opt.ResponseFormat, &params); err != nil {
		return contracts.Result{}, err
	}
	if err := m.thinkingBudget(template, turns, opt.ThinkingBudget, &params); err != nil {
		return contracts.Result{}, err
	}
	var marks []cache.Breakpoint
	if probe != nil {
		marks = m.breakpoints(probe, segments, ids, func(system string, msgs []contracts.Message) ([]tokenizer.Segment, error) {
			system, turns, err := conversation(msgs, system)
			if err != nil {
				return nil, err
			}
			return render(system, turns)
		})
	}
	session := contracts.Session(opt, ids, marks)
	stream := m.Tokens.NewStream()
	result := contracts.Result{PromptTokens: len(ids), FinishReason: "stop"}
	trace := observe.From(ctx)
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
	reply := toolReply{template: template, plan: plan, text: write}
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
	trace.Begin(len(ids))
	var logprobs []contracts.TokenLogprob
	cached, err := m.Decode(ctx, ids, opt.MaxTokens, session, params, func(info decoder.SampleInfo) error {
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
	})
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

func Prepare(spec model.Spec, window int, encode func([]tokenizer.Segment, bool) ([]int, error)) *Model {
	if encode == nil {
		encode = spec.Tokens.EncodeSegments
	}
	return &Model{encode: encode, Spec: spec, Window: window}
}
