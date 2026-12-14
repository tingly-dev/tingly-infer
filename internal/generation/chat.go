package generation

import (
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
	Decode       func(context.Context, []int, int, cache.State, decoder.SamplingParams, func(int) error) (int, error)
	VocabSize    int
	vocabOnce    sync.Once
	vocab        [][]byte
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
	if opt.MaxTokens < 1 || opt.MaxTokens >= m.Window {
		return contracts.Result{}, fmt.Errorf("max_tokens must be between 1 and %d", m.Window-1)
	}
	if math.IsNaN(opt.Temperature) || opt.Temperature < 0 || opt.Temperature > 2 || math.IsNaN(opt.TopP) || opt.TopP < 0 || opt.TopP > 1 {
		return contracts.Result{}, errors.New("temperature must be in [0,2] and top_p in [0,1]")
	}
	if !m.SupportsTools() && len(opt.Tools) > 0 {
		return contracts.Result{}, errors.New("model supports text chat only")
	}
	system, turns, err := conversation(messages)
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
	var segments []tokenizer.Segment
	var stops []int
	if m.Program != nil {
		input := make([]tpl.Message, len(messages))
		for i, msg := range messages {
			input[i] = tpl.Message{Role: msg.Role, Content: msg.Content}
		}
		segments, err = m.Program.Segments(input, m.NativeRender)
		if err != nil {
			return contracts.Result{}, err
		}
	} else {
		segments = template.RenderToolsSegments(system, turns, defs)
		stops = template.StopIDs(m.Tokens)
	}
	if answerStart != "" {
		segments = append(segments, tokenizer.Segment{Text: answerStart, Special: true})
	}
	ids, err := m.encode(segments, false)
	if err != nil {
		return contracts.Result{}, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	if len(ids)+opt.MaxTokens > m.Window {
		return contracts.Result{}, fmt.Errorf("conversation and generation exceed %d tokens", m.Window)
	}
	params := decoder.SamplingParams{Temperature: opt.Temperature, TopP: opt.TopP, Seed: opt.Seed, StopIDs: stops}
	if err := plan.constrain(m, template, &params); err != nil {
		return contracts.Result{}, err
	}
	session := contracts.Session(opt, ids)
	stream := m.Tokens.NewStream()
	result := contracts.Result{PromptTokens: len(ids), FinishReason: "stop"}
	trace := observe.From(ctx)
	var text strings.Builder
	write := func(piece string) error {
		if piece == "" {
			return nil
		}
		trace.Text()
		piece = strings.ToValidUTF8(piece, "�")
		text.WriteString(piece)
		if emit != nil {
			return emit(piece)
		}
		return nil
	}
	reply := toolReply{template: template, plan: plan, text: write, emit: opt.OnToolCall}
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
	push := func(piece string) error {
		if splitter != nil {
			_, piece = splitter.Push(piece)
		}
		return reply.push(piece)
	}
	trace.Begin(len(ids))
	cached, err := m.Decode(ctx, ids, opt.MaxTokens, session, params, func(id int) error {
		trace.Token()
		if result.CompletionTokens == 0 {
			if err := contracts.Start(opt); err != nil {
				return err
			}
		}
		result.CompletionTokens++
		piece, err := stream.Write(id)
		if err != nil {
			return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		return push(piece)
	})
	if err != nil {
		return contracts.Result{}, err
	}
	if err := ctx.Err(); err != nil {
		return contracts.Result{}, err
	}
	if err := push(stream.Flush()); err != nil {
		return contracts.Result{}, err
	}
	if splitter != nil {
		_, tail, _ := splitter.Finish()
		if err := reply.push(tail); err != nil {
			return contracts.Result{}, err
		}
	}
	truncated := result.CompletionTokens == opt.MaxTokens
	if len(plan.tools) > 0 {
		if err := reply.finish(truncated, splitter.ToolCalls()); err != nil {
			return contracts.Result{}, err
		}
	}
	result.ToolCalls = reply.calls
	if truncated {
		result.FinishReason = "length"
	} else if len(result.ToolCalls) > 0 {
		result.FinishReason = "tool_calls"
	}
	result.CachedTokens = cached
	result.Text = text.String()
	return result, nil
}

func Prepare(spec model.Spec, window int, encode func([]tokenizer.Segment, bool) ([]int, error)) *Model {
	if encode == nil {
		encode = spec.Tokens.EncodeSegments
	}
	return &Model{encode: encode, Spec: spec, Window: window}
}
