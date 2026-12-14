package generation

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/catalog"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Model owns prompt construction and token interpretation for all engines.
type Model struct {
	encode    func([]tokenizer.Segment, bool) ([]int, error)
	Decode    func(context.Context, []int, int, cache.State, decoder.SamplingParams, func(int) error) (int, error)
	VocabSize int
	vocabOnce sync.Once
	vocab     [][]byte
	ID        string
	Window    int
	tok       *tokenizer.Tokenizer
	Template  *chat.Template
}

func (m *Model) SupportsTools() bool {
	return m.ID != catalog.SmolID && m.Template.SupportsTools()
}

func (m *Model) SupportsThinking() bool {
	return (m.ID == catalog.Qwen3ID || m.ID == catalog.Qwen35ID) && m.Template.Reasoning() != nil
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
	if m.ID == catalog.SmolID && len(opt.Tools) > 0 {
		return contracts.Result{}, errors.New("SmolLM2 supports text chat only")
	}
	system, turns, err := conversation(messages)
	if err != nil {
		return contracts.Result{}, err
	}
	plan, err := planTools(opt)
	if err != nil {
		return contracts.Result{}, err
	}

	template := m.Template
	if opt.EnableThinking && m.ID != catalog.Qwen3ID && m.ID != catalog.Qwen35ID {
		return contracts.Result{}, errors.New("thinking requires Qwen3")
	}
	if m.ID == catalog.Qwen3ID || m.ID == catalog.Qwen35ID {
		mode := chat.ThinkOff
		if opt.EnableThinking {
			mode = chat.ThinkOn
		}
		template = template.WithThinking(mode)
	}
	var answerStart string
	if m.ID == catalog.InklingID {
		// With effort zero the model can still open a thinking message.
		// Prefill the text-channel header and initialize the matching parser.
		template = template.WithThinking(chat.ThinkOff)
		if plan.required {
			// Inkling uses a channel, not ChatML wrappers. Only validated
			// function identifiers may appear in the trusted channel header.
			name := ""
			if len(plan.allowed) == 1 {
				for n := range plan.allowed {
					name = n
				}
			}
			answerStart = "<|message_model|>" + name + "<|content_invoke_tool_json|>"
		} else if len(plan.tools) == 0 {
			answerStart = "<|message_model|><|content_text|>"
		}
	}
	if plan.required {
		// Forced calls need the JSON grammar. Auto follows native XML
		// when the checkpoint declares that template.
		template = template.WithToolFormat(chat.ToolFormatHermes)
	} else if len(plan.tools) > 0 && template.DeclaresNativeTools() {
		template = template.WithToolFormat(chat.ToolFormatTemplate)
	}
	if len(opt.Tools) > 0 && !template.SupportsTools() {
		return contracts.Result{}, errors.New("unsupported tool template")
	}
	defs := plan.tools
	if len(defs) == 0 {
		for _, turn := range turns {
			if len(turn.ToolCalls) > 0 {
				return contracts.Result{}, errors.New("replay tool history with tools and tool_choice auto")
			}
		}
	}
	segments := template.RenderToolsSegments(system, turns, defs)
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
	params := decoder.SamplingParams{Temperature: opt.Temperature, TopP: opt.TopP, Seed: opt.Seed, StopIDs: template.StopIDs(m.tok)}
	if err := plan.constrain(m, template, &params); err != nil {
		return contracts.Result{}, err
	}
	session := contracts.Session(opt, ids)
	stream := m.tok.NewStream()
	result := contracts.Result{PromptTokens: len(ids), FinishReason: "stop"}
	var text strings.Builder
	write := func(piece string) error {
		if piece == "" {
			return nil
		}
		piece = strings.ToValidUTF8(piece, "�")
		text.WriteString(piece)
		if emit != nil {
			return emit(piece)
		}
		return nil
	}
	reply := toolReply{template: template, plan: plan, text: write, emit: opt.OnToolCall}
	if opener, ok := template.ToolCallOpener(); ok && len(plan.tools) > 0 {
		reply.prose = chat.NewBareAwareProseStreamer(opener)
	}
	// Only visible answer text reaches the client. The generation budget
	// includes all generated tokens, even when a reasoning block is truncated.
	splitter := template.NewReplySplitter(turns)
	if answerStart != "" {
		splitter.Push(answerStart)
	}
	push := func(piece string) error {
		if splitter != nil {
			_, piece = splitter.Push(piece)
		}
		return reply.push(piece)
	}
	cached, err := m.Decode(ctx, ids, opt.MaxTokens, session, params, func(id int) error {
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

func Prepare(path, id string, window int, encode func([]tokenizer.Segment, bool) ([]int, error)) (*Model, error) {
	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		return nil, err
	}
	if encode == nil {
		if reason := tok.PreTokenizerDecline(); reason != "" {
			return nil, fmt.Errorf("unsupported tokenizer: %s", reason)
		}
		encode = tok.EncodeSegments
	}
	template, err := chat.DetectFor(tok)
	if err != nil {
		return nil, err
	}
	if (id == catalog.Qwen3ID || id == catalog.Qwen35ID) && template.Reasoning() == nil {
		return nil, errors.New("Qwen3 template lacks thinking support")
	}
	return &Model{encode: encode, ID: id, tok: tok, Template: template, Window: window}, nil
}
