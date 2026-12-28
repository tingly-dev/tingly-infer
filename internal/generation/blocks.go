package generation

import (
	"encoding/json"
	"errors"

	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// blockStream turns visible text, reasoning and validated calls into
// content blocks. A new block starts whenever the kind changes, so events for
// one block are never interleaved with another's.
type blockStream struct {
	on     func(contracts.BlockEvent) error
	blocks []contracts.Block
	open   bool
}

func (s *blockStream) send(kind string, b contracts.Block) error {
	if s.on == nil {
		return nil
	}
	return s.on(contracts.BlockEvent{Kind: kind, Index: len(s.blocks) - 1, Block: b})
}

func (s *blockStream) begin(b contracts.Block) error {
	if err := s.stop(); err != nil {
		return err
	}
	s.blocks = append(s.blocks, b)
	s.open = true
	return s.send(contracts.BlockStart, b)
}

// delta appends text to a text or thinking block. Empty pieces open nothing.
func (s *blockStream) delta(kind, piece string) error {
	if piece == "" {
		return nil
	}
	if !s.open || s.blocks[len(s.blocks)-1].Type != kind {
		if err := s.begin(contracts.Block{Type: kind}); err != nil {
			return err
		}
	}
	last := &s.blocks[len(s.blocks)-1]
	d := contracts.Block{Type: kind}
	if kind == contracts.BlockThinking {
		last.Thinking += piece
		d.Thinking = piece
	} else {
		last.Text += piece
		d.Text = piece
	}
	return s.send(contracts.BlockDelta, d)
}

// tool emits a complete tool_use block: start with ID and name, one delta
// with the validated arguments and stop.
func (s *blockStream) tool(c contracts.ToolCall) error {
	if err := s.begin(contracts.Block{Type: contracts.BlockToolUse, ID: c.ID, Name: c.Function.Name}); err != nil {
		return err
	}
	input := json.RawMessage(c.Function.Arguments)
	s.blocks[len(s.blocks)-1].Input = input
	if err := s.send(contracts.BlockDelta, contracts.Block{Type: contracts.BlockToolUse, Input: input}); err != nil {
		return err
	}
	return s.stop()
}

func (s *blockStream) stop() error {
	if !s.open {
		return nil
	}
	s.open = false
	return s.send(contracts.BlockStop, contracts.Block{Type: s.blocks[len(s.blocks)-1].Type})
}

// specialTokens resolves a marker through the model's own encoder, so the
// budget uses the IDs the backend actually samples.
type specialTokens struct{ m *Model }

func (t specialTokens) TokenID(text string) (int, bool) {
	ids, err := t.m.encode([]tokenizer.Segment{{Text: text, Special: true}}, false)
	if err != nil || len(ids) != 1 {
		return 0, false
	}
	return ids[0], true
}

// EncodeText encodes plain text (a budget closing phrase) without special
// tokens.
func (t specialTokens) EncodeText(text string) ([]int, bool) {
	ids, err := t.m.encode([]tokenizer.Segment{{Text: text}}, false)
	if err != nil || len(ids) == 0 {
		return nil, false
	}
	return ids, true
}

// TokenBytes is the raw bytes id decodes to, so the budget can wait for a
// split multi-byte character.
func (t specialTokens) TokenBytes(id int) []byte { return t.m.Tokens.TokenText(id) }

// thinkingBudget forces the end of reasoning after limit tokens, with the
// family's closing phrase when maxTokens leaves room for it. It composes
// with an existing logit processor.
func (m *Model) thinkingBudget(t *chat.Template, turns []chat.Turn, limit, maxTokens int, s *sampling.Params) error {
	if limit == 0 {
		return nil
	}
	if t == nil {
		return errors.New("thinking budget is unsupported for this model template")
	}
	budget := t.NewReasoningBudgetFor(specialTokens{m}, turns, limit).FitOutput(maxTokens)
	if budget == nil {
		return errors.New("thinking budget is unsupported for this model template")
	}
	if prev := s.LogitProcessor; prev != nil {
		s.LogitProcessor = func(generated []int, logits []float32) {
			prev(generated, logits)
			budget.Process(generated, logits)
		}
		s.LogitProcessorGate = nil
		return nil
	}
	s.LogitProcessor, s.LogitProcessorGate = budget.Process, budget.Gate
	return nil
}
