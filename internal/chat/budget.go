package chat

import (
	"math"
	"slices"
)

// TokenLookup resolves a single-token string to its vocabulary id.
type TokenLookup interface {
	TokenID(text string) (int, bool)
}

// ReasoningBudget caps reasoning length: once limit tokens are spent inside
// the reasoning block, Process forces the token that closes it (for Harmony,
// the token sequence that moves to the final channel).
type ReasoningBudget struct {
	openID, closeID int
	opens           bool
	limit           int

	// Harmony: the analysis header the reply must start with, the message
	// end token, and the forced transition.
	head, force []int
	endID       int
}

// NewReasoningBudgetFor builds the reasoning budget for replies to a prompt
// rendered by t from turns, or nil when none applies.
func (t *Template) NewReasoningBudgetFor(tk TokenLookup, turns []Turn, limit int) *ReasoningBudget {
	if !t.ThinkingPossible() || limit < 1 || tk == nil {
		return nil
	}
	if t.name == "harmony" {
		return harmonyBudget(tk, limit)
	}
	r := t.Reasoning()
	if r == nil {
		return nil
	}
	openID, ok1 := tk.TokenID(r.OpenToken())
	closeID, ok2 := tk.TokenID(r.CloseToken())
	if !ok1 || !ok2 {
		return nil
	}
	return &ReasoningBudget{openID: openID, closeID: closeID, opens: t.PromptOpensThinkFor(turns), limit: limit}
}

// harmonyBudget resolves gpt-oss's single-token channel words. A reply that
// opens the analysis channel and runs out of budget is moved to the final
// channel with <|end|><|start|>assistant<|channel|>final<|message|>.
func harmonyBudget(tk TokenLookup, limit int) *ReasoningBudget {
	words := []string{"<|channel|>", "analysis", "<|message|>", "<|end|>", "<|start|>", "assistant", "final"}
	ids := make([]int, len(words))
	for i, w := range words {
		id, ok := tk.TokenID(w)
		if !ok {
			return nil
		}
		ids[i] = id
	}
	channel, analysis, message, end, start, assistant, final := ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6]
	head := []int{channel, analysis, message}
	force := []int{end, start, assistant, channel, final, message}
	if limit-len(force) < len(head)+1 {
		return nil
	}
	return &ReasoningBudget{head: head, endID: end, force: force, limit: limit}
}

// forcedHarmony is the token the Harmony transition forces next, or -1.
func (b *ReasoningBudget) forcedHarmony(generated []int) int {
	trigger := b.limit - len(b.force)
	n := len(generated)
	if n < trigger || n >= trigger+len(b.force) || n < len(b.head) {
		return -1
	}
	if !slices.Equal(generated[:len(b.head)], b.head) || slices.Contains(generated[:trigger], b.endID) {
		return -1
	}
	return b.force[n-trigger]
}

// due reports whether the next token must close the reasoning block.
func (b *ReasoningBudget) due(generated []int) bool {
	if b.force != nil {
		return b.forcedHarmony(generated) >= 0
	}
	start := 0
	if !b.opens {
		i := slices.Index(generated, b.openID)
		if i < 0 {
			return false
		}
		start = i + 1
	}
	inside := generated[start:]
	return len(inside) >= b.limit && !slices.Contains(inside, b.closeID)
}

// Gate reports whether Process has work on this step, so a sampler can skip
// it otherwise.
func (b *ReasoningBudget) Gate(generated []int) bool { return b.due(generated) }

// Process masks logits to the forced token when the budget is spent.
func (b *ReasoningBudget) Process(generated []int, logits []float32) {
	next := b.closeID
	if b.force != nil {
		next = b.forcedHarmony(generated)
	} else if !b.due(generated) {
		return
	}
	if next < 0 || next >= len(logits) {
		return
	}
	neg := float32(math.Inf(-1))
	for i := range logits {
		logits[i] = neg
	}
	logits[next] = 0
}
