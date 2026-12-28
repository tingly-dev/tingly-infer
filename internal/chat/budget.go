package chat

import (
	"math"
	"slices"
	"unicode"
	"unicode/utf8"
)

// TokenLookup resolves a single-token string to its vocabulary id.
type TokenLookup interface {
	TokenID(text string) (int, bool)
}

// TextEncoder is an optional TokenLookup extension that encodes plain text
// (no special tokens). A budget needs it to force a closing phrase; without
// it the budget forces the bare close token.
type TextEncoder interface {
	EncodeText(text string) ([]int, bool)
}

// TokenBytes is an optional TokenLookup extension that returns the raw bytes
// a token decodes to. With it a budget waits for a multi-byte UTF-8
// character split across tokens to finish before it forces the close, as
// llama.cpp's reasoning budget does; without it the budget forces at the
// limit.
type TokenBytes interface {
	TokenBytes(id int) []byte
}

// BudgetClose is the text a reasoning budget forces before the close token
// when it runs out, so the model hands over to the answer instead of being
// cut mid-sentence (Qwen's budget guidance; llama.cpp's
// --reasoning-budget-message). Chinese is used when the last user turn
// contains Han characters and no kana, Default otherwise. An empty phrase forces the bare
// close token.
type BudgetClose struct {
	Default, Chinese string
}

// ThinkBudgetClose returns the default for <think>/</think> families (Qwen3,
// Qwen3.5 and other ChatML thinkers). The English phrase is Qwen's own.
func ThinkBudgetClose() BudgetClose { return thinkBudgetClose }

var thinkBudgetClose = BudgetClose{
	Default: "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n",
	Chinese: "\n\n考虑到用户的时间有限，我现在必须根据已有的思考直接给出答案。\n",
}

// phrase picks the closing phrase for a reply to turns.
func (c BudgetClose) phrase(turns []Turn) string {
	if c.Chinese != "" {
		if i := lastUserIndex(turns); i >= 0 && isChinese(turns[i].Content) {
			return c.Chinese
		}
	}
	return c.Default
}

// isChinese reports whether s has Han characters and no kana, so Japanese
// text (which also uses kanji) keeps the default phrase.
func isChinese(s string) bool {
	han := false
	for _, r := range s {
		switch {
		case unicode.In(r, unicode.Hiragana, unicode.Katakana):
			return false
		case unicode.Is(unicode.Han, r):
			han = true
		}
	}
	return han
}

// BudgetClose returns the closing phrases t's reasoning budget forces.
func (t *Template) BudgetClose() BudgetClose {
	if t == nil {
		return BudgetClose{}
	}
	if t.budgetClose != nil {
		return *t.budgetClose
	}
	if t.reason != nil {
		return t.reason.budgetClose
	}
	return BudgetClose{}
}

// WithBudgetClose returns a copy of t whose reasoning budget forces c before
// the close token. A zero c forces the bare close token.
func (t *Template) WithBudgetClose(c BudgetClose) *Template {
	if t == nil {
		return t
	}
	cp := *t
	cp.budgetClose = &c
	return &cp
}

// ReasoningBudget caps reasoning length: once limit tokens are spent inside
// the reasoning block, Process forces the sequence that closes it: the
// family's closing phrase, if any, then the close token. As in llama.cpp's
// reasoning budget, the phrase comes after the limit, so the block holds
// limit free tokens plus the phrase; when the limit splits a multi-byte
// UTF-8 character, forcing waits until it is complete. Harmony instead fits
// its forced transition to the final channel inside the limit.
type ReasoningBudget struct {
	openID, closeID int
	opens           bool
	limit           int
	// seq is the closing phrase plus closeID, forced from inside token limit
	// or, with bytes, from the first character boundary after it.
	seq   []int
	bytes func(int) []byte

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
	phrase := closingTokens(tk, t.BudgetClose().phrase(turns), closeID)
	b := &ReasoningBudget{openID: openID, closeID: closeID, opens: t.PromptOpensThinkFor(turns), limit: limit,
		seq: append(phrase, closeID)}
	if tb, ok := tk.(TokenBytes); ok {
		b.bytes = tb.TokenBytes
	}
	return b
}

// closingTokens encodes phrase as plain text, or nil when it is empty, the
// lookup cannot encode text, or the encoding holds the close token.
func closingTokens(tk TokenLookup, phrase string, closeID int) []int {
	enc, ok := tk.(TextEncoder)
	if phrase == "" || !ok {
		return nil
	}
	ids, ok := enc.EncodeText(phrase)
	if !ok || slices.Contains(ids, closeID) {
		return nil
	}
	return slices.Clone(ids)
}

// minAnswerTokens is the room FitOutput keeps for the answer after a forced
// closing phrase.
const minAnswerTokens = 16

// FitOutput drops the closing phrase when the reply could not fit the
// budget, the phrase, the close token and a short answer in maxTokens, so a
// tight output cap is not spent on the phrase. It returns b.
func (b *ReasoningBudget) FitOutput(maxTokens int) *ReasoningBudget {
	if b != nil && b.force == nil && len(b.seq) > 1 && b.limit+len(b.seq)+minAnswerTokens > maxTokens {
		b.seq = b.seq[len(b.seq)-1:]
	}
	return b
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

// forcedThink is the token the delimiter budget forces next, or -1.
func (b *ReasoningBudget) forcedThink(generated []int) int {
	start := 0
	if !b.opens {
		i := slices.Index(generated, b.openID)
		if i < 0 {
			return -1
		}
		start = i + 1
	}
	inside := generated[start:]
	n := len(inside)
	if n >= b.limit+maxUTF8Wait+len(b.seq) {
		// Past any forced sequence: skip the byte scan on later steps.
		return -1
	}
	at := b.forceAt(inside)
	if at < 0 || n >= at+len(b.seq) || slices.Contains(inside[:at], b.closeID) {
		return -1
	}
	return b.seq[n-at]
}

// maxUTF8Wait bounds the tokens a budget waits past its limit for a
// character to finish; a longer run of continuation bytes is malformed
// anyway.
const maxUTF8Wait = utf8.UTFMax

// forceAt is where in inside the forced sequence starts: the limit, or the
// first token after it that ends a multi-byte character the reasoning left
// open. It is -1 while the budget is not spent or the character is pending.
func (b *ReasoningBudget) forceAt(inside []int) int {
	if len(inside) < b.limit {
		return -1
	}
	if b.bytes == nil {
		return b.limit
	}
	for at := b.limit; at <= len(inside); at++ {
		if at == b.limit+maxUTF8Wait || b.boundary(inside[:at]) {
			return at
		}
	}
	return -1
}

// boundary reports whether the bytes of ids end on a UTF-8 character
// boundary. Only the last utf8.UTFMax bytes matter.
func (b *ReasoningBudget) boundary(ids []int) bool {
	var tail []byte
	for i := len(ids) - 1; i >= 0 && len(tail) < utf8.UTFMax; i-- {
		tail = append(slices.Clone(b.bytes(ids[i])), tail...)
	}
	if len(tail) > utf8.UTFMax {
		tail = tail[len(tail)-utf8.UTFMax:]
	}
	for i := len(tail) - 1; i >= 0; i-- {
		if utf8.RuneStart(tail[i]) {
			return tail[i] < utf8.RuneSelf || utf8.FullRune(tail[i:])
		}
	}
	// Only continuation bytes: malformed, nothing to wait for.
	return true
}

// forced is the token Process forces on this step, or -1.
func (b *ReasoningBudget) forced(generated []int) int {
	if b.force != nil {
		return b.forcedHarmony(generated)
	}
	return b.forcedThink(generated)
}

// Gate reports whether Process has work on this step, so a sampler can skip
// it otherwise.
func (b *ReasoningBudget) Gate(generated []int) bool { return b.forced(generated) >= 0 }

// Process masks logits to the forced token when the budget is spent.
func (b *ReasoningBudget) Process(generated []int, logits []float32) {
	next := b.forced(generated)
	if next < 0 || next >= len(logits) {
		return
	}
	neg := float32(math.Inf(-1))
	for i := range logits {
		logits[i] = neg
	}
	logits[next] = 0
}
