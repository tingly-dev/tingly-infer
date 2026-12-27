package generation

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/townsendmerino/goinfer/constrain"
)

// Limits follow the OpenAI API where it defines them. The OpenAI request
// layer narrows stop to 4 sequences; native callers such as an Anthropic
// gateway, whose stop_sequences has no small limit, may pass more.
const (
	maxStops       = 16
	maxStopBytes   = 256
	maxTopLogprobs = 20
)

// checkControls validates the decoding controls before any work is done, so
// an unsupported combination is a 400 and never silently ignored.
func (m *Model) checkControls(opt contracts.ChatOptions) error {
	if len(opt.Stop) > maxStops {
		return fmt.Errorf("stop accepts at most %d sequences", maxStops)
	}
	for _, s := range opt.Stop {
		if s == "" || len(s) > maxStopBytes {
			return fmt.Errorf("each stop sequence must have 1 to %d bytes", maxStopBytes)
		}
	}
	if opt.TopK < 0 {
		return errors.New("top_k must not be negative")
	}
	if opt.ThinkingBudget != 0 && (!opt.EnableThinking || opt.ThinkingBudget < 1 || opt.ThinkingBudget >= opt.MaxTokens) {
		return errors.New("thinking budget requires thinking and must be between 1 and max_tokens-1")
	}
	for _, p := range []float64{opt.PresencePenalty, opt.FrequencyPenalty} {
		if math.IsNaN(p) || p < -2 || p > 2 {
			return errors.New("presence_penalty and frequency_penalty must be in [-2,2]")
		}
	}
	for id, bias := range opt.LogitBias {
		if id < 0 || id >= m.VocabSize {
			return fmt.Errorf("logit_bias token %d is outside the vocabulary", id)
		}
		if math.IsNaN(float64(bias)) || bias < -100 || bias > 100 {
			return errors.New("logit_bias values must be in [-100,100]")
		}
	}
	if opt.TopLogprobs < 0 || opt.TopLogprobs > maxTopLogprobs {
		return fmt.Errorf("top_logprobs must be between 0 and %d", maxTopLogprobs)
	}
	if opt.TopLogprobs > 0 && !opt.Logprobs {
		return errors.New("top_logprobs requires logprobs=true")
	}
	if opt.Logprobs {
		if !m.Logprobs {
			return errors.New("logprobs unsupported by this backend")
		}
		// Hidden reasoning and tool syntax are generated tokens too. Reporting
		// them would expose text the API deliberately withholds.
		if opt.EnableThinking || len(opt.Tools) > 0 {
			return errors.New("logprobs cannot be combined with tools or thinking")
		}
	}
	if f := opt.ResponseFormat; f != nil {
		if f.Type != "json_object" && f.Type != "json_schema" {
			return fmt.Errorf("unsupported response_format type %q", f.Type)
		}
		if len(opt.Tools) > 0 || opt.EnableThinking {
			return errors.New("response_format cannot be combined with tools or thinking")
		}
	}
	return nil
}

// structured installs a grammar that only admits the requested JSON. The
// answer ends at the first complete document, so stops must hold the
// template's end-of-turn tokens.
func (m *Model) structured(f *contracts.ResponseFormat, s *sampling.Params) error {
	if f == nil {
		return nil
	}
	if len(s.StopIDs) == 0 {
		return errors.New("response_format is unsupported for this model template")
	}
	var grammar constrain.Grammar = &objectGrammar{inner: constrain.JSON()}
	if f.Type == "json_schema" {
		var err error
		if grammar, err = constrain.JSONSchema(f.Schema); err != nil {
			return fmt.Errorf("unsupported response_format schema: %w", err)
		}
	}
	s.LogitProcessor = constrain.NewMasker(grammar, m.tokenBytes(), s.StopIDs).StopWhenComplete().Process
	return nil
}

func (m *Model) tokenBytes() [][]byte {
	m.vocabOnce.Do(func() { m.vocab = constrain.TokenBytes(m.VocabSize, m.Tokens.TokenText) })
	return m.vocab
}

func (m *Model) logprob(id int, logprob float64) contracts.TokenLogprob {
	var raw []byte
	if v := m.tokenBytes(); id >= 0 && id < len(v) {
		raw = v[id]
	}
	bytes := make([]int, len(raw))
	for i, b := range raw {
		bytes[i] = int(b)
	}
	return contracts.TokenLogprob{Token: strings.ToValidUTF8(string(raw), "�"), Logprob: logprob, Bytes: bytes}
}

// stopFilter withholds visible text that could still become a stop
// sequence, so a match split across decode steps or stream chunks never
// leaks its first bytes. After a match it drops everything.
type stopFilter struct {
	stops   []string
	held    string
	hit     bool
	matched string
	out     func(string) error
}

func (f *stopFilter) push(piece string) error {
	if f.hit {
		return nil
	}
	if len(f.stops) == 0 {
		return f.out(piece)
	}
	buf := f.held + piece
	cut, matched := -1, ""
	for _, s := range f.stops {
		if i := strings.Index(buf, s); i >= 0 && (cut < 0 || i < cut) {
			cut, matched = i, s
		}
	}
	if cut >= 0 {
		f.hit, f.held, f.matched = true, "", matched
		if err := f.out(buf[:cut]); err != nil {
			return err
		}
		return contracts.ErrHalt
	}
	keep := 0
	for _, s := range f.stops {
		for n := min(len(s)-1, len(buf)); n > keep; n-- {
			if strings.HasPrefix(s, buf[len(buf)-n:]) {
				keep = n
				break
			}
		}
	}
	f.held = buf[len(buf)-keep:]
	return f.out(buf[:len(buf)-keep])
}

// flush releases text held back for a stop sequence that never completed.
func (f *stopFilter) flush() error {
	held := f.held
	f.held = ""
	if f.hit || held == "" {
		return nil
	}
	return f.out(held)
}

// visibleLogprobs drops entries for tokens that start after the returned
// text, such as a stop sequence and anything decoded after it. Offsets are
// measured on the same replacement-character text the client receives; a
// trailing incomplete rune does not count until it completes.
func visibleLogprobs(all []contracts.TokenLogprob, visible int) []contracts.TokenLogprob {
	out := make([]contracts.TokenLogprob, 0, len(all))
	var raw []byte
	for _, e := range all {
		if visibleLen(raw) >= visible {
			break
		}
		out = append(out, e)
		for _, b := range e.Bytes {
			raw = append(raw, byte(b))
		}
	}
	return out
}

func visibleLen(raw []byte) int {
	for cut := 1; cut <= min(3, len(raw)); cut++ {
		tail := raw[len(raw)-cut:]
		if utf8.RuneStart(tail[0]) {
			if !utf8.FullRune(tail) {
				raw = raw[:len(raw)-cut]
			}
			break
		}
	}
	return len(strings.ToValidUTF8(string(raw), "\uFFFD"))
}

// objectGrammar narrows free JSON to an object, which json_object promises.
// A schema cannot express that: the constrain package rejects a freeform
// object schema.
type objectGrammar struct {
	inner   constrain.Grammar
	started bool
}

func (g *objectGrammar) admits(bs []byte) bool {
	if g.started {
		return true
	}
	for _, b := range bs {
		switch b {
		case ' ', '\t', '\n', '\r':
			continue
		case '{':
			return true
		}
		return false
	}
	return true
}

func (g *objectGrammar) TryBytes(bs []byte) bool { return g.admits(bs) && g.inner.TryBytes(bs) }

func (g *objectGrammar) Commit(bs []byte) {
	g.started = g.started || strings.TrimLeft(string(bs), " \t\n\r") != ""
	g.inner.Commit(bs)
}

func (g *objectGrammar) CanEnd() bool { return g.started && g.inner.CanEnd() }

func (g *objectGrammar) Reset() { g.started = false; g.inner.Reset() }

func (g *objectGrammar) Clone() constrain.Grammar {
	return &objectGrammar{inner: g.inner.Clone(), started: g.started}
}
