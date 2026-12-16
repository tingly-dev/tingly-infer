package generation

import (
	"context"
	"sync/atomic"

	applog "github.com/tingly-dev/tingly-infer/internal/log"
)

// ToolStats counts tool-call outcomes for one loaded model. Counters restart
// with the model, like the other runtime counters, and never carry request
// content.
type ToolStats struct {
	// GrammarFailures counts constrained requests whose grammar could not be
	// installed; each one decoded through the prompt parser instead.
	GrammarFailures uint64 `json:"grammar_failures"`
	// ParseFailures counts generated tool calls rejected as malformed, out of
	// schema or naming an undeclared function.
	ParseFailures uint64 `json:"parse_failures"`
	// Repaired counts calls the prompt parser recovered after the grammar
	// path was unavailable, so an operator can see the fallback working.
	Repaired uint64 `json:"repaired"`
}

type toolCounters struct {
	grammarFailures atomic.Uint64
	parseFailures   atomic.Uint64
	repaired        atomic.Uint64
}

// ToolStats returns a snapshot of this model's tool-call counters.
func (m *Model) ToolStats() ToolStats {
	return ToolStats{
		GrammarFailures: m.tool.grammarFailures.Load(),
		ParseFailures:   m.tool.parseFailures.Load(),
		Repaired:        m.tool.repaired.Load(),
	}
}

// NoteGrammarFailure records that a constrained request had to decode without
// its grammar. Backends call it when the native sampler cannot be created;
// the request continues with prompt-based parsing. The structured logger
// rate-limits each distinct cause per model, so a repeatedly hit schema cannot
// flood the log.
func (m *Model) NoteGrammarFailure(err error) {
	m.tool.grammarFailures.Add(1)
	if err == nil {
		return
	}
	msg := err.Error()
	applog.WarnLimited(context.Background(), "tool_grammar:"+m.ID+":"+msg,
		"tool grammar unavailable", "model", m.ID, "fallback", "prompt_parser", "error", msg)
}

func (m *Model) noteParseFailure() { m.tool.parseFailures.Add(1) }
func (m *Model) noteRepaired()     { m.tool.repaired.Add(1) }
