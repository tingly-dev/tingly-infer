package generation

import (
	"log"
	"sync"
	"sync/atomic"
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

	logMu  sync.Mutex
	logged map[string]bool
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
// the request continues with prompt-based parsing. Each distinct cause is
// logged once, so a repeatedly hit schema cannot flood the log.
func (m *Model) NoteGrammarFailure(err error) {
	m.tool.grammarFailures.Add(1)
	if err == nil {
		return
	}
	msg := err.Error()
	m.tool.logMu.Lock()
	if m.tool.logged == nil {
		m.tool.logged = map[string]bool{}
	}
	// Log each distinct cause once, up to a bound. Past it, a new cause is
	// suppressed rather than logged on every request.
	logNow := false
	if !m.tool.logged[msg] && len(m.tool.logged) < 32 {
		m.tool.logged[msg] = true
		logNow = true
	}
	m.tool.logMu.Unlock()
	if logNow {
		log.Printf("tingly-infer: tool grammar unavailable for %s, falling back to prompt parsing: %v", m.ID, err)
	}
}

func (m *Model) noteParseFailure() { m.tool.parseFailures.Add(1) }
func (m *Model) noteRepaired()     { m.tool.repaired.Add(1) }
