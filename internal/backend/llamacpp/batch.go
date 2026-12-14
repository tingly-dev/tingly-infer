package llamacpp

import (
	"fmt"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

type llamaSteps struct {
	kv    llamaKV
	batch llama.Batch
	vocab int
	fatal error
}

func (m *llamaModel) startBatch(n, budget int) error {
	e := &llamaSteps{vocab: m.VocabSize}
	budget = max(budget, n)
	if err := m.initContext(&e.kv, n, budget); err != nil {
		return err
	}
	e.batch = llama.BatchInit(int32(budget), 0, 1)
	m.steps = scheduler.NewBatcher[llama.Token](n, budget, e)
	return nil
}

func (e *llamaSteps) Close() {
	llama.BatchFree(e.batch)
	e.kv.Dispose()
}

func (e *llamaSteps) Execute(steps []*scheduler.Step[llama.Token]) error {
	if e.fatal != nil {
		return e.fatal
	}
	if err := e.decode(steps); err != nil {
		// A failed native call can leave other lanes in an unknown state.
		e.fatal = fmt.Errorf("%w: shared decode: %v", contracts.ErrBackend, err)
	}
	return e.fatal
}

func (e *llamaSteps) decode(steps []*scheduler.Step[llama.Token]) error {
	e.batch.Clear()
	state := e.kv.state
	rows := make([]*scheduler.Step[llama.Token], 0, len(steps))
	for _, s := range steps {
		seq := llama.SeqId(s.Lane)
		if len(s.Tokens) == 0 {
			mem, err := llama.GetMemory(state)
			if err != nil {
				return err
			}
			ok, err := llama.MemorySeqRm(mem, seq, 0, -1)
			if err != nil || !ok {
				return fmt.Errorf("clear sequence %d (%v)", seq, err)
			}
			continue
		}
		// Only a submission's last chunk needs an output row.
		final := s.Final()
		for j, id := range s.Tokens {
			if err := e.batch.Add(id, llama.Pos(s.Pos+j), []llama.SeqId{seq}, final && j == len(s.Tokens)-1); err != nil {
				return err
			}
		}
		if final {
			rows = append(rows, s)
		}
	}
	if e.batch.NTokens == 0 {
		return nil
	}
	code, err := llama.Decode(state, e.batch)
	if err != nil || code != 0 {
		return fmt.Errorf("decode %d (%v)", code, err)
	}
	for i, s := range rows {
		// Negative indices address compact output rows, not token positions.
		logits, err := llama.GetLogitsIth(state, int32(i-len(rows)), e.vocab)
		if err != nil || len(logits) != e.vocab {
			return fmt.Errorf("row %d unavailable (%v)", i, err)
		}
		s.Logits = append(s.Logits[:0], logits...)
	}
	return nil
}
