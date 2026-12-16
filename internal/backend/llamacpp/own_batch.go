package llamacpp

import (
	"fmt"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// ownSteps coalesces concurrent decode steps onto one native context through
// the self-owned binding. It mirrors llamaSteps lane for lane.
type ownSteps struct {
	model *ownModel
	kv    ownKV
	batch *llamabind.Batch
	vocab int
	fatal error
}

func (m *ownModel) startBatch(n, budget int) error {
	e := &ownSteps{model: m, vocab: m.Model.VocabSize}
	budget = max(budget, n)
	if err := m.initContext(&e.kv, n, budget); err != nil {
		return err
	}
	batch, err := m.lib.NewBatch(budget)
	if err != nil {
		e.kv.release()
		return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	e.batch = batch
	m.steps = scheduler.NewBatcher[int32](n, budget, e)
	return nil
}

func (e *ownSteps) Close() {
	e.batch.Free()
	e.kv.release()
}

func (e *ownSteps) Execute(steps []*scheduler.Step[int32]) error {
	if e.fatal != nil {
		return e.fatal
	}
	if err := e.decode(steps); err != nil {
		// A failed native call can leave other lanes in an unknown state.
		e.fatal = fmt.Errorf("%w: shared decode: %v", contracts.ErrBackend, err)
	}
	return e.fatal
}

func (e *ownSteps) decode(steps []*scheduler.Step[int32]) error {
	e.batch.Clear()
	state := e.kv.state
	var mem *llamabind.Memory
	rows := make([]*scheduler.Step[int32], 0, len(steps))
	for _, s := range steps {
		seq := int32(s.Lane)
		if len(s.Tokens) == 0 {
			if mem == nil {
				var err error
				if mem, err = state.Memory(); err != nil {
					return err
				}
			}
			if _, err := mem.SeqRm(seq, 0, -1); err != nil {
				return fmt.Errorf("clear sequence %d (%v)", seq, err)
			}
			continue
		}
		// Only a submission's last chunk needs an output row.
		final := s.Final()
		for j, id := range s.Tokens {
			if err := e.batch.Add(id, int32(s.Pos+j), seq, final && j == len(s.Tokens)-1); err != nil {
				return err
			}
		}
		if final {
			rows = append(rows, s)
		}
	}
	if e.batch.Len() == 0 {
		return nil
	}
	if err := state.Decode(e.batch); err != nil {
		return fmt.Errorf("decode (%v)", err)
	}
	for i, s := range rows {
		// Negative indices address compact output rows, not token positions.
		logits, err := state.Logits(i - len(rows))
		if err != nil || len(logits) != e.vocab {
			return fmt.Errorf("row %d unavailable (%v)", i, err)
		}
		s.Logits = append(s.Logits[:0], logits...)
	}
	return nil
}
