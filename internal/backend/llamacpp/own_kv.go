package llamacpp

import (
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// ownKV is one native context and the tokens it has already decoded. It is
// the self-owned binding's cache.State: sessions and prefix entries keep it
// alive between requests, and non-persistent requests dispose it. Unlike the
// yzma state it has no host/disk offload payload: the runtime refuses KV
// offload with this binding.
type ownKV struct {
	lease  *memory.Reservation
	state  *llamabind.Context
	tokens []int32 // only IDs successfully submitted to Decode
	// batch is reused by the request's prefill and decode chunks.
	batch    *llamabind.Batch
	batchCap int
	// ctxBatch is the native context's n_batch. A media request creates a
	// context sized for its chunks, so a later text request on the same
	// session must rebuild it before submitting a larger chunk.
	ctxBatch int
}

func (k *ownKV) Match(ids []int) int { return cache.ReusablePrefix(k.tokens, ids) }

func (k *ownKV) Retained() int { return len(k.tokens) }

func (k *ownKV) Dispose() { k.release() }

func (k *ownKV) release() {
	if k.batch != nil {
		k.batch.Free()
		k.batch, k.batchCap = nil, 0
	}
	if k.state != nil {
		k.state.Free()
		k.state = nil
	}
	k.lease.Release()
	k.tokens = nil
	k.ctxBatch = 0
}

// rewind trims the state to the prompt's reusable prefix. The last prompt
// token is never reused so the decode loop can replay it as a one-token step
// and read fresh logits, exactly like the yzma backend.
func (m *ownModel) rewind(kv *ownKV, prompt []int32) (int, error) {
	mem, err := kv.state.Memory()
	if err != nil {
		return 0, err
	}
	if len(kv.tokens) == 0 {
		// A context with no token history must not keep its positions: the
		// next prompt starts at 0.
		if _, err := mem.SeqRm(0, 0, -1); err != nil {
			return 0, err
		}
		return 0, nil
	}
	n := cache.ReusablePrefix(kv.tokens, prompt)
	if n > 0 {
		ok, err := mem.SeqRm(0, int32(n), -1)
		if err != nil {
			return 0, err
		}
		if ok {
			kv.tokens = kv.tokens[:n]
			return n, nil
		}
	}
	kv.tokens = kv.tokens[:0]
	if _, err := mem.SeqRm(0, 0, -1); err != nil {
		return 0, err
	}
	return 0, nil
}
