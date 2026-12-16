package llamacpp

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// ownKV is one native context and the tokens it has already decoded. It is
// the self-owned binding's cache.State: sessions and prefix entries keep it
// alive between requests, and non-persistent requests dispose it. It also
// implements cache.Offloader through llama_state_seq_get_data/set_data, the
// same sequence-state surface the yzma path uses.
type ownKV struct {
	lease  *memory.Reservation
	state  *llamabind.Context
	tokens []int32 // only IDs successfully submitted to Decode
	// pending is a restored sequence state applied once a context exists.
	// Creating the context takes a device lease, which must not happen while
	// the cache pool holds its lock.
	pending []byte
	failed  func()
	// batch is reused by the request's prefill and decode chunks.
	batch    *llamabind.Batch
	batchCap int
	// ctxBatch is the native context's n_batch. A media request creates a
	// context sized for its chunks, so a later text request on the same
	// session must rebuild it before submitting a larger chunk.
	ctxBatch int
}

// Offload copies sequence 0 through llama_state_seq_get_data. The payload
// starts with a digest of id so a restore under another model or context
// configuration is refused before llama.cpp parses it.
func (k *ownKV) Offload(id string) ([]int, []byte, error) {
	if len(k.tokens) == 0 {
		return nil, nil, errEmptyKV
	}
	tokens := make([]int, len(k.tokens))
	for i, t := range k.tokens {
		tokens[i] = int(t)
	}
	if k.pending != nil {
		return tokens, k.pending, nil
	}
	if k.state == nil {
		return nil, nil, errEmptyKV
	}
	tag := sha256.Sum256([]byte(id))
	size, err := k.state.StateSeqSize(0)
	if err != nil {
		return nil, nil, err
	}
	if size == 0 {
		return nil, nil, errEmptyKV
	}
	buf := make([]byte, len(tag)+size)
	copy(buf, tag[:])
	n, err := k.state.StateSeqGetData(0, buf[len(tag):])
	if err != nil {
		return nil, nil, err
	}
	if n != size {
		return nil, nil, fmt.Errorf("llama state copied %d of %d bytes", n, size)
	}
	return tokens, buf, nil
}

func (k *ownKV) Restore(id string, tokens []int, data []byte, failed func()) error {
	if k.state != nil || len(k.tokens) > 0 {
		return errors.New("restore into a used KV state")
	}
	tag := sha256.Sum256([]byte(id))
	if len(tokens) == 0 || !bytes.HasPrefix(data, tag[:]) || len(data) == len(tag) {
		return errors.New("offloaded KV belongs to another model or context")
	}
	ids := make([]int32, len(tokens))
	for i, t := range tokens {
		ids[i] = int32(t)
	}
	k.tokens, k.pending, k.failed = ids, data, failed
	return nil
}

// applyPending loads a restored state into the freshly created context. On
// failure it reports the failed restore and clears the sequence so the request
// recomputes the prompt instead of erroring.
func (k *ownKV) applyPending() error {
	data := k.pending
	k.pending = nil
	if data == nil {
		return nil
	}
	fail := func() {
		if k.failed != nil {
			k.failed()
		}
		k.tokens = k.tokens[:0]
	}
	mem, err := k.state.Memory()
	if err != nil {
		fail()
		return err
	}
	payload := data[sha256.Size:]
	if n, err := k.state.StateSeqSetData(0, payload); err == nil && n == len(payload) {
		if last, err := mem.SeqPosMax(0); err == nil && last == int32(len(k.tokens)-1) {
			return nil
		}
	}
	fail()
	return mem.Clear(true)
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
	k.pending, k.failed = nil, nil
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
