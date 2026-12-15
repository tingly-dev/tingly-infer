package llamacpp

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/memory"
)

type llamaKV struct {
	lease  *memory.Reservation
	state  llama.Context
	tokens []llama.Token // only IDs successfully submitted to Decode
	// pending is offloaded sequence state applied once a context exists.
	// Creating the context takes a device lease, which must not happen while
	// the cache pool holds its lock.
	pending []byte
	failed  func()
}

var errEmptyKV = errors.New("no KV to offload")

// Offload copies sequence 0 through llama_state_seq_get_data. The payload
// starts with a digest of id so a restore under another model or context
// configuration is refused before llama.cpp parses it.
func (k *llamaKV) Offload(id string) ([]int, []byte, error) {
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
	if k.state == 0 {
		return nil, nil, errEmptyKV
	}
	tag := sha256.Sum256([]byte(id))
	size := llama.StateSeqGetSize(k.state, 0)
	if size == 0 {
		return nil, nil, errEmptyKV
	}
	buf := make([]byte, len(tag)+int(size))
	copy(buf, tag[:])
	if n := llama.StateSeqGetData(k.state, buf[len(tag):], 0); n != size {
		return nil, nil, fmt.Errorf("llama state copied %d of %d bytes", n, size)
	}
	return tokens, buf, nil
}

func (k *llamaKV) Restore(id string, tokens []int, data []byte, failed func()) error {
	if k.state != 0 || len(k.tokens) > 0 {
		return errors.New("restore into a used KV state")
	}
	tag := sha256.Sum256([]byte(id))
	if len(tokens) == 0 || !bytes.HasPrefix(data, tag[:]) || len(data) == len(tag) {
		return errors.New("offloaded KV belongs to another model or context")
	}
	ids := make([]llama.Token, len(tokens))
	for i, t := range tokens {
		ids[i] = llama.Token(t)
	}
	k.tokens, k.pending, k.failed = ids, data, failed
	return nil
}

// applyPending loads restored state into a new context. On failure it
// clears the sequence so the request recomputes the prompt.
func (k *llamaKV) applyPending() error {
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
	mem, err := llama.GetMemory(k.state)
	if err != nil {
		fail()
		return err
	}
	payload := data[sha256.Size:]
	n := llama.StateSeqSetData(k.state, payload, 0)
	if n == uint64(len(payload)) {
		if last, err := llama.MemorySeqPosMax(mem, 0); err == nil && int(last) == len(k.tokens)-1 {
			return nil
		}
	}
	fail()
	return llama.MemoryClear(mem, true)
}

func (k *llamaKV) Retained() int { return len(k.tokens) }

// resetContext frees the native context and its device lease and clears the
// token history. A media request recreates the context with its own batch.
func (k *llamaKV) resetContext() {
	if k.state != 0 {
		llama.Free(k.state)
		k.state = 0
	}
	if k.lease != nil {
		k.lease.Release()
		k.lease = nil
	}
	k.tokens, k.pending, k.failed = nil, nil, nil
}

func (k *llamaKV) Match(ids []int) int { return cache.ReusablePrefix(k.tokens, ids) }

func (k *llamaKV) Dispose() {
	if k.state != 0 {
		llama.Free(k.state)
		k.state = 0
	}
	k.lease.Release()
	k.tokens, k.pending = nil, nil
}

func (k *llamaKV) rewind(prompt []llama.Token) (int, error) {
	if len(k.tokens) == 0 {
		// A context with no token history, such as one left by a media
		// request, must not keep its positions: the next prompt starts at 0.
		if k.state != 0 {
			mem, err := llama.GetMemory(k.state)
			if err != nil {
				return 0, err
			}
			if err := llama.MemoryClear(mem, true); err != nil {
				return 0, err
			}
		}
		return 0, nil
	}
	// Always replay the final prompt token to obtain fresh logits.
	n := cache.ReusablePrefix(k.tokens, prompt)
	mem, err := llama.GetMemory(k.state)
	if err != nil {
		return 0, err
	}
	if n > 0 {
		ok, err := llama.MemorySeqRm(mem, 0, llama.Pos(n), -1)
		if err != nil {
			return 0, err
		}
		if ok {
			k.tokens = k.tokens[:n]
			return n, nil
		}
	}
	k.tokens = k.tokens[:0]
	return 0, llama.MemoryClear(mem, true)
}
