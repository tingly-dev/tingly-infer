package llamacpp

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"testing"
)

// TestOwnKVOffloadContract covers the parts of the offload interface that do
// not need a native context: empty states, the fingerprint tag, and reusing a
// restored payload before it is applied. Native save/restore is exercised by
// the live offload tests and the parity gate.
func TestOwnKVOffloadContract(t *testing.T) {
	var empty ownKV
	if _, _, err := empty.Offload("fp"); !errors.Is(err, errEmptyKV) {
		t.Fatalf("empty offload err = %v, want errEmptyKV", err)
	}
	empty.Dispose() // a state that was never used must dispose cleanly

	id := "model-and-context"
	tag := sha256.Sum256([]byte(id))
	payload := append(append([]byte(nil), tag[:]...), 1, 2, 3)

	var k ownKV
	if err := k.Restore(id, []int{5, 6, 7}, payload, func() {}); err != nil {
		t.Fatalf("restore: %v", err)
	}
	tokens, data, err := k.Offload(id)
	if err != nil {
		t.Fatalf("offload restored: %v", err)
	}
	if len(tokens) != 3 || tokens[0] != 5 || tokens[2] != 7 || !bytes.Equal(data, payload) {
		t.Fatalf("offload restored = %v %x", tokens, data)
	}
	// Disposing a restored state that never created a context must not panic on
	// the nil lease, batch or state.
	k.Dispose()

	used := ownKV{tokens: []int32{1}}
	if err := used.Restore(id, []int{1}, payload, nil); err == nil {
		t.Fatal("restore into a used state accepted")
	}
	if _, _, err := used.Offload(id); !errors.Is(err, errEmptyKV) {
		t.Fatalf("used state without a context offload err = %v, want errEmptyKV", err)
	}

	for _, tc := range []struct {
		name string
		id   string
		data []byte
	}{
		{"foreign fingerprint", "other", payload},
		{"tag only", id, tag[:]},
		{"empty payload", id, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var state ownKV
			if err := state.Restore(tc.id, []int{1, 2}, tc.data, nil); err == nil {
				t.Fatal("foreign payload accepted")
			}
			if state.pending != nil || len(state.tokens) != 0 {
				t.Fatalf("rejected restore left state: %+v", state)
			}
		})
	}

	var noTokens ownKV
	if err := noTokens.Restore(id, nil, payload, nil); err == nil {
		t.Fatal("restore without tokens accepted")
	}
}
