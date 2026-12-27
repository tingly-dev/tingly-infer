package gguf

import (
	"bytes"
	"errors"
	"reflect"
	"testing"
)

// FuzzParse feeds arbitrary bytes to Parse. It must return a value or an
// error wrapping ErrFormat (never panic or over-allocate), and an accepted
// header must re-encode to one that parses to the same content.
func FuzzParse(f *testing.F) {
	f.Add(build(sampleKVs(), sampleTensors(), 64))
	f.Add(build(nil, nil, 0))
	f.Add(build([]kv{{"general.alignment", uint32(8)}, {"x", []any{[]any{}}}}, []tensor{{"t", Q4_K, []uint64{256}, 0}}, 0))
	f.Add([]byte("GGUF"))
	f.Fuzz(func(t *testing.T, raw []byte) {
		g, err := Parse(raw)
		if err != nil {
			if !errors.Is(err, ErrFormat) && !errors.Is(err, ErrHeaderTooLarge) {
				t.Fatalf("unexpected error kind: %v", err)
			}
			return
		}
		again := encodeFile(g)
		h, err := Parse(again)
		if err != nil {
			t.Fatalf("re-encoded header rejected: %v", err)
		}
		if !reflect.DeepEqual(g.Keys, h.Keys) || !reflect.DeepEqual(g.Tensors, h.Tensors) || len(g.Metadata) != len(h.Metadata) {
			t.Fatal("round trip changed the header")
		}
		for k, v := range g.Metadata {
			if !equalValue(v, h.Metadata[k]) {
				t.Fatalf("%q: %#v != %#v", k, v, h.Metadata[k])
			}
		}
		// Keep must not change acceptance.
		if _, err := Read(bytes.NewReader(raw), int64(len(raw)), Options{Limit: int64(len(raw)), Keep: func(string) bool { return false }}); err != nil {
			t.Fatalf("skipping values rejected an accepted header: %v", err)
		}
	})
}

// equalValue is DeepEqual that treats NaN floats as equal bit patterns.
func equalValue(a, b any) bool {
	var ea, eb enc
	ea.value(a)
	eb.value(b)
	return reflect.TypeOf(a) == reflect.TypeOf(b) && bytes.Equal(ea.Bytes(), eb.Bytes())
}
