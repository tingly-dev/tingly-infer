package engines

import (
	"errors"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/parity"
)

// The missing-library guard runs before any native load, so it is covered
// without a llama.cpp library or weights. The embedding, media and adapter
// surfaces no longer short-circuit: they are exercised by the live gate.
func TestOpenWithoutLibrary(t *testing.T) {
	cases := []struct {
		name string
		opt  parity.Options
	}{
		{"text", parity.Options{Path: "model.gguf", Context: 2048}},
		{"embeddings", parity.Options{Path: "model.gguf", Context: 2048, Embeddings: true}},
		{"projector", parity.Options{Path: "model.gguf", Context: 2048, Projector: "mmproj.gguf"}},
		{"adapters", parity.Options{Path: "model.gguf", Context: 2048, Adapters: []parity.Adapter{{Path: "a.gguf", Scale: 1}}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := (LlamaRT{}).Open(tc.opt)
			if !errors.Is(err, parity.ErrUnsupported) {
				t.Fatalf("want ErrUnsupported, got %v", err)
			}
			if !strings.Contains(err.Error(), "no llama.cpp library") {
				t.Fatalf("error %q does not name the missing library", err)
			}
		})
	}
}

func TestOpenRejectsNonPositiveContext(t *testing.T) {
	_, err := (LlamaRT{}).Open(parity.Options{Path: "model.gguf", Library: "/lib"})
	if err == nil || errors.Is(err, parity.ErrUnsupported) {
		t.Fatalf("want a parameter error, got %v", err)
	}
}

func TestRegistryIncludesLlamaRT(t *testing.T) {
	if _, ok := Registry()["llamart"]; !ok {
		t.Fatal("registry has no llamart engine")
	}
	if got := (LlamaRT{}).Name(); got != "llamart" {
		t.Fatalf("engine name = %q", got)
	}
}
