package engines

import (
	"errors"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/parity"
)

// The unsupported-surface guards run before any native load, so they are
// covered without a llama.cpp library or weights.
func TestOpenRejectsUnimplementedSurfaces(t *testing.T) {
	cases := []struct {
		name string
		opt  parity.Options
		want string
	}{
		{"embeddings", parity.Options{Path: "model.gguf", Library: "/lib", Context: 2048, Embeddings: true}, "embedding surface"},
		{"projector", parity.Options{Path: "model.gguf", Library: "/lib", Context: 2048, Projector: "mmproj.gguf"}, "multimodal surface"},
		{"adapters", parity.Options{Path: "model.gguf", Library: "/lib", Context: 2048, Adapters: []parity.Adapter{{Path: "a.gguf", Scale: 1}}}, "adapter surface"},
		{"encoder", parity.Options{Path: "model.gguf", Library: "/lib", Context: 2048, Encoder: true}, "encoder checkpoints"},
		{"no library", parity.Options{Path: "model.gguf", Context: 2048}, "no llama.cpp library"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := (LlamaRT{}).Open(tc.opt)
			if !errors.Is(err, parity.ErrUnsupported) {
				t.Fatalf("want ErrUnsupported, got %v", err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %q does not name %q", err, tc.want)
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
