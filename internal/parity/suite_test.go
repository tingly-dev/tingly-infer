package parity

import (
	"os"
	"path/filepath"
	"testing"
)

// TestBaselineSuiteParses guards the shipped case matrix. It does not resolve
// model paths, so it runs without local weights or a llama.cpp library.
func TestBaselineSuiteParses(t *testing.T) {
	path := filepath.Join("..", "..", "benchmark", "parity.yaml")
	suite, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if suite.Engines.A != "yzma" || suite.Engines.B != "yzma" {
		t.Fatalf("baseline must compare yzma with itself, got %+v", suite.Engines)
	}
	kinds := map[string]bool{}
	for _, c := range suite.Cases {
		kinds[c.Kind] = true
	}
	for _, want := range []string{"chat", "completion", "prefix", "embed", "media"} {
		if !kinds[want] {
			t.Errorf("baseline suite has no %s case", want)
		}
	}
	for _, want := range []string{"qwen25", "qwen3", "bge", "smolvlm", "lfm2-audio"} {
		if _, ok := suite.Models[want]; !ok {
			t.Errorf("baseline suite has no model %q", want)
		}
	}
	var prefix, media, adapter, kv bool
	for _, c := range suite.Cases {
		prefix = prefix || c.Kind == "prefix"
		media = media || c.Kind == "media"
		adapter = adapter || len(c.Adapters) > 0
		kv = kv || c.KVType == "q8_0"
	}
	if !(prefix && media && adapter && kv) {
		t.Fatalf("baseline coverage: prefix=%v media=%v adapter=%v kv=%v", prefix, media, adapter, kv)
	}
	if _, err := os.Stat(filepath.Join(suite.Dir, "media", "parity.png")); err != nil {
		t.Fatalf("vision case image missing: %v", err)
	}
}
