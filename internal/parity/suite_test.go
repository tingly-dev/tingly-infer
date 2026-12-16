package parity

import (
	"os"
	"path/filepath"
	"reflect"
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
	if suite.Engines.A != "yzma" || suite.Engines.B == "" {
		t.Fatalf("baseline must name the yzma smoke engine, got %+v", suite.Engines)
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

// TestLlamartGateSuiteMatchesBaseline keeps the migration gate honest: the
// llamart suite must run exactly the same models and cases as the baseline,
// with only engines.b switched to the new binding.
func TestLlamartGateSuiteMatchesBaseline(t *testing.T) {
	baseline, err := Load(filepath.Join("..", "..", "benchmark", "parity.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	gate, err := Load(filepath.Join("..", "..", "benchmark", "parity-llamart.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if gate.Engines.A != baseline.Engines.A {
		t.Fatalf("engines.a differs: baseline=%q gate=%q", baseline.Engines.A, gate.Engines.A)
	}
	if gate.Engines.B != "llamart" {
		t.Fatalf("gate engines.b must be llamart, got %q", gate.Engines.B)
	}
	if !reflect.DeepEqual(gate.Models, baseline.Models) {
		t.Fatal("gate suite models drifted from benchmark/parity.yaml")
	}
	if !reflect.DeepEqual(gate.Cases, baseline.Cases) {
		t.Fatal("gate suite cases drifted from benchmark/parity.yaml")
	}
	// The gate must be strictly tighter than the baseline. Equality would mean
	// a tolerance line was dropped and Parse filled it with the baseline value.
	if gate.Tolerance.LogitAbs >= baseline.Tolerance.LogitAbs ||
		gate.Tolerance.LogitRel >= baseline.Tolerance.LogitRel ||
		gate.Tolerance.Cosine <= baseline.Tolerance.Cosine ||
		gate.Tolerance.EmbeddingAbs >= baseline.Tolerance.EmbeddingAbs ||
		gate.Tolerance.EmbeddingRel >= baseline.Tolerance.EmbeddingRel ||
		gate.Tolerance.EmbeddingCosine <= baseline.Tolerance.EmbeddingCosine {
		t.Fatalf("gate tolerance must be strictly tighter than baseline: gate=%+v baseline=%+v", gate.Tolerance, baseline.Tolerance)
	}
	if len(baseline.Required) != 0 {
		t.Fatal("baseline suite must not mark required cases")
	}
	// Every case the text-only binding can serve today must be required, and a
	// case that needs an unimplemented surface must not be. Mirror the guards
	// in LlamaRT.Open: media needs a projector, but a text case on a vision
	// checkpoint does not.
	required := make(map[string]bool, len(gate.Required))
	for _, name := range gate.Required {
		required[name] = true
	}
	for _, c := range gate.Cases {
		m := gate.Models[c.Model]
		textOnly := c.Kind != "embed" && c.Kind != "media" && !m.Embeddings && !m.Encoder && len(c.Adapters) == 0
		if textOnly && !required[c.Name] {
			t.Errorf("text-only case %s is not required by the gate", c.Name)
		}
		if !textOnly && required[c.Name] {
			t.Errorf("case %s needs an unimplemented surface but is required", c.Name)
		}
	}
}
