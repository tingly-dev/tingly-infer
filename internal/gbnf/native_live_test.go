package gbnf_test

import (
	"encoding/json"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/gbnf"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/llama"
)

// TestNativeGrammarCompiles hands every widened construct to llama.cpp's own
// GBNF parser, so the native path accepts what the Go engine runs. It needs
// YZMA_LIB (or LLAMA_LIB) and TINGLY_QWEN.
func TestNativeGrammarCompiles(t *testing.T) {
	libPath := testassets.Getenv("LLAMA_LIB")
	if libPath == "" {
		libPath = testassets.Getenv("YZMA_LIB")
	}
	modelPath := testassets.Getenv("TINGLY_QWEN")
	if libPath == "" || modelPath == "" {
		testassets.Skip(t, "set YZMA_LIB and TINGLY_QWEN to run")
	}
	lib, err := llama.New(llama.Options{LibraryPath: libPath})
	if err != nil {
		t.Fatal(err)
	}
	defer lib.Close()
	params, err := lib.DefaultModelParams()
	if err != nil {
		t.Fatal(err)
	}
	params.VocabOnly = true
	model, err := lib.LoadModel(modelPath, params)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Free()
	sources := map[string]string{"json_object": gbnf.JSONObject()}
	for name, schema := range map[string]string{
		"array bounds": `{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":3}`,
		"array min":    `{"type":"array","items":{"type":"integer"},"minItems":2}`,
		"exclusive":    `{"type":"integer","exclusiveMinimum":0,"exclusiveMaximum":100}`,
		"recursive":    `{"$defs":{"C":{"type":"object","properties":{"r":{"type":"array","items":{"$ref":"#/$defs/C"}}},"required":["r"]}},"$ref":"#/$defs/C"}`,
		"optional ref": `{"$defs":{"N":{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#/$defs/N"},{"type":"null"}]}},"required":["next"]}},"$ref":"#/$defs/N"}`,
		"oneOf tagged": `{"oneOf":[{"type":"object","properties":{"k":{"const":"a"}},"required":["k"]},{"type":"object","properties":{"k":{"const":"b"},"n":{"type":"number","minimum":0}},"required":["k"]}]}`,
		"formats":      `{"type":"object","properties":{"d":{"type":"string","format":"date-time"},"e":{"type":"string","format":"email"},"i":{"type":"string","format":"ipv4"},"u":{"type":"string","format":"uuid"},"t":{"type":"string","format":"time"},"x":{"type":"string","format":"date"}},"required":["d"]}`,
		"object enum":  `{"enum":[{"a":[1,"x<y"]},null]}`,
	} {
		src, err := gbnf.Schema(json.RawMessage(schema))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		sources[name] = src
	}
	// The probe must be able to fail: llama.cpp refuses an undefined rule.
	if s, err := model.NewGrammarSampler(`root ::= missing`, "root"); err == nil {
		s.Free()
		t.Fatal("llama.cpp accepted an invalid grammar; the probe proves nothing")
	}
	for name, src := range sources {
		s, err := model.NewGrammarSampler(src, "root")
		if err != nil {
			t.Errorf("%s: llama.cpp rejects the grammar: %v\n%s", name, err, src)
			continue
		}
		s.Free()
	}
}
