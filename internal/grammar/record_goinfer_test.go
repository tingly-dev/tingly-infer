package grammar_test

// TEMPORARY recorder for testdata/goinfer_grammar.json; deleted with the
// GoInfer requirement. Run: TINGLY_RECORD_GOINFER=1 go test -run RecordGoInfer.

import (
	"encoding/json"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/constrain"
	"go.yaml.in/yaml/v3"
)

type corpusSchema struct {
	name string
	raw  json.RawMessage
	tool bool // a tool parameter schema, compared as a ChatML tool call
}

func loadCorpus(t *testing.T) []corpusSchema {
	t.Helper()
	var out []corpusSchema
	add := func(name string, v any, tool bool) {
		raw, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, corpusSchema{name: name, raw: raw, tool: tool})
	}
	// Eval suites: response_format schemas and tool parameters.
	for _, suite := range []string{"json", "tools"} {
		data, err := os.ReadFile(filepath.Join("..", "..", "eval", "suites", suite+".yaml"))
		if err != nil {
			t.Fatal(err)
		}
		var doc any
		if err := yaml.Unmarshal(data, &doc); err != nil {
			t.Fatal(err)
		}
		n := 0
		walkYAML(doc, func(m map[string]any) {
			if rf, ok := m["response_format"].(map[string]any); ok && rf["type"] == "json_schema" {
				n++
				add(suite+"/response_format", rf["schema"], false)
			}
			if fn, ok := m["function"].(map[string]any); ok {
				if p, ok := fn["parameters"]; ok {
					n++
					add(suite+"/tool/"+fn["name"].(string), p, true)
				}
			}
		})
		if n == 0 {
			t.Fatalf("no schemas in %s suite", suite)
		}
	}
	// GoInfer's own fixtures.
	dir := goinferDir(t)
	var pins []struct{ Name, Schema string }
	readJSON(t, filepath.Join(dir, "schema_pin.json"), &pins)
	for _, p := range pins {
		out = append(out, corpusSchema{name: "pin/" + p.Name, raw: json.RawMessage(p.Schema)})
	}
	files, _ := filepath.Glob(filepath.Join(dir, "pydantic", "*.json"))
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, corpusSchema{name: "pydantic/" + filepath.Base(f), raw: raw})
	}
	var oc struct {
		Tools []struct {
			Function struct {
				Name       string
				Parameters json.RawMessage
			}
		}
	}
	readJSON(t, filepath.Join(dir, "opencode-ken-tools.json"), &oc)
	for _, tool := range oc.Tools {
		out = append(out, corpusSchema{name: "opencode/" + tool.Function.Name, raw: tool.Function.Parameters, tool: true})
	}
	// Hand-written shapes both compilers support.
	for i, s := range []string{
		`{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"},"c":{"type":"boolean"}},"required":["a"],"additionalProperties":false}`,
		`{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string","enum":["x","y<z","q&"]}}},"required":["tags"],"additionalProperties":false}`,
		`{"type":"object","properties":{"n":{"type":["number","null"]},"o":{"type":"object","properties":{"k":{"const":"v"}},"required":["k"],"additionalProperties":false}},"required":["n","o"],"additionalProperties":false}`,
		`{"type":"array","items":{"type":"number"}}`,
		`{"type":"string","enum":["red","green","blue"]}`,
		`{"$defs":{"p":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}},"type":"object","properties":{"a":{"$ref":"#/$defs/p"},"b":{"$ref":"#/$defs/p"}},"required":["a"],"additionalProperties":false}`,
		`{"type":"object","properties":{"v":{"anyOf":[{"type":"string"},{"type":"integer"},{"type":"null"}]}},"required":["v"],"additionalProperties":false}`,
	} {
		out = append(out, corpusSchema{name: "hand/" + string(rune('a'+i)), raw: json.RawMessage(s)})
	}
	return out
}

func walkYAML(v any, f func(map[string]any)) {
	switch x := v.(type) {
	case map[string]any:
		f(x)
		for _, c := range x {
			walkYAML(c, f)
		}
	case []any:
		for _, c := range x {
			walkYAML(c, f)
		}
	}
}

func readJSON(t *testing.T, path string, v any) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatal(err)
	}
}

func goinferDir(t *testing.T) string {
	t.Helper()
	out, err := exec.Command("go", "list", "-m", "-f", "{{.Dir}}", "github.com/townsendmerino/goinfer").Output()
	if err != nil {
		t.Skipf("goinfer module not available: %v", err)
	}
	return filepath.Join(strings.TrimSpace(string(out)), "constrain", "testdata")
}

// objectGrammar is generation's json_object wrapper over GoInfer's free JSON
// grammar, copied so the comparison targets the shipped behaviour.
type objectGrammar struct {
	inner   constrain.Grammar
	started bool
}

func (g *objectGrammar) admits(bs []byte) bool {
	if g.started {
		return true
	}
	for _, b := range bs {
		switch b {
		case ' ', '\t', '\n', '\r':
			continue
		case '{':
			return true
		}
		return false
	}
	return true
}
func (g *objectGrammar) TryBytes(bs []byte) bool { return g.admits(bs) && g.inner.TryBytes(bs) }
func (g *objectGrammar) Commit(bs []byte) {
	g.started = g.started || strings.TrimLeft(string(bs), " \t\n\r") != ""
	g.inner.Commit(bs)
}
func (g *objectGrammar) CanEnd() bool { return g.started && g.inner.CanEnd() }
func (g *objectGrammar) Reset()       { g.started = false; g.inner.Reset() }
func (g *objectGrammar) Clone() constrain.Grammar {
	return &objectGrammar{inner: g.inner.Clone(), started: g.started}
}

func theirGrammar(c corpusSchema) (constrain.Grammar, error) {
	if c.tool {
		return constrain.ToolCallsGrammar(chatmlPrefix, chatmlSuffix, "arguments", false, []constrain.ToolSpec{{Name: "f", Parameters: c.raw}})
	}
	return constrain.JSONSchema(c.raw)
}

func TestRecordGoInfer(t *testing.T) {
	if os.Getenv("TINGLY_RECORD_GOINFER") == "" {
		t.Skip("set TINGLY_RECORD_GOINFER=1")
	}
	var out grammarGolden
	for _, c := range loadCorpus(t) {
		r := recordedSchema{Name: c.name, Tool: c.tool, Schema: c.raw}
		if len(c.raw) == 0 {
			r.Schema = json.RawMessage("null") // absent; compileOurs maps it back
		}
		g, err := theirGrammar(c)
		r.Compiles = err == nil
		if r.Compiles {
			_, strictErr := constrain.JSONSchema(c.raw)
			r.Lenient = c.tool && strictErr != nil
			rnd := rand.New(rand.NewPCG(uint64(len(c.raw)), 11))
			for range 20 {
				theirs := g.Clone()
				theirs.Reset()
				var doc []byte
				if c.tool {
					theirs.Commit([]byte(chatmlPrefix))
					doc = []byte(chatmlPrefix)
				}
				for steps := 0; steps < 600 && !theirs.CanEnd(); steps++ {
					if c.tool && theirs.TryBytes([]byte(chatmlSuffix)) {
						theirs.Commit([]byte(chatmlSuffix))
						doc = append(doc, chatmlSuffix...)
						break
					}
					var allowed []byte
					for b := 0x21; b < 0x7f; b++ {
						if theirs.TryBytes([]byte{byte(b)}) {
							allowed = append(allowed, byte(b))
						}
					}
					if len(allowed) == 0 {
						break
					}
					b := pick(rnd, allowed, steps)
					theirs.Commit([]byte{b})
					doc = append(doc, b)
				}
				if theirs.CanEnd() && !slices.Contains(r.Docs, string(doc)) {
					r.Docs = append(r.Docs, string(doc))
				}
			}
		}
		out.Schemas = append(out.Schemas, r)
	}
	// json_object walks driven by GoInfer's grammar.
	index := map[byteSet]int{}
	state := func(gr constrain.Grammar) int {
		var s byteSet
		for b := range 0x80 {
			if gr.TryBytes([]byte{byte(b)}) {
				s.Allowed += string(rune(b))
			}
		}
		s.CanEnd = gr.CanEnd()
		i, ok := index[s]
		if !ok {
			i = len(out.ObjectSets)
			index[s] = i
			out.ObjectSets = append(out.ObjectSets, s)
		}
		return i
	}
	rnd := rand.New(rand.NewPCG(3, 4))
	for walk := range 200 {
		var theirs constrain.Grammar = &objectGrammar{inner: constrain.JSON()}
		var w objectWalk
		var doc []byte
		for steps := 0; steps < 300; steps++ {
			i := state(theirs)
			w.Sets = append(w.Sets, i)
			s := out.ObjectSets[i]
			if (s.CanEnd && rnd.IntN(4) == 0) || s.Allowed == "" {
				break
			}
			b := pick(rnd, []byte(s.Allowed), steps)
			if walk%2 == 0 && strings.IndexByte(s.Allowed, ' ') >= 0 && rnd.IntN(3) == 0 {
				b = ' '
			}
			theirs.Commit([]byte{b})
			doc = append(doc, b)
		}
		if len(w.Sets) == len(doc) { // stopped by the step bound
			w.Sets = append(w.Sets, state(theirs))
		}
		w.Doc = string(doc)
		out.Object = append(out.Object, w)
	}
	raw, err := json.MarshalIndent(out, "", " ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll("testdata", 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(grammarGoldenPath, append(raw, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("recorded %d schemas, %d object walks, %d distinct sets", len(out.Schemas), len(out.Object), len(out.ObjectSets))
}
