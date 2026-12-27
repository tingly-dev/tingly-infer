package grammar_test

// Equivalence against GoInfer's constrain package, the implementation this
// package replaces. It lives only while GoInfer is still a dependency;
// workstream G deletes this file together with the go.mod entry.

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tingly-dev/tingly-infer/internal/gbnf"
	"github.com/tingly-dev/tingly-infer/internal/grammar"
	"github.com/tingly-dev/tingly-infer/tokenizer"
	"github.com/townsendmerino/goinfer/constrain"
	"go.yaml.in/yaml/v3"
)

type corpusSchema struct {
	name string
	raw  json.RawMessage
	tool bool // a tool parameter schema, compared as a ChatML tool call
}

const (
	chatmlPrefix = "<tool_call>\n"
	chatmlSuffix = "\n</tool_call>"
)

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

// compiled holds both implementations of one corpus entry.
type compiled struct {
	ours *grammar.Grammar
	// canon accepts the Canonical form of the same values: ours for tool
	// calls, which are canonical already, CanonicalSchema for schemas.
	canon  *grammar.Grammar
	theirs constrain.Grammar
}

func compile(c corpusSchema) (compiled, error, error) {
	var src string
	var ourErr, theirErr error
	var out compiled
	if c.tool {
		src, ourErr = gbnf.ToolCalls(chatmlPrefix, chatmlSuffix, "arguments", false, false, []gbnf.Tool{{Name: "f", Parameters: c.raw}})
		out.theirs, theirErr = constrain.ToolCallsGrammar(chatmlPrefix, chatmlSuffix, "arguments", false, []constrain.ToolSpec{{Name: "f", Parameters: c.raw}})
	} else {
		src, ourErr = gbnf.Schema(c.raw)
		out.theirs, theirErr = constrain.JSONSchema(c.raw)
	}
	if ourErr == nil {
		out.ours, ourErr = grammar.Parse(src)
		out.canon = out.ours
	}
	if ourErr == nil && !c.tool {
		var canon string
		if canon, ourErr = gbnf.CanonicalSchema(c.raw); ourErr == nil {
			out.canon, ourErr = grammar.Parse(canon)
		}
	}
	return out, ourErr, theirErr
}

func allowedBytes(m *grammar.Matcher) []byte {
	var out []byte
	for b := range 256 {
		if m.Try([]byte{byte(b)}) {
			out = append(out, byte(b))
		}
	}
	return out
}

// pick chooses the next byte of a random walk, leaning towards bytes that
// close structures so walks end.
func pick(rnd *rand.Rand, allowed []byte, steps int) byte {
	if rnd.IntN(100) < 25+steps/4 {
		var closing []byte
		for _, b := range allowed {
			if strings.IndexByte(`"}],0123456789eln`, b) >= 0 {
				closing = append(closing, b)
			}
		}
		if len(closing) > 0 {
			return closing[rnd.IntN(len(closing))]
		}
	}
	return allowed[rnd.IntN(len(allowed))]
}

// TestEquivalenceSchemas compares the in-house schema grammar with GoInfer's
// on every corpus schema both accept:
//   - soundness: every prefix and sentence of the in-house grammar is accepted
//     by GoInfer (the in-house language is never looser);
//   - completeness on the canonical form: every document GoInfer generates
//     without whitespace is accepted by the in-house grammar once
//     gbnf.Canonical sorts its members.
//
// Schemas only one side compiles are listed, not failed: the two subsets
// differ by design (see .design/generation.md).
func TestEquivalenceSchemas(t *testing.T) {
	corpus := loadCorpus(t)
	both := 0
	for _, c := range corpus {
		g, ourErr, theirErr := compile(c)
		switch {
		case ourErr != nil && theirErr != nil:
			t.Logf("%-40s neither: ours=%v", c.name, ourErr)
			continue
		case ourErr != nil:
			t.Logf("%-40s goinfer only: %v", c.name, ourErr)
			continue
		case theirErr != nil:
			t.Logf("%-40s in-house only: goinfer=%v", c.name, theirErr)
			continue
		}
		both++
		rnd := rand.New(rand.NewPCG(uint64(len(c.raw)), 7))
		docs := 0
		for walk := range 20 {
			m := g.ours.NewMatcher()
			theirs := g.theirs.Clone()
			theirs.Reset()
			var doc []byte
			for steps := 0; steps < 600 && !m.CanEnd(); steps++ {
				allowed := allowedBytes(m)
				if len(allowed) == 0 {
					t.Fatalf("%s: dead end after %q", c.name, doc)
				}
				b := pick(rnd, allowed, steps)
				m.Accept([]byte{b})
				doc = append(doc, b)
				if !theirs.TryBytes([]byte{b}) {
					t.Fatalf("%s walk %d: goinfer rejects in-house prefix %q", c.name, walk, doc)
				}
				theirs.Commit([]byte{b})
			}
			if m.CanEnd() {
				docs++
				if !theirs.CanEnd() {
					t.Fatalf("%s: goinfer does not accept in-house document %q", c.name, doc)
				}
			}
		}
		// Completeness: GoInfer-driven walks without whitespace. GoInfer
		// compiles tool parameters leniently: a keyword it cannot enforce
		// (for example "maximum") is dropped, so its documents may violate
		// what the in-house grammar enforces. Those are counted, not failed.
		matched, narrower := 0, 0
		_, strictErr := constrain.JSONSchema(c.raw)
		lenient := c.tool && strictErr != nil
		for walk := range 20 {
			theirs := g.theirs.Clone()
			theirs.Reset()
			var doc []byte
			if c.tool {
				// The wrapper holds newlines, which the walk below excludes.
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
			if !theirs.CanEnd() {
				continue
			}
			body := doc
			if c.tool {
				body = []byte(strings.TrimSuffix(strings.TrimPrefix(string(doc), chatmlPrefix), chatmlSuffix))
			}
			canon, err := gbnf.Canonical(body)
			if err != nil {
				t.Fatalf("%s: goinfer document %q is not JSON: %v", c.name, doc, err)
			}
			if c.tool {
				// The envelope keeps "name" first; only arguments are sorted.
				var call struct {
					Name      string
					Arguments json.RawMessage
				}
				if err := json.Unmarshal(body, &call); err != nil {
					t.Fatal(err)
				}
				args, err := gbnf.Canonical(call.Arguments)
				if err != nil {
					t.Fatal(err)
				}
				canon = []byte(chatmlPrefix + `{"name":"` + call.Name + `","arguments":` + string(args) + "}" + chatmlSuffix)
			}
			if !g.canon.Match(canon) {
				if lenient {
					narrower++
					continue
				}
				t.Errorf("%s walk %d: in-house rejects canonical goinfer document %q", c.name, walk, canon)
			}
			matched++
		}
		t.Logf("%-40s both: %d in-house documents accepted by goinfer, %d goinfer documents accepted canonically, %d outside a constraint goinfer drops", c.name, docs, matched, narrower)
	}
	t.Logf("corpus %d schemas, %d compiled by both", len(corpus), both)
	if both < 15 {
		t.Fatalf("only %d schemas compiled by both", both)
	}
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

// TestEquivalenceJSONObject compares the next-byte sets of the two json_object
// grammars along random walks driven by each side in turn. They must agree on
// every ASCII byte; above ASCII, GoInfer passes raw bytes through strings
// while the in-house grammar admits only valid UTF-8.
func TestEquivalenceJSONObject(t *testing.T) {
	ours := mustGrammar(t, gbnf.JSONObject())
	rnd := rand.New(rand.NewPCG(3, 4))
	nonASCII := 0
	for walk := range 300 {
		m := ours.NewMatcher()
		var theirs constrain.Grammar = &objectGrammar{inner: constrain.JSON()}
		var doc []byte
		for steps := 0; steps < 300 && !(m.CanEnd() && rnd.IntN(4) == 0); steps++ {
			var common []byte
			for b := range 256 {
				o, g := m.Try([]byte{byte(b)}), theirs.TryBytes([]byte{byte(b)})
				if o != g {
					if b >= 0x80 {
						nonASCII++
						continue
					}
					t.Fatalf("walk %d after %q: byte %#x ours=%v goinfer=%v", walk, doc, b, o, g)
				}
				if o && b < 0x80 {
					common = append(common, byte(b))
				}
			}
			if m.CanEnd() != theirs.CanEnd() {
				t.Fatalf("walk %d after %q: CanEnd ours=%v goinfer=%v", walk, doc, m.CanEnd(), theirs.CanEnd())
			}
			if len(common) == 0 {
				break
			}
			b := pick(rnd, common, steps)
			if walk%2 == 0 && slices.Contains(common, ' ') && rnd.IntN(3) == 0 {
				b = ' ' // exercise the whitespace bound
			}
			m.Accept([]byte{b})
			theirs.Commit([]byte{b})
			doc = append(doc, b)
		}
	}
	t.Logf("ASCII next-byte sets identical over 300 walks; %d non-ASCII byte decisions differ (UTF-8 validation)", nonASCII)
}

func mustGrammar(t testing.TB, src string) *grammar.Grammar {
	t.Helper()
	g, err := grammar.Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func qwenVocab(t testing.TB) [][]byte {
	t.Helper()
	path := os.Getenv("TINGLY_QWEN")
	if path == "" {
		t.Skip("TINGLY_QWEN not set")
	}
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	return constrain.TokenBytes(tk.Size(), tk.TokenText)
}

// TestEquivalenceTokenMasks compares token masks on a real vocabulary
// (TINGLY_QWEN): along in-house masked walks, the in-house allowed set must
// be a subset of GoInfer's, and for json_object the two must be equal except
// for tokens whose bytes are not valid UTF-8 in context.
func TestEquivalenceTokenMasks(t *testing.T) {
	vocab := qwenVocab(t)
	v := grammar.NewVocab(vocab)
	eos := []int{len(vocab) - 1}
	type pair struct {
		name   string
		ours   *grammar.Grammar
		theirs constrain.Grammar
		exact  bool
	}
	pairs := []pair{{name: "json_object", ours: mustGrammar(t, gbnf.JSONObject()), theirs: &objectGrammar{inner: constrain.JSON()}, exact: true}}
	for _, c := range loadCorpus(t) {
		if g, a, b := compile(c); a == nil && b == nil {
			pairs = append(pairs, pair{name: c.name, ours: g.ours, theirs: g.theirs})
		}
	}
	rnd := rand.New(rand.NewPCG(5, 6))
	for _, p := range pairs {
		extra, steps := 0, 0
		for range 3 {
			ours := grammar.NewMasker(p.ours, v, eos)
			p.theirs.Reset()
			theirs := constrain.NewMasker(p.theirs.Clone(), vocab, eos)
			var gen []int
			for range 25 {
				a := make([]float32, len(vocab))
				b := make([]float32, len(vocab))
				ours.Process(gen, a)
				theirs.Process(gen, b)
				var allowed []int
				for id := range a {
					o, g := !math.IsInf(float64(a[id]), -1), !math.IsInf(float64(b[id]), -1)
					if o && !g {
						t.Fatalf("%s after %q: token %d %q admitted in-house only", p.name, text(vocab, gen), id, vocab[id])
					}
					if g && !o {
						if p.exact && validUTF8Prefix(text(vocab, gen)+string(vocab[id])) {
							t.Fatalf("%s after %q: token %d %q admitted by goinfer only", p.name, text(vocab, gen), id, vocab[id])
						}
						extra++
					}
					if o && id != eos[0] {
						allowed = append(allowed, id)
					}
				}
				steps++
				if len(allowed) == 0 {
					break
				}
				gen = append(gen, allowed[rnd.IntN(len(allowed))])
			}
		}
		t.Logf("%-40s %d steps, %d goinfer-only token admissions (whitespace, member order, raw bytes)", p.name, steps, extra)
	}
}

// validUTF8Prefix reports text that is valid UTF-8 up to a trailing
// incomplete code point. Other continuations may legitimately differ: the
// in-house grammar validates encodings, GoInfer passes raw bytes.
func validUTF8Prefix(s string) bool {
	for cut := 1; cut <= 3 && cut <= len(s); cut++ {
		if tail := s[len(s)-cut:]; utf8.RuneStart(tail[0]) {
			if !utf8.FullRuneInString(tail) {
				s = s[:len(s)-cut]
			}
			break
		}
	}
	return utf8.ValidString(s)
}

func text(vocab [][]byte, ids []int) string {
	var b []byte
	for _, id := range ids {
		b = append(b, vocab[id]...)
	}
	return string(b)
}

// BenchmarkMaskWalk measures one masked decode step on a real vocabulary
// (TINGLY_QWEN), averaged over a 40-token schema-constrained walk that starts
// from a fresh masker, so the in-house DFA warm-up is included.
func BenchmarkMaskWalk(b *testing.B) {
	vocab := qwenVocab(b)
	schema := json.RawMessage(`{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}},"required":["name","age","tags"],"additionalProperties":false}`)
	src, err := gbnf.Schema(schema)
	if err != nil {
		b.Fatal(err)
	}
	ours := mustGrammar(b, src)
	v := grammar.NewVocab(vocab)
	eos := []int{len(vocab) - 1}
	// A fixed token path: the in-house mask picks the lowest admitted id
	// that is not a quote-closing token for the first steps of each string.
	var path []int
	{
		m := grammar.NewMasker(ours, v, eos)
		rnd := rand.New(rand.NewPCG(9, 9))
		for range 40 {
			logits := make([]float32, len(vocab))
			m.Process(path, logits)
			var ok []int
			for id, l := range logits {
				if !math.IsInf(float64(l), -1) && id != eos[0] {
					ok = append(ok, id)
				}
			}
			if len(ok) == 0 {
				break
			}
			path = append(path, ok[rnd.IntN(len(ok))])
		}
	}
	logits := make([]float32, len(vocab))
	b.Run("in-house", func(b *testing.B) {
		for range b.N {
			m := grammar.NewMasker(ours, v, eos)
			for i := range path {
				m.Process(path[:i], logits)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/float64(b.N*len(path)), "µs/step")
	})
	b.Run("goinfer", func(b *testing.B) {
		g, err := constrain.JSONSchema(schema)
		if err != nil {
			b.Fatal(err)
		}
		for range b.N {
			m := constrain.NewMasker(g, vocab, eos)
			for i := range path {
				m.Process(path[:i], logits)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/float64(b.N*len(path)), "µs/step")
	})
	b.Run("vocab-build", func(b *testing.B) {
		for range b.N {
			grammar.NewVocab(vocab)
		}
	})
}
