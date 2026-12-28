package grammar_test

// Recorded equivalence with GoInfer's constrain package, the implementation
// this package replaced. testdata/goinfer_grammar.json was recorded from
// GoInfer v0.27.0 before the module was dropped (see testdata/README.md):
//   - every corpus schema with whether GoInfer compiled it and the documents
//     its grammar generated (no whitespace); the in-house grammar must accept
//     each once gbnf.Canonical sorts its members;
//   - GoInfer-driven walks of its json_object grammar with the ASCII
//     next-byte set and end flag after every byte; the in-house json_object
//     grammar must agree exactly.

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/gbnf"
	"github.com/tingly-dev/tingly-infer/internal/grammar"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

const (
	chatmlPrefix = "<tool_call>\n"
	chatmlSuffix = "\n</tool_call>"
)

// recordedSchema is one corpus schema with GoInfer's recorded behaviour.
type recordedSchema struct {
	Name   string          `json:"name"`
	Tool   bool            `json:"tool,omitempty"` // a tool parameter schema, compiled as a ChatML tool call
	Schema json.RawMessage `json:"schema"`
	// Compiles reports whether GoInfer compiled it; Lenient that it did so
	// only by dropping keywords it could not enforce (tool parameters), so
	// its documents may violate what the in-house grammar enforces.
	Compiles bool     `json:"goinfer_compiles"`
	Lenient  bool     `json:"goinfer_lenient,omitempty"`
	Docs     []string `json:"goinfer_documents,omitempty"`
}

// byteSet is a recorded ASCII next-byte set and end flag.
type byteSet struct {
	Allowed string `json:"allowed"`
	CanEnd  bool   `json:"can_end"`
}

// objectWalk is one GoInfer-driven json_object walk: Sets[i] indexes the
// state before Doc[i]; the last entry is the state after the whole Doc.
type objectWalk struct {
	Doc  string `json:"doc"`
	Sets []int  `json:"sets"`
}

type grammarGolden struct {
	Schemas    []recordedSchema `json:"schemas"`
	ObjectSets []byteSet        `json:"object_sets"`
	Object     []objectWalk     `json:"object_walks"`
}

const grammarGoldenPath = "testdata/goinfer_grammar.json"

func loadGrammarGolden(t testing.TB) grammarGolden {
	t.Helper()
	raw, err := os.ReadFile(filepath.FromSlash(grammarGoldenPath))
	if err != nil {
		t.Fatal(err)
	}
	var g grammarGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	return g
}

// compileOurs builds the in-house grammar for a schema and the one accepting
// its canonical form: itself for tool calls, which are canonical already,
// CanonicalSchema for schemas.
func compileOurs(s recordedSchema) (ours, canon *grammar.Grammar, err error) {
	var src string
	if string(s.Schema) == "null" {
		s.Schema = nil // recorded absent (a tool without parameters)
	}
	if s.Tool {
		src, err = gbnf.ToolCalls(chatmlPrefix, chatmlSuffix, "arguments", false, false, []gbnf.Tool{{Name: "f", Parameters: s.Schema}})
	} else {
		src, err = gbnf.Schema(s.Schema)
	}
	if err != nil {
		return nil, nil, err
	}
	if ours, err = grammar.Parse(src); err != nil {
		return nil, nil, err
	}
	canon = ours
	if !s.Tool {
		var c string
		if c, err = gbnf.CanonicalSchema(s.Schema); err != nil {
			return nil, nil, err
		}
		if canon, err = grammar.Parse(c); err != nil {
			return nil, nil, err
		}
	}
	return ours, canon, nil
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

// canonicalDoc sorts the members of a recorded document: the whole value for
// a schema, the arguments only for a tool call, whose envelope keeps "name"
// first.
func canonicalDoc(t *testing.T, s recordedSchema, doc string) []byte {
	t.Helper()
	if !s.Tool {
		canon, err := gbnf.Canonical([]byte(doc))
		if err != nil {
			t.Fatalf("%s: recorded document %q is not JSON: %v", s.Name, doc, err)
		}
		return canon
	}
	body := strings.TrimSuffix(strings.TrimPrefix(doc, chatmlPrefix), chatmlSuffix)
	var call struct {
		Name      string
		Arguments json.RawMessage
	}
	if err := json.Unmarshal([]byte(body), &call); err != nil {
		t.Fatalf("%s: recorded tool call %q: %v", s.Name, doc, err)
	}
	args, err := gbnf.Canonical(call.Arguments)
	if err != nil {
		t.Fatal(err)
	}
	return []byte(chatmlPrefix + `{"name":"` + call.Name + `","arguments":` + string(args) + "}" + chatmlSuffix)
}

// TestMatchesGoInferSchemas checks every corpus schema both compilers accept:
//   - completeness on the canonical form: every recorded GoInfer document is
//     accepted by the in-house grammar once its members are sorted;
//   - in-house random walks never dead-end and end in valid JSON.
//
// Schemas only one side compiles are listed, not failed: the two subsets
// differ by design (see .design/generation.md).
func TestMatchesGoInferSchemas(t *testing.T) {
	g := loadGrammarGolden(t)
	both := 0
	for _, s := range g.Schemas {
		ours, canon, ourErr := compileOurs(s)
		switch {
		case ourErr != nil && !s.Compiles:
			t.Logf("%-40s neither: ours=%v", s.Name, ourErr)
			continue
		case ourErr != nil:
			t.Logf("%-40s goinfer only: %v", s.Name, ourErr)
			continue
		case !s.Compiles:
			t.Logf("%-40s in-house only", s.Name)
			continue
		}
		both++
		matched, narrower := 0, 0
		for _, doc := range s.Docs {
			if !canon.Match(canonicalDoc(t, s, doc)) {
				if s.Lenient {
					narrower++
					continue
				}
				t.Errorf("%s: in-house rejects canonical goinfer document %q", s.Name, canonicalDoc(t, s, doc))
			}
			matched++
		}
		rnd := rand.New(rand.NewPCG(uint64(len(s.Schema)), 7))
		docs := 0
		for range 20 {
			m := ours.NewMatcher()
			var doc []byte
			for steps := 0; steps < 600 && !m.CanEnd(); steps++ {
				allowed := allowedBytes(m)
				if len(allowed) == 0 {
					t.Fatalf("%s: dead end after %q", s.Name, doc)
				}
				b := pick(rnd, allowed, steps)
				m.Accept([]byte{b})
				doc = append(doc, b)
			}
			if !m.CanEnd() {
				continue
			}
			docs++
			body := string(doc)
			if s.Tool {
				body = strings.TrimSuffix(strings.TrimPrefix(body, chatmlPrefix), chatmlSuffix)
			}
			if !json.Valid([]byte(body)) {
				t.Fatalf("%s: in-house document %q is not JSON", s.Name, doc)
			}
		}
		t.Logf("%-40s both: %d in-house documents, %d goinfer documents accepted canonically, %d outside a constraint goinfer drops", s.Name, docs, matched, narrower)
	}
	t.Logf("corpus %d schemas, %d compiled by both", len(g.Schemas), both)
	if both < 15 {
		t.Fatalf("only %d schemas compiled by both", both)
	}
}

// TestMatchesGoInferJSONObject replays GoInfer's json_object walks: the
// in-house grammar must have the same ASCII next-byte set and end flag at
// every step. (Above ASCII, GoInfer passed raw bytes through strings while
// the in-house grammar admits only valid UTF-8.)
func TestMatchesGoInferJSONObject(t *testing.T) {
	g := loadGrammarGolden(t)
	ours := mustGrammar(t, gbnf.JSONObject())
	steps := 0
	for w, walk := range g.Object {
		if len(walk.Sets) != len(walk.Doc)+1 {
			t.Fatalf("walk %d: %d sets for %d bytes", w, len(walk.Sets), len(walk.Doc))
		}
		m := ours.NewMatcher()
		for i := 0; ; i++ {
			want := g.ObjectSets[walk.Sets[i]]
			var got []byte
			for _, b := range allowedBytes(m) {
				if b < 0x80 {
					got = append(got, b)
				}
			}
			if string(got) != want.Allowed || m.CanEnd() != want.CanEnd {
				t.Fatalf("walk %d after %q: ours %q end=%v, goinfer %q end=%v", w, walk.Doc[:i], got, m.CanEnd(), want.Allowed, want.CanEnd)
			}
			if i == len(walk.Doc) {
				break
			}
			m.Accept([]byte{walk.Doc[i]})
			steps++
		}
	}
	t.Logf("ASCII next-byte sets identical over %d walks, %d steps", len(g.Object), steps)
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
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "TINGLY_QWEN not set")
	}
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	out := make([][]byte, tk.Size())
	for id := range out {
		out[id] = tk.TokenText(id)
	}
	return out
}

// BenchmarkMaskWalk measures one masked decode step on a real vocabulary
// (TINGLY_QWEN), averaged over a 40-token schema-constrained walk that starts
// from a fresh masker, so the DFA warm-up is included.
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
	b.Run("vocab-build", func(b *testing.B) {
		for range b.N {
			grammar.NewVocab(vocab)
		}
	})
}
