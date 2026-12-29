package grammar

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/gbnf"
)

const jsonGBNF = `
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null")
object ::=
  "{" ws (
            string ws ":" ws value ws
    ("," ws string ws ":" ws value ws)*
  )? "}"
array  ::= "[" ws ( value ws ("," ws value ws)* )? "]"
string ::= "\"" ( [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}) )* "\""
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
ws     ::= [ \t\n]{0,4}  # bounded
`

func mustParse(t testing.TB, src string) *Grammar {
	t.Helper()
	g, err := Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func TestMatch(t *testing.T) {
	g := mustParse(t, jsonGBNF)
	for doc, want := range map[string]bool{
		`{}`:                           true,
		`{"a":1}`:                      true,
		`{ "a" : [1, 2.5e3, "x"] }`:    true,
		`{"a":{"b":null,"c":true}}`:    true,
		`{"éé":"日本"}`:                  true,
		`{"a":01}`:                     false,
		`{"a":1,}`:                     false,
		`[1]`:                          false,
		`{"a":1}x`:                     false,
		`{"a":"` + "\x01" + `"}`:       false,
		`{     "a":1}`:                 false, // five spaces exceed ws{0,4}
		`{"a":"\ud83d"}`:               true,
		"{\"a\":\"\xff\"}":             false, // invalid UTF-8
		"{\"a\":\"\xed\xa0\x80\"}":     false, // surrogate
		"{\"a\":\"\xf0\x9f\x98\x80\"}": true,
	} {
		if got := g.Match([]byte(doc)); got != want {
			t.Errorf("Match(%q) = %v, want %v", doc, got, want)
		}
	}
}

func TestPrefixAndSplitRunes(t *testing.T) {
	g := mustParse(t, `root ::= "a" [α-ω]+ "z"`)
	m := g.NewMatcher()
	doc := []byte("aβγz")
	for i := range doc {
		if !m.Accept(doc[i : i+1]) {
			t.Fatalf("byte %d rejected", i)
		}
		if m.CanEnd() != (i == len(doc)-1) {
			t.Fatalf("CanEnd at %d", i)
		}
	}
	m.Reset()
	if m.Try([]byte("a\xce")) != true || m.Try([]byte("a\xd0")) {
		t.Fatal("partial rune ranges")
	}
}

func TestParseErrors(t *testing.T) {
	for _, src := range []string{
		`a ::= "x"`,            // no root
		`root ::= a`,           // undefined
		`root ::= root "x"`,    // left recursion
		`root ::= ("" )* "x"`,  // nullable star
		`root ::= "x`,          // unterminated
		`root ::= [a-`,         // unterminated class
		`root ::= "x"{2,1}`,    // inverted repeat
		`root ::= "x" ::= "y"`, // junk
		`root ::= "a"` + "\n" + `root ::= "b"`,
	} {
		if _, err := Parse(src); err == nil {
			t.Errorf("Parse(%q) succeeded", src)
		}
	}
}

func TestRepeatBounds(t *testing.T) {
	g := mustParse(t, `root ::= "a"{2,3} "b"{1,} "c"{2}`)
	for doc, want := range map[string]bool{
		"aabcc": true, "aaabbbcc": true, "abcc": false, "aaaabcc": false, "aacc": false, "aabc": false,
	} {
		if g.Match([]byte(doc)) != want {
			t.Errorf("%q", doc)
		}
	}
}

// TestMaskMatchesBruteForce checks the trie walk against trying every token
// on a matcher, across random walks through the JSON grammar.
func TestMaskMatchesBruteForce(t *testing.T) {
	g := mustParse(t, jsonGBNF)
	var tokens [][]byte
	pieces := []string{"{", "}", "[", "]", `"`, `":`, `",`, ":", ",", " ", "  ", "\n", "a", "ab", "abc", `"a`, `"a"`,
		"1", "12", "0", "-", ".", "e", "true", "tr", "ue", "null", "\\", "\\u", "00e9", "é", "\xc3", "\xa9", "日",
		"\xe6", "\x97\xa5", `{"`, `"}`, `}]`, "", "<eos>"}
	for _, p := range pieces {
		tokens = append(tokens, []byte(p))
	}
	tokens[len(tokens)-1] = nil // control token without bytes
	v := NewVocab(tokens)
	rnd := rand.New(rand.NewPCG(1, 2))
	for walk := range 200 {
		m := NewMasker(g, v, []int{len(tokens) - 1})
		ref := g.NewMatcher()
		var gen []int
		for step := range 40 {
			logits := make([]float32, len(tokens)+3) // padded vocab
			m.Process(gen, logits)
			var ok []int
			for id, b := range tokens {
				want := len(b) > 0 && ref.Try(b)
				if id == len(tokens)-1 {
					want = ref.CanEnd()
				}
				got := !math.IsInf(float64(logits[id]), -1)
				if got != want {
					t.Fatalf("walk %d step %d token %q: got %v want %v", walk, step, b, got, want)
				}
				if got && len(b) > 0 {
					ok = append(ok, id)
				}
			}
			for id := len(tokens); id < len(logits); id++ {
				if !math.IsInf(float64(logits[id]), -1) {
					t.Fatal("padded id admitted")
				}
			}
			if len(ok) == 0 {
				break
			}
			id := ok[rnd.IntN(len(ok))]
			ref.Accept(tokens[id])
			gen = append(gen, id)
		}
	}
}

func TestStopWhenComplete(t *testing.T) {
	g := mustParse(t, `root ::= [0-9]+ " "?`)
	tokens := [][]byte{[]byte("1"), []byte(" "), []byte("2 "), nil}
	v := NewVocab(tokens)
	m := NewMasker(g, v, []int{3}).StopWhenComplete()
	logits := make([]float32, 4)
	m.Process([]int{0}, logits)
	if math.IsInf(float64(logits[0]), -1) || !math.IsInf(float64(logits[1]), -1) || math.IsInf(float64(logits[3]), -1) {
		t.Fatalf("logits %v", logits)
	}
	if math.IsInf(float64(logits[2]), -1) {
		t.Fatal("a token extending the value must stay admitted")
	}
}

func TestFailedAdmitsOnlyStop(t *testing.T) {
	g := mustParse(t, `root ::= "a"`)
	v := NewVocab([][]byte{[]byte("a"), []byte("b"), nil})
	m := NewMasker(g, v, []int{2})
	logits := make([]float32, 3)
	m.Process([]int{1}, logits)
	if !m.Failed() || !math.IsInf(float64(logits[0]), -1) || math.IsInf(float64(logits[2]), -1) {
		t.Fatalf("logits %v", logits)
	}
}

func TestFlushKeepsState(t *testing.T) {
	g := mustParse(t, jsonGBNF)
	m := g.NewMatcher()
	if !m.Accept([]byte(`{"k":[`)) {
		t.Fatal()
	}
	// Force a flush and continue.
	for len(m.e.states) <= maxStates {
		m.e.states = append(m.e.states, &state{})
	}
	if !m.Accept([]byte(`1`)) || !m.Accept([]byte(`]}`)) || !m.CanEnd() {
		t.Fatal("state lost across flush")
	}
	if len(m.e.states) > 100 {
		t.Fatalf("flush did not shrink: %d", len(m.e.states))
	}
}

func TestDeepNesting(t *testing.T) {
	g := mustParse(t, jsonGBNF)
	doc := `{"a":` + strings.Repeat("[", 500) + strings.Repeat("]", 500) + `}`
	if !g.Match([]byte(doc)) {
		t.Fatal("deep nesting rejected")
	}
}

func TestRepeatBudget(t *testing.T) {
	if _, err := Parse(`root ::= "a"{1024}{1024}{1024}`); err == nil {
		t.Fatal("stacked repetitions must hit the element budget")
	}
	if _, err := Parse(`root ::= ("a"{1024}){1024}`); err != nil {
		t.Fatalf("a repeated group is one reference: %v", err)
	}
}

// TestMaskerFlushDropsMasks keeps the mask cache honest across a DFA flush:
// ids are renumbered, so a cached mask must not survive under a reused id,
// even when the current state keeps its id.
func TestMaskerFlushDropsMasks(t *testing.T) {
	g := mustParse(t, `root ::= ("a" "b" | "c" "d")*`)
	tokens := [][]byte{[]byte("a"), []byte("b"), []byte("c"), []byte("d"), nil}
	v := NewVocab(tokens)
	m := NewMasker(g, v, []int{4})
	m.Process(nil, make([]float32, 5))      // start: state 0
	m.Process([]int{0}, make([]float32, 5)) // after "a": state 1, mask {b}
	for len(m.e.states) <= maxStates {
		m.e.states = append(m.e.states, &state{})
	}
	m.Process([]int{0, 1}, make([]float32, 5)) // back at the start: flushed, still id 0
	logits := make([]float32, 5)
	m.Process([]int{0, 1, 2}, logits) // after "c": the new id 1
	if math.IsInf(float64(logits[3]), -1) || !math.IsInf(float64(logits[1]), -1) {
		t.Fatalf("after a flush the mask must follow the new state: %v", logits)
	}
}

// The Go masker compiles tool calls with gbnf.SpacedToolCalls: the spelling a
// model was trained on must match, while the name, keys and argument types
// stay as exact as in the compact grammar llama.cpp runs.
func TestSpacedToolCalls(t *testing.T) {
	tools := []gbnf.Tool{{Name: "get_weather", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}`)}}
	compile := func(f func(string, string, string, bool, bool, []gbnf.Tool) (string, error), array bool) *Grammar {
		prefix, suffix := "<tool_call>\n", "\n</tool_call>"
		if array {
			prefix, suffix = "[TOOL_CALLS]", ""
		}
		src, err := f(prefix, suffix, "arguments", array, false, tools)
		if err != nil {
			t.Fatal(err)
		}
		g, err := Parse(src)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	compact, spaced := compile(gbnf.ToolCalls, false), compile(gbnf.SpacedToolCalls, false)
	wrap := func(s string) []byte { return []byte("<tool_call>\n" + s + "\n</tool_call>") }
	for _, tc := range []struct {
		doc             string
		compact, spaced bool
	}{
		{`{"name":"get_weather","arguments":{"city":"Paris"}}`, true, true},
		{`{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}`, false, true},
		{"{\n  \"name\": \"get_weather\",\n  \"arguments\": {\"city\": \"Paris\"}\n}", false, true},
		{`{"name": "get_time", "arguments": {"city": "Paris"}}`, false, false},
		{`{"name": "get_weather", "arguments": {"city": 3}}`, false, false},
		{`{"name": "get_weather", "arguments": {"days": 3}}`, false, false},
		{`{"name" : "get_weather", "arguments": {"city": "Paris"}}`, false, false},
		{`{"name":  "get_weather", "arguments": {"city": "Paris"}}`, false, false},
	} {
		if got := compact.Match(wrap(tc.doc)); got != tc.compact {
			t.Errorf("compact %q = %v", tc.doc, got)
		}
		if got := spaced.Match(wrap(tc.doc)); got != tc.spaced {
			t.Errorf("spaced %q = %v", tc.doc, got)
		}
	}
	array := compile(gbnf.SpacedToolCalls, true)
	if !array.Match([]byte(`[TOOL_CALLS][ {"name": "get_weather", "arguments": {"city": "Paris"}} ]`)) {
		t.Error("spaced array call rejected")
	}
}
