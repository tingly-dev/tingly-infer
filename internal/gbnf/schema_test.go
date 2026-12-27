package gbnf_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/gbnf"
	"github.com/tingly-dev/tingly-infer/internal/grammar"
)

func compileSchema(t *testing.T, schema string) *grammar.Grammar {
	t.Helper()
	src, err := gbnf.Schema(json.RawMessage(schema))
	if err != nil {
		t.Fatal(err)
	}
	g, err := grammar.Parse(src)
	if err != nil {
		t.Fatalf("%v\n%s", err, src)
	}
	return g
}

func TestSchemaLanguage(t *testing.T) {
	g := compileSchema(t, `{"type":"object","properties":{"b":{"type":"integer","minimum":1,"maximum":12},"a":{"type":"string","enum":["x<y","z&w"]},"c":{"type":"array","items":{"type":["number","null"]}}},"required":["a","b"],"additionalProperties":false}`)
	for doc, want := range map[string]bool{
		`{"b":3,"a":"x<y"}`:                   true,
		`{"b":12,"a":"z&w","c":[1.5,null]}`:   true,
		`{"b":3,"a":"x\u003cy"}`:              false, // literals are written unescaped
		`{"a":"x<y","b":3}`:                   false, // declared order only
		`{"b":13,"a":"x<y"}`:                  false,
		`{"a":"x<y"}`:                         false,
		"{\n  \"b\": 3,\n  \"a\": \"x<y\"\n}": true,  // formatting whitespace
		`{"b":  3,"a":"x<y"}`:                 false, // one byte before a value
		`{"b" :3,"a":"x<y"}`:                  false, // none before a colon
		`{"b":3,"a":"x<y","d":1}`:             false,
	} {
		if got := g.Match([]byte(doc)); got != want {
			t.Errorf("%s: got %v want %v", doc, got, want)
		}
	}
}

func TestSchemaTopLevelShapes(t *testing.T) {
	for schema, doc := range map[string]string{
		`{"type":"array","items":{"type":"boolean"}}`:                         `[true,false]`,
		`{"type":"string","pattern":"^[a-z]{2}$"}`:                            `"ab"`,
		`{"enum":[1,"two",null]}`:                                             `"two"`,
		`{"$defs":{"n":{"type":"integer"}},"$ref":"#/$defs/n"}`:               `42`,
		`{"anyOf":[{"type":"string"},{"type":"null"}]}`:                       `null`,
		`{"type":"object","properties":{"k":{"const":"v"}},"required":["k"]}`: `{"k":"v"}`,
	} {
		if !compileSchema(t, schema).Match([]byte(doc)) {
			t.Errorf("%s rejects %s", schema, doc)
		}
	}
}

func TestSchemaRejectsUnsupported(t *testing.T) {
	for _, schema := range []string{
		``, `[]`, `{"type":"object","additionalProperties":true}`, `{"type":"string","minLength":1}`, `{"oneOf":[{"type":"integer"},{"type":"number"}]}`,
	} {
		if _, err := gbnf.Schema(json.RawMessage(schema)); err == nil {
			t.Errorf("Schema(%s) succeeded", schema)
		}
	}
}

func TestJSONObject(t *testing.T) {
	g, err := grammar.Parse(gbnf.JSONObject())
	if err != nil {
		t.Fatal(err)
	}
	for doc, want := range map[string]bool{
		`{}`:                                  true,
		" \n{ \"a\" : [1, {\"b\": null}] }\n": true,
		`{"a":"日本"}`:                          true,
		`[1]`:                                 false,
		`"s"`:                                 false,
		`{"a":1,}`:                            false,
		"{" + strings.Repeat(" ", 64) + "}":   true,
		"{" + strings.Repeat(" ", 65) + "}":   false,
	} {
		if got := g.Match([]byte(doc)); got != want {
			t.Errorf("%q: got %v want %v", doc, got, want)
		}
	}
}

func TestCanonical(t *testing.T) {
	for in, want := range map[string]string{
		` { "b" : 1.50, "a" : [ "x<&>" , { "d":null, "c":true } ] } `: `{"a":["x<&>",{"c":true,"d":null}],"b":1.50}`,
		`"é\n"`:                   `"é\n"`,
		`12345678901234567890123`: `12345678901234567890123`,
		`"a\u2028b\u0001\/"`:      "\"a\u2028b\\u0001/\"",
	} {
		got, err := gbnf.Canonical([]byte(in))
		if err != nil || string(got) != want {
			t.Errorf("Canonical(%s) = %s, %v; want %s", in, got, err, want)
		}
	}
	for _, in := range []string{`{"a":1,"a":2}`, `{"a":1} x`, `{`, ``} {
		if _, err := gbnf.Canonical([]byte(in)); err == nil {
			t.Errorf("Canonical(%q) succeeded", in)
		}
	}
}

// TestWidenedSubset covers keywords GoInfer's compiler accepted and this
// package now compiles exactly.
func TestWidenedSubset(t *testing.T) {
	cases := []struct {
		schema string
		accept []string
		reject []string
	}{
		{`{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":3}`,
			[]string{`[1,2]`, `[1,2,3]`}, []string{`[]`, `[1]`, `[1,2,3,4]`}},
		{`{"type":"array","items":{"type":"integer"},"minItems":1}`,
			[]string{`[1]`, `[1,2,3,4,5]`}, []string{`[]`}},
		{`{"type":"array","items":{"type":"integer"},"maxItems":1}`,
			[]string{`[]`, `[7]`}, []string{`[1,2]`}},
		{`{"type":"array","items":{"type":"integer"},"maxItems":0}`,
			[]string{`[]`}, []string{`[1]`}},
		{`{"type":"integer","exclusiveMinimum":0,"exclusiveMaximum":10.5}`,
			[]string{`1`, `10`}, []string{`0`, `11`, `-1`}},
		{`{"type":"integer","minimum":3,"exclusiveMinimum":1}`,
			[]string{`3`}, []string{`2`}},
		{`{"$id":"x","properties":{"a":{"type":"string"}},"required":["a"]}`,
			[]string{`{"a":"s"}`}, []string{`{}`, `"s"`}},
		{`{"anyOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},{"type":"array","items":{"type":"string"}},{"type":"null"}]}`,
			[]string{`{"a":1}`, `["x"]`, `null`}, []string{`{"b":1}`, `[1]`}},
		// Pydantic Optional[Model].
		{`{"$defs":{"Home":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},"type":"object","properties":{"home":{"anyOf":[{"$ref":"#/$defs/Home"},{"type":"null"}]}},"required":["home"]}`,
			[]string{`{"home":null}`, `{"home":{"city":"x"}}`}, []string{`{"home":{}}`}},
		// Recursion through an array and through an optional member.
		{`{"$defs":{"C":{"type":"object","properties":{"text":{"type":"string"},"replies":{"type":"array","items":{"$ref":"#/$defs/C"}}},"required":["text","replies"]}},"$ref":"#/$defs/C"}`,
			[]string{`{"text":"a","replies":[]}`, `{"text":"a","replies":[{"text":"b","replies":[{"text":"c","replies":[]}]}]}`},
			[]string{`{"text":"a","replies":[{}]}`, `{"replies":[],"text":"a"}`}},
		{`{"$defs":{"N":{"type":"object","properties":{"v":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/N"},{"type":"null"}]}},"required":["v"]}},"$ref":"#/$defs/N"}`,
			[]string{`{"v":1}`, `{"v":1,"next":{"v":2,"next":null}}`}, []string{`{"v":1,"next":{}}`}},
		// Discriminated union (pydantic emits oneOf + discriminator).
		{`{"$defs":{"Cat":{"type":"object","properties":{"kind":{"const":"cat"},"lives":{"type":"integer"}},"required":["kind","lives"]},"Dog":{"type":"object","properties":{"kind":{"enum":["dog"]},"good":{"type":"boolean"}},"required":["kind"]}},"oneOf":[{"$ref":"#/$defs/Cat"},{"$ref":"#/$defs/Dog"}],"discriminator":{"propertyName":"kind"}}`,
			[]string{`{"kind":"cat","lives":9}`, `{"kind":"dog"}`, `{"kind":"dog","good":true}`}, []string{`{"kind":"cat"}`, `{"kind":"cow"}`}},
		{`{"type":"object","properties":{"a":{"type":"number","minimum":0},"b":{"type":"number","minimum":0}},"required":["a","b"]}`,
			[]string{`{"a":0,"b":1.5e3}`}, []string{`{"a":-1,"b":0}`}},
		{`{"enum":[{"b":1,"a":[true]},[1,"x"],"s"]}`,
			[]string{`{"a":[true],"b":1}`, `[1,"x"]`, `"s"`}, []string{`{"b":1,"a":[true]}`}},
		{`{"type":"string","enum":["a",1,null]}`,
			[]string{`"a"`}, []string{`1`, `null`}},
		{`{"oneOf":[{"type":"string"},{"type":"integer"},{"type":"null"}]}`,
			[]string{`"a"`, `1`, `null`}, []string{`1.5`}},
	}
	for _, tc := range cases {
		g := compileSchema(t, tc.schema)
		for _, doc := range tc.accept {
			if !g.Match([]byte(doc)) {
				t.Errorf("%s rejects %s", tc.schema, doc)
			}
		}
		for _, doc := range tc.reject {
			if g.Match([]byte(doc)) {
				t.Errorf("%s accepts %s", tc.schema, doc)
			}
		}
	}
}

func TestFormats(t *testing.T) {
	for format, docs := range map[string][2][]string{
		"date":      {{`"2024-02-29"`, `"1999-12-31"`}, {`"2024-13-01"`, `"2024-00-10"`, `"2024-01-32"`, `"24-01-01"`}},
		"time":      {{`"23:59:60Z"`, `"08:00:00.123+05:30"`, `"00:00:00z"`}, {`"24:00:00Z"`, `"12:00:00"`, `"12:60:00Z"`, `"12:00:00.Z"`}},
		"date-time": {{`"2024-01-01T12:00:00Z"`, `"2024-01-01t12:00:00-01:00"`}, {`"2024-01-01 12:00:00Z"`}},
		"uuid":      {{`"123e4567-e89b-12d3-a456-426614174000"`}, {`"123e4567e89b12d3a456426614174000"`, `"123e4567-e89b-12d3-a456-42661417400g"`}},
		"ipv4":      {{`"192.168.0.1"`, `"255.255.255.255"`, `"0.0.0.0"`}, {`"256.1.1.1"`, `"01.1.1.1"`, `"1.1.1"`}},
		"email":     {{`"a.b+c@example.co"`, `"x@a-b.io"`}, {`"a..b@x.io"`, `".a@x.io"`, `"a@x"`, `"a@-x.io"`, `"a@x-.io"`}},
		"hostname":  {{`"anything at all"`}, {}}, // unknown formats are annotations
	} {
		g := compileSchema(t, `{"type":"string","format":"`+format+`"}`)
		for _, doc := range docs[0] {
			if !g.Match([]byte(doc)) {
				t.Errorf("%s rejects %s", format, doc)
			}
		}
		for _, doc := range docs[1] {
			if g.Match([]byte(doc)) {
				t.Errorf("%s accepts %s", format, doc)
			}
		}
	}
	// Two properties sharing a format share its rule.
	if _, err := gbnf.Schema(json.RawMessage(`{"type":"object","properties":{"a":{"type":"string","format":"date"},"b":{"type":"string","format":"date"}},"required":["a","b"]}`)); err != nil {
		t.Fatal(err)
	}
	if _, err := gbnf.Schema(json.RawMessage(`{"type":"string","format":"date","pattern":"^.*$"}`)); err == nil {
		t.Fatal("format with pattern must be refused")
	}
}

// Schema keeps the declared member order; CanonicalSchema accepts exactly
// the Canonical form of the same values.
func TestDeclaredOrderAndCanonicalSchema(t *testing.T) {
	const schema = `{"type":"object","properties":{"reasoning":{"type":"string"},"answer":{"type":"integer"},"extra":{"type":"boolean"}},"required":["reasoning","answer"]}`
	g := compileSchema(t, schema)
	for doc, want := range map[string]bool{
		`{"reasoning":"r","answer":1}`:              true,
		`{"reasoning":"r","answer":1,"extra":true}`: true,
		`{"answer":1,"reasoning":"r"}`:              false,
	} {
		if g.Match([]byte(doc)) != want {
			t.Errorf("Schema %s: want %v", doc, want)
		}
	}
	src, err := gbnf.CanonicalSchema(json.RawMessage(schema))
	if err != nil {
		t.Fatal(err)
	}
	cg, err := grammar.Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	canon, err := gbnf.Canonical([]byte(`{ "reasoning": "r", "extra": true, "answer": 1 }`))
	if err != nil || !cg.Match(canon) || cg.Match([]byte(`{"reasoning":"r","answer":1}`)) {
		t.Fatalf("canonical %s: %v", canon, err)
	}
}
