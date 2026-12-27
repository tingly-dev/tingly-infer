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
		`{"a":"x<y","b":3}`:                 true,
		`{"a":"z&w","b":12,"c":[1.5,null]}`: true,
		`{"a":"x\u003cy","b":3}`:            false, // literals are written unescaped
		`{"b":3,"a":"x<y"}`:                 false, // canonical order only
		`{"a":"x<y","b":13}`:                false,
		`{"a":"x<y"}`:                       false,
		`{"a": "x<y","b":3}`:                false, // compact only
		`{"a":"x<y","b":3,"d":1}`:           false,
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
		``, `[]`, `{"type":"object","additionalProperties":true}`, `{"type":"string","minLength":1}`, `{"oneOf":[{"type":"string"}]}`,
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
