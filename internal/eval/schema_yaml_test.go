package eval

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func TestParseYAMLSchemaPreservesExactDecimalBounds(t *testing.T) {
	src := suiteYAML(`
  - id: exact
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - type: json_schema
        name: exact min
        schema:
          type: number
          minimum: 0.10000000000000000001
      - type: json_schema
        name: exact max
        schema:
          type: number
          maximum: 0.10000000000000000001
      - type: json_schema
        name: quoted numeric string
        schema:
          enum: ["1e400"]
`)
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	checks := suite.Cases[0].Checks
	if len(checks) != 3 {
		t.Fatalf("checks = %d, want 3", len(checks))
	}

	below := textSample("0.100000000000000000005")
	equal := textSample("0.10000000000000000001")
	if res := Evaluate(&checks[0], []Sample{below}); res.Passed {
		t.Fatalf("value below exact YAML minimum passed: %+v", res)
	}
	if res := Evaluate(&checks[0], []Sample{equal}); !res.Passed {
		t.Fatalf("value equal to exact YAML minimum failed: %+v", res)
	}
	if res := Evaluate(&checks[1], []Sample{textSample("0.10000000000000000002")}); res.Passed {
		t.Fatalf("value above exact YAML maximum passed: %+v", res)
	}
	if res := Evaluate(&checks[1], []Sample{equal}); !res.Passed {
		t.Fatalf("value equal to exact YAML maximum failed: %+v", res)
	}

	if res := Evaluate(&checks[2], []Sample{textSample(`"1e400"`)}); !res.Passed {
		t.Fatalf("quoted string schema enum failed: %+v", res)
	}
	if res := Evaluate(&checks[2], []Sample{textSample(`1e400`)}); res.Passed {
		t.Fatalf("number unexpectedly matched string enum: %+v", res)
	}
}

func TestParseYAMLSchemaHugeExponentBounds(t *testing.T) {
	src := suiteYAML(`
  - id: huge
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - type: json_schema
        name: huge min
        schema:
          type: number
          minimum: 1e400
      - type: json_schema
        name: huge max
        schema:
          type: number
          maximum: 1e999999999
      - type: json_schema
        name: huge int
        schema:
          type: integer
`)
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse huge schema bounds: %v", err)
	}
	checks := suite.Cases[0].Checks
	if res := Evaluate(&checks[0], []Sample{textSample("1e400")}); !res.Passed {
		t.Fatalf("1e400 below/at YAML minimum: %+v", res)
	}
	if res := Evaluate(&checks[0], []Sample{textSample("1e399")}); res.Passed {
		t.Fatalf("1e399 passed YAML minimum 1e400: %+v", res)
	}
	if res := Evaluate(&checks[1], []Sample{textSample("1e999999999")}); !res.Passed {
		t.Fatalf("1e999999999 above/at YAML maximum: %+v", res)
	}
	if res := Evaluate(&checks[1], []Sample{textSample("1e1000000000")}); res.Passed {
		t.Fatalf("1e1000000000 passed YAML maximum 1e999999999: %+v", res)
	}
	if res := Evaluate(&checks[2], []Sample{textSample("1e999999999")}); !res.Passed {
		t.Fatalf("huge integer rejected: %+v", res)
	}
}

func TestYAMLSchemaMergeKeys(t *testing.T) {
	src := suiteYAML(`
  - id: merge
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - type: json_schema
        name: base
        schema: &base
          type: object
          properties:
            a: {type: integer}
          required: [a]
      - type: json_schema
        name: merged
        schema:
          <<: *base
      - type: json_schema
        name: merged override
        schema:
          <<: *base
          properties:
            b: {type: string}
          required: [b]
`)
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse merged schema: %v", err)
	}
	checks := suite.Cases[0].Checks
	if res := Evaluate(&checks[1], []Sample{textSample(`{"a": 1}`)}); !res.Passed {
		t.Fatalf("merged schema failed its inherited requirement: %+v", res)
	}
	if res := Evaluate(&checks[2], []Sample{textSample(`{"b": "ok"}`)}); !res.Passed {
		t.Fatalf("override schema failed: %+v", res)
	}
	if res := Evaluate(&checks[2], []Sample{textSample(`{"a": 1}`)}); res.Passed {
		t.Fatalf("override schema should require b, not merged required a: %+v", res)
	}
}

func TestYAMLSchemaDuplicateKeysRejected(t *testing.T) {
	src := suiteYAML(`
  - id: dup
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - type: json_schema
        name: c
        schema: {type: number, minimum: 1, minimum: 100}
`)
	if _, err := Parse([]byte(src)); err == nil || !strings.Contains(err.Error(), "already defined") {
		t.Fatalf("duplicate schema key err = %v, want already defined", err)
	}
}

func TestYAMLNumericLeadingZeroForms(t *testing.T) {
	src := suiteYAML(`
  - id: zeros
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: json_schema, name: octal int, schema: {type: number, minimum: 010}}
      - {type: json_schema, name: leading zero float, schema: {type: number, minimum: 01.5}}
      - {type: json_schema, name: double zero float, schema: {type: number, minimum: 00.5}}
      - {type: json_schema, name: leading zero exp, schema: {type: number, minimum: 010e1}}
      - {type: json_schema, name: invalid octal float, schema: {type: number, minimum: 08}}
`)
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse leading-zero schemas: %v", err)
	}
	checks := suite.Cases[0].Checks
	cases := []struct {
		idx  int
		pass string
		fail string
	}{
		{0, "8", "7"},
		{1, "1.5", "1.4"},
		{2, "0.5", "0.4"},
		{3, "100", "99"},
		{4, "8", "7"},
	}
	for _, tc := range cases {
		if res := Evaluate(&checks[tc.idx], []Sample{textSample(tc.pass)}); !res.Passed {
			t.Fatalf("check %d rejected %s: %+v", tc.idx, tc.pass, res)
		}
		if res := Evaluate(&checks[tc.idx], []Sample{textSample(tc.fail)}); res.Passed {
			t.Fatalf("check %d accepted %s: %+v", tc.idx, tc.fail, res)
		}
	}
}

func TestYAMLSchemaPlainNumericForms(t *testing.T) {
	src := suiteYAML(`
  - id: plain
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: json_schema, name: plus huge, schema: {type: number, minimum: +1e400}}
      - {type: json_schema, name: leading dot huge, schema: {type: number, minimum: .5e400}}
      - {type: json_schema, name: trailing dot huge, schema: {type: number, minimum: 5.e400}}
`)
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse plain numeric schemas: %v", err)
	}
	checks := suite.Cases[0].Checks
	cases := []struct {
		idx  int
		pass string
		fail string
	}{
		{0, "1e400", "1e399"},
		{1, "5e399", "4e399"},
		{2, "5e400", "4e400"},
	}
	for _, tc := range cases {
		if res := Evaluate(&checks[tc.idx], []Sample{textSample(tc.pass)}); !res.Passed {
			t.Fatalf("check %d rejected %s: %+v", tc.idx, tc.pass, res)
		}
		if res := Evaluate(&checks[tc.idx], []Sample{textSample(tc.fail)}); res.Passed {
			t.Fatalf("check %d accepted %s: %+v", tc.idx, tc.fail, res)
		}
	}
}

func TestYAMLSchemaAliasExpansionBudget(t *testing.T) {
	var b strings.Builder
	b.WriteString(suiteYAML(`
  - id: bomb
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - type: json_schema
        name: c
        schema:
          enum:
            - &a0 [1]
`))
	for i := 1; i <= 16; i++ {
		fmt.Fprintf(&b, "            - &a%d [*a%d, *a%d]\n", i, i-1, i-1)
	}
	b.WriteString("            - *a16\n")
	if _, err := Parse([]byte(b.String())); err == nil || !strings.Contains(err.Error(), "too large") {
		t.Fatalf("alias bomb err = %v, want expansion too large", err)
	}
}

// TestYAMLSchemaAliasByteBudget keeps repeated scalar aliases from expanding
// one small suite into gigabytes of JSON within the node budget.
func TestYAMLSchemaAliasByteBudget(t *testing.T) {
	big := strings.Repeat("x", 1<<10)
	var b strings.Builder
	b.WriteString(suiteYAML(`
  - id: bomb
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - type: json_schema
        name: c
        schema:
          const: &big "` + big + `"
          enum:
`))
	for i := 0; i < 10000; i++ {
		b.WriteString("            - *big\n")
	}
	_, err := Parse([]byte(b.String()))
	if err == nil || !strings.Contains(err.Error(), "size limit") {
		t.Fatalf("alias byte bomb err = %v, want size limit", err)
	}
}

func TestYAMLSchemaPlainStringNumericLookalikes(t *testing.T) {
	src := suiteYAML(`
  - id: lookalikes
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: json_schema, name: underscore prefix, schema: {const: _1}}
      - {type: json_schema, name: double sign, schema: {const: +-1}}
`)
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse lookalike schemas: %v", err)
	}
	checks := suite.Cases[0].Checks
	for i, tc := range []struct {
		str string
		num string
	}{
		{`"_1"`, `1`},
		{`"+-1"`, `-1`},
	} {
		if res := Evaluate(&checks[i], []Sample{textSample(tc.str)}); !res.Passed {
			t.Fatalf("check %d rejected string %s: %+v", i, tc.str, res)
		}
		if res := Evaluate(&checks[i], []Sample{textSample(tc.num)}); res.Passed {
			t.Fatalf("check %d accepted numeric %s as string: %+v", i, tc.num, res)
		}
	}
}

func TestYAMLSchemaBigRadixInteger(t *testing.T) {
	src := suiteYAML(`
  - id: radix
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: json_schema, name: big hex, schema: {type: number, minimum: 0x10000000000000000}}
`)
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse big radix schema: %v", err)
	}
	chk := &suite.Cases[0].Checks[0]
	if res := Evaluate(chk, []Sample{textSample("18446744073709551616")}); !res.Passed {
		t.Fatalf("huge hex minimum rejected equal value: %+v", res)
	}
	if res := Evaluate(chk, []Sample{textSample("18446744073709551615")}); res.Passed {
		t.Fatalf("huge hex minimum accepted smaller value: %+v", res)
	}
}

func TestToolParameterSchemaPreservesExactYAMLNumbers(t *testing.T) {
	src := suiteYAML(`
  - id: tool
    tags: [t]
    messages: [{role: user, content: hi}]
    options:
      tools:
        - type: function
          function:
            name: get_value
            parameters:
              type: object
              properties:
                x:
                  type: number
                  minimum: 0.10000000000000000001
                  maximum: 1e400
    checks: [{type: contains, name: ok, value: hi}]
`)
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse tool parameter schema: %v", err)
	}
	raw, err := suite.Cases[0].Options.Tools[0].Function.ParameterSchema()
	if err != nil {
		t.Fatal(err)
	}
	decoded, ok := decodeJSONValueStringStrict(string(raw))
	if !ok {
		t.Fatalf("tool parameter schema is not valid JSON: %s", raw)
	}
	obj, _ := decoded.(map[string]any)
	props, _ := obj["properties"].(map[string]any)
	x, _ := props["x"].(map[string]any)
	if num, ok := x["minimum"].(json.Number); !ok || num.String() != "0.10000000000000000001" {
		t.Fatalf("tool parameters minimum = %v, want exact literal", x["minimum"])
	}
	if num, ok := x["maximum"].(json.Number); !ok || num.String() != "1e400" {
		t.Fatalf("tool parameters maximum = %v, want 1e400", x["maximum"])
	}
	opt, err := suite.Cases[0].ContractsOptions()
	if err != nil {
		t.Fatal(err)
	}
	if len(opt.Tools) != 1 || !strings.Contains(string(opt.Tools[0].Function.Parameters), "0.10000000000000000001") {
		t.Fatalf("contracts tool parameters lost exact literal: %s", opt.Tools[0].Function.Parameters)
	}
}

func TestYAMLSchemaNullAndBooleanForms(t *testing.T) {
	nullCheck := suiteYAML(`
  - id: null-schema
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: json_schema, name: c, schema: null}
`)
	if _, err := Parse([]byte(nullCheck)); err == nil || !strings.Contains(err.Error(), "requires schema") {
		t.Fatalf("schema: null err = %v, want requires schema", err)
	}
	nullFormat := suiteYAML(`
  - id: null-rf
    tags: [t]
    messages: [{role: user, content: hi}]
    options:
      response_format:
        type: json_schema
        schema: null
    checks: [{type: contains, name: ok, value: hi}]
`)
	if _, err := Parse([]byte(nullFormat)); err == nil || !strings.Contains(err.Error(), "requires schema") {
		t.Fatalf("response_format schema: null err = %v, want requires schema", err)
	}

	boolSchema := suiteYAML(`
  - id: bool-schema
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: json_schema, name: c, schema: true}
`)
	suite, err := Parse([]byte(boolSchema))
	if err != nil {
		t.Fatalf("Parse boolean schema: %v", err)
	}
	if res := Evaluate(&suite.Cases[0].Checks[0], []Sample{textSample("42")}); !res.Passed {
		t.Fatalf("boolean true schema rejected 42: %+v", res)
	}
}

func TestResponseFormatSchemaPreservesExactYAMLNumbers(t *testing.T) {
	src := suiteYAML(`
  - id: rf
    tags: [t]
    messages: [{role: user, content: hi}]
    options:
      response_format:
        type: json_schema
        schema:
          type: object
          properties:
            x:
              type: number
              minimum: 0.10000000000000000001
              maximum: 1e400
    checks: [{type: contains, name: ok, value: hi}]
`)
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse response_format schema: %v", err)
	}
	rf := suite.Cases[0].Options.ResponseFormat
	if rf == nil || rf.CompiledSchema() == nil {
		t.Fatalf("response_format schema not compiled: %+v", rf)
	}
	schema := rf.CompiledSchema()
	below, ok := decodeJSONValueStringStrict(`{"x": 0.100000000000000000005}`)
	if !ok {
		t.Fatal("decode below sample")
	}
	if err := schema.Validate(below); err == nil {
		t.Fatal("response_format schema accepted value below exact YAML minimum")
	}
	okValue, ok := decodeJSONValueStringStrict(`{"x": 0.10000000000000000001}`)
	if !ok {
		t.Fatal("decode ok sample")
	}
	if err := schema.Validate(okValue); err != nil {
		t.Fatalf("response_format schema rejected exact minimum: %v", err)
	}
	huge, ok := decodeJSONValueStringStrict(`{"x": 1e400}`)
	if !ok {
		t.Fatal("decode huge sample")
	}
	if err := schema.Validate(huge); err != nil {
		t.Fatalf("response_format schema rejected 1e400 at maximum: %v", err)
	}

	opt, err := suite.Cases[0].ContractsOptions()
	if err != nil {
		t.Fatal(err)
	}
	if opt.ResponseFormat == nil || opt.ResponseFormat.Schema == nil {
		t.Fatalf("contracts response_format missing: %+v", opt.ResponseFormat)
	}
	var raw map[string]any
	dec := json.NewDecoder(strings.NewReader(string(opt.ResponseFormat.Schema)))
	dec.UseNumber()
	if err := dec.Decode(&raw); err != nil {
		t.Fatalf("response_format schema is not valid JSON: %v", err)
	}
	props, _ := raw["properties"].(map[string]any)
	x, _ := props["x"].(map[string]any)
	if num, ok := x["minimum"].(json.Number); !ok || num.String() != "0.10000000000000000001" {
		t.Fatalf("raw response_format minimum = %v, want exact YAML literal", x["minimum"])
	}
	if num, ok := x["maximum"].(json.Number); !ok || num.String() != "1e400" {
		t.Fatalf("raw response_format maximum = %v, want 1e400", x["maximum"])
	}
}
