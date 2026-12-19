package eval

import (
	"strings"
	"testing"
)

// validateJSON validates a raw JSON document against a compiled schema.
func validateJSON(t *testing.T, schema *jsonSchema, doc string) error {
	t.Helper()
	v, ok := decodeJSONValueStringStrict(doc)
	if !ok {
		t.Fatalf("decode %s", doc)
	}
	return schema.Validate(v)
}

func TestSchemaExactDecimalNumbers(t *testing.T) {
	cases := []struct {
		name   string
		schema string
		doc    string
		wantOK bool
		wantIn string
	}{
		// Adjacent values around 2^53 lose precision through float64.
		{"minimum boundary below", `{"type":"number","minimum":9007199254740993}`, `9007199254740992`, false, "expected >="},
		{"minimum boundary equal", `{"type":"number","minimum":9007199254740993}`, `9007199254740993`, true, ""},
		{"minimum boundary above", `{"type":"number","minimum":9007199254740993}`, `9007199254740994`, true, ""},
		{"maximum boundary equal", `{"type":"number","maximum":9007199254740993}`, `9007199254740993`, true, ""},
		{"maximum boundary above", `{"type":"number","maximum":9007199254740993}`, `9007199254740994`, false, "expected <="},
		{"maximum boundary below", `{"type":"number","maximum":9007199254740993}`, `9007199254740992`, true, ""},
		{"exclusiveMinimum equal", `{"type":"number","exclusiveMinimum":9007199254740993}`, `9007199254740993`, false, "expected >"},
		{"exclusiveMinimum above", `{"type":"number","exclusiveMinimum":9007199254740993}`, `9007199254740994`, true, ""},
		{"exclusiveMaximum equal", `{"type":"number","exclusiveMaximum":9007199254740993}`, `9007199254740993`, false, "expected <"},
		{"exclusiveMaximum below", `{"type":"number","exclusiveMaximum":9007199254740993}`, `9007199254740992`, true, ""},

		// Long decimal fractions beyond float64 precision.
		{"long decimal maximum above", `{"type":"number","maximum":1.0000000000000000001}`, `1.0000000000000000002`, false, "expected <="},
		{"long decimal maximum equal", `{"type":"number","maximum":1.0000000000000000001}`, `1.00000000000000000010`, true, ""},
		{"long decimal minimum below", `{"type":"number","minimum":1.0000000000000000002}`, `1.0000000000000000001`, false, "expected >="},
		{"long decimal negative bounds", `{"type":"number","minimum":-1.0000000000000000002}`, `-1.0000000000000000001`, true, ""},

		// Exact decimals shared between schema bounds and JSON values.
		{"decimal minimum equal", `{"type":"number","minimum":0.1}`, `0.1`, true, ""},
		{"decimal maximum equal", `{"type":"number","maximum":0.1}`, `0.1`, true, ""},
		{"decimal minimum below", `{"type":"number","minimum":0.1}`, `0.09999999999999999999`, false, "expected >="},
		{"decimal exclusiveMinimum equal", `{"type":"number","exclusiveMinimum":0.1}`, `0.1`, false, "expected >"},
		{"decimal exclusiveMinimum above", `{"type":"number","exclusiveMinimum":0.1}`, `0.1000000000000000001`, true, ""},

		// Literals outside float64 range must still compile and compare.
		{"huge minimum skip", `{"type":"number","minimum":1e400}`, `1e399`, false, "expected >="},
		{"huge minimum equal", `{"type":"number","minimum":1e400}`, `1e400`, true, ""},
		{"huge minimum above", `{"type":"number","minimum":1e400}`, `1e401`, true, ""},
		{"huge maximum above", `{"type":"number","maximum":1e400}`, `1e401`, false, "expected <="},
		{"huge maximum equal", `{"type":"number","maximum":1e400}`, `1e400`, true, ""},
		{"huge exclusiveMinimum equal", `{"type":"number","exclusiveMinimum":1e400}`, `1e400`, false, "expected >"},
		{"huge exclusiveMaximum equal", `{"type":"number","exclusiveMaximum":1e400}`, `1e400`, false, "expected <"},

		// enum, const and integer use the same exact numeric semantics.
		{"const 2^53+1 rejects 2^53", `{"const":9007199254740993}`, `9007199254740992`, false, "expected 9007199254740993"},
		{"const 2^53+1 accepts itself", `{"const":9007199254740993}`, `9007199254740993`, true, ""},
		{"enum long decimals", `{"enum":[0.10000000000000000001,0.2]}`, `0.10000000000000000002`, false, "is not one of"},
		{"enum long decimal equal", `{"enum":[0.10000000000000000001,0.2]}`, `0.100000000000000000010`, true, ""},
		{"huge exponent integer accepted", `{"type":"integer"}`, `1e999999999`, true, ""},
		{"huge negative exponent not integer", `{"type":"integer"}`, `1e-999999999`, false, "expected integer"},
		{"huge integer value below bound", `{"type":"number","minimum":1e1000000000}`, `1e999999999`, false, "expected >="},
		{"huge integer value equal bound", `{"type":"number","minimum":1e1000000000}`, `1e1000000000`, true, ""},
		{"huge exponent constant equal", `{"const":1e999999999}`, `1e999999999`, true, ""},
		{"huge exponent constant different", `{"const":1e999999999}`, `1e999999998`, false, "expected 1e999999999"},
		{"equivalent huge forms", `{"const":1e999999999}`, `10e999999998`, true, ""},
		{"exponent beyond int64 equal", `{"const":1e999999999999999999999999}`, `1e999999999999999999999999`, true, ""},
		{"exponent beyond int64 different", `{"const":1e999999999999999999999999}`, `1e999999999999999999999998`, false, "expected 1e999999999999999999999999"},
		{"huge exponent compare to float range", `{"type":"number","maximum":9007199254740992}`, `1e999999999`, false, "expected <="},
		{"tiny positive exponent below bound", `{"type":"number","minimum":0}`, `1e-999999999`, true, ""},
		{"negative huge exponent orders", `{"type":"number","maximum":-1e999999999}`, `-1e999999998`, false, "expected <="},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			schema, err := compileSchema([]byte(tc.schema), "test")
			if err != nil {
				t.Fatalf("compileSchema(%s): %v", tc.schema, err)
			}
			err = validateJSON(t, schema, tc.doc)
			if tc.wantOK {
				if err != nil {
					t.Fatalf("%s should pass: %v", tc.doc, err)
				}
				return
			}
			if err == nil {
				t.Fatalf("%s should fail", tc.doc)
			}
			if tc.wantIn != "" && !strings.Contains(err.Error(), tc.wantIn) {
				t.Fatalf("error %q does not contain %q", err, tc.wantIn)
			}
		})
	}
}

func TestSchemaUniqueItemsExactNumbers(t *testing.T) {
	schema, err := compileSchema([]byte(`{"type":"array","uniqueItems":true}`), "test")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		doc    string
		wantOK bool
	}{
		{`[9007199254740992, 9007199254740993]`, true},
		{`[0.10000000000000000001, 0.10000000000000000002]`, true},
		{`[1e999999999, 1e999999999]`, false},
		{`[1e999999999, 1e1000000000]`, true},
		{`[1e999999999, 10e999999998]`, false},
		{`[1e999999999999999999999999, 1e999999999999999999999999]`, false},
	}
	for _, tc := range cases {
		got := validateJSON(t, schema, tc.doc)
		if (got == nil) != tc.wantOK {
			t.Errorf("%s: err = %v, want ok=%v", tc.doc, got, tc.wantOK)
		}
	}
}

func TestSchemaIntDiagnostics(t *testing.T) {
	for _, tc := range []struct {
		schema string
		want   string
	}{
		{`{"type":"array","minItems":1e999}`, "out of range"},
		{`{"type":"array","maxItems":9007199254740993}`, "out of range"},
		{`{"type":"array","uniqueItems":true,"minItems":1e-999}`, "non-negative integer"},
		{`{"type":"array","maxItems":-1}`, "non-negative integer"},
		{`{"type":"array","minItems":1.5}`, "non-negative integer"},
	} {
		_, err := compileSchema([]byte(tc.schema), "test")
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("compileSchema(%s) err = %v, want containing %q", tc.schema, err, tc.want)
		}
	}
	if _, err := compileSchema([]byte(`{"type":"array","minItems":1e2,"maxItems":200}`), "test"); err != nil {
		t.Fatalf("exact integer exponent bound rejected: %v", err)
	}
}

func TestNumericTextStandaloneExtraction(t *testing.T) {
	cases := []struct {
		name   string
		target string
		text   string
		want   bool
		wantIn string
	}{
		{"plain", `42`, "42", true, ""},
		{"sentence trailing dot", `42`, "The answer is 42.", true, ""},
		{"negative decimal", `-3.5`, "-3.5", true, ""},
		{"identifier model name skipped", `42`, "Using Qwen2.5, the answer is 42.", true, ""},
		{"identifier model name only", `42`, "Using Qwen2.5 only.", false, "no number found"},
		{"hyphenated model name skipped", `7`, "GPT-4 is the model; result is 7.", true, ""},
		{"hyphenated model name not negative", `-4`, "GPT-4", false, "no number found"},
		{"dotted version skipped", `2`, "Version 1.2.3 is out.", false, "no number found"},
		{"reasoning before answer", `42`, "First 17 and 25, then final answer: 42.", true, ""},
		{"reasoning before answer cue", `42`, "I considered 17 and 25. Final answer: 42.", true, ""},
		{"reasoning with equals", `42`, "Let me compute: 17 + 25 = 42.", true, ""},
		{"reasoning with chinese cue", `42`, "我先算了 17 和 25，结果是 42。", true, ""},
		{"trailing parenthetical after answer", `42`, "The answer is 42 (17 * 2 + 8).", true, ""},
		{"trailing parenthetical with equals", `42`, "The answer is 42 (17 * 2 + 8 = 42).", true, ""},
		{"trailing unrelated equation after answer", `42`, "The answer is 42. Note that 1 + 1 = 2.", true, ""},
		{"trailing unit conversion", `42`, "42 meters (about 137.8 feet).", true, ""},
		{"trailing cue without number", `42`, "先算 17 和 25，答案是 42，结果正确。", true, ""},
		{"trailing cue word after answer", `42`, "We add 2 and 40 to get 42. Answer: 42; results verified.", true, ""},
		{"equation answer on the left", `42`, "42 = 6 * 7", true, ""},
		{"equation answer on the right", `42`, "Let me compute: 17 + 25 = 42.", true, ""},
		{"equals word with answer on the left", `42`, "42 equals 6 * 7", true, ""},
		{"equals word with answer on the right", `42`, "17 + 25 equals 42", true, ""},
		{"answer cue before equals explanation", `42`, "The answer is 42, which equals 6 * 7.", true, ""},
		{"millisecond unit suffix", `42`, "42ms", true, ""},
		{"second unit suffix decimal", `3.5`, "3.5s", true, ""},
		{"unit suffix in sentence", `42`, "The answer is 42ms.", true, ""},
		{"subtotal does not trigger total cue", `42`, "The answer is 42. Subtotal: 7.", true, ""},
		{"underscore label answer cue", `42`, "We add 17 and 25. final_answer: 42", true, ""},
		{"underscore label result cue", `42`, "Reasoning 17 and 25. final_result: 42", true, ""},
		{"word cue before later equation", `7`, "The result of 3 + 4 equals 7.", true, ""},
		{"chinese word cue before later equation", `7`, "结果显示 3 + 4 等于 7。", true, ""},
		{"chinese sentence after equation", `2`, "1 + 1 = 2。后面还有 3 和 4 个步骤", true, ""},
		{"comma clause after equation", `2`, "1 + 1 = 2, then 3 and 4 more steps", true, ""},
		{"hex literal skipped", `42`, "0x2A is 42", true, ""},
		{"hex literal is not zero", `0`, "0x2A is 42", false, "got 42"},
		{"binary literal only", `42`, "0b101", false, "no number found"},
		{"incomplete exponent skipped", `42`, "1e then 42", true, ""},
		{"ordinal skipped", `42`, "2nd try: 42", true, ""},
		{"greater-or-equal is not equation", `42`, "42 >= 40", true, ""},
		{"not-equal is not equation", `42`, "42 != 41", true, ""},
		{"answer beats trailing total cue", `42`, "The answer is 42. Total time: 3 seconds.", true, ""},
		{"answer beats later total same sentence", `42`, "The answer is 42, total count: 3", true, ""},
		{"underscore answer value label", `42`, "Reasoning 7. answer_value: 42", true, ""},
		{"underscore total count label", `7`, "Reasoning 5. total_count: 7", true, ""},
		{"trailing equation parenthetical", `42`, "The answer is 42 (check: 10 - 8 = 2).", true, ""},
		{"trailing equation comma clause", `42`, "The answer is 42, check 10 - 8 = 2.", true, ""},
		{"trailing equation comma aside", `42`, "We add 2 and 40 to get 42, and note 1 + 1 = 2.", true, ""},
		{"negative hex literal skipped", `42`, "-0x2A is 42", true, ""},
		{"negative binary only", `42`, "-0b101", false, "no number found"},
		{"electronvolt unit suffix", `5`, "5eV", true, ""},
		{"incomplete exponent only", `1`, "1e", false, "no number found"},
		{"chinese adjacency", `19`, "答案是19。", true, ""},
		{"overflow literal range error", `42`, "value 1e400", false, "out of range"},
		{"overflow literal keeps finite note", `42`, "value 1e999", false, "no finite number"},
		{"huge exponent literal", `42`, "value 1e999999999", false, "out of range"},
		{"later sentence does not satisfy result cue", `2`, "Result is unknown. 10 - 8 = 2", true, ""},
		{"later sentence does not satisfy answer cue", `2`, "The answer is unknown. 10 - 8 = 2", true, ""},
		{"later sentence does not satisfy total cue", `5`, "Total: unknown. Step 1 + 4 = 5", true, ""},
		{"chinese explanatory equation aside", `42`, "总计 42（检查：10 - 8 = 2）", true, ""},
		{"answer newline label value", `42`, "Compute 20 + 22.\nAnswer:\n42", true, ""},
		{"result newline label value", `7`, "Step 1: 5\nResult:\n7", true, ""},
		{"answer approx abbreviation", `42`, "Calculate 23 * 2. Answer: approx. 42", true, ""},
		{"answer leading dot decimal", `0.5`, "Compute 10 / 20. The answer is .5", true, ""},
		{"result newline sentence boundary", `2`, "Result is unknown\n10 - 8 = 2", true, ""},
		{"answer newline prose value", `42`, "Compute 20 + 22.\nAnswer:\nThe value is 42", true, ""},
		{"answer newline approx prose value", `42`, "Compute 20 + 22.\nAnswer:\napproximately 42", true, ""},
		{"cjk parenthetical equation", `2`, "（检查 10 - 8 = 2）", true, ""},
		{"ellipsis before number", `42`, "The answer is...42", true, ""},
		{"sentence period after abbreviation before number", `42`, "Answer: no.42", true, ""},
		{"ellipsis after reasoning cue", `42`, "Step 1. Result.42", true, ""},
		{"no dot is a sentence boundary", `2`, "The answer is no. 10 - 8 = 2", true, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			chk := parseCheck(t, "      - {type: numeric, name: c, target: "+tc.target+", tolerance: 0}")
			res := Evaluate(chk, []Sample{textSample(tc.text)})
			if res.Passed != tc.want {
				t.Fatalf("passed = %v, want %v (detail %q)", res.Passed, tc.want, res.Detail)
			}
			if tc.wantIn != "" && !strings.Contains(res.Detail, tc.wantIn) {
				t.Fatalf("detail %q does not contain %q", res.Detail, tc.wantIn)
			}
		})
	}
}
