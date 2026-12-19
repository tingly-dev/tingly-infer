package eval

import (
	"strings"
	"testing"
)

func TestExtractJSONSkipsStrayUnterminatedContainers(t *testing.T) {
	cases := []struct {
		name  string
		text  string
		shape jsonShape
	}{
		{
			name:  "stray brace before object",
			text:  `Use { as the opening brace. Final: {"answer": 42}`,
			shape: shapeObject,
		},
		{
			name:  "stray bracket before object",
			text:  `Use [ as the opening bracket. Final: {"answer": 42}`,
			shape: shapeObject,
		},
		{
			name:  "quoted stray brace before object",
			text:  `Use the "{" character. Final: {"answer": 42}`,
			shape: shapeObject,
		},
		{
			name:  "quoted stray brace in prose before object",
			text:  `Wrap it like "{" then output {"answer": 42}`,
			shape: shapeObject,
		},
		{
			name:  "quoted stray bracket before object",
			text:  `Use "[" as bracket. Final: {"answer": 42}`,
			shape: shapeObject,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			v, ok := extractJSONShape(tc.text, tc.shape)
			if !ok {
				t.Fatalf("extractJSONShape(%q) failed to find the later JSON value", tc.text)
			}
			if tc.shape == shapeObject {
				obj, ok := v.(map[string]any)
				if !ok || obj["answer"] == nil {
					t.Fatalf("extracted %#v, want object with answer", v)
				}
			} else {
				if _, ok := v.([]any); !ok {
					t.Fatalf("extracted %#v, want array", v)
				}
			}
		})
	}

	// An actually truncated container must still not expose values nested in it.
	if _, ok := extractJSONShape(`[{"answer": 42}`, shapeObject); ok {
		t.Fatal("a truncated array must not yield its nested object")
	}
	if _, ok := extractJSONShape(`{"answer": 42`, shapeObject); ok {
		t.Fatal("a truncated object must not be extracted")
	}
	if _, ok := extractJSONShape(`{"wrapper": {"answer": 42} oops`, shapeObject); ok {
		t.Fatal("a malformed object must not yield its nested object")
	}
	if _, ok := extractJSONShape(`[1, 2 {"answer": 42}`, shapeObject); ok {
		t.Fatal("a malformed array must not yield its nested object")
	}
	if _, ok := extractJSONShape(`{ broken: {"answer": 42}`, shapeObject); ok {
		t.Fatal("a malformed object key must not yield its nested object")
	}
	for _, malformed := range []string{
		`{1: {"answer": 42}}`,
		`{user id: {"answer": 42}}`,
		`{ {"answer": 42}}`,
		`{1: {"answer": 42}`,
		`{1.5: {"answer": 42}}`,
		`{字段：{"answer": 42}}`,
		`{foo"bar": {"answer": 42}}`,
		`{foo"bar: {"answer": 42}}`,
	} {
		if _, ok := extractJSONShape(malformed, shapeObject); ok {
			t.Fatalf("a malformed object key in %q must not yield its nested object", malformed)
		}
	}
	if _, ok := extractJSONShape(`[1, x {"answer": 42}`, shapeObject); ok {
		t.Fatal("a malformed array element must not yield its nested object")
	}
	if _, ok := extractJSONShape(`Earlier {"answer": and final {"answer": 42}`, shapeObject); ok {
		t.Fatal("a malformed earlier object must not yield a later object")
	}
	if _, ok := extractJSONShape(`Earlier [1, 2 and final [3, 4]`, shapeArray); ok {
		t.Fatal("a malformed earlier array must not yield a later array")
	}
	for _, text := range []string{
		`Use {short form: then {"answer": 42}`,
		`Use {note about x: ... Final: {"answer": 42}`,
		`Use {short form: 1 item, then {"answer": 42}}`,
	} {
		v, ok := extractJSONShape(text, shapeObject)
		if !ok {
			t.Fatalf("stray prose brace %q blocked later JSON object", text)
		}
		if obj, ok := v.(map[string]any); !ok || obj["answer"] == nil {
			t.Fatalf("extractJSONShape(%q) = %#v, want object with answer", text, v)
		}
	}
	for _, text := range []string{
		"```text\nExample {broken: x\n```\nFinal: {\"answer\": 42}",
		"```json\n{\"a\": 1\n```\n{\"answer\": 42}",
	} {
		v, ok := extractJSONShape(text, shapeObject)
		if !ok {
			t.Fatalf("malformed fence %q blocked later JSON object", text)
		}
		if obj, ok := v.(map[string]any); !ok || obj["answer"] == nil {
			t.Fatalf("extractJSONShape(%q) = %#v, want object with answer", text, v)
		}
	}
}

func TestJSONSchemaObjectAfterStrayBrace(t *testing.T) {
	chk := parseCheck(t, `      - {type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`)
	res := Evaluate(chk, []Sample{textSample(`Use { as the opening brace. Final: {"answer": 42}`)})
	if !res.Passed {
		t.Fatalf("valid final object after stray brace failed: %+v", res)
	}
}

func TestFieldNumericFirstSegmentAcceptsObjectKeys(t *testing.T) {
	cases := []struct {
		name  string
		check string
		text  string
		want  bool
	}{
		{
			name:  "exact numeric object key",
			check: `{type: exact, name: c, value: Alice, field: 0}`,
			text:  `{"0": "Alice"}`,
			want:  true,
		},
		{
			name:  "exact numeric object key in prose",
			check: `{type: exact, name: c, value: Alice, field: 0}`,
			text:  `Result: {"0": "Alice"}`,
			want:  true,
		},
		{
			name:  "regex numeric object key",
			check: `{type: regex, name: c, pattern: "^A", field: 0}`,
			text:  `{"0": "Alice"}`,
			want:  true,
		},
		{
			name:  "numeric numeric object key",
			check: `{type: numeric, name: c, field: 0, target: 42, tolerance: 0}`,
			text:  `{"0": 42}`,
			want:  true,
		},
		{
			name:  "nested numeric object key",
			check: `{type: exact, name: c, value: Alice, field: 0.name}`,
			text:  `{"0": {"name": "Alice"}}`,
			want:  true,
		},
		{
			name:  "numeric object key value path",
			check: `{type: numeric, name: c, field: 0.value, target: 42, tolerance: 0}`,
			text:  `{"0": {"value": 42}}`,
			want:  true,
		},
		{
			name:  "array index still works",
			check: `{type: numeric, name: c, field: 0, target: 42, tolerance: 0}`,
			text:  `[42]`,
			want:  true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			chk := parseCheck(t, "      - "+tc.check)
			res := Evaluate(chk, []Sample{textSample(tc.text)})
			if res.Passed != tc.want {
				t.Fatalf("passed = %v, want %v (detail %q)", res.Passed, tc.want, res.Detail)
			}
		})
	}

	// A missing numeric object key should still report a clear field error
	// rather than a shape error.
	chk := parseCheck(t, `      - {type: exact, name: c, value: Alice, field: 0}`)
	res := Evaluate(chk, []Sample{textSample(`{"1": "Alice"}`)})
	if res.Passed || !strings.Contains(res.Detail, `field "0" not found`) {
		t.Fatalf("missing numeric key: %+v", res)
	}
}

func TestJSONFieldNumericSegmentTriesLaterContainers(t *testing.T) {
	cases := []struct {
		name  string
		check string
		text  string
	}{
		{
			name:  "object without key then array index",
			check: `{type: numeric, name: c, field: 0, target: 42, tolerance: 0}`,
			text:  `Result: {"a": 1} then [42]`,
		},
		{
			name:  "object without key then object with key",
			check: `{type: exact, name: c, value: Alice, field: 0}`,
			text:  `Result: {"a": 1} then {"0": "Alice"}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			chk := parseCheck(t, "      - "+tc.check)
			res := Evaluate(chk, []Sample{textSample(tc.text)})
			if !res.Passed {
				t.Fatalf("numeric field did not continue to later container: %+v", res)
			}
		})
	}

	// Non-numeric field paths still stop at the first matching container.
	chk := parseCheck(t, `      - {type: exact, name: c, value: ok, field: status}`)
	res := Evaluate(chk, []Sample{textSample(`{"error": "timeout"} The expected format is {"status": "ok"}`)})
	if res.Passed || !strings.Contains(res.Detail, `field "status" not found`) {
		t.Fatalf("non-numeric field should not scan later containers: %+v", res)
	}
}
