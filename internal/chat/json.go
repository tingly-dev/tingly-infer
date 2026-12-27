package chat

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// jkind is a jv's JSON kind.
type jkind uint8

const (
	jNull jkind = iota
	jBool
	jNum
	jStr
	jArr
	jObj
)

// jv is a JSON value that keeps object key order and number literals, which
// Jinja's tojson and Python's json.dumps reproduce and encoding/json loses.
type jv struct {
	kind jkind
	b    bool
	s    string // string value or number literal
	arr  []jv
	keys []string
	vals map[string]jv
}

func parseJV(raw []byte) (jv, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	v, err := readJV(dec)
	if err != nil {
		return jv{}, err
	}
	if dec.More() {
		return jv{}, errors.New("trailing data after JSON value")
	}
	return v, nil
}

func readJV(dec *json.Decoder) (jv, error) {
	tok, err := dec.Token()
	if err != nil {
		return jv{}, err
	}
	switch t := tok.(type) {
	case json.Delim:
		if t == '{' {
			v := jv{kind: jObj, vals: map[string]jv{}}
			for dec.More() {
				kt, err := dec.Token()
				if err != nil {
					return jv{}, err
				}
				key, _ := kt.(string)
				val, err := readJV(dec)
				if err != nil {
					return jv{}, err
				}
				if _, dup := v.vals[key]; !dup {
					v.keys = append(v.keys, key)
				}
				v.vals[key] = val
			}
			_, err := dec.Token()
			return v, err
		}
		v := jv{kind: jArr}
		for dec.More() {
			el, err := readJV(dec)
			if err != nil {
				return jv{}, err
			}
			v.arr = append(v.arr, el)
		}
		_, err := dec.Token()
		return v, err
	case string:
		return jv{kind: jStr, s: t}, nil
	case json.Number:
		return jv{kind: jNum, s: t.String()}, nil
	case bool:
		return jv{kind: jBool, b: t}, nil
	}
	return jv{kind: jNull}, nil
}

func (v jv) get(k string) (jv, bool) {
	if v.kind != jObj {
		return jv{}, false
	}
	x, ok := v.vals[k]
	return x, ok
}

// truthy is Python/Jinja truthiness.
func (v jv) truthy() bool {
	switch v.kind {
	case jBool:
		return v.b
	case jNum:
		return v.s != "0" && v.s != "0.0"
	case jStr:
		return v.s != ""
	case jArr:
		return len(v.arr) > 0
	case jObj:
		return len(v.keys) > 0
	}
	return false
}

// text is how Jinja string concatenation prints v.
func (v jv) text() string {
	switch v.kind {
	case jStr, jNum:
		return v.s
	case jBool:
		if v.b {
			return "True"
		}
		return "False"
	case jNull:
		return "None"
	}
	return pyDumps(v)
}

// pyStr is Python's str() of a decoded JSON argument as XML tool calls print
// it: containers as JSON.
func pyStr(v jv) string {
	switch v.kind {
	case jArr, jObj:
		return pyDumps(v)
	}
	return v.text()
}

// pyDumps is Python's json.dumps(v, ensure_ascii=False).
func pyDumps(v jv) string {
	var b strings.Builder
	writePyJSON(&b, v)
	return b.String()
}

func writePyJSON(b *strings.Builder, v jv) {
	switch v.kind {
	case jNull:
		b.WriteString("null")
	case jBool:
		if v.b {
			b.WriteString("true")
		} else {
			b.WriteString("false")
		}
	case jNum:
		b.WriteString(v.s)
	case jStr:
		b.WriteString(pyQuote(v.s))
	case jArr:
		b.WriteByte('[')
		for i, el := range v.arr {
			if i > 0 {
				b.WriteString(", ")
			}
			writePyJSON(b, el)
		}
		b.WriteByte(']')
	case jObj:
		b.WriteByte('{')
		for i, k := range v.keys {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(pyQuote(k))
			b.WriteString(": ")
			writePyJSON(b, v.vals[k])
		}
		b.WriteByte('}')
	}
}

// pyQuote is Python's json.dumps of a string with ensure_ascii=False.
func pyQuote(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			if r < 0x20 {
				fmt.Fprintf(&b, `\u%04x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}

// pyArgs prints call arguments with pyDumps; malformed bytes stay verbatim.
func pyArgs(raw json.RawMessage) string {
	if len(bytes.TrimSpace(raw)) == 0 {
		return "{}"
	}
	v, err := parseJV(raw)
	if err != nil {
		return string(raw)
	}
	return pyDumps(v)
}

// htmlSafe applies the apostrophe escape of Jinja's htmlsafe_json_dumps on
// top of encoding/json output, which already escapes <, > and &.
// apostropheEscape is the six-byte JSON escape of an apostrophe.
var apostropheEscape = fmt.Sprintf(`\u%04x`, '\'')

func htmlSafe(s string) string { return strings.ReplaceAll(s, "'", apostropheEscape) }

// jsonStr is a JSON string literal as Jinja's tojson writes it.
func jsonStr(s string) string {
	b, _ := json.Marshal(s)
	return htmlSafe(string(b))
}

// funcDefJSON is an OpenAI function definition as Jinja's tojson writes it.
func funcDefJSON(t Tool) string {
	m := map[string]any{"type": "function", "function": map[string]any{
		"name": t.Name, "description": t.Description, "parameters": json.RawMessage(t.Parameters),
	}}
	b, _ := json.Marshal(m)
	return htmlSafe(string(b))
}

// callObjectJSON is {"name": ..., "<argsKey>": {...}} for call history.
func callObjectJSON(c ToolCall, argsKey string) string {
	args := string(c.Arguments)
	if args == "" {
		args = "{}"
	}
	return `{"name": ` + jsonStr(c.Name) + `, "` + argsKey + `": ` + args + `}`
}

// normalizeArgs makes arguments a JSON object, unwrapping a stringified one.
func normalizeArgs(raw json.RawMessage) json.RawMessage {
	if len(raw) == 0 {
		return json.RawMessage("{}")
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		var obj map[string]any
		if json.Unmarshal([]byte(s), &obj) == nil {
			return json.RawMessage(s)
		}
	}
	return raw
}

// callFromJSON reads the first JSON object in s as a named call. Arguments
// come from argsKey, else "arguments", else "parameters".
func callFromJSON(s, argsKey string) (ToolCall, bool) {
	var raw map[string]json.RawMessage
	if json.NewDecoder(strings.NewReader(s)).Decode(&raw) != nil {
		return ToolCall{}, false
	}
	var name string
	if json.Unmarshal(raw["name"], &name) != nil || name == "" {
		return ToolCall{}, false
	}
	args := raw[argsKey]
	if args == nil {
		if a, ok := raw["arguments"]; ok {
			args = a
		} else {
			args = raw["parameters"]
		}
	}
	var id string
	if v, ok := raw["id"]; ok {
		_ = json.Unmarshal(v, &id)
	}
	return ToolCall{ID: id, Name: name, Arguments: normalizeArgs(args)}, true
}

// callsFromArray reads the first JSON array in s as calls.
func callsFromArray(s, argsKey string) []ToolCall {
	var arr []json.RawMessage
	if json.NewDecoder(strings.NewReader(s)).Decode(&arr) != nil {
		return nil
	}
	var calls []ToolCall
	for _, e := range arr {
		if c, ok := callFromJSON(string(e), argsKey); ok {
			calls = append(calls, c)
		}
	}
	return calls
}

// bareToolCall reads an unwrapped leading call object whose name is one of
// tools and whose arguments are an object.
func bareToolCall(out string, tools []Tool) (ToolCall, bool) {
	s := strings.TrimLeft(out, " \t\r\n")
	if !strings.HasPrefix(s, "{") {
		return ToolCall{}, false
	}
	var raw map[string]json.RawMessage
	if json.NewDecoder(strings.NewReader(s)).Decode(&raw) != nil {
		return ToolCall{}, false
	}
	var name string
	if json.Unmarshal(raw["name"], &name) != nil || !hasTool(tools, name) {
		return ToolCall{}, false
	}
	args, ok := raw["arguments"]
	if !ok {
		args, ok = raw["parameters"]
	}
	var obj map[string]json.RawMessage
	if !ok || json.Unmarshal(args, &obj) != nil || obj == nil {
		return ToolCall{}, false
	}
	var id string
	if v, ok := raw["id"]; ok {
		_ = json.Unmarshal(v, &id)
	}
	return ToolCall{ID: id, Name: name, Arguments: args}, true
}

func hasTool(tools []Tool, name string) bool {
	for _, t := range tools {
		if t.Name == name {
			return true
		}
	}
	return false
}

// paramTypes is the declared JSON Schema type of each property of the named tool.
func paramTypes(name string, tools []Tool) map[string]string {
	out := map[string]string{}
	for _, t := range tools {
		if t.Name != name {
			continue
		}
		schema, err := parseJV(t.Parameters)
		if err != nil {
			return out
		}
		props, _ := schema.get("properties")
		for _, k := range props.keys {
			if ty, ok := props.vals[k].get("type"); ok && ty.kind == jStr {
				out[k] = ty.s
			}
		}
	}
	return out
}

// typedParam encodes a text parameter value as JSON for its declared schema
// type ("" when undeclared, which infers Python-ish literals).
func typedParam(val, typ string) []byte {
	asString := func() []byte { b, _ := json.Marshal(val); return b }
	t := strings.TrimSpace(val)
	switch typ {
	case "string":
		return asString()
	case "integer", "number":
		if t == "null" {
			return []byte("null")
		}
		var n json.Number
		if json.Valid([]byte(t)) && json.Unmarshal([]byte(t), &n) == nil && n != "" {
			return []byte(n.String())
		}
		return asString()
	case "boolean":
		switch strings.ToLower(t) {
		case "true":
			return []byte("true")
		case "false":
			return []byte("false")
		}
		return asString()
	case "null":
		if t == "None" || t == "null" {
			return []byte("null")
		}
		return asString()
	case "array", "object":
		if json.Valid([]byte(t)) {
			return []byte(t)
		}
		return asString()
	}
	switch t {
	case "True":
		return []byte("true")
	case "False":
		return []byte("false")
	case "None":
		return []byte("null")
	}
	if t != "" && json.Valid([]byte(t)) {
		var v any
		if json.Unmarshal([]byte(t), &v) == nil {
			switch v.(type) {
			case float64, bool, nil, map[string]any, []any:
				return []byte(t)
			}
		}
	}
	return asString()
}
