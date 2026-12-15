// Package gbnf compiles declared tools into a llama.cpp GBNF grammar.
//
// A tool call is a fixed template wrapper (for example ChatML's
// "<tool_call>\n{…}\n</tool_call>") around one JSON object. The grammar pins
// the call's form, the tool name and every argument, so constrained decoding
// cannot produce a syntactically valid but semantically wrong call.
//
// Only a deliberate subset of JSON Schema is compiled. A keyword this package
// cannot enforce is a compile error naming the keyword, never a silently
// dropped constraint: a weakened grammar still lets the model emit a call the
// caller believed was impossible.
//
// Supported subset:
//   - object: properties (required and optional), additionalProperties:false
//     (an omitted additionalProperties is treated as closed for tool
//     arguments), nested to depth 32
//   - string, number, integer, boolean, null
//   - array with one items schema
//   - enum over strings, numbers, booleans and null
//
// Annotations (description, title, default, examples, $comment, deprecated,
// readOnly, writeOnly, $schema) are ignored: they do not change the language.
package gbnf

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
)

const (
	maxDepth      = 32
	maxProperties = 64
	maxEnum       = 64
)

// Tool is one declared function and its parameter schema.
type Tool struct {
	Name       string
	Parameters json.RawMessage
}

type rule struct {
	name, body string
}

type compiler struct {
	rules []rule
	seq   int
}

// ToolCalls returns a GBNF document whose root accepts a tool call framed by
// prefix/suffix (and, when multiple is set, further calls in the same answer).
// argsKey names the property holding the arguments object. array wraps the
// call objects in an array (Mistral).
//
// prefix/suffix/argsKey come from the model template, so the grammar matches
// exactly the text the parser will later read.
func ToolCalls(prefix, suffix, argsKey string, array, multiple bool, tools []Tool) (string, error) {
	if len(tools) == 0 {
		return "", errors.New("gbnf: no tools")
	}
	if argsKey == "" {
		return "", errors.New("gbnf: empty arguments key")
	}
	if argsKey == "name" {
		return "", errors.New(`gbnf: arguments key cannot be "name"`)
	}
	if multiple && !array && (prefix == "" || suffix == "") {
		return "", errors.New("gbnf: repeated calls need a wrapping prefix and suffix")
	}
	c := newCompiler()
	var objects, envelopes []string
	for _, tool := range tools {
		if tool.Name == "" {
			return "", errors.New("gbnf: empty tool name")
		}
		schema, err := decodeSchema(tool.Parameters)
		if err != nil {
			return "", fmt.Errorf("gbnf: tool %q: %w", tool.Name, err)
		}
		// planTools accepts a parameter document that omits "type"; a tool's
		// arguments are an object by definition, so infer it when nothing
		// says otherwise.
		if _, ok := schema["type"]; !ok && objectish(schema) {
			schema["type"] = "object"
		}
		if typ, _ := schema["type"].(string); typ != "object" {
			return "", fmt.Errorf(`gbnf: tool %q parameters must have "type":"object"`, tool.Name)
		}
		// The canonical no-argument tool declares an object without
		// properties. Close it; a nested property-less object means "any
		// object", which object() refuses instead of narrowing to "{}".
		if emptyProperties(schema) {
			if _, ok := schema["additionalProperties"]; !ok {
				schema["additionalProperties"] = false
			}
		}
		args, err := c.value(schema, "tool "+tool.Name+" parameters", 0)
		if err != nil {
			return "", fmt.Errorf("gbnf: tool %q: %w", tool.Name, err)
		}
		object := c.fresh("object")
		c.add(object, join(
			lit("{"),
			lit(`"name"`), lit(":"), lit(quoteJSON(tool.Name)),
			lit(","),
			lit(quoteJSON(argsKey)), lit(":"), args,
			lit("}"),
		))
		objects = append(objects, object)
		if !array {
			call := c.fresh("call")
			c.add(call, join(lit(prefix), object, lit(suffix)))
			envelopes = append(envelopes, call)
		}
	}
	if array {
		body := c.fresh("array")
		items := union(c, "item", objects)
		if multiple {
			c.add(body, `"[" `+items+` ("," `+items+`)* "]"`)
		} else {
			c.add(body, `"[" `+items+` "]"`)
		}
		c.add("root", join(lit(prefix), body, lit(suffix)))
	} else if multiple {
		env := union(c, "call", envelopes)
		c.add("root", env+` ("\n" `+env+`)*`)
	} else {
		c.add("root", union(c, "call", envelopes))
	}
	return c.render(), nil
}

func newCompiler() *compiler { return &compiler{} }

func (c *compiler) fresh(prefix string) string {
	c.seq++
	return fmt.Sprintf("%s%d", prefix, c.seq)
}

func (c *compiler) add(name, body string) {
	c.rules = append(c.rules, rule{name: name, body: body})
}

// union returns a reference to a rule accepting any of refs. A single
// alternative needs no rule of its own.
func union(c *compiler, prefix string, refs []string) string {
	if len(refs) == 1 {
		return refs[0]
	}
	name := c.fresh(prefix + "s")
	c.add(name, strings.Join(refs, " | "))
	return name
}

func (c *compiler) render() string {
	var b strings.Builder
	for _, r := range sharedRules() {
		b.WriteString(r.name + " ::= " + r.body + "\n")
	}
	for _, r := range c.rules {
		b.WriteString(r.name + " ::= " + r.body + "\n")
	}
	return b.String()
}

// sharedRules are the JSON lexical rules every document uses.
func sharedRules() []rule {
	return []rule{
		{"jsonstr", `"\"" jsonchar* "\""`},
		{"jsonchar", `[^"\\\x00-\x1F] | "\\" jsonesc`},
		{"jsonesc", `["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]`},
		{"jsonbool", `"true" | "false"`},
		{"jsonnull", `"null"`},
		{"jsonint", `"-"? ("0" | [1-9] [0-9]*)`},
		{"jsonnum", `"-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] ("+" | "-")? [0-9]+)?`},
	}
}

// value compiles one schema and returns the rule that accepts its JSON value.
func (c *compiler) value(schema map[string]any, path string, depth int) (string, error) {
	if depth > maxDepth {
		return "", fmt.Errorf("schema at %s nests deeper than %d levels", path, maxDepth)
	}
	if err := unknownKeyword(schema, path); err != nil {
		return "", err
	}
	constValue, hasConst := schema["const"]
	if _, ok := schema["enum"]; ok {
		if hasConst {
			return "", fmt.Errorf(`schema at %s uses both "const" and "enum"`, path)
		}
		if err := checkKeywords(schema, path, enumKeywords); err != nil {
			return "", err
		}
		typ, err := declaredType(schema, path)
		if err != nil {
			return "", err
		}
		return c.enum(schema["enum"], path, typ)
	}
	if hasConst {
		if err := checkKeywords(schema, path, enumKeywords); err != nil {
			return "", err
		}
		typ, err := declaredType(schema, path)
		if err != nil {
			return "", err
		}
		return c.enum([]any{constValue}, path, typ)
	}
	typ, err := declaredType(schema, path)
	if err != nil {
		return "", err
	}
	if typ == "" {
		return "", fmt.Errorf(`schema at %s has no "type"`, path)
	}
	var keywords map[string]bool
	switch typ {
	case "object":
		keywords = objectKeywords
	case "array":
		keywords = arrayKeywords
	case "string", "number", "integer", "boolean", "null":
		keywords = scalarKeywords
	default:
		return "", fmt.Errorf(`schema at %s has unsupported "type" %q`, path, typ)
	}
	if err := checkKeywords(schema, path, keywords); err != nil {
		return "", err
	}
	switch typ {
	case "object":
		return c.object(schema, path, depth)
	case "array":
		return c.array(schema, path, depth)
	case "string":
		return "jsonstr", nil
	case "number":
		return "jsonnum", nil
	case "integer":
		return "jsonint", nil
	case "boolean":
		return "jsonbool", nil
	default: // null
		return "jsonnull", nil
	}
}

func (c *compiler) object(schema map[string]any, path string, depth int) (string, error) {
	if ap, ok := schema["additionalProperties"]; ok {
		if b, isBool := ap.(bool); !isBool || b {
			return "", fmt.Errorf(`schema at %s uses unsupported schema keyword "additionalProperties": only false is supported`, path)
		}
	}
	props, err := properties(schema, path)
	if err != nil {
		return "", err
	}
	if len(props) > maxProperties {
		return "", fmt.Errorf(`schema at %s has more than %d "properties"`, path, maxProperties)
	}
	required, err := requiredNames(schema, props, path)
	if err != nil {
		return "", err
	}
	names := make([]string, 0, len(props))
	for name := range props {
		names = append(names, name)
	}
	sort.Strings(names)
	if len(names) == 0 {
		if _, ok := schema["additionalProperties"]; !ok {
			return "", fmt.Errorf(`schema at %s is an object with no "properties" and no "additionalProperties":false`, path)
		}
		name := c.fresh("object")
		c.add(name, `"{" "}"`)
		return name, nil
	}
	values := make([]string, len(names))
	for i, name := range names {
		values[i], err = c.value(props[name], path+".properties."+name, depth+1)
		if err != nil {
			return "", err
		}
	}
	// Two states per position: "first" is the next member after "{" and must
	// not carry a comma; "next" follows at least one member and must. Optional
	// members may be skipped in either state. This keeps the language exact:
	// properties in declared (sorted) order, required ones present, no
	// duplicate or trailing commas.
	base := c.fresh("object")
	first := func(i int) string { return fmt.Sprintf("%sfirst%d", base, i) }
	next := func(i int) string { return fmt.Sprintf("%snext%d", base, i) }
	c.add(first(len(names)), `""`)
	c.add(next(len(names)), `""`)
	for i := len(names) - 1; i >= 0; i-- {
		member := join(lit(quoteJSON(names[i])), lit(":"), values[i])
		_, req := required[names[i]]
		if req {
			c.add(first(i), join(member, next(i+1)))
			c.add(next(i), join(lit(","), member, next(i+1)))
		} else {
			c.add(first(i), member+" "+next(i+1)+" | "+first(i+1))
			c.add(next(i), lit(",")+" "+member+" "+next(i+1)+" | "+next(i+1))
		}
	}
	name := base
	c.add(name, join(lit("{"), first(0), lit("}")))
	return name, nil
}

func (c *compiler) array(schema map[string]any, path string, depth int) (string, error) {
	items, ok := schema["items"].(map[string]any)
	if !ok {
		return "", fmt.Errorf(`schema at %s needs an "items" object schema`, path)
	}
	item, err := c.value(items, path+".items", depth+1)
	if err != nil {
		return "", err
	}
	name := c.fresh("array")
	c.add(name, join(lit("["), "("+item+` ("," `+item+")*)?", lit("]")))
	return name, nil
}

func (c *compiler) enum(raw any, path, typ string) (string, error) {
	values, ok := raw.([]any)
	if !ok || len(values) == 0 {
		return "", fmt.Errorf(`schema at %s has an "enum" that is not a non-empty array`, path)
	}
	if len(values) > maxEnum {
		return "", fmt.Errorf(`schema at %s has more than %d "enum" values`, path, maxEnum)
	}
	seen := map[string]bool{}
	var alts []string
	for _, v := range values {
		if !scalar(v) {
			return "", fmt.Errorf(`schema at %s has an "enum" value that is not a string, number, boolean or null`, path)
		}
		if typ != "" && !matchesType(v, typ) {
			return "", fmt.Errorf(`schema at %s has an "enum" value that does not match "type":%q`, path, typ)
		}
		raw, err := json.Marshal(v)
		if err != nil {
			return "", fmt.Errorf(`schema at %s has an "enum" value that cannot be encoded: %v`, path, err)
		}
		lit := lit(string(raw))
		if !seen[lit] {
			seen[lit] = true
			alts = append(alts, lit)
		}
	}
	name := c.fresh("enum")
	c.add(name, strings.Join(alts, " | "))
	return name, nil
}

// declaredType returns the single type name beside an enum or const, if any.
func declaredType(schema map[string]any, path string) (string, error) {
	raw, ok := schema["type"]
	if !ok {
		return "", nil
	}
	typ, ok := raw.(string)
	if !ok {
		return "", fmt.Errorf(`schema at %s has unsupported "type" %v: only one type name is supported`, path, raw)
	}
	return typ, nil
}

func matchesType(v any, typ string) bool {
	switch typ {
	case "string":
		_, ok := v.(string)
		return ok
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "null":
		return v == nil
	case "number":
		_, ok := v.(json.Number)
		return ok
	case "integer":
		switch n := v.(type) {
		case json.Number:
			f, err := n.Float64()
			return err == nil && f == math.Trunc(f)
		case float64:
			return n == math.Trunc(n)
		}
	}
	return false
}

var annotations = map[string]bool{
	"description": true, "title": true, "default": true, "examples": true,
	"$comment": true, "deprecated": true, "readOnly": true, "writeOnly": true, "$schema": true,
}

var (
	objectKeywords = keywords("type", "properties", "required", "additionalProperties")
	arrayKeywords  = keywords("type", "items")
	scalarKeywords = keywords("type")
	enumKeywords   = keywords("type", "enum", "const")
	allKeywords    = keywords("type", "properties", "required", "additionalProperties", "items", "enum", "const")
)

// unknownKeyword names a keyword this package does not understand. It runs
// before the type is required, so a union or reference schema reports that
// keyword instead of a misleading "no type".
func unknownKeyword(schema map[string]any, path string) error {
	keys := make([]string, 0, len(schema))
	for k := range schema {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if !allKeywords[k] {
			return fmt.Errorf("schema at %s uses unsupported schema keyword %q", path, k)
		}
	}
	return nil
}

func keywords(names ...string) map[string]bool {
	m := make(map[string]bool, len(names)+len(annotations))
	for k := range annotations {
		m[k] = true
	}
	for _, n := range names {
		m[n] = true
	}
	return m
}

func checkKeywords(schema map[string]any, path string, allowed map[string]bool) error {
	keys := make([]string, 0, len(schema))
	for k := range schema {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if !allowed[k] {
			return fmt.Errorf("schema at %s uses unsupported schema keyword %q", path, k)
		}
	}
	return nil
}

// objectish reports a top-level tool parameter document that describes an
// object without saying so. A document whose keywords imply another shape
// (enum, const, items) keeps its declared meaning.
func objectish(schema map[string]any) bool {
	for _, k := range []string{"enum", "const", "items"} {
		if _, ok := schema[k]; ok {
			return false
		}
	}
	return true
}

// emptyProperties reports an object schema that declares no properties. Used
// only for the tool's top-level arguments object, where that is the canonical
// no-argument form.
func emptyProperties(schema map[string]any) bool {
	raw, ok := schema["properties"]
	if !ok {
		return true
	}
	props, ok := raw.(map[string]any)
	return ok && len(props) == 0
}

func properties(schema map[string]any, path string) (map[string]map[string]any, error) {
	out := map[string]map[string]any{}
	raw, ok := schema["properties"]
	if !ok {
		return out, nil
	}
	props, ok := raw.(map[string]any)
	if !ok {
		return nil, fmt.Errorf(`schema at %s has a "properties" value that is not an object`, path)
	}
	for name, value := range props {
		sub, ok := value.(map[string]any)
		if !ok {
			return nil, fmt.Errorf(`schema at %s has a "properties" entry %q that is not an object`, path, name)
		}
		out[name] = sub
	}
	return out, nil
}

func requiredNames(schema map[string]any, props map[string]map[string]any, path string) (map[string]bool, error) {
	out := map[string]bool{}
	raw, ok := schema["required"]
	if !ok {
		return out, nil
	}
	names, ok := raw.([]any)
	if !ok {
		return nil, fmt.Errorf(`schema at %s has a "required" value that is not an array`, path)
	}
	for _, item := range names {
		name, ok := item.(string)
		if !ok {
			return nil, fmt.Errorf(`schema at %s has a "required" entry that is not a string`, path)
		}
		if _, defined := props[name]; !defined {
			return nil, fmt.Errorf(`schema at %s has a "required" name %q that is not a property`, path, name)
		}
		out[name] = true
	}
	return out, nil
}

func decodeSchema(raw json.RawMessage) (map[string]any, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		raw = json.RawMessage(`{"type":"object","properties":{},"additionalProperties":false}`)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var schema map[string]any
	if err := dec.Decode(&schema); err != nil {
		return nil, fmt.Errorf("parse parameters: %w", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("parse parameters: unexpected data after the schema")
	}
	return schema, nil
}

func scalar(v any) bool {
	switch v.(type) {
	case nil, bool, string, json.Number, float64:
		return true
	}
	return false
}

// quoteJSON returns the compact JSON encoding of s (including its quotes).
func quoteJSON(s string) string {
	b, err := json.Marshal(s)
	if err != nil {
		return `""`
	}
	return string(b)
}

// lit turns raw text into a GBNF string literal. Only one escape layer is
// applied, so callers pass the JSON text they want the model to emit.
func lit(s string) string {
	if s == "" {
		return ""
	}
	var b strings.Builder
	b.WriteByte('"')
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch c {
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
		default:
			if c < 0x20 || c == 0x7f {
				fmt.Fprintf(&b, `\x%02X`, c)
			} else {
				b.WriteByte(c)
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}

// join drops empty parts and separates the rest, keeping generated rules
// readable when a template has no prefix or suffix.
func join(parts ...string) string {
	out := parts[:0]
	for _, p := range parts {
		if p != "" {
			out = append(out, p)
		}
	}
	return strings.Join(out, " ")
}
