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
//     (an omitted additionalProperties is treated as closed), nested to
//     depth 32; a schema with properties/required but no type is an object
//   - string, number, integer, boolean, null, and a type array naming any of
//     them (for example ["string","null"])
//   - array with one items schema, minItems and maxItems (up to 1024)
//   - enum and const over any JSON values (objects and arrays match their
//     canonical encoding); values outside a sibling "type" are dropped
//   - local "$ref" pointers into the same document, including recursive
//     ones as long as an object or array lies on the cycle
//   - anyOf over any branches; oneOf when the branches provably exclude each
//     other (distinct types, or objects with a distinct const tag property)
//   - "pattern" on a string, when it is a fully anchored ^...$ expression in
//     the small regular subset described in compilePattern
//   - "format" date, time, date-time, uuid, ipv4 and email on a string; other
//     formats are annotations, as JSON Schema 2020-12 defines them
//   - "minimum"/"maximum"/"exclusiveMinimum"/"exclusiveMaximum" on an
//     integer, compiled to an exact decimal range; "minimum":0 on a number
//
// Annotations (description, title, default, examples, $comment, deprecated,
// readOnly, writeOnly, $schema, $defs, definitions, $id, $anchor,
// discriminator) are ignored: they do not change the language.
package gbnf

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/big"
	"sort"
	"strings"
	"unicode/utf8"
)

const (
	maxDepth      = 32
	maxProperties = 64
	maxEnum       = 64
	maxBranches   = 64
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
	// root is the document a local "$ref" resolves against; it is replaced
	// per tool. active guards against a reference cycle while it is walked.
	root   map[string]any
	active map[string]bool
	// refs maps a "$ref" to the rule compiled for its target, so a target
	// used twice is compiled once and a recursive one refers to itself.
	refs map[string]string
	// order holds the declared key order of every object in the schema
	// document, keyed by map identity (Schema). Without it members are
	// sorted by name, the canonical order tool calls use.
	order map[uintptr][]string
	// spaced admits formatting whitespace between JSON tokens (Schema):
	// ws, bounded, at structural positions and sp, one byte, before a value.
	spaced bool
	// formats records the shared rules already emitted (string formats
	// and the non-negative number).
	formats map[string]bool
}

// ToolCalls returns a GBNF document whose root accepts a tool call framed by
// prefix/suffix (and, when multiple is set, further calls in the same answer).
// argsKey names the property holding the arguments object. array wraps the
// call objects in an array (Mistral).
//
// prefix/suffix/argsKey come from the model template, so the grammar matches
// exactly the text the parser will later read.
func ToolCalls(prefix, suffix, argsKey string, array, multiple bool, tools []Tool) (string, error) {
	return toolCalls(newCompiler(), prefix, suffix, argsKey, array, multiple, tools)
}

// SpacedToolCalls is ToolCalls with Schema's formatting whitespace: up to
// maxSpace bytes between structural tokens and one byte before a value. The
// name, keys, member order and arguments are constrained exactly as in
// ToolCalls; only the spacing a model was trained to write (ChatML's
// {"name": "f", "arguments": {...}}) stays admitted. It is the grammar of
// the Go-side masker, which, unlike llama.cpp's sampler, ranks only the
// tokens the grammar admits; a compact-only call forces a model off its
// trained spelling at every separator.
func SpacedToolCalls(prefix, suffix, argsKey string, array, multiple bool, tools []Tool) (string, error) {
	c := newCompiler()
	c.spaced = true
	return toolCalls(c, prefix, suffix, argsKey, array, multiple, tools)
}

func toolCalls(c *compiler, prefix, suffix, argsKey string, array, multiple bool, tools []Tool) (string, error) {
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
	var objects, envelopes []string
	for _, tool := range tools {
		if tool.Name == "" {
			return "", errors.New("gbnf: empty tool name")
		}
		args, err := c.arguments(tool)
		if err != nil {
			return "", err
		}
		object := c.fresh("object")
		c.add(object, join(
			lit("{"), c.ws(),
			lit(`"name"`), lit(":"), c.sp(), lit(quoteJSON(tool.Name)), c.ws(),
			lit(","), c.ws(),
			lit(quoteJSON(argsKey)), lit(":"), c.sp(), args, c.ws(),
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
			item := join(items, c.ws())
			c.add(body, join(lit("["), c.ws(), item, "("+join(lit(","), c.ws(), item)+")*", lit("]")))
		} else {
			c.add(body, join(lit("["), c.ws(), items, c.ws(), lit("]")))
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

// Arguments returns a GBNF document whose root accepts one tool's arguments
// object in the canonical form ToolCalls constrains. Matching
// Canonical(arguments) against it validates a strict call by value.
func Arguments(tool Tool) (string, error) {
	c := newCompiler()
	args, err := c.arguments(tool)
	if err != nil {
		return "", err
	}
	c.add("root", args)
	return c.render(), nil
}

// arguments compiles one tool's parameter schema as its arguments object.
func (c *compiler) arguments(tool Tool) (string, error) {
	schema, err := decodeSchema(tool.Parameters)
	if err != nil {
		return "", fmt.Errorf("gbnf: tool %q: %w", tool.Name, err)
	}
	// A document may describe its arguments through a top-level
	// "$ref" to "$defs". Resolve that before the object checks; nested
	// references resolve against the same document.
	c.root, c.active, c.refs = schema, map[string]bool{}, map[string]string{}
	if schema, err = c.topSchema(schema); err != nil {
		return "", fmt.Errorf("gbnf: tool %q: %w", tool.Name, err)
	}
	// planTools accepts a parameter document that omits "type"; a tool's
	// arguments are an object by definition, so infer it when nothing
	// says otherwise. A top-level type array only counts when it admits
	// an object: the arguments value is never null.
	if _, ok := schema["type"]; !ok && objectish(schema) {
		schema["type"] = "object"
	}
	if types, isArray := schema["type"].([]any); isArray {
		admitted := false
		for _, typ := range types {
			admitted = admitted || typ == "object"
		}
		if !admitted {
			return "", fmt.Errorf(`gbnf: tool %q parameters must have "type":"object"`, tool.Name)
		}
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
	return args, nil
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

// ws and sp return the whitespace rules in spaced mode and nothing
// otherwise; join drops the empty parts.
func (c *compiler) ws() string {
	if c.spaced {
		return "ws"
	}
	return ""
}

func (c *compiler) sp() string {
	if c.spaced {
		return "sp"
	}
	return ""
}

func (c *compiler) render() string {
	var b strings.Builder
	for _, r := range sharedRules() {
		b.WriteString(r.name + " ::= " + r.body + "\n")
	}
	if c.spaced {
		fmt.Fprintf(&b, "ws ::= [ \\t\\n\\r]{0,%d}\n", maxSpace)
		b.WriteString("sp ::= [ \\t\\n\\r]?\n")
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
	if ref, ok := schema["$ref"]; ok {
		return c.reference(ref, schema, path, depth)
	}
	if raw, ok := schema["anyOf"]; ok {
		return c.anyOf(raw, schema, path, depth)
	}
	if raw, ok := schema["oneOf"]; ok {
		return c.oneOf(raw, schema, path, depth)
	}
	if err := unknownKeyword(schema, path); err != nil {
		return "", err
	}
	schema = impliedObject(schema)
	constValue, hasConst := schema["const"]
	if _, ok := schema["enum"]; ok {
		if hasConst {
			return "", fmt.Errorf(`schema at %s uses both "const" and "enum"`, path)
		}
		if err := checkKeywords(schema, path, enumKeywords); err != nil {
			return "", err
		}
		types, err := declaredTypes(schema, path)
		if err != nil {
			return "", err
		}
		return c.enum(schema["enum"], path, types)
	}
	if hasConst {
		if err := checkKeywords(schema, path, enumKeywords); err != nil {
			return "", err
		}
		types, err := declaredTypes(schema, path)
		if err != nil {
			return "", err
		}
		return c.enum([]any{constValue}, path, types)
	}
	types, err := declaredTypes(schema, path)
	if err != nil {
		return "", err
	}
	if len(types) == 0 {
		return "", fmt.Errorf(`schema at %s has no "type"`, path)
	}
	if len(types) > 1 {
		return c.unionType(schema, types, path, depth)
	}
	typ := types[0]
	keywords, ok := typeKeywords[typ]
	if !ok {
		return "", fmt.Errorf(`schema at %s has unsupported "type" %q`, path, typ)
	}
	if err := checkKeywords(schema, path, keywords); err != nil {
		return "", err
	}
	switch typ {
	case "object":
		return c.container(func() (string, error) { return c.object(schema, path, depth) })
	case "array":
		return c.container(func() (string, error) { return c.array(schema, path, depth) })
	case "string":
		return c.string(schema, path)
	case "number":
		return c.number(schema, path)
	case "integer":
		return c.integer(schema, path)
	case "boolean":
		return "jsonbool", nil
	default: // null
		return "jsonnull", nil
	}
}

// unionType compiles a type array such as ["string","null"]. Constraints that
// do not apply to a branch are ignored for it, as JSON Schema specifies;
// every constraint keyword must still apply to at least one listed type.
func (c *compiler) unionType(schema map[string]any, types []string, path string, depth int) (string, error) {
	applicable := map[string]bool{}
	for _, typ := range types {
		keywords, ok := typeKeywords[typ]
		if !ok {
			return "", fmt.Errorf(`schema at %s has unsupported "type" %q`, path, typ)
		}
		for k := range keywords {
			applicable[k] = true
		}
	}
	for k := range schema {
		if k == "type" || annotations[k] {
			continue
		}
		if !applicable[k] {
			return "", fmt.Errorf("schema at %s uses unsupported schema keyword %q", path, k)
		}
	}
	// Bounds on a number branch are a decimal range this compiler cannot
	// express. The integer branch must not silently absorb them while the
	// number branch stays unbounded.
	for _, typ := range types {
		if typ != "number" {
			continue
		}
		for _, k := range []string{"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"} {
			if _, ok := schema[k]; ok {
				return "", fmt.Errorf("schema at %s uses unsupported schema keyword %q on a number branch", path, k)
			}
		}
	}
	var refs []string
	for _, typ := range types {
		if typ == "null" {
			// Value constraints never apply to null.
			refs = append(refs, "jsonnull")
			continue
		}
		sub := map[string]any{"type": typ}
		for k, v := range schema {
			if k == "type" || annotations[k] {
				continue
			}
			if typeKeywords[typ][k] {
				sub[k] = v
			}
		}
		rule, err := c.value(sub, path, depth+1)
		if err != nil {
			return "", err
		}
		refs = append(refs, rule)
	}
	return union(c, "type", refs), nil
}

// reference compiles a local "$ref". Only annotations may accompany it: a
// sibling constraint would either be silently lost or need full JSON Schema
// merging, neither of which belongs in this subset.
func (c *compiler) reference(raw any, schema map[string]any, path string, depth int) (string, error) {
	ref, ok := raw.(string)
	if !ok {
		return "", fmt.Errorf(`schema at %s has a "$ref" that is not a string`, path)
	}
	for k := range schema {
		if k == "$ref" || annotations[k] {
			continue
		}
		return "", fmt.Errorf(`schema at %s combines "$ref" with unsupported keyword %q`, path, k)
	}
	if c.active[ref] {
		return "", fmt.Errorf(`schema at %s has a "$ref" cycle at %q that no object or array breaks`, path, ref)
	}
	if name, ok := c.refs[ref]; ok {
		return name, nil
	}
	target, err := c.resolve(ref, path)
	if err != nil {
		return "", err
	}
	// The rule is named before its body compiles, so a recursive reference
	// inside an object or array resolves to it. A cycle that reaches the
	// same reference before any container would be a left-recursive rule.
	name := c.fresh("ref")
	c.refs[ref] = name
	c.active[ref] = true
	body, err := c.value(target, path+" -> "+ref, depth+1)
	delete(c.active, ref)
	if err != nil {
		return "", err
	}
	c.add(name, body)
	return name, nil
}

// container runs f with the reference cycle guard cleared: the object or
// array being compiled consumes a byte before any nested value, so a
// reference reached from inside it is no longer left-recursive.
func (c *compiler) container(f func() (string, error)) (string, error) {
	saved := c.active
	c.active = map[string]bool{}
	defer func() { c.active = saved }()
	return f()
}

// topSchema follows a top-level "$ref" so the tool's root document can be
// checked for its object shape like any other.
func (c *compiler) topSchema(schema map[string]any) (map[string]any, error) {
	if _, ok := schema["$ref"]; !ok {
		return schema, nil
	}
	ref, ok := schema["$ref"].(string)
	if !ok {
		return nil, fmt.Errorf(`the parameters "$ref" is not a string`)
	}
	for k := range schema {
		if k == "$ref" || annotations[k] {
			continue
		}
		return nil, fmt.Errorf(`the parameters combine "$ref" with unsupported keyword %q`, k)
	}
	target, err := c.resolve(ref, "parameters")
	if err != nil {
		return nil, err
	}
	return target, nil
}

// resolve walks a local JSON pointer in the tool's parameter document.
func (c *compiler) resolve(ref, path string) (map[string]any, error) {
	if !strings.HasPrefix(ref, "#/") {
		return nil, fmt.Errorf(`schema at %s has unsupported "$ref" %q: only local pointers are supported`, path, ref)
	}
	var cur any = c.root
	for _, segment := range strings.Split(ref[2:], "/") {
		segment = strings.ReplaceAll(strings.ReplaceAll(segment, "~1", "/"), "~0", "~")
		node, ok := cur.(map[string]any)
		if !ok {
			return nil, fmt.Errorf(`schema at %s has unsupported "$ref" %q: the pointer leaves the object tree`, path, ref)
		}
		cur, ok = node[segment]
		if !ok {
			return nil, fmt.Errorf(`schema at %s has unsupported "$ref" %q: no such path`, path, ref)
		}
	}
	target, ok := cur.(map[string]any)
	if !ok {
		return nil, fmt.Errorf(`schema at %s has unsupported "$ref" %q: the target is not a schema object`, path, ref)
	}
	return target, nil
}

// anyOf compiles a union of branches. A value matching any branch is valid,
// which is exactly the grammar alternation; no sibling keyword is allowed,
// so nothing has to be merged into the branches.
func (c *compiler) anyOf(raw any, schema map[string]any, path string, depth int) (string, error) {
	if err := checkKeywords(schema, path, anyOfKeywords); err != nil {
		return "", err
	}
	return c.branches("anyOf", raw, path, depth)
}

// oneOf compiles "exactly one branch" as an alternation, which is only exact
// when no value can match two branches. exclusiveBranches proves that or the
// schema is refused.
func (c *compiler) oneOf(raw any, schema map[string]any, path string, depth int) (string, error) {
	if err := checkKeywords(schema, path, oneOfKeywords); err != nil {
		return "", err
	}
	list, _ := raw.([]any)
	if err := c.exclusiveBranches(list, path); err != nil {
		return "", err
	}
	return c.branches("oneOf", raw, path, depth)
}

func (c *compiler) branches(keyword string, raw any, path string, depth int) (string, error) {
	list, ok := raw.([]any)
	if !ok || len(list) == 0 {
		return "", fmt.Errorf(`schema at %s has an %q that is not a non-empty array`, path, keyword)
	}
	if len(list) > maxBranches {
		return "", fmt.Errorf(`schema at %s has more than %d %q branches`, path, maxBranches, keyword)
	}
	var refs []string
	for i, rawBranch := range list {
		branch, ok := rawBranch.(map[string]any)
		if !ok {
			return "", fmt.Errorf(`schema at %s has an %q branch that is not an object`, path, keyword)
		}
		rule, err := c.value(branch, fmt.Sprintf("%s.%s[%d]", path, keyword, i), depth+1)
		if err != nil {
			return "", err
		}
		refs = append(refs, rule)
	}
	return union(c, keyword, refs), nil
}

// exclusiveBranches proves that no JSON value matches two oneOf branches,
// in one of two ways: the branches' types are pairwise disjoint (integer and
// number overlap), or every branch is an object that requires one shared
// property whose const values all differ (a discriminated union).
func (c *compiler) exclusiveBranches(list []any, path string) error {
	refuse := fmt.Errorf(`schema at %s has "oneOf" branches that may overlap: only branches of distinct types or objects with a distinct const tag are supported`, path)
	if len(list) == 0 {
		return nil // branches reports the shape error
	}
	resolved := make([]map[string]any, len(list))
	for i, raw := range list {
		branch, ok := raw.(map[string]any)
		if !ok {
			return nil
		}
		target, err := c.deref(branch, path)
		if err != nil {
			return err
		}
		resolved[i] = target
	}
	seen := map[string]bool{}
	disjoint := true
	for _, b := range resolved {
		types, err := declaredTypes(b, path)
		if err != nil {
			return err
		}
		if _, ok := b["type"]; !ok && objectish(b) && hasAny(b, "properties", "required", "additionalProperties") {
			types = []string{"object"}
		}
		if len(types) == 0 || hasAny(b, "enum", "const", "anyOf", "oneOf") {
			disjoint = false
			break
		}
		for _, typ := range types {
			if typ == "integer" {
				typ = "number"
			}
			if seen[typ] {
				disjoint = false
			}
			seen[typ] = true
		}
	}
	if disjoint {
		return nil
	}
	// Discriminated objects: a property required by every branch with a
	// single literal value, distinct per branch.
	var candidates []string
	for i, b := range resolved {
		names, _ := b["required"].([]any)
		var here []string
		for _, n := range names {
			if s, ok := n.(string); ok {
				here = append(here, s)
			}
		}
		if i == 0 {
			candidates = here
			continue
		}
		var keep []string
		for _, n := range candidates {
			for _, h := range here {
				if n == h {
					keep = append(keep, n)
					break
				}
			}
		}
		candidates = keep
	}
	sort.Strings(candidates)
	for _, name := range candidates {
		tags := map[string]bool{}
		ok := true
		for _, b := range resolved {
			props, _ := b["properties"].(map[string]any)
			prop, _ := props[name].(map[string]any)
			if prop == nil {
				ok = false
				break
			}
			prop, err := c.deref(prop, path)
			if err != nil {
				return err
			}
			tag, single := singleLiteral(prop)
			if !single || tags[tag] {
				ok = false
				break
			}
			tags[tag] = true
		}
		if ok {
			return nil
		}
	}
	return refuse
}

// deref follows local references to the schema they name.
func (c *compiler) deref(schema map[string]any, path string) (map[string]any, error) {
	for range maxDepth {
		ref, ok := schema["$ref"].(string)
		if !ok {
			return schema, nil
		}
		target, err := c.resolve(ref, path)
		if err != nil {
			return nil, err
		}
		schema = target
	}
	return nil, fmt.Errorf(`schema at %s has a "$ref" chain longer than %d`, path, maxDepth)
}

// singleLiteral returns the one value a const or one-element enum admits,
// encoded as JSON.
func singleLiteral(schema map[string]any) (string, bool) {
	v, ok := schema["const"]
	if !ok {
		values, isList := schema["enum"].([]any)
		if !isList || len(values) != 1 {
			return "", false
		}
		v = values[0]
	}
	if !scalar(v) {
		return "", false
	}
	raw, err := marshalLiteral(v)
	return string(raw), err == nil
}

func hasAny(schema map[string]any, keys ...string) bool {
	for _, k := range keys {
		if _, ok := schema[k]; ok {
			return true
		}
	}
	return false
}

// impliedObject gives an untyped schema that only describes object members
// its object type, the way validators read it for object instances. A
// schema that also could describe other values keeps its meaning.
// The input is not modified: a "$defs" target may be read again.
func impliedObject(schema map[string]any) map[string]any {
	if _, ok := schema["type"]; ok || !objectish(schema) {
		return schema
	}
	if !hasAny(schema, "properties", "required", "additionalProperties") {
		return schema
	}
	typed := make(map[string]any, len(schema)+1)
	for k, v := range schema {
		typed[k] = v
	}
	typed["type"] = "object"
	return typed
}

func (c *compiler) string(schema map[string]any, path string) (string, error) {
	if raw, ok := schema["format"]; ok {
		format, isString := raw.(string)
		if !isString {
			return "", fmt.Errorf(`schema at %s has a "format" that is not a string`, path)
		}
		if body, known := formats[format]; known {
			if _, both := schema["pattern"]; both {
				return "", fmt.Errorf(`schema at %s combines "format" %q with "pattern"`, path, format)
			}
			name := "format-" + format
			if !c.formats[format] {
				if c.formats == nil {
					c.formats = map[string]bool{}
				}
				c.formats[format] = true
				c.add(name, body)
			}
			return name, nil
		}
		// Any other format is an annotation, as JSON Schema 2020-12 defines
		// it: the string stays free.
	}
	raw, ok := schema["pattern"]
	if !ok {
		return "jsonstr", nil
	}
	pattern, ok := raw.(string)
	if !ok {
		return "", fmt.Errorf(`schema at %s has a "pattern" that is not a string`, path)
	}
	rule, err := c.compilePattern(pattern, path)
	if err != nil {
		return "", err
	}
	name := c.fresh("string")
	c.add(name, join(lit(`"`), rule, lit(`"`)))
	return name, nil
}

// number compiles a number. The only bound a grammar states cheaply is
// "minimum": 0, a number without a minus sign. That also refuses -0, which
// equals 0: narrower than the schema, never wider.
func (c *compiler) number(schema map[string]any, path string) (string, error) {
	raw, ok := schema["minimum"]
	if !ok {
		return "jsonnum", nil
	}
	if n, isNumber := raw.(json.Number); isNumber {
		if r, valid := new(big.Rat).SetString(string(n)); valid && r.Sign() == 0 {
			if !c.formats["jsonnonneg"] {
				if c.formats == nil {
					c.formats = map[string]bool{}
				}
				c.formats["jsonnonneg"] = true
				c.add("jsonnonneg", `("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] ("+" | "-")? [0-9]+)?`)
			}
			return "jsonnonneg", nil
		}
	}
	return "", fmt.Errorf(`schema at %s uses unsupported schema keyword "minimum" on a number: only 0 is supported`, path)
}

func (c *compiler) integer(schema map[string]any, path string) (string, error) {
	minimum, hasMin, err := bound(schema, "minimum", true, path)
	if err != nil {
		return "", err
	}
	maximum, hasMax, err := bound(schema, "maximum", false, path)
	if err != nil {
		return "", err
	}
	// Exclusive bounds (the numeric form of draft 6 and later): the smallest
	// integer above x is floor(x)+1, the largest below it ceil(x)-1.
	if low, ok, err := bound(schema, "exclusiveMinimum", false, path); err != nil {
		return "", err
	} else if ok {
		low.Add(low, bigOne)
		if !hasMin || low.Cmp(minimum) > 0 {
			minimum, hasMin = low, true
		}
	}
	if high, ok, err := bound(schema, "exclusiveMaximum", true, path); err != nil {
		return "", err
	} else if ok {
		high.Sub(high, bigOne)
		if !hasMax || high.Cmp(maximum) < 0 {
			maximum, hasMax = high, true
		}
	}
	if !hasMin && !hasMax {
		return "jsonint", nil
	}
	if hasMin && len(strings.TrimPrefix(minimum.String(), "-")) > maxDigits {
		return "", fmt.Errorf(`schema at %s has a "minimum" outside the supported integer range`, path)
	}
	if hasMax && len(strings.TrimPrefix(maximum.String(), "-")) > maxDigits {
		return "", fmt.Errorf(`schema at %s has a "maximum" outside the supported integer range`, path)
	}
	if hasMin && hasMax && minimum.Cmp(maximum) > 0 {
		return "", fmt.Errorf(`schema at %s has an empty integer range: "minimum" is above "maximum"`, path)
	}
	return c.intRange(minimum, hasMin, maximum, hasMax), nil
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
	names := c.memberOrder(schema, props)
	if len(names) == 0 {
		if _, ok := schema["additionalProperties"]; !ok {
			return "", fmt.Errorf(`schema at %s is an object with no "properties" and no "additionalProperties":false`, path)
		}
		name := c.fresh("object")
		c.add(name, join(lit("{"), c.ws(), lit("}")))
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
		member := join(lit(quoteJSON(names[i])), lit(":"), c.sp(), values[i], c.ws())
		_, req := required[names[i]]
		if req {
			c.add(first(i), join(member, next(i+1)))
			c.add(next(i), join(lit(","), c.ws(), member, next(i+1)))
		} else {
			c.add(first(i), member+" "+next(i+1)+" | "+first(i+1))
			c.add(next(i), join(lit(","), c.ws(), member, next(i+1))+" | "+next(i+1))
		}
	}
	name := base
	c.add(name, join(lit("{"), c.ws(), first(0), lit("}")))
	return name, nil
}

func (c *compiler) array(schema map[string]any, path string, depth int) (string, error) {
	items, ok := schema["items"].(map[string]any)
	if !ok {
		return "", fmt.Errorf(`schema at %s needs an "items" object schema`, path)
	}
	minItems, hasMin, err := count(schema, "minItems", path)
	if err != nil {
		return "", err
	}
	maxItems, hasMax, err := count(schema, "maxItems", path)
	if err != nil {
		return "", err
	}
	if hasMin && hasMax && minItems > maxItems {
		return "", fmt.Errorf(`schema at %s has "minItems" above "maxItems"`, path)
	}
	item, err := c.value(items, path+".items", depth+1)
	if err != nil {
		return "", err
	}
	name := c.fresh("array")
	if hasMax && maxItems == 0 {
		c.add(name, join(lit("["), c.ws(), lit("]")))
		return name, nil
	}
	item = join(item, c.ws())
	// The first item, then the rest as ("," item) repeated: at least
	// minItems-1 more and at most maxItems-1.
	rest := "(" + join(lit(","), c.ws(), item) + ")"
	lo := max(minItems-1, 0)
	switch {
	case !hasMax && lo == 0:
		rest += "*"
	case !hasMax:
		rest += fmt.Sprintf("{%d,}", lo)
	case lo == maxItems-1:
		if lo == 0 {
			rest = ""
		} else {
			rest += fmt.Sprintf("{%d}", lo)
		}
	default:
		rest += fmt.Sprintf("{%d,%d}", lo, maxItems-1)
	}
	body := join(item, rest)
	if minItems == 0 {
		body = "(" + body + ")?"
	}
	c.add(name, join(lit("["), c.ws(), body, lit("]")))
	return name, nil
}

// maxCount bounds minItems/maxItems: each count expands into grammar rules.
const maxCount = 1024

// count reads a non-negative integer keyword.
func count(schema map[string]any, name, path string) (int, bool, error) {
	raw, ok := schema[name]
	if !ok {
		return 0, false, nil
	}
	var n int64
	var err error
	switch v := raw.(type) {
	case json.Number:
		n, err = v.Int64()
	case float64:
		n = int64(v)
		if float64(n) != v {
			err = errors.New("not an integer")
		}
	default:
		err = errors.New("not a number")
	}
	if err != nil || n < 0 {
		return 0, false, fmt.Errorf(`schema at %s has a %q that is not a non-negative integer`, path, name)
	}
	if n > maxCount {
		return 0, false, fmt.Errorf(`schema at %s has a %q above %d`, path, name, maxCount)
	}
	return int(n), true, nil
}

func (c *compiler) enum(raw any, path string, types []string) (string, error) {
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
		// A value must satisfy both "enum" and "type", so one outside the
		// type is unreachable and dropping it is exact.
		if !matchesTypes(v, types) {
			continue
		}
		raw, err := canonicalLiteral(v)
		if err != nil {
			return "", fmt.Errorf(`schema at %s has an "enum" value that cannot be encoded: %v`, path, err)
		}
		lit := lit(string(raw))
		if !seen[lit] {
			seen[lit] = true
			alts = append(alts, lit)
		}
	}
	if len(alts) == 0 {
		return "", fmt.Errorf(`schema at %s has no "enum" value that matches "type" %v`, path, types)
	}
	name := c.fresh("enum")
	c.add(name, strings.Join(alts, " | "))
	return name, nil
}

// canonicalLiteral encodes an enum or const value in the canonical form the
// grammars produce: objects and arrays compact with sorted members, so a
// structured value is one fixed literal.
func canonicalLiteral(v any) ([]byte, error) {
	switch x := v.(type) {
	case map[string]any:
		names := make([]string, 0, len(x))
		for k := range x {
			names = append(names, k)
		}
		sort.Strings(names)
		out := []byte{'{'}
		for i, k := range names {
			if i > 0 {
				out = append(out, ',')
			}
			out = appendQuoted(out, k)
			out = append(out, ':')
			sub, err := canonicalLiteral(x[k])
			if err != nil {
				return nil, err
			}
			out = append(out, sub...)
		}
		return append(out, '}'), nil
	case []any:
		out := []byte{'['}
		for i, e := range x {
			if i > 0 {
				out = append(out, ',')
			}
			sub, err := canonicalLiteral(e)
			if err != nil {
				return nil, err
			}
			out = append(out, sub...)
		}
		return append(out, ']'), nil
	}
	return marshalLiteral(v)
}

// declaredTypes returns the type names beside an enum or const (none means
// unconstrained) or the members of a type array.
func declaredTypes(schema map[string]any, path string) ([]string, error) {
	raw, ok := schema["type"]
	if !ok {
		return nil, nil
	}
	switch value := raw.(type) {
	case string:
		return []string{value}, nil
	case []any:
		if len(value) == 0 {
			return nil, fmt.Errorf(`schema at %s has an empty "type" array`, path)
		}
		types := make([]string, 0, len(value))
		for _, item := range value {
			typ, ok := item.(string)
			if !ok {
				return nil, fmt.Errorf(`schema at %s has unsupported "type" %v: only type names are supported`, path, raw)
			}
			types = append(types, typ)
		}
		return types, nil
	}
	return nil, fmt.Errorf(`schema at %s has unsupported "type" %v: only type names are supported`, path, raw)
}

// matchesTypes reports whether one scalar value satisfies any declared type;
// an empty list accepts any scalar.
func matchesTypes(v any, types []string) bool {
	if len(types) == 0 {
		return true
	}
	for _, typ := range types {
		if matchesType(v, typ) {
			return true
		}
	}
	return false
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
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "array":
		_, ok := v.([]any)
		return ok
	case "number":
		switch v.(type) {
		case json.Number, float64:
			return true
		}
		return false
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
	"$comment": true, "deprecated": true, "readOnly": true, "writeOnly": true,
	"$schema": true, "$defs": true, "definitions": true, "$id": true, "$anchor": true,
	// OpenAPI's discriminator only names the tag property; exclusivity is
	// checked on the branches themselves (exclusiveBranches).
	"discriminator": true,
}

var (
	objectKeywords = keywords("type", "properties", "required", "additionalProperties")
	arrayKeywords  = keywords("type", "items", "minItems", "maxItems")
	// Scalar keywords differ per type: a pattern only constrains strings and
	// integer bounds are the only numeric range a grammar expresses cheaply.
	stringKeywords  = keywords("type", "pattern", "format")
	numberKeywords  = keywords("type", "minimum")
	integerKeywords = keywords("type", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
	scalarKeywords  = keywords("type")
	enumKeywords    = keywords("type", "enum", "const")
	anyOfKeywords   = keywords("anyOf")
	oneOfKeywords   = keywords("oneOf")
	allKeywords     = keywords("type", "properties", "required", "additionalProperties",
		"items", "minItems", "maxItems", "enum", "const", "pattern", "format", "anyOf", "oneOf",
		"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
)

// typeKeywords validates the keywords that can constrain one declared type.
var typeKeywords = map[string]map[string]bool{
	"object":  objectKeywords,
	"array":   arrayKeywords,
	"string":  stringKeywords,
	"number":  numberKeywords,
	"integer": integerKeywords,
	"boolean": scalarKeywords,
	"null":    scalarKeywords,
}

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
	return string(appendQuoted(nil, s))
}

// appendQuoted appends s as a JSON string with the minimal escapes: quote,
// backslash and control characters. Unlike encoding/json it leaves <, >, &,
// U+2028 and U+2029 raw, so a literal is the text a model naturally writes.
// Invalid UTF-8 becomes U+FFFD, as in encoding/json.
func appendQuoted(b []byte, s string) []byte {
	const hex = "0123456789abcdef"
	b = append(b, '"')
	for _, r := range strings.ToValidUTF8(s, "\uFFFD") {
		switch {
		case r == '"' || r == '\\':
			b = append(b, '\\', byte(r))
		case r == '\n':
			b = append(b, '\\', 'n')
		case r == '\r':
			b = append(b, '\\', 'r')
		case r == '\t':
			b = append(b, '\\', 't')
		case r < 0x20:
			b = append(b, '\\', 'u', '0', '0', hex[r>>4], hex[r&0xF])
		default:
			b = utf8.AppendRune(b, r)
		}
	}
	return append(b, '"')
}

// marshalLiteral encodes an enum or const scalar as compact JSON, strings
// through appendQuoted.
func marshalLiteral(v any) ([]byte, error) {
	if s, ok := v.(string); ok {
		return appendQuoted(nil, s), nil
	}
	return json.Marshal(v)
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
