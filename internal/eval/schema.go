package eval

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"regexp"
	"sort"
	"strings"
)

// jsonSchema is a compiled subset of JSON Schema. Suites use a small,
// deterministic vocabulary so validation needs no third-party dependency and
// unsupported keywords fail at load time instead of being ignored.
type jsonSchema struct {
	root *schemaNode
}

type schemaNode struct {
	allow *bool // boolean schema: true accepts anything, false nothing

	types []string
	// properties, required and additionalProperties apply to objects.
	properties           map[string]*schemaNode
	required             []string
	additionalProperties *schemaNode // nil: allowed
	propertyOrder        []string
	// items, minItems, maxItems and uniqueItems apply to arrays.
	items       *schemaNode
	minItems    *int
	maxItems    *int
	uniqueItems bool
	// Strings.
	minLength *int
	maxLength *int
	pattern   *regexp.Regexp
	// Numbers (exact decimal values, never float64).
	minimum      *jsonDecimal
	maximum      *jsonDecimal
	exclusiveMin *jsonDecimal
	exclusiveMax *jsonDecimal
	// Constants and combinators.
	enum          []any
	hasEnum       bool
	constVal      any
	hasConst      bool
	anyOf         []*schemaNode
	oneOf         []*schemaNode
	allOf         []*schemaNode
	not           *schemaNode
	minProperties *int
	maxProperties *int
}

var annotationKeywords = map[string]bool{
	"$schema": true, "$id": true, "title": true, "description": true,
	"default": true, "examples": true, "$comment": true,
}

var schemaKeywords = map[string]bool{
	"type": true, "properties": true, "required": true, "additionalProperties": true,
	"items": true, "minItems": true, "maxItems": true, "uniqueItems": true,
	"minLength": true, "maxLength": true, "pattern": true,
	"minimum": true, "maximum": true, "exclusiveMinimum": true, "exclusiveMaximum": true,
	"enum": true, "const": true, "anyOf": true, "oneOf": true, "allOf": true, "not": true,
	"minProperties": true, "maxProperties": true,
}

// compileSchema parses raw JSON Schema bytes and checks that every keyword is
// supported. where names the schema location in errors.
func compileSchema(raw []byte, where string) (*jsonSchema, error) {
	v, err := decodeJSONValue(raw)
	if err != nil {
		return nil, fmt.Errorf("%s: invalid JSON Schema: %w", where, err)
	}
	node, err := compileNode(v, where)
	if err != nil {
		return nil, err
	}
	return &jsonSchema{root: node}, nil
}

func decodeJSONValue(raw []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		if err == nil {
			return nil, fmt.Errorf("unexpected trailing data")
		}
		return nil, err
	}
	return v, nil
}

func compileNode(v any, where string) (*schemaNode, error) {
	switch x := v.(type) {
	case bool:
		return &schemaNode{allow: &x}, nil
	case map[string]any:
		n := &schemaNode{}
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, key := range keys {
			val := x[key]
			kw := where + "." + key
			if annotationKeywords[key] {
				continue
			}
			if !schemaKeywords[key] {
				return nil, fmt.Errorf("%s: unsupported JSON Schema keyword %q (supported: %s)", kw, key, strings.Join(schemaKeyNames(), ", "))
			}
			switch key {
			case "type":
				types, err := schemaTypes(val, kw)
				if err != nil {
					return nil, err
				}
				n.types = types
			case "properties":
				props, ok := val.(map[string]any)
				if !ok {
					return nil, fmt.Errorf("%s: must be an object", kw)
				}
				n.properties = make(map[string]*schemaNode, len(props))
				names := make([]string, 0, len(props))
				for name := range props {
					names = append(names, name)
				}
				sort.Strings(names)
				for _, name := range names {
					child, err := compileNode(props[name], kw+"."+name)
					if err != nil {
						return nil, err
					}
					n.properties[name] = child
					n.propertyOrder = append(n.propertyOrder, name)
				}
			case "required":
				list, err := stringList(val, kw)
				if err != nil {
					return nil, err
				}
				n.required = list
			case "additionalProperties":
				child, err := compileNode(val, kw)
				if err != nil {
					return nil, err
				}
				n.additionalProperties = child
			case "items":
				child, err := compileNode(val, kw)
				if err != nil {
					return nil, err
				}
				n.items = child
			case "minItems":
				i, err := schemaInt(val, kw)
				if err != nil {
					return nil, err
				}
				n.minItems = &i
			case "maxItems":
				i, err := schemaInt(val, kw)
				if err != nil {
					return nil, err
				}
				n.maxItems = &i
			case "uniqueItems":
				b, ok := val.(bool)
				if !ok {
					return nil, fmt.Errorf("%s: must be a boolean", kw)
				}
				n.uniqueItems = b
			case "minLength":
				i, err := schemaInt(val, kw)
				if err != nil {
					return nil, err
				}
				n.minLength = &i
			case "maxLength":
				i, err := schemaInt(val, kw)
				if err != nil {
					return nil, err
				}
				n.maxLength = &i
			case "pattern":
				s, ok := val.(string)
				if !ok {
					return nil, fmt.Errorf("%s: must be a string", kw)
				}
				re, err := regexp.Compile(s)
				if err != nil {
					return nil, fmt.Errorf("%s: invalid pattern: %w", kw, err)
				}
				n.pattern = re
			case "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum":
				d, err := schemaDecimal(val, kw)
				if err != nil {
					return nil, err
				}
				switch key {
				case "minimum":
					n.minimum = &d
				case "maximum":
					n.maximum = &d
				case "exclusiveMinimum":
					n.exclusiveMin = &d
				case "exclusiveMaximum":
					n.exclusiveMax = &d
				}
			case "enum":
				list, ok := val.([]any)
				if !ok {
					return nil, fmt.Errorf("%s: must be an array", kw)
				}
				n.enum, n.hasEnum = list, true
			case "const":
				n.constVal, n.hasConst = val, true
			case "anyOf", "oneOf", "allOf":
				list, ok := val.([]any)
				if !ok || len(list) == 0 {
					return nil, fmt.Errorf("%s: must be a non-empty array of schemas", kw)
				}
				children := make([]*schemaNode, len(list))
				for i, item := range list {
					child, err := compileNode(item, fmt.Sprintf("%s[%d]", kw, i))
					if err != nil {
						return nil, err
					}
					children[i] = child
				}
				switch key {
				case "anyOf":
					n.anyOf = children
				case "oneOf":
					n.oneOf = children
				case "allOf":
					n.allOf = children
				}
			case "not":
				child, err := compileNode(val, kw)
				if err != nil {
					return nil, err
				}
				n.not = child
			case "minProperties":
				i, err := schemaInt(val, kw)
				if err != nil {
					return nil, err
				}
				n.minProperties = &i
			case "maxProperties":
				i, err := schemaInt(val, kw)
				if err != nil {
					return nil, err
				}
				n.maxProperties = &i
			}
		}
		return n, nil
	default:
		return nil, fmt.Errorf("%s: schema must be an object or boolean", where)
	}
}

func schemaKeyNames() []string {
	out := make([]string, 0, len(schemaKeywords))
	for k := range schemaKeywords {
		out = append(out, k)
	}
	out = append(out, "$schema", "title", "description")
	sort.Strings(out)
	return out
}

func schemaTypes(val any, where string) ([]string, error) {
	valid := map[string]bool{"object": true, "array": true, "string": true, "number": true, "integer": true, "boolean": true, "null": true}
	var names []string
	switch x := val.(type) {
	case string:
		names = []string{x}
	case []any:
		for _, item := range x {
			s, ok := item.(string)
			if !ok {
				return nil, fmt.Errorf("%s: type entries must be strings", where)
			}
			names = append(names, s)
		}
		if len(names) == 0 {
			return nil, fmt.Errorf("%s: type array must not be empty", where)
		}
	default:
		return nil, fmt.Errorf("%s: must be a type name or an array of type names", where)
	}
	for _, name := range names {
		if !valid[name] {
			return nil, fmt.Errorf("%s: unknown type %q", where, name)
		}
	}
	return names, nil
}

func stringList(val any, where string) ([]string, error) {
	list, ok := val.([]any)
	if !ok {
		return nil, fmt.Errorf("%s: must be an array of strings", where)
	}
	out := make([]string, len(list))
	for i, item := range list {
		s, ok := item.(string)
		if !ok {
			return nil, fmt.Errorf("%s[%d]: must be a string", where, i)
		}
		out[i] = s
	}
	return out, nil
}

var maxSchemaIntDecimal = jsonDecimal{digits: "2147483647"}

func schemaInt(val any, where string) (int, error) {
	if !isJSONNumber(val) {
		return 0, fmt.Errorf("%s: must be a non-negative integer", where)
	}
	d, ok := toJSONDecimal(val)
	if !ok {
		return 0, fmt.Errorf("%s: must be a non-negative integer", where)
	}
	if !d.isInt() || (d.neg && d.digits != "") {
		return 0, fmt.Errorf("%s: must be a non-negative integer", where)
	}
	if d.cmp(maxSchemaIntDecimal) > 0 || (d.expBig != nil && d.expBig.Sign() > 0) {
		return 0, fmt.Errorf("%s: integer %s is out of range (max %d)", where, d.String(), math.MaxInt32)
	}
	if d.digits == "" {
		return 0, nil
	}
	var n int64
	for i := 0; i < len(d.digits); i++ {
		n = n*10 + int64(d.digits[i]-'0')
	}
	for i := int64(0); i < d.exp; i++ {
		n *= 10
	}
	return int(n), nil
}

func schemaDecimal(val any, where string) (jsonDecimal, error) {
	if !isJSONNumber(val) {
		return jsonDecimal{}, fmt.Errorf("%s: must be a number", where)
	}
	d, ok := toJSONDecimal(val)
	if !ok {
		return jsonDecimal{}, fmt.Errorf("%s: must be a number", where)
	}
	return d, nil
}

// Validate checks v (decoded with json.Number numbers) against the schema.
func (s *jsonSchema) Validate(v any) error {
	return validateNode(s.root, v, "$")
}

// containerExtractionAllowed reports whether a root schema can accept a JSON
// container and therefore permits extracting a fenced or embedded container
// from prose. Non-container schemas require the whole trimmed output to be one
// JSON value; mixed container+scalar unions extract only container candidates
// so fenced scalars are rejected consistently while fenced/prose containers
// still pass.
func (s *jsonSchema) containerExtractionAllowed() bool {
	shape := nodeDeclaredShapes(s.root)
	if shape&shapeObject != 0 {
		return true
	}
	return shape&shapeArray != 0 && shape&shapeScalar != 0
}

// extractionShape is the set of top-level JSON shapes the root schema accepts
// when embedded values may be pulled from prose. A schema restricted to
// objects skips array candidates before it, while a union that also accepts
// scalars or arrays keeps accepting those shapes.
func (s *jsonSchema) extractionShape() jsonShape {
	return nodeAcceptedShapes(s.root)
}

func shapeForTypeName(t string) jsonShape {
	switch t {
	case "object":
		return shapeObject
	case "array":
		return shapeArray
	case "string", "number", "integer", "boolean", "null":
		return shapeScalar
	}
	return shapeAny
}

func shapeForJSONValue(v any) jsonShape {
	switch v.(type) {
	case map[string]any:
		return shapeObject
	case []any:
		return shapeArray
	case nil, bool, string, json.Number, float64, float32, int, int64, int32:
		return shapeScalar
	}
	return shapeAny
}

// nodeAcceptedShapes approximates the top-level shapes a schema node accepts.
// Type-specific keywords are intersected with type/const/enum/combinators.
// Untyped keyword-only and not-only nodes contribute shapeAny here so unions
// do not drop shapes their validation accepts; extraction eligibility is
// decided separately by nodeDeclaredShapes.
func nodeAcceptedShapes(n *schemaNode) jsonShape {
	if n == nil || n.allow != nil {
		return shapeAny
	}
	mask := shapeAny
	if len(n.types) > 0 {
		mask = 0
		for _, t := range n.types {
			mask |= shapeForTypeName(t)
		}
	}
	if n.hasEnum {
		enumMask := jsonShape(0)
		for _, v := range n.enum {
			enumMask |= shapeForJSONValue(v)
		}
		mask &= enumMask
	}
	if n.hasConst {
		mask &= shapeForJSONValue(n.constVal)
	}
	for _, child := range n.allOf {
		mask &= nodeAcceptedShapes(child)
	}
	if len(n.anyOf) > 0 || len(n.oneOf) > 0 {
		union := jsonShape(0)
		for _, child := range n.anyOf {
			union |= nodeAcceptedShapes(child)
		}
		for _, child := range n.oneOf {
			union |= nodeAcceptedShapes(child)
		}
		mask &= union
	}
	return mask
}

// nodeDeclaredShapes reports the top-level shapes a node positively declares
// for embedded container extraction. Untyped keyword-only and not-only schemas
// declare no extractable shape, so they keep whole-document parsing; empty
// schemas still allow container extraction. Combinators combine only positive
// child declarations.
func nodeDeclaredShapes(n *schemaNode) jsonShape {
	if n == nil || n.allow != nil {
		return shapeAny
	}
	mask := shapeAny
	explicit := false
	if len(n.types) > 0 {
		explicit = true
		mask = 0
		for _, t := range n.types {
			mask |= shapeForTypeName(t)
		}
	}
	if n.hasEnum {
		explicit = true
		enumMask := jsonShape(0)
		for _, v := range n.enum {
			enumMask |= shapeForJSONValue(v)
		}
		mask &= enumMask
	}
	if n.hasConst {
		explicit = true
		mask &= shapeForJSONValue(n.constVal)
	}
	hasCombinator := len(n.allOf) > 0 || len(n.anyOf) > 0 || len(n.oneOf) > 0
	if !explicit && !hasCombinator {
		objectKeywords := n.properties != nil || len(n.required) > 0 || n.additionalProperties != nil || n.minProperties != nil || n.maxProperties != nil
		arrayKeywords := n.items != nil || n.minItems != nil || n.maxItems != nil || n.uniqueItems
		scalarKeywords := n.minLength != nil || n.maxLength != nil || n.pattern != nil ||
			n.minimum != nil || n.maximum != nil || n.exclusiveMin != nil || n.exclusiveMax != nil
		switch {
		case objectKeywords:
			return shapeObject
		case scalarKeywords || arrayKeywords || n.not != nil:
			return 0
		default:
			return shapeAny
		}
	}
	positiveCombinator := false
	if len(n.allOf) > 0 {
		all := shapeAny
		anyPositive := false
		for _, child := range n.allOf {
			d := nodeDeclaredShapes(child)
			if d == 0 {
				continue
			}
			anyPositive = true
			all &= d
		}
		if anyPositive {
			mask &= all
			positiveCombinator = true
		}
	}
	if len(n.anyOf) > 0 || len(n.oneOf) > 0 {
		union := jsonShape(0)
		for _, child := range n.anyOf {
			union |= nodeDeclaredShapes(child)
		}
		for _, child := range n.oneOf {
			union |= nodeDeclaredShapes(child)
		}
		if union != 0 {
			mask &= union
			positiveCombinator = true
		}
	}
	if !explicit && !positiveCombinator {
		mask = 0
	}
	return mask
}

// validateStrictArgs enforces closed-world argument keys for a tool_call check
// with strict_args: every object key must be declared in the schema's
// properties at that level. Unlike additionalProperties: false in the schema,
// this rejects undeclared keys even when the schema leaves
// additionalProperties open. Declared properties, array items, allOf children
// and combinators are checked recursively: properties declared by any
// applicable schema (allOf branches, and anyOf/oneOf branches that validate the
// value) are accepted, and the matching subschemas constrain nested keys.
func validateStrictArgs(n *schemaNode, v any, path string) error {
	return strictCheckNodes([]*schemaNode{n}, v, path)
}

func strictCheckNodes(nodes []*schemaNode, v any, path string) error {
	switch x := v.(type) {
	case []any:
		applicable := constrainedStrictNodes(nodes, v, path)
		if len(applicable) == 0 {
			return nil
		}
		var itemNodes []*schemaNode
		for _, n := range applicable {
			if n.items != nil {
				itemNodes = append(itemNodes, n.items)
			}
		}
		if len(itemNodes) == 0 {
			return nil
		}
		for i, item := range x {
			if err := strictCheckNodes(itemNodes, item, fmt.Sprintf("%s[%d]", path, i)); err != nil {
				return err
			}
		}
		return nil
	case map[string]any:
		applicable := constrainedStrictNodes(nodes, v, path)
		if len(applicable) == 0 {
			return nil
		}
		props := map[string][]*schemaNode{}
		for _, n := range applicable {
			for key, child := range n.properties {
				props[key] = append(props[key], child)
			}
		}
		for _, key := range sortedObjectKeys(x) {
			children, ok := props[key]
			if !ok {
				return fmt.Errorf("%s.%s: undeclared argument", path, key)
			}
			if err := strictCheckNodes(children, x[key], path+"."+key); err != nil {
				return err
			}
		}
		return nil
	default:
		return nil
	}
}

// constrainedStrictNodes returns the applicable nodes that actually constrain
// the value. Boolean true and empty schema nodes are unconstrained: values
// below them are not subject to closed-world key checks.
func constrainedStrictNodes(nodes []*schemaNode, v any, path string) []*schemaNode {
	applicable := expandStrictNodes(nodes, v, path)
	out := make([]*schemaNode, 0, len(applicable))
	for _, n := range applicable {
		if !schemaNodeUnconstrained(n) {
			out = append(out, n)
		}
	}
	return out
}

func schemaNodeUnconstrained(n *schemaNode) bool {
	if n == nil {
		return true
	}
	if n.allow != nil {
		return *n.allow
	}
	if len(n.types) > 0 || n.hasEnum || n.hasConst || n.not != nil {
		return false
	}
	if len(n.properties) > 0 || len(n.required) > 0 || n.additionalProperties != nil || n.items != nil {
		return false
	}
	if n.minItems != nil && *n.minItems > 0 {
		return false
	}
	if n.maxItems != nil || n.uniqueItems {
		return false
	}
	if n.minLength != nil && *n.minLength > 0 {
		return false
	}
	if n.maxLength != nil || n.pattern != nil {
		return false
	}
	if n.minimum != nil || n.maximum != nil || n.exclusiveMin != nil || n.exclusiveMax != nil {
		return false
	}
	if n.minProperties != nil && *n.minProperties > 0 {
		return false
	}
	if n.maxProperties != nil {
		return false
	}
	for _, child := range n.allOf {
		if !schemaNodeUnconstrained(child) {
			return false
		}
	}
	if len(n.anyOf) > 0 {
		unconstrained := false
		for _, child := range n.anyOf {
			if schemaNodeUnconstrained(child) {
				unconstrained = true
				break
			}
		}
		if !unconstrained {
			return false
		}
	}
	if len(n.oneOf) > 0 {
		unconstrained := false
		for _, child := range n.oneOf {
			if schemaNodeUnconstrained(child) {
				unconstrained = true
				break
			}
		}
		if !unconstrained {
			return false
		}
	}
	return true
}

// expandStrictNodes returns every schema node that applies to v: each node
// itself, all of its allOf children, and only the anyOf/oneOf branches that
// validate v.
func expandStrictNodes(nodes []*schemaNode, v any, path string) []*schemaNode {
	out := make([]*schemaNode, 0, len(nodes))
	seen := make(map[*schemaNode]bool, len(nodes))
	var walk func(n *schemaNode)
	walk = func(n *schemaNode) {
		if n == nil || seen[n] {
			return
		}
		seen[n] = true
		out = append(out, n)
		if schemaNodeUnconstrained(n) {
			return
		}
		if n.allow != nil {
			return
		}
		for _, child := range n.allOf {
			walk(child)
		}
		for _, child := range n.anyOf {
			if validateNode(child, v, path) == nil {
				walk(child)
			}
		}
		for _, child := range n.oneOf {
			if validateNode(child, v, path) == nil {
				walk(child)
			}
		}
	}
	for _, n := range nodes {
		walk(n)
	}
	return out
}

func sortedObjectKeys(obj map[string]any) []string {
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func validateNode(n *schemaNode, v any, path string) error {
	if n == nil {
		return nil
	}
	if n.allow != nil {
		if !*n.allow {
			return fmt.Errorf("%s: schema does not allow any value", path)
		}
		return nil
	}
	if len(n.types) > 0 && !matchesAnyType(n.types, v) {
		return fmt.Errorf("%s: expected %s, got %s", path, strings.Join(n.types, " or "), jsonTypeName(v))
	}
	if n.hasConst && !jsonValuesEqual(n.constVal, v) {
		return fmt.Errorf("%s: expected %s, got %s", path, jsonCompact(n.constVal), jsonCompact(v))
	}
	if n.hasEnum {
		matched := false
		for _, e := range n.enum {
			if jsonValuesEqual(e, v) {
				matched = true
				break
			}
		}
		if !matched {
			return fmt.Errorf("%s: value %s is not one of %s", path, jsonCompact(v), jsonCompact(n.enum))
		}
	}
	if obj, ok := v.(map[string]any); ok {
		if n.minProperties != nil && len(obj) < *n.minProperties {
			return fmt.Errorf("%s: expected at least %d properties, got %d", path, *n.minProperties, len(obj))
		}
		if n.maxProperties != nil && len(obj) > *n.maxProperties {
			return fmt.Errorf("%s: expected at most %d properties, got %d", path, *n.maxProperties, len(obj))
		}
		for _, req := range n.required {
			if _, ok := obj[req]; !ok {
				return fmt.Errorf("%s: missing required property %q", path, req)
			}
		}
		keys := make([]string, 0, len(obj))
		for k := range obj {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			childPath := path + "." + k
			if child, ok := n.properties[k]; ok {
				if err := validateNode(child, obj[k], childPath); err != nil {
					return err
				}
				continue
			}
			if n.additionalProperties != nil {
				if n.additionalProperties.allow != nil && !*n.additionalProperties.allow {
					return fmt.Errorf("%s: additional property not allowed", childPath)
				}
				if err := validateNode(n.additionalProperties, obj[k], childPath); err != nil {
					return err
				}
			}
		}
	}
	if arr, ok := v.([]any); ok {
		if n.minItems != nil && len(arr) < *n.minItems {
			return fmt.Errorf("%s: expected at least %d items, got %d", path, *n.minItems, len(arr))
		}
		if n.maxItems != nil && len(arr) > *n.maxItems {
			return fmt.Errorf("%s: expected at most %d items, got %d", path, *n.maxItems, len(arr))
		}
		if n.uniqueItems {
			for i := range arr {
				for j := i + 1; j < len(arr); j++ {
					if jsonValuesEqual(arr[i], arr[j]) {
						return fmt.Errorf("%s[%d]: duplicate item %s", path, j, jsonCompact(arr[j]))
					}
				}
			}
		}
		if n.items != nil {
			for i, item := range arr {
				if err := validateNode(n.items, item, fmt.Sprintf("%s[%d]", path, i)); err != nil {
					return err
				}
			}
		}
	}
	if s, ok := v.(string); ok {
		length := len([]rune(s))
		if n.minLength != nil && length < *n.minLength {
			return fmt.Errorf("%s: expected length >= %d, got %d", path, *n.minLength, length)
		}
		if n.maxLength != nil && length > *n.maxLength {
			return fmt.Errorf("%s: expected length <= %d, got %d", path, *n.maxLength, length)
		}
		if n.pattern != nil && !n.pattern.MatchString(s) {
			return fmt.Errorf("%s: string %q does not match pattern %q", path, s, n.pattern.String())
		}
	}
	if isJSONNumber(v) {
		got := numberDisplay(v)
		if d, ok := toJSONDecimal(v); ok {
			if n.minimum != nil && d.cmp(*n.minimum) < 0 {
				return fmt.Errorf("%s: expected >= %v, got %v", path, *n.minimum, got)
			}
			if n.maximum != nil && d.cmp(*n.maximum) > 0 {
				return fmt.Errorf("%s: expected <= %v, got %v", path, *n.maximum, got)
			}
			if n.exclusiveMin != nil && d.cmp(*n.exclusiveMin) <= 0 {
				return fmt.Errorf("%s: expected > %v, got %v", path, *n.exclusiveMin, got)
			}
			if n.exclusiveMax != nil && d.cmp(*n.exclusiveMax) >= 0 {
				return fmt.Errorf("%s: expected < %v, got %v", path, *n.exclusiveMax, got)
			}
		}
	}
	if len(n.allOf) > 0 {
		for i, child := range n.allOf {
			if err := validateNode(child, v, path); err != nil {
				return fmt.Errorf("allOf[%d]: %w", i, err)
			}
		}
	}
	if len(n.anyOf) > 0 {
		matched := false
		for _, child := range n.anyOf {
			if validateNode(child, v, path) == nil {
				matched = true
				break
			}
		}
		if !matched {
			return fmt.Errorf("%s: value does not match any of the anyOf schemas", path)
		}
	}
	if len(n.oneOf) > 0 {
		count := 0
		for _, child := range n.oneOf {
			if validateNode(child, v, path) == nil {
				count++
			}
		}
		if count != 1 {
			return fmt.Errorf("%s: value matched %d of the oneOf schemas, want exactly 1", path, count)
		}
	}
	if n.not != nil && validateNode(n.not, v, path) == nil {
		return fmt.Errorf("%s: value must not match the 'not' schema", path)
	}
	return nil
}

func matchesAnyType(types []string, v any) bool {
	for _, t := range types {
		if matchesType(t, v) {
			return true
		}
	}
	return false
}

func matchesType(t string, v any) bool {
	switch t {
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "array":
		_, ok := v.([]any)
		return ok
	case "string":
		_, ok := v.(string)
		return ok
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "null":
		return v == nil
	case "number":
		return isJSONNumber(v)
	case "integer":
		if !isJSONNumber(v) {
			return false
		}
		d, ok := toJSONDecimal(v)
		return ok && d.isInt()
	}
	return false
}

func isJSONNumber(v any) bool {
	switch v.(type) {
	case json.Number, float64, float32, int, int64, int32:
		return true
	}
	return false
}

func jsonTypeName(v any) string {
	switch x := v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case string:
		return "string"
	case map[string]any:
		return "object"
	case []any:
		return "array"
	case json.Number:
		if d, ok := toJSONDecimal(x); ok && d.isInt() {
			return "integer"
		}
		return "number"
	case float64, float32, int, int64, int32:
		return "number"
	}
	return fmt.Sprintf("%T", v)
}

func toFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	case float64:
		return x, true
	case float32:
		return float64(x), true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	case int32:
		return float64(x), true
	}
	return 0, false
}

func numberDisplay(v any) any {
	if x, ok := v.(json.Number); ok {
		return x.String()
	}
	if f, ok := toFloat(v); ok {
		return f
	}
	return v
}

func jsonCompact(v any) string {
	raw, err := json.Marshal(v)
	if err != nil {
		return fmt.Sprintf("%v", v)
	}
	return string(raw)
}

// jsonValuesEqual compares two decoded JSON values with JSON Schema equality:
// numbers compare numerically, objects compare by key set, arrays element-wise.
func jsonValuesEqual(a, b any) bool {
	if isJSONNumber(a) {
		if !isJSONNumber(b) {
			return false
		}
		if da, oka := toJSONDecimal(a); oka {
			if db, okb := toJSONDecimal(b); okb {
				return da.cmp(db) == 0
			}
		}
		fa, oka := toFloat(a)
		fb, okb := toFloat(b)
		return oka && okb && fa == fb
	}
	switch x := a.(type) {
	case nil:
		return b == nil
	case bool:
		y, ok := b.(bool)
		return ok && x == y
	case string:
		y, ok := b.(string)
		return ok && x == y
	case []any:
		y, ok := b.([]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for i := range x {
			if !jsonValuesEqual(x[i], y[i]) {
				return false
			}
		}
		return true
	case map[string]any:
		y, ok := b.(map[string]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for k, av := range x {
			bv, ok := y[k]
			if !ok || !jsonValuesEqual(av, bv) {
				return false
			}
		}
		return true
	}
	return false
}
