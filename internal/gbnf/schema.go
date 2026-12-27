package gbnf

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"slices"
	"sort"
	"strconv"
)

// Schema returns a GBNF document whose root accepts one JSON value matching
// the schema, under the same subset as tool arguments. Unlike tool calls,
// object members follow the schema's declared property order (a schema may
// put "reasoning" before "answer" on purpose), and it admits formatting
// whitespace: up to
// maxSpace bytes between structural tokens and one byte before a value,
// GoInfer's bounds, so a model can pretty-print as it was trained to. It is
// the grammar for response_format json_schema.
func Schema(raw json.RawMessage) (string, error) {
	if len(raw) == 0 {
		return "", fmt.Errorf("gbnf: empty schema")
	}
	schema, order, err := decodeOrdered(raw)
	if err != nil {
		return "", fmt.Errorf("gbnf: %w", err)
	}
	c := newCompiler()
	c.spaced, c.order = true, order
	c.root, c.active, c.refs = schema, map[string]bool{}, map[string]string{}
	value, err := c.value(schema, "schema", 0)
	if err != nil {
		return "", fmt.Errorf("gbnf: %w", err)
	}
	c.add("root", join(c.sp(), value))
	return c.render(), nil
}

// CanonicalSchema returns a GBNF document whose root accepts exactly
// Canonical(doc) for every document Schema accepts: compact, members sorted.
// It validates a response by value, whatever its formatting and order.
func CanonicalSchema(raw json.RawMessage) (string, error) {
	if len(raw) == 0 {
		return "", fmt.Errorf("gbnf: empty schema")
	}
	schema, err := decodeSchema(raw)
	if err != nil {
		return "", fmt.Errorf("gbnf: %w", err)
	}
	c := newCompiler()
	c.root, c.active, c.refs = schema, map[string]bool{}, map[string]string{}
	value, err := c.value(schema, "schema", 0)
	if err != nil {
		return "", fmt.Errorf("gbnf: %w", err)
	}
	c.add("root", value)
	return c.render(), nil
}

// memberOrder returns an object's property names in declared order when the
// document recorded one, otherwise sorted.
func (c *compiler) memberOrder(schema map[string]any, props map[string]map[string]any) []string {
	names := make([]string, 0, len(props))
	if raw, ok := schema["properties"].(map[string]any); ok && c.order != nil {
		for _, name := range c.order[reflect.ValueOf(raw).Pointer()] {
			if _, ok := props[name]; ok && !slices.Contains(names, name) {
				names = append(names, name)
			}
		}
		if len(names) == len(props) {
			return names
		}
		names = names[:0]
	}
	for name := range props {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// decodeOrdered decodes a schema like decodeSchema and also records the key
// order of every object, keyed by the identity of its map.
func decodeOrdered(raw json.RawMessage) (map[string]any, map[uintptr][]string, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	order := map[uintptr][]string{}
	v, err := orderedValue(dec, order, 0)
	if err != nil {
		return nil, nil, fmt.Errorf("parse schema: %w", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, nil, errors.New("parse schema: unexpected data after the schema")
	}
	schema, ok := v.(map[string]any)
	if !ok {
		return nil, nil, errors.New("parse schema: not an object")
	}
	return schema, order, nil
}

func orderedValue(dec *json.Decoder, order map[uintptr][]string, depth int) (any, error) {
	if depth > 1000 {
		return nil, errors.New("schema nests too deeply")
	}
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	d, ok := tok.(json.Delim)
	if !ok {
		return tok, nil
	}
	if d == '[' {
		list := []any{}
		for dec.More() {
			v, err := orderedValue(dec, order, depth+1)
			if err != nil {
				return nil, err
			}
			list = append(list, v)
		}
		_, err := dec.Token()
		return list, err
	}
	obj := map[string]any{}
	var keys []string
	for dec.More() {
		key, err := dec.Token()
		if err != nil {
			return nil, err
		}
		v, err := orderedValue(dec, order, depth+1)
		if err != nil {
			return nil, err
		}
		name := key.(string)
		if _, dup := obj[name]; !dup {
			keys = append(keys, name)
		}
		obj[name] = v
	}
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	order[reflect.ValueOf(obj).Pointer()] = keys
	return obj, nil
}

// maxSpace bounds the whitespace between two JSON tokens in JSONObject. A
// mask that leaves whitespace as the only legal choice must not let a model
// pad it until max_tokens; real formatting needs far less.
const maxSpace = 64

// JSONObject returns a GBNF document whose root accepts any JSON object
// (RFC 8259), with up to maxSpace whitespace bytes between tokens, before the
// object and after it. It is the grammar for response_format json_object.
func JSONObject() string {
	ws := fmt.Sprintf(`[ \t\n\r]{0,%d}`, maxSpace)
	var c compiler
	c.add("root", "ws jsonobject ws")
	c.add("ws", ws)
	c.add("jsonvalue", "jsonobject | jsonarray | jsonstr | jsonnum | jsonbool | jsonnull")
	c.add("jsonmember", `jsonstr ws ":" ws jsonvalue`)
	c.add("jsonobject", `"{" ws (jsonmember ws ("," ws jsonmember ws)*)? "}"`)
	c.add("jsonarray", `"[" ws (jsonvalue ws ("," ws jsonvalue ws)*)? "]"`)
	return c.render()
}

// Canonical rewrites a JSON document into the form this package's grammars
// accept: compact, object members sorted by name, numbers kept verbatim.
// A duplicate member name is an error, since the grammars cannot produce one.
// Validating Canonical(doc) against a Schema grammar checks the document's
// value rather than its formatting.
func Canonical(doc []byte) ([]byte, error) {
	dec := json.NewDecoder(bytes.NewReader(doc))
	dec.UseNumber()
	var out bytes.Buffer
	if err := canonicalValue(dec, &out, 0); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("gbnf: unexpected data after the document")
	}
	return out.Bytes(), nil
}

func canonicalValue(dec *json.Decoder, out *bytes.Buffer, depth int) error {
	if depth > 1000 {
		return errors.New("gbnf: document nests too deeply")
	}
	tok, err := dec.Token()
	if err != nil {
		return fmt.Errorf("gbnf: %w", err)
	}
	switch t := tok.(type) {
	case json.Delim:
		if t == '[' {
			out.WriteByte('[')
			for i := 0; dec.More(); i++ {
				if i > 0 {
					out.WriteByte(',')
				}
				if err := canonicalValue(dec, out, depth+1); err != nil {
					return err
				}
			}
			if _, err := dec.Token(); err != nil {
				return fmt.Errorf("gbnf: %w", err)
			}
			out.WriteByte(']')
			return nil
		}
		members := map[string][]byte{}
		for dec.More() {
			key, err := dec.Token()
			if err != nil {
				return fmt.Errorf("gbnf: %w", err)
			}
			name := key.(string)
			if _, dup := members[name]; dup {
				return fmt.Errorf("gbnf: duplicate member %q", name)
			}
			var sub bytes.Buffer
			if err := canonicalValue(dec, &sub, depth+1); err != nil {
				return err
			}
			members[name] = sub.Bytes()
		}
		if _, err := dec.Token(); err != nil {
			return fmt.Errorf("gbnf: %w", err)
		}
		names := make([]string, 0, len(members))
		for name := range members {
			names = append(names, name)
		}
		sort.Strings(names)
		out.WriteByte('{')
		for i, name := range names {
			if i > 0 {
				out.WriteByte(',')
			}
			out.WriteString(quoteJSON(name))
			out.WriteByte(':')
			out.Write(members[name])
		}
		out.WriteByte('}')
		return nil
	case string:
		out.WriteString(quoteJSON(t))
	case json.Number:
		out.WriteString(t.String())
	case bool:
		out.WriteString(strconv.FormatBool(t))
	case nil:
		out.WriteString("null")
	}
	return nil
}
