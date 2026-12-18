package generation

import (
	"bytes"
	"encoding/json"
)

// schemaNode is the part of a declared tool parameter schema needed to drop
// undeclared object properties from a parsed call. Only direct object and
// array schemas are compiled; $refs and combinators return nil (no pruning),
// so pruning never guesses at a schema it cannot see whole.
type schemaNode struct {
	// strip is set when additionalProperties is exactly false.
	strip bool
	props map[string]*schemaNode
	items *schemaNode
}

// compileSchema builds the pruning tree for one parameter schema. It returns
// nil when nothing in the schema forbids extra properties, so calls for tools
// with additionalProperties true or absent keep their arguments untouched.
func compileSchema(raw json.RawMessage) *schemaNode {
	var doc struct {
		Properties           map[string]json.RawMessage `json:"properties"`
		AdditionalProperties json.RawMessage            `json:"additionalProperties"`
		Items                json.RawMessage            `json:"items"`
		Ref                  string                     `json:"$ref"`
	}
	if len(bytes.TrimSpace(raw)) == 0 || json.Unmarshal(raw, &doc) != nil || doc.Ref != "" {
		return nil
	}
	node := &schemaNode{
		strip: len(bytes.TrimSpace(doc.AdditionalProperties)) > 0 && bytes.Equal(bytes.TrimSpace(doc.AdditionalProperties), []byte("false")),
	}
	useful := node.strip
	if len(doc.Properties) > 0 {
		node.props = make(map[string]*schemaNode, len(doc.Properties))
		for name, sub := range doc.Properties {
			child := compileSchema(sub)
			node.props[name] = child
			if child != nil {
				useful = true
			}
		}
	}
	if len(doc.Items) > 0 && !bytes.Equal(bytes.TrimSpace(doc.Items), []byte("false")) {
		node.items = compileSchema(doc.Items)
		if node.items != nil {
			useful = true
		}
	}
	if !useful {
		return nil
	}
	return node
}

// pruneArguments removes object properties the declared schema forbids
// (additionalProperties: false) from a parsed tool call's arguments, recursing
// through declared object properties and array items. It returns the original
// bytes unchanged when nothing is removed, so formatting and hashes stay stable
// for conforming calls. Missing required properties and type errors are not
// invented or coerced here; strict mode still rejects them.
func pruneArguments(node *schemaNode, raw json.RawMessage) (json.RawMessage, bool) {
	if node == nil {
		return raw, false
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var value any
	if err := dec.Decode(&value); err != nil {
		return raw, false
	}
	var trailing any
	if err := dec.Decode(&trailing); err == nil {
		return raw, false
	}
	pruned, changed := pruneValue(node, value)
	if !changed {
		return raw, false
	}
	var out bytes.Buffer
	enc := json.NewEncoder(&out)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(pruned); err != nil {
		return raw, false
	}
	return bytes.TrimSuffix(out.Bytes(), []byte("\n")), true
}

func pruneValue(node *schemaNode, value any) (any, bool) {
	if node == nil {
		return value, false
	}
	if list, ok := value.([]any); ok {
		if node.items == nil {
			return value, false
		}
		changed := false
		for i := range list {
			if next, ok := pruneValue(node.items, list[i]); ok {
				list[i], changed = next, true
			}
		}
		return list, changed
	}
	object, ok := value.(map[string]any)
	if !ok {
		return value, false
	}
	changed := false
	if node.strip {
		for key := range object {
			if _, declared := node.props[key]; !declared {
				delete(object, key)
				changed = true
			}
		}
	}
	for key, child := range node.props {
		if child == nil {
			continue
		}
		if value, present := object[key]; present {
			if next, ok := pruneValue(child, value); ok {
				object[key], changed = next, true
			}
		}
	}
	return object, changed
}
