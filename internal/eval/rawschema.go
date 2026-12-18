package eval

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math/big"
	"regexp"
	"strconv"
	"strings"

	"go.yaml.in/yaml/v3"
)

var jsonNumberLiteralRE = regexp.MustCompile(`^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$`)

// RawSchema is a JSON Schema value decoded from YAML without going through
// float64. The original YAML node is converted to JSON with numeric scalars
// preserved as literal JSON numbers, so exact-decimal bounds and huge
// exponents reach the schema compiler unchanged.
type RawSchema struct {
	node *yaml.Node
}

func (s *RawSchema) UnmarshalYAML(node *yaml.Node) error {
	s.node = node
	return nil
}

// JSON returns the schema as compact JSON preserving numeric literal text.
func (s *RawSchema) JSON() (json.RawMessage, error) {
	if s == nil || s.node == nil {
		return nil, errors.New("schema is empty")
	}
	var buf bytes.Buffer
	if err := writeYAMLJSON(&buf, s.node, 0); err != nil {
		return nil, err
	}
	return json.RawMessage(buf.Bytes()), nil
}

func writeYAMLJSON(buf *bytes.Buffer, node *yaml.Node, depth int) error {
	if depth > 100 {
		return errors.New("YAML alias nesting too deep")
	}
	if node == nil {
		buf.WriteString("null")
		return nil
	}
	switch node.Kind {
	case yaml.DocumentNode:
		if len(node.Content) == 0 {
			buf.WriteString("null")
			return nil
		}
		return writeYAMLJSON(buf, node.Content[0], depth+1)
	case yaml.AliasNode:
		if node.Alias == nil {
			return errors.New("YAML alias has no target")
		}
		return writeYAMLJSON(buf, node.Alias, depth+1)
	case yaml.MappingNode:
		buf.WriteByte('{')
		for i := 0; i+1 < len(node.Content); i += 2 {
			if i > 0 {
				buf.WriteByte(',')
			}
			key := node.Content[i]
			for key.Kind == yaml.AliasNode && key.Alias != nil {
				key = key.Alias
			}
			if key.Kind != yaml.ScalarNode {
				return fmt.Errorf("JSON schema object key must be a scalar (line %d)", key.Line)
			}
			encodedKey, err := json.Marshal(key.Value)
			if err != nil {
				return err
			}
			buf.Write(encodedKey)
			buf.WriteByte(':')
			if err := writeYAMLJSON(buf, node.Content[i+1], depth+1); err != nil {
				return err
			}
		}
		buf.WriteByte('}')
		return nil
	case yaml.SequenceNode:
		buf.WriteByte('[')
		for i, item := range node.Content {
			if i > 0 {
				buf.WriteByte(',')
			}
			if err := writeYAMLJSON(buf, item, depth+1); err != nil {
				return err
			}
		}
		buf.WriteByte(']')
		return nil
	case yaml.ScalarNode:
		return writeYAMLScalarJSON(buf, node)
	default:
		return fmt.Errorf("unsupported YAML node kind %d in JSON schema", node.Kind)
	}
}

func writeYAMLScalarJSON(buf *bytes.Buffer, node *yaml.Node) error {
	// yaml.v3 resolves overflowing floats such as 1e400 as plain !!str. Treat
	// unquoted plain scalars that are valid JSON number literals as numbers so
	// huge-exponent schema bounds survive; quoted values stay strings.
	if node.Tag == "!!str" && node.Style == 0 && jsonNumberLiteralRE.MatchString(node.Value) {
		buf.WriteString(node.Value)
		return nil
	}
	switch node.Tag {
	case "!!str", "!!timestamp":
		encoded, err := json.Marshal(node.Value)
		if err != nil {
			return err
		}
		buf.Write(encoded)
		return nil
	case "!!bool":
		var v bool
		if err := node.Decode(&v); err != nil {
			return fmt.Errorf("invalid YAML boolean %q: %w", node.Value, err)
		}
		buf.WriteString(strconv.FormatBool(v))
		return nil
	case "!!null":
		buf.WriteString("null")
		return nil
	case "!!int":
		s, err := normalizeYAMLInt(node.Value)
		if err != nil {
			return err
		}
		buf.WriteString(s)
		return nil
	case "!!float":
		s, err := normalizeYAMLFloat(node.Value)
		if err != nil {
			return err
		}
		buf.WriteString(s)
		return nil
	}
	return fmt.Errorf("unsupported YAML tag %q in JSON schema", node.Tag)
}

func normalizeYAMLInt(lit string) (string, error) {
	clean := strings.ReplaceAll(lit, "_", "")
	if strings.HasPrefix(clean, "+") {
		clean = clean[1:]
	}
	if jsonNumberLiteralRE.MatchString(clean) {
		return clean, nil
	}
	neg := false
	if strings.HasPrefix(clean, "-") {
		neg = true
		clean = clean[1:]
	}
	base := 10
	switch {
	case strings.HasPrefix(clean, "0x") || strings.HasPrefix(clean, "0X"):
		base, clean = 16, clean[2:]
	case strings.HasPrefix(clean, "0o") || strings.HasPrefix(clean, "0O"):
		base, clean = 8, clean[2:]
	case strings.HasPrefix(clean, "0b") || strings.HasPrefix(clean, "0B"):
		base, clean = 2, clean[2:]
	}
	n, ok := new(big.Int).SetString(clean, base)
	if !ok {
		return "", fmt.Errorf("invalid YAML integer %q in JSON schema", lit)
	}
	if neg && n.Sign() != 0 {
		return "-" + n.String(), nil
	}
	return n.String(), nil
}

func normalizeYAMLFloat(lit string) (string, error) {
	clean := strings.ReplaceAll(lit, "_", "")
	switch strings.ToLower(clean) {
	case ".inf", "+.inf", "-.inf", ".nan":
		return "", fmt.Errorf("non-finite YAML number %q is not valid in JSON schema", lit)
	}
	if strings.HasPrefix(clean, "+") {
		clean = clean[1:]
	}
	if jsonNumberLiteralRE.MatchString(clean) {
		return clean, nil
	}
	sign := ""
	if strings.HasPrefix(clean, "-") {
		sign, clean = "-", clean[1:]
	}
	mant, exp := clean, ""
	if i := strings.IndexAny(clean, "eE"); i >= 0 {
		mant, exp = clean[:i], clean[i:]
	}
	if strings.HasPrefix(mant, ".") {
		mant = "0" + mant
	}
	if strings.HasSuffix(mant, ".") {
		mant = mant[:len(mant)-1]
	}
	if mant == "" {
		mant = "0"
	}
	out := sign + mant + exp
	if !jsonNumberLiteralRE.MatchString(out) {
		return "", fmt.Errorf("invalid YAML number %q in JSON schema", lit)
	}
	return out, nil
}
