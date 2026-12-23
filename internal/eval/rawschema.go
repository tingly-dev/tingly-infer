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

const (
	maxYAMLJSONNodes = 100000
	// maxYAMLJSONBytes bounds the converted schema text. Without a byte cap,
	// YAML aliases repeat one scalar many times within the node budget and
	// allocate gigabytes from a small suite file.
	maxYAMLJSONBytes = 4 << 20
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
	w := &yamlJSONWriter{}
	if err := w.write(s.node, 0); err != nil {
		return nil, err
	}
	if w.buf.Len() > maxYAMLJSONBytes {
		return nil, errors.New("YAML schema expansion exceeds the size limit")
	}
	return json.RawMessage(w.buf.Bytes()), nil
}

type yamlJSONWriter struct {
	buf   bytes.Buffer
	nodes int
}

func (w *yamlJSONWriter) visit() error {
	w.nodes++
	if w.nodes > maxYAMLJSONNodes {
		return errors.New("YAML schema expansion is too large")
	}
	return nil
}

func resolveYAMLNode(node *yaml.Node) *yaml.Node {
	for node != nil && node.Kind == yaml.AliasNode && node.Alias != nil {
		node = node.Alias
	}
	return node
}

func (w *yamlJSONWriter) write(node *yaml.Node, depth int) error {
	if depth > 100 {
		return errors.New("YAML schema nesting too deep")
	}
	if w.buf.Len() > maxYAMLJSONBytes {
		return errors.New("YAML schema expansion exceeds the size limit")
	}
	if err := w.visit(); err != nil {
		return err
	}
	if node == nil {
		w.buf.WriteString("null")
		return nil
	}
	switch node.Kind {
	case yaml.DocumentNode:
		if len(node.Content) == 0 {
			w.buf.WriteString("null")
			return nil
		}
		return w.write(node.Content[0], depth+1)
	case yaml.AliasNode:
		if node.Alias == nil {
			return errors.New("YAML alias has no target")
		}
		return w.write(node.Alias, depth+1)
	case yaml.MappingNode:
		entries, err := w.mappingEntries(node, depth)
		if err != nil {
			return err
		}
		w.buf.WriteByte('{')
		for i, entry := range entries {
			if i > 0 {
				w.buf.WriteByte(',')
			}
			encodedKey, err := json.Marshal(entry.key)
			if err != nil {
				return err
			}
			w.buf.Write(encodedKey)
			w.buf.WriteByte(':')
			if err := w.write(entry.value, depth+1); err != nil {
				return err
			}
		}
		w.buf.WriteByte('}')
		return nil
	case yaml.SequenceNode:
		w.buf.WriteByte('[')
		for i, item := range node.Content {
			if i > 0 {
				w.buf.WriteByte(',')
			}
			if err := w.write(item, depth+1); err != nil {
				return err
			}
		}
		w.buf.WriteByte(']')
		return nil
	case yaml.ScalarNode:
		return w.writeScalar(node)
	default:
		return fmt.Errorf("unsupported YAML node kind %d in JSON schema", node.Kind)
	}
}

type yamlMapEntry struct {
	key   string
	value *yaml.Node
}

// mappingEntries resolves a YAML mapping, including merge keys (<<) and alias
// targets, rejects duplicate explicit keys, and applies YAML override
// precedence: explicit keys override merged mappings, and earlier mappings in
// a merge sequence override later ones.
func (w *yamlJSONWriter) mappingEntries(node *yaml.Node, depth int) ([]yamlMapEntry, error) {
	if depth > 100 {
		return nil, errors.New("YAML schema nesting too deep")
	}
	node = resolveYAMLNode(node)
	if node == nil || node.Kind != yaml.MappingNode {
		return nil, fmt.Errorf("YAML merge target must be a mapping")
	}
	if err := w.visit(); err != nil {
		return nil, err
	}
	var explicit []yamlMapEntry
	seenExplicit := map[string]bool{}
	seenMerge := false
	var mergeTargets []*yaml.Node
	for i := 0; i+1 < len(node.Content); i += 2 {
		keyNode := resolveYAMLNode(node.Content[i])
		if keyNode == nil || keyNode.Kind != yaml.ScalarNode {
			return nil, fmt.Errorf("JSON schema object key must be a scalar (line %d)", node.Content[i].Line)
		}
		if keyNode.Tag == "!!merge" {
			if seenMerge {
				return nil, fmt.Errorf("mapping key \"<<\" already defined (line %d)", keyNode.Line)
			}
			seenMerge = true
			val := resolveYAMLNode(node.Content[i+1])
			if val == nil {
				return nil, fmt.Errorf("YAML merge value is empty (line %d)", node.Content[i+1].Line)
			}
			switch val.Kind {
			case yaml.MappingNode:
				mergeTargets = append(mergeTargets, val)
			case yaml.SequenceNode:
				for _, item := range val.Content {
					item = resolveYAMLNode(item)
					if item == nil || item.Kind != yaml.MappingNode {
						return nil, fmt.Errorf("YAML merge sequence entries must be mappings (line %d)", val.Line)
					}
					mergeTargets = append(mergeTargets, item)
				}
			default:
				return nil, fmt.Errorf("YAML merge value must be a mapping or sequence of mappings (line %d)", val.Line)
			}
			continue
		}
		key := keyNode.Value
		if seenExplicit[key] {
			return nil, fmt.Errorf("mapping key %q already defined (line %d)", key, keyNode.Line)
		}
		seenExplicit[key] = true
		if err := w.visit(); err != nil {
			return nil, err
		}
		explicit = append(explicit, yamlMapEntry{key: key, value: node.Content[i+1]})
	}
	var out []yamlMapEntry
	index := map[string]int{}
	add := func(entry yamlMapEntry) {
		if i, ok := index[entry.key]; ok {
			out[i].value = entry.value
			return
		}
		index[entry.key] = len(out)
		out = append(out, entry)
	}
	for j := len(mergeTargets) - 1; j >= 0; j-- {
		merged, err := w.mappingEntries(mergeTargets[j], depth+1)
		if err != nil {
			return nil, err
		}
		for _, entry := range merged {
			add(entry)
		}
	}
	for _, entry := range explicit {
		add(entry)
	}
	return out, nil
}

func (w *yamlJSONWriter) writeScalar(node *yaml.Node) error {
	// yaml.v3 resolves overflowing floats such as 1e400 (and some non-canonical
	// forms like +1e400 or .5e400) as plain !!str. Treat unquoted plain scalars
	// that normalize to a JSON number as numbers so huge-exponent schema bounds
	// survive; quoted or explicitly tagged strings stay strings.
	if node.Tag == "!!str" && node.Style == 0 {
		if s, ok := normalizePlainYAMLNumber(node.Value); ok {
			w.buf.WriteString(s)
			return nil
		}
	}
	switch node.Tag {
	case "!!str", "!!timestamp":
		encoded, err := json.Marshal(node.Value)
		if err != nil {
			return err
		}
		w.buf.Write(encoded)
		return nil
	case "!!bool":
		var v bool
		if err := node.Decode(&v); err != nil {
			return fmt.Errorf("invalid YAML boolean %q: %w", node.Value, err)
		}
		w.buf.WriteString(strconv.FormatBool(v))
		return nil
	case "!!null":
		w.buf.WriteString("null")
		return nil
	case "!!int":
		s, err := normalizeYAMLInt(node.Value)
		if err != nil {
			return err
		}
		w.buf.WriteString(s)
		return nil
	case "!!float":
		s, err := normalizeYAMLFloat(node.Value)
		if err != nil {
			return err
		}
		w.buf.WriteString(s)
		return nil
	}
	return fmt.Errorf("unsupported YAML tag %q in JSON schema", node.Tag)
}

func isHexDigit(c byte) bool {
	return isASCIIDigit(c) || c >= 'a' && c <= 'f' || c >= 'A' && c <= 'F'
}

func validDigitsWithUnderscores(s string, allow func(byte) bool) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == '_' {
			if i == 0 || i == len(s)-1 || s[i-1] == '_' || s[i+1] == '_' {
				return false
			}
			if !allow(s[i-1]) || !allow(s[i+1]) {
				return false
			}
			continue
		}
		if !allow(c) {
			return false
		}
	}
	return true
}

func validYAMLRadixInt(lit string) bool {
	s := lit
	if strings.HasPrefix(s, "+") || strings.HasPrefix(s, "-") {
		s = s[1:]
	}
	if len(s) < 3 || s[0] != '0' {
		return false
	}
	switch s[1] {
	case 'x', 'X':
		return validDigitsWithUnderscores(s[2:], isHexDigit)
	case 'o', 'O':
		return validDigitsWithUnderscores(s[2:], func(c byte) bool { return c >= '0' && c <= '7' })
	case 'b', 'B':
		return validDigitsWithUnderscores(s[2:], func(c byte) bool { return c == '0' || c == '1' })
	}
	return false
}

func validYAMLDecimalLiteral(lit string) bool {
	s := lit
	if strings.HasPrefix(s, "+") || strings.HasPrefix(s, "-") {
		s = s[1:]
	}
	if s == "" {
		return false
	}
	mant, exp := s, ""
	hasExp := false
	if i := strings.IndexAny(s, "eE"); i >= 0 {
		mant, exp, hasExp = s[:i], s[i+1:], true
	}
	if strings.Count(mant, ".") > 1 {
		return false
	}
	left, right, hasDot := mant, "", false
	if i := strings.IndexByte(mant, '.'); i >= 0 {
		left, right, hasDot = mant[:i], mant[i+1:], true
	}
	if left == "" && right == "" {
		return false
	}
	if left != "" && !validDigitsWithUnderscores(left, isASCIIDigit) {
		return false
	}
	if hasDot && right != "" && !validDigitsWithUnderscores(right, isASCIIDigit) {
		return false
	}
	if hasExp {
		e := exp
		if strings.HasPrefix(e, "+") || strings.HasPrefix(e, "-") {
			e = e[1:]
		}
		if !validDigitsWithUnderscores(e, isASCIIDigit) {
			return false
		}
	}
	return true
}

func normalizePlainYAMLNumber(lit string) (string, bool) {
	if validYAMLRadixInt(lit) {
		s, err := normalizeYAMLInt(lit)
		return s, err == nil
	}
	if validYAMLDecimalLiteral(lit) {
		s, err := normalizeYAMLFloat(lit)
		return s, err == nil
	}
	return "", false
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
	case len(clean) > 1 && clean[0] == '0':
		// yaml.v3 resolves leading-zero integer scalars as octal.
		base = 8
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
	if clean == "" {
		return "", fmt.Errorf("invalid YAML number %q in JSON schema", lit)
	}
	mant, exp := clean, ""
	if i := strings.IndexAny(clean, "eE"); i >= 0 {
		mant, exp = clean[:i], clean[i:]
	}
	dot := -1
	for i := 0; i < len(mant); i++ {
		c := mant[i]
		if c == '.' {
			if dot >= 0 {
				return "", fmt.Errorf("invalid YAML number %q in JSON schema", lit)
			}
			dot = i
			continue
		}
		if !isASCIIDigit(c) {
			return "", fmt.Errorf("invalid YAML number %q in JSON schema", lit)
		}
	}
	if !strings.ContainsAny(mant, "0123456789") {
		return "", fmt.Errorf("invalid YAML number %q in JSON schema", lit)
	}
	if len(exp) > 0 {
		e := exp[1:]
		if len(e) > 0 && (e[0] == '+' || e[0] == '-') {
			e = e[1:]
		}
		if e == "" {
			return "", fmt.Errorf("invalid YAML number %q in JSON schema", lit)
		}
		for i := 0; i < len(e); i++ {
			if !isASCIIDigit(e[i]) {
				return "", fmt.Errorf("invalid YAML number %q in JSON schema", lit)
			}
		}
	}
	intPart, fracPart := mant, ""
	if dot >= 0 {
		intPart, fracPart = mant[:dot], mant[dot+1:]
	}
	for len(intPart) > 1 && intPart[0] == '0' {
		intPart = intPart[1:]
	}
	if intPart == "" {
		intPart = "0"
	}
	var b strings.Builder
	b.WriteString(sign)
	b.WriteString(intPart)
	if fracPart != "" {
		b.WriteByte('.')
		b.WriteString(fracPart)
	}
	b.WriteString(exp)
	out := b.String()
	if !jsonNumberLiteralRE.MatchString(out) {
		return "", fmt.Errorf("invalid YAML number %q in JSON schema", lit)
	}
	return out, nil
}
