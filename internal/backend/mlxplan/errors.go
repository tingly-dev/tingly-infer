package mlxplan

import (
	"fmt"
	"sort"
	"strings"
)

// Problem is one config field or weight layout the plan cannot represent.
type Problem struct {
	// Key is the config path (quantization.bits, rope_scaling.type) or the
	// tensor/module name for weight checks.
	Key string
	// Value is the offending JSON value or shape, compacted and truncated.
	// Empty when the field is missing.
	Value string
	// Reason explains what is unsupported and what was expected.
	Reason string
}

// UnsupportedError lists every problem found in one pass, instead of failing
// on the first one. errors.As can retrieve it for structured reporting.
type UnsupportedError struct {
	Family   Family
	Problems []Problem
}

func (e *UnsupportedError) Error() string {
	ps := append([]Problem(nil), e.Problems...)
	sort.SliceStable(ps, func(i, j int) bool {
		if ps[i].Key != ps[j].Key {
			return ps[i].Key < ps[j].Key
		}
		return ps[i].Reason < ps[j].Reason
	})
	var b strings.Builder
	family := string(e.Family)
	if family == "" {
		family = "unknown"
	}
	fmt.Fprintf(&b, "mlxplan: %d unsupported field(s) for family %s", len(ps), family)
	for _, p := range ps {
		b.WriteString("\n  ")
		b.WriteString(p.Key)
		if p.Value != "" {
			b.WriteString(" = ")
			b.WriteString(p.Value)
		}
		b.WriteString(": ")
		b.WriteString(p.Reason)
	}
	return b.String()
}

// compactValue renders a JSON value for an error, bounded so a huge array
// cannot flood the message.
func compactValue(raw []byte) string {
	if len(raw) == 0 {
		return ""
	}
	var b strings.Builder
	space := false
	for _, c := range raw {
		if c == ' ' || c == '\n' || c == '\t' || c == '\r' {
			space = true
			continue
		}
		if space && b.Len() > 0 {
			b.WriteByte(' ')
		}
		space = false
		b.WriteByte(c)
	}
	s := b.String()
	const max = 160
	if len(s) > max {
		s = s[:max] + "..."
	}
	if s == "null" {
		return "null"
	}
	return s
}
