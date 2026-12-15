package gbnf

import (
	"encoding/json"
	"fmt"
	"math/big"
	"strconv"
	"strings"
)

// maxDigits caps a generated integer range. A bound with more digits is
// refused instead of expanding into a huge grammar.
const maxDigits = 20

var (
	bigZero = big.NewInt(0)
	bigOne  = big.NewInt(1)
)

// bound reads "minimum" or "maximum" as an exact rational and rounds it into
// the integer range: ceil for a lower bound, floor for an upper one. Reading
// the schema number as a rational avoids binary rounding at int64 edges.
func bound(schema map[string]any, name string, up bool, path string) (*big.Int, bool, error) {
	raw, ok := schema[name]
	if !ok {
		return nil, false, nil
	}
	number, ok := raw.(json.Number)
	if !ok {
		if f, isFloat := raw.(float64); isFloat {
			number = json.Number(strconv.FormatFloat(f, 'g', -1, 64))
		} else {
			return nil, false, fmt.Errorf("schema at %s has a %q that is not a number", path, name)
		}
	}
	rat, ok := new(big.Rat).SetString(string(number))
	if !ok {
		return nil, false, fmt.Errorf("schema at %s has a %q that is not a number", path, name)
	}
	quotient, remainder := new(big.Int).QuoRem(rat.Num(), rat.Denom(), new(big.Int))
	if remainder.Sign() != 0 {
		switch {
		case up && rat.Sign() > 0:
			quotient.Add(quotient, bigOne)
		case !up && rat.Sign() < 0:
			quotient.Sub(quotient, bigOne)
		}
	}
	return quotient, true, nil
}

// intRange returns a rule for the integers between the bounds (an absent
// bound leaves that side open). The decimal language is exact: no leading
// zeros, no "+", never "-0".
func (c *compiler) intRange(minimum *big.Int, hasMin bool, maximum *big.Int, hasMax bool) string {
	switch {
	case hasMin && hasMax:
		if minimum.Sign() >= 0 {
			return c.nonneg(minimum, maximum)
		}
		if maximum.Sign() < 0 {
			return c.rule(join(lit("-"), c.nonneg(abs(maximum), abs(minimum))))
		}
		parts := []string{join(lit("-"), c.nonneg(bigOne, abs(minimum)))}
		if maximum.Sign() > 0 {
			parts = append(parts, c.nonneg(bigZero, maximum))
		} else {
			parts = append(parts, lit("0"))
		}
		return c.rule(strings.Join(parts, " | "))
	case hasMin:
		if minimum.Sign() >= 0 {
			return c.nonneg(minimum, nil)
		}
		return c.rule(strings.Join([]string{
			join(lit("-"), c.nonneg(abs(minimum), nil)),
			c.nonneg(bigZero, nil),
		}, " | "))
	default: // hasMax
		if maximum.Sign() < 0 {
			return c.rule(join(lit("-"), c.nonneg(abs(maximum), nil)))
		}
		return c.rule(strings.Join([]string{
			join(lit("-"), `[1-9] [0-9]*`),
			c.nonneg(bigZero, maximum),
		}, " | "))
	}
}

// nonneg returns a rule for 0 <= n and (when hi is not nil) n <= hi, written
// without a leading zero. Each digit length is its own segment, and the two
// partial segments around the bounds use a prefix tree rather than enumerating
// values, so the grammar stays small even for a wide range.
func (c *compiler) nonneg(lo, hi *big.Int) string {
	var parts []string
	if lo.Sign() == 0 {
		parts = append(parts, lit("0"))
	}
	if hi == nil {
		if lo.Sign() == 0 {
			parts = append(parts, `[1-9] [0-9]*`)
		} else {
			low := lo.String()
			parts = append(parts, c.fixed(low, strings.Repeat("9", len(low))))
			parts = append(parts, `[1-9] [0-9]{`+strconv.Itoa(len(low))+`,}`)
		}
		return c.rule(strings.Join(parts, " | "))
	}
	high := hi.String()
	start := len(lo.String())
	if lo.Sign() == 0 {
		start = 1
	}
	for length := start; length <= len(high); length++ {
		segmentLo := pow10(length - 1)
		if lo.Cmp(segmentLo) > 0 {
			segmentLo = lo
		}
		segmentHi := new(big.Int).Sub(pow10(length), bigOne)
		if hi.Cmp(segmentHi) < 0 {
			segmentHi = hi
		}
		if segmentLo.Cmp(segmentHi) > 0 {
			continue
		}
		parts = append(parts, c.fixed(segmentLo.String(), segmentHi.String()))
	}
	return c.rule(strings.Join(parts, " | "))
}

// fixed returns a rule for the same-length decimal strings between lo and hi
// inclusive. The caller has fixed the first digit, so leading zeros in a
// suffix are ordinary digits here.
func (c *compiler) fixed(lo, hi string) string {
	var body string
	switch {
	case len(lo) == 0:
		body = `""`
	case lo == hi:
		body = digits(lo)
	case lo[0] == hi[0]:
		body = join(lit(string(lo[0])), c.fixed(lo[1:], hi[1:]))
	default:
		var parts []string
		parts = append(parts, joinDigits(string(lo[0]), c.fixed(lo[1:], strings.Repeat("9", len(lo)-1))))
		if hi[0]-lo[0] > 1 {
			parts = append(parts, join(classRange(lo[0]+1, hi[0]-1), anyDigits(len(lo)-1)))
		}
		parts = append(parts, joinDigits(string(hi[0]), c.fixed(strings.Repeat("0", len(hi)-1), hi[1:])))
		body = strings.Join(parts, " | ")
	}
	name := c.fresh("digits")
	c.add(name, body)
	return name
}

func (c *compiler) rule(body string) string {
	return c.ruleNamed("int", body)
}

func (c *compiler) ruleNamed(prefix, body string) string {
	name := c.fresh(prefix)
	c.add(name, body)
	return name
}

func digits(s string) string {
	parts := make([]string, len(s))
	for i := range len(s) {
		parts[i] = lit(string(s[i]))
	}
	return strings.Join(parts, " ")
}

// joinDigits concatenates a literal first digit and an already-built atom.
func joinDigits(first, rest string) string {
	return join(lit(first), rest)
}

func anyDigits(n int) string {
	if n == 0 {
		return ""
	}
	return strings.TrimSpace(strings.Repeat("[0-9] ", n))
}

// classRange renders a one-character GBNF class for two ASCII digits.
func classRange(lo, hi byte) string {
	return "[" + string(lo) + "-" + string(hi) + "]"
}

func pow10(n int) *big.Int {
	return new(big.Int).Exp(big.NewInt(10), big.NewInt(int64(n)), nil)
}

func abs(v *big.Int) *big.Int {
	return new(big.Int).Abs(v)
}
