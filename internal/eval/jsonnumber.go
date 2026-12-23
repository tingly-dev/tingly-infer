package eval

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"strconv"
)

// jsonDecimal is an exact decimal representation of a JSON number:
// value = (-1)^neg × digits × 10^exp, where digits holds the significant
// decimal digits without leading or trailing zeros ("" means zero).
//
// Comparisons are structural (sign, significant digits, decimal exponent), so
// arbitrary-precision bounds and enormous exponents such as 1e999999999 are
// handled in time linear in the literal length without materialising powers of
// ten.
type jsonDecimal struct {
	neg    bool
	digits string
	exp    int64    // used when expBig is nil
	expBig *big.Int // used when the exponent does not fit in int64
	raw    string   // source literal for diagnostics
}

func (d jsonDecimal) String() string {
	if d.raw != "" {
		return d.raw
	}
	if d.digits == "" {
		return "0"
	}
	sign := ""
	if d.neg {
		sign = "-"
	}
	if d.expBig != nil {
		return fmt.Sprintf("%s%se%s", sign, d.digits, d.expBig.String())
	}
	return fmt.Sprintf("%s%se%d", sign, d.digits, d.exp)
}

func isASCIIDigit(c byte) bool { return c >= '0' && c <= '9' }

func isASCIIWordByte(c byte) bool {
	return c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

// parseJSONDecimal parses a JSON number literal (RFC 8259 grammar) exactly.
func parseJSONDecimal(s string) (jsonDecimal, bool) {
	d := jsonDecimal{raw: s}
	i := 0
	if i < len(s) && s[i] == '-' {
		d.neg = true
		i++
	}
	if i >= len(s) {
		return jsonDecimal{}, false
	}
	intStart := i
	switch {
	case s[i] == '0':
		i++
		if i < len(s) && isASCIIDigit(s[i]) {
			return jsonDecimal{}, false
		}
	case s[i] >= '1' && s[i] <= '9':
		i++
		for i < len(s) && isASCIIDigit(s[i]) {
			i++
		}
	default:
		return jsonDecimal{}, false
	}
	intPart := s[intStart:i]
	fracPart := ""
	if i < len(s) && s[i] == '.' {
		i++
		fracStart := i
		for i < len(s) && isASCIIDigit(s[i]) {
			i++
		}
		if i == fracStart {
			return jsonDecimal{}, false
		}
		fracPart = s[fracStart:i]
	}

	var expNeg bool
	expDigits := ""
	if i < len(s) && (s[i] == 'e' || s[i] == 'E') {
		i++
		if i < len(s) && (s[i] == '+' || s[i] == '-') {
			expNeg = s[i] == '-'
			i++
		}
		expStart := i
		for i < len(s) && isASCIIDigit(s[i]) {
			i++
		}
		if i == expStart {
			return jsonDecimal{}, false
		}
		expDigits = s[expStart:i]
		// Big decimal exponents are kept exactly, but converting a huge
		// digit string to big.Int is superlinear. Real numbers never carry a
		// four-digit exponent; rejecting longer ones bounds model/schema
		// numeric parsing.
		digitsAfterZeros := 0
		for j := 0; j < len(expDigits); j++ {
			if expDigits[j] != '0' {
				digitsAfterZeros = len(expDigits) - j
				break
			}
		}
		if digitsAfterZeros > 1024 {
			return jsonDecimal{}, false
		}
	}
	if i != len(s) {
		return jsonDecimal{}, false
	}

	combined := intPart
	if fracPart != "" {
		combined = intPart + fracPart
	}
	lead := 0
	for lead < len(combined) && combined[lead] == '0' {
		lead++
	}
	if lead == len(combined) {
		// Zero: normalize sign and exponent.
		return jsonDecimal{raw: s}, true
	}
	digits := combined[lead:]
	trailingZeros := 0
	end := len(digits)
	for end > 0 && digits[end-1] == '0' {
		end--
		trailingZeros++
	}
	d.digits = digits[:end]

	expVal, expBig := parseDecimalExponent(expNeg, expDigits)
	// The literal has len(fracPart) fractional digits; stripping trailing
	// zeros moves the decimal point right by that many places.
	delta := int64(trailingZeros) - int64(len(fracPart))
	if expBig != nil {
		if delta != 0 {
			expBig.Add(expBig, big.NewInt(delta))
		}
		d.expBig = expBig
	} else if e, ok := addInt64(expVal, delta); ok {
		d.exp = e
	} else {
		b := big.NewInt(expVal)
		b.Add(b, big.NewInt(delta))
		d.expBig = b
	}
	return d, true
}

func parseDecimalExponent(neg bool, digits string) (int64, *big.Int) {
	i := 0
	for i < len(digits) && digits[i] == '0' {
		i++
	}
	digits = digits[i:]
	if digits == "" {
		return 0, nil
	}
	if len(digits) <= 18 {
		var n int64
		for j := 0; j < len(digits); j++ {
			n = n*10 + int64(digits[j]-'0')
		}
		if neg {
			n = -n
		}
		return n, nil
	}
	b, ok := new(big.Int).SetString(digits, 10)
	if !ok {
		return 0, nil
	}
	if neg {
		b.Neg(b)
	}
	return 0, b
}

func addInt64(a, b int64) (int64, bool) {
	if b > 0 && a > math.MaxInt64-b || b < 0 && a < math.MinInt64-b {
		return 0, false
	}
	return a + b, true
}

// toJSONDecimal converts a JSON or Go numeric value into its exact decimal
// form. Float values use their shortest round-tripping decimal representation.
func toJSONDecimal(v any) (jsonDecimal, bool) {
	switch x := v.(type) {
	case json.Number:
		return parseJSONDecimal(string(x))
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return jsonDecimal{}, false
		}
		return parseJSONDecimal(strconv.FormatFloat(x, 'g', -1, 64))
	case float32:
		f := float64(x)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return jsonDecimal{}, false
		}
		return parseJSONDecimal(strconv.FormatFloat(f, 'g', -1, 32))
	case int:
		return parseJSONDecimal(strconv.FormatInt(int64(x), 10))
	case int64:
		return parseJSONDecimal(strconv.FormatInt(x, 10))
	case int32:
		return parseJSONDecimal(strconv.FormatInt(int64(x), 10))
	}
	return jsonDecimal{}, false
}

// cmp compares two decimal values numerically.
func (a jsonDecimal) cmp(b jsonDecimal) int {
	az := a.digits == ""
	bz := b.digits == ""
	if az || bz {
		if az && bz {
			return 0
		}
		if az {
			if b.neg {
				return 1
			}
			return -1
		}
		if a.neg {
			return -1
		}
		return 1
	}
	if a.neg != b.neg {
		if a.neg {
			return -1
		}
		return 1
	}
	c := a.cmpAbs(b)
	if a.neg {
		return -c
	}
	return c
}

func (a jsonDecimal) cmpAbs(b jsonDecimal) int {
	if c := a.cmpIntegerDigits(b); c != 0 {
		return c
	}
	// Same order of magnitude: compare significant digits left to right,
	// treating absent positions as trailing zeros.
	n := len(a.digits)
	if len(b.digits) > n {
		n = len(b.digits)
	}
	for i := 0; i < n; i++ {
		ca, cb := byte('0'), byte('0')
		if i < len(a.digits) {
			ca = a.digits[i]
		}
		if i < len(b.digits) {
			cb = b.digits[i]
		}
		if ca != cb {
			if ca < cb {
				return -1
			}
			return 1
		}
	}
	return 0
}

// cmpIntegerDigits compares the position of the most significant digit
// (len(digits) + exponent), which determines magnitude order.
func (a jsonDecimal) cmpIntegerDigits(b jsonDecimal) int {
	if a.expBig == nil && b.expBig == nil {
		ai, aok := addInt64(int64(len(a.digits)), a.exp)
		bi, bok := addInt64(int64(len(b.digits)), b.exp)
		if aok && bok {
			switch {
			case ai < bi:
				return -1
			case ai > bi:
				return 1
			default:
				return 0
			}
		}
	}
	return a.integerDigitsBig().Cmp(b.integerDigitsBig())
}

func (d jsonDecimal) integerDigitsBig() *big.Int {
	var e *big.Int
	if d.expBig != nil {
		e = new(big.Int).Set(d.expBig)
	} else {
		e = big.NewInt(d.exp)
	}
	return e.Add(e, big.NewInt(int64(len(d.digits))))
}

// isInt reports whether the value has no fractional part.
func (d jsonDecimal) isInt() bool {
	if d.digits == "" {
		return true
	}
	if d.expBig != nil {
		return d.expBig.Sign() >= 0
	}
	return d.exp >= 0
}
