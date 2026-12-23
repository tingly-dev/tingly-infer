package eval

import (
	"strings"
	"testing"
)

// TestParseJSONDecimalExponentBound keeps conversion of enormous exponent digit
// strings to big.Int bounded while exact huge exponents like 1e400 still work.
func TestParseJSONDecimalExponentBound(t *testing.T) {
	if _, ok := parseJSONDecimal("1e400"); !ok {
		t.Fatal("ordinary huge exponent rejected")
	}
	if _, ok := parseJSONDecimal("1e" + strings.Repeat("1", 1025)); ok {
		t.Fatal("overlong exponent accepted")
	}
	if _, ok := parseJSONDecimal("1e" + strings.Repeat("0", 5000) + "5"); !ok {
		t.Fatal("leading-zero exponent with five significant digits rejected")
	}
}
