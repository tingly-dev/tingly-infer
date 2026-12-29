package sampling

import (
	"math"
	"math/rand"
	"testing"
)

// portablePins are pexp/plog/plog1p results recorded on linux/amd64 and
// checked identical under GOARCH=arm64 (qemu). They pin the unfused IEEE
// double result: if the compiler fused a product into an add (FMA) on some
// architecture, or the code switched back to math.Exp/Log, which differ
// between amd64 and arm64, a pin here would break on that architecture.
var portablePins = map[string]struct {
	fn   func(float64) float64
	pins []struct {
		x    float64
		bits uint64
	}
}{
	"exp": {pexp, []struct {
		x    float64
		bits uint64
	}{
		{-745.1, 0x0000000000000001},
		{-740.5, 0x0000000000000033},
		{-708.9, 0x0009ab77c6e3d8a4},
		{-50.25, 0x3b66b30390494d8e},
		{-20.123456789, 0x3e1f4c3baeb287ee},
		{-3.75, 0x3f981509354f0d29},
		{-1, 0x3fd78b56362cef38},
		{-0.5, 0x3fe368b2fc6f960a},
		{-1e-09, 0x3fefffffff768fa1},
		{0, 0x3ff0000000000000},
		{1e-12, 0x3ff0000000001198},
		{0.1, 0x3ff1aec7b35a00d4},
		{0.6931471805599453, 0x4000000000000000},
		{1, 0x4005bf0a8b145769},
		{2.5, 0x40285d6fd931e0bb},
		{13.7, 0x412b303e54fb3873},
		{88.72283905206835, 0x47efffffdffffff5},
		{700.5, 0x7f18625c7d4f56c3},
		{709.7, 0x7ff0000000000000},
	}},
	"log": {plog, []struct {
		x    float64
		bits uint64
	}{
		{5e-324, 0xc0874385446d71c3},
		{1e-310, 0xc0864e69394d9508},
		{2.2250738585072014e-308, 0xc086232bdd7abcd2},
		{1e-300, 0xc085963447f87fb5},
		{1e-20, 0xc047069e2aa2aa5b},
		{3.3e-07, 0xc02dd92d3a353bf7},
		{0.001, 0xc01ba18a998fffa0},
		{0.25, 0xbff62e42fefa39ef},
		{0.5, 0xbfe62e42fefa39ef},
		{0.70710678, 0xbfd62e4300c77ae8},
		{0.9999999, 0xbe7ad7f2b1049b9f},
		{1, 0x0000000000000000},
		{1.0000001, 0x3e7ad7f2847b6492},
		{2, 0x3fe62e42fefa39ef},
		{2.718281828459045, 0x3ff0000000000000},
		{10, 0x40026bb1bbb55516},
		{123456.789, 0x40277281cad8a844},
		{1e+300, 0x4085963447f87fb5},
	}},
	"log1p": {plog1p, []struct {
		x    float64
		bits uint64
	}{
		{-0.9999999999, 0xc037069e293f4c5c},
		{-0.75, 0xbff62e42fefa39ef},
		{-0.5, 0xbfe62e42fefa39ef},
		{-0.29, 0xbfd5eb5c7907e4c8},
		{-0.1, 0xbfbaf8e8210a415e},
		{-1e-06, 0xbeb0c6f82d72bfbd},
		{-1e-10, 0xbddb7cdfd9dda4e3},
		{-1e-17, 0xbc670ef54646d497},
		{0, 0x0000000000000000},
		{1e-17, 0x3c670ef54646d497},
		{1e-10, 0x3ddb7cdfd9d1d693},
		{1e-06, 0x3eb0c6f713f927aa},
		{0.3, 0x3fd0ca937be1b9dc},
		{0.5, 0x3fd9f323ecbf984c},
		{1, 0x3fe62e42fefa39ef},
		{3, 0x3ff62e42fefa39ef},
		{1e+20, 0x4047069e2aa2aa5b},
	}},
}

func TestPortableMathPinned(t *testing.T) {
	for name, c := range portablePins {
		for _, p := range c.pins {
			if got := math.Float64bits(c.fn(p.x)); got != p.bits {
				t.Errorf("%s(%v) = %v (%#016x), pinned %v (%#016x)", name, p.x, math.Float64frombits(got), got, math.Float64frombits(p.bits), p.bits)
			}
		}
	}
}

// TestPortableMathAccuracy keeps the portable functions within 2 ulp of the
// standard library (each is within about 1 ulp of the true value, and arm64's
// math.Exp errs on the other side of it at times) over the ranges sampling uses, so the switch changed only
// last bits, never behaviour. (On linux/amd64 with FMA they are bit-identical
// to math.Exp, math.Log and math.Log1p, which is why the GoInfer streams still
// match.)
func TestPortableMathAccuracy(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	ulps := func(a, b float64) float64 {
		if a == b {
			return 0
		}
		return math.Abs(a-b) / math.Abs(math.Nextafter(b, math.Inf(1))-b)
	}
	for range 200000 {
		x := (r.Float64()*2 - 1) * 700
		if d := ulps(pexp(x), math.Exp(x)); d > 2 {
			t.Fatalf("pexp(%v) is %v ulp from math.Exp", x, d)
		}
		y := math.Exp((r.Float64()*2 - 1) * 700) // normal, positive
		if d := ulps(plog(y), math.Log(y)); d > 2 {
			t.Fatalf("plog(%v) is %v ulp from math.Log", y, d)
		}
		z := r.Float64()*2 - 1
		if d := ulps(plog1p(z), math.Log1p(z)); d > 2 {
			t.Fatalf("plog1p(%v) is %v ulp from math.Log1p", z, d)
		}
	}
	for _, x := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), 710, -800, 0} {
		if a, b := pexp(x), math.Exp(x); math.Float64bits(a) != math.Float64bits(b) && !(math.IsNaN(a) && math.IsNaN(b)) {
			t.Errorf("pexp(%v) = %v, math.Exp %v", x, a, b)
		}
	}
	for _, x := range []float64{math.NaN(), math.Inf(1), -1, 0} {
		if a, b := plog(x), math.Log(x); math.Float64bits(a) != math.Float64bits(b) && !(math.IsNaN(a) && math.IsNaN(b)) {
			t.Errorf("plog(%v) = %v, math.Log %v", x, a, b)
		}
	}
	for _, x := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), -2, -1, 0} {
		if a, b := plog1p(x), math.Log1p(x); math.Float64bits(a) != math.Float64bits(b) && !(math.IsNaN(a) && math.IsNaN(b)) {
			t.Errorf("plog1p(%v) = %v, math.Log1p %v", x, a, b)
		}
	}
}
