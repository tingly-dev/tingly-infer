package sampling

// Portable exp, log and log1p.
//
// The standard library's math.Exp, math.Log and math.Log1p are not bit-for-bit
// the same on every architecture: Exp has separate assembly on amd64 and
// arm64, Log has assembly on amd64 only, and the Go compiler may fuse x*y+z
// into one FMA instruction on arm64 (and other FMA targets) but not on amd64.
// Their last bits feed draw thresholds and the reported logprobs, so a seed
// would sample, or at least report, differently on an Apple Silicon Mac than
// on a Linux amd64 box.
//
// pexp follows Go's amd64 FMA assembly with math.FMA; plog and plog1p use the
// same fdlibm algorithms and constants as Go's pure-Go implementations, with
// every product wrapped in an explicit float64 conversion. The Go spec lets an implementation fuse operations
// "possibly across statements" but an explicit conversion rounds to the
// target precision and prevents fusion, so each step rounds exactly as IEEE
// 754 double arithmetic and the result is the same on every GOARCH.
//
// Derived from Go's src/math/exp_amd64.s, log.go and log1p.go (Copyright 2009/2010
// The Go Authors, BSD-style license), which in turn are from FreeBSD's
// /usr/src/lib/msun/src/{e_log.c,s_log1p.c} (and, for exp, Naoki Shibata's
// public-domain SLEEF):
//
//	Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
//	Developed at SunPro, a Sun Microsystems, Inc. business.
//	Permission to use, copy, modify, and distribute this
//	software is freely granted, provided that this notice
//	is preserved.

import "math"

// pexp returns e**x, bit-identical on every architecture. It is the
// algorithm of Go's amd64 math.Exp assembly on a CPU with FMA (Shibata's
// method from SLEEF, public domain), written with math.FMA, which is
// correctly rounded everywhere: hardware FMA on arm64 and FMA-capable amd64,
// an exact software fallback elsewhere. So it returns exactly what math.Exp
// returned on the amd64 host that recorded the GoInfer streams.
func pexp(x float64) float64 {
	const (
		log2e    = 1.4426950408889634073599246810018920        // 1/ln2
		ln2U     = 0.69314718055966295651160180568695068359375 // upper half of ln2
		ln2L     = 0.28235290563031577122588448175013436025525412068e-12
		overflow = 7.09782712893384e+02
		// Below this every k underflows to 0 (k+1023 < -52).
		underflow = -7.5e+02
	)
	switch {
	case math.IsNaN(x) || math.IsInf(x, 1):
		return x
	case x > overflow:
		return math.Inf(1)
	case x < underflow: // includes -Inf
		return 0
	}
	// CVTSD2SL rounds to nearest even.
	k := int(math.RoundToEven(float64(log2e * x)))
	kf := float64(k)
	r := math.FMA(-ln2U, kf, x)
	r = math.FMA(-ln2L, kf, r)
	r = float64(r * 0.0625)
	// Taylor series of exp(r)-1 at r/16, then squared up four times.
	p := 2.4801587301587301587e-5
	for _, c := range [...]float64{
		1.9841269841269841270e-4,
		1.3888888888888888889e-3,
		8.3333333333333333333e-3,
		4.1666666666666666667e-2,
		1.6666666666666666667e-1,
		0.5,
		1.0,
	} {
		p = math.FMA(p, r, c)
	}
	y := float64(r * p)
	for range 3 {
		y = float64(y * (y + 2))
	}
	y = math.FMA(y+2, y, 1)
	// Scale by 2**k as the assembly does: one multiply by a normal power of
	// two, or for a subnormal result two multiplies (2**(k+1022), 2**-1022)
	// so that only the last one rounds.
	switch e := k + 1023; {
	case e >= 0x7ff:
		return math.Inf(1)
	case e > 0:
		return float64(y * math.Float64frombits(uint64(e)<<52))
	case e < -52:
		return 0
	default:
		y = float64(y * math.Float64frombits(uint64(e+1022)<<52))
		return float64(y * math.Float64frombits(1<<52))
	}
}

// plog returns the natural logarithm of x, bit-identical on every
// architecture.
func plog(x float64) float64 {
	const (
		ln2Hi = 6.93147180369123816490e-01 /* 3fe62e42 fee00000 */
		ln2Lo = 1.90821492927058770002e-10 /* 3dea39ef 35793c76 */
		l1    = 6.666666666666735130e-01   /* 3FE55555 55555593 */
		l2    = 3.999999999940941908e-01   /* 3FD99999 9997FA04 */
		l3    = 2.857142874366239149e-01   /* 3FD24924 94229359 */
		l4    = 2.222219843214978396e-01   /* 3FCC71C5 1D8E78AF */
		l5    = 1.818357216161805012e-01   /* 3FC74664 96CB03DE */
		l6    = 1.531383769920937332e-01   /* 3FC39A09 D078C69F */
		l7    = 1.479819860511658591e-01   /* 3FC2F112 DF3E5244 */
	)
	switch {
	case math.IsNaN(x) || math.IsInf(x, 1):
		return x
	case x < 0:
		return math.NaN()
	case x == 0:
		return math.Inf(-1)
	}
	f1, ki := math.Frexp(x) // exact
	if f1 < math.Sqrt2/2 {
		f1 *= 2 // exact
		ki--
	}
	f := f1 - 1
	k := float64(ki)

	s := f / (2 + f)
	s2 := float64(s * s)
	s4 := float64(s2 * s2)
	odd := l5 + float64(s4*l7)
	odd = l3 + float64(s4*odd)
	odd = l1 + float64(s4*odd)
	t1 := float64(s2 * odd)
	even := l4 + float64(s4*l6)
	even = l2 + float64(s4*even)
	t2 := float64(s4 * even)
	R := t1 + t2
	hfsq := float64(float64(0.5*f) * f)
	return float64(k*ln2Hi) - ((hfsq - (float64(s*(hfsq+R)) + float64(k*ln2Lo))) - f)
}

// plog1p returns log(1+x), accurate near zero and bit-identical on every
// architecture.
func plog1p(x float64) float64 {
	const (
		sqrt2M1     = 4.142135623730950488017e-01  // Sqrt(2)-1 = 0x3fda827999fcef34
		sqrt2HalfM1 = -2.928932188134524755992e-01 // Sqrt(2)/2-1 = 0xbfd2bec333018866
		small       = 1.0 / (1 << 29)              // 2**-29 = 0x3e20000000000000
		tiny        = 1.0 / (1 << 54)              // 2**-54
		two53       = 1 << 53                      // 2**53
		ln2Hi       = 6.93147180369123816490e-01   // 3fe62e42fee00000
		ln2Lo       = 1.90821492927058770002e-10   // 3dea39ef35793c76
		lp1         = 6.666666666666735130e-01     // 3FE5555555555593
		lp2         = 3.999999999940941908e-01     // 3FD999999997FA04
		lp3         = 2.857142874366239149e-01     // 3FD2492494229359
		lp4         = 2.222219843214978396e-01     // 3FCC71C51D8E78AF
		lp5         = 1.818357216161805012e-01     // 3FC7466496CB03DE
		lp6         = 1.531383769920937332e-01     // 3FC39A09D078C69F
		lp7         = 1.479819860511658591e-01     // 3FC2F112DF3E5244
	)
	switch {
	case x < -1 || math.IsNaN(x): // includes -Inf
		return math.NaN()
	case x == -1:
		return math.Inf(-1)
	case math.IsInf(x, 1):
		return math.Inf(1)
	}

	absx := math.Abs(x)
	var f float64
	var iu uint64
	k := 1
	if absx < sqrt2M1 { // |x| < Sqrt(2)-1
		if absx < small { // |x| < 2**-29
			if absx < tiny { // |x| < 2**-54
				return x
			}
			return x - float64(float64(x*x)*0.5)
		}
		if x > sqrt2HalfM1 { // Sqrt(2)/2-1 < x < Sqrt(2)-1
			k = 0
			f = x
			iu = 1
		}
	}
	var c float64
	if k != 0 {
		var u float64
		if absx < two53 {
			u = 1.0 + x
			iu = math.Float64bits(u)
			k = int((iu >> 52) - 1023)
			// correction term
			if k > 0 {
				c = 1.0 - (u - x)
			} else {
				c = x - (u - 1.0)
			}
			c /= u
		} else {
			u = x
			iu = math.Float64bits(u)
			k = int((iu >> 52) - 1023)
			c = 0
		}
		iu &= 0x000fffffffffffff
		if iu < 0x0006a09e667f3bcd { // mantissa of Sqrt(2)
			u = math.Float64frombits(iu | 0x3ff0000000000000) // normalize u
		} else {
			k++
			u = math.Float64frombits(iu | 0x3fe0000000000000) // normalize u/2
			iu = (0x0010000000000000 - iu) >> 2
		}
		f = u - 1.0 // Sqrt(2)/2 < u < Sqrt(2)
	}
	fk := float64(k)
	hfsq := float64(float64(0.5*f) * f)
	if iu == 0 { // |f| < 2**-20
		if f == 0 {
			if k == 0 {
				return 0
			}
			c += float64(fk * ln2Lo)
			return float64(fk*ln2Hi) + c
		}
		R := float64(hfsq * (1.0 - float64(0.66666666666666666*f))) // avoid division
		if k == 0 {
			return f - R
		}
		return float64(fk*ln2Hi) - ((R - (float64(fk*ln2Lo) + c)) - f)
	}
	s := f / (2.0 + f)
	z := float64(s * s)
	poly := lp6 + float64(z*lp7)
	poly = lp5 + float64(z*poly)
	poly = lp4 + float64(z*poly)
	poly = lp3 + float64(z*poly)
	poly = lp2 + float64(z*poly)
	poly = lp1 + float64(z*poly)
	R := float64(z * poly)
	if k == 0 {
		return f - (hfsq - float64(s*(hfsq+R)))
	}
	return float64(fk*ln2Hi) - ((hfsq - (float64(s*(hfsq+R)) + (float64(fk*ln2Lo) + c))) - f)
}
