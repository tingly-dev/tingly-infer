package mlxrt

import "math"

// Silu is sigmoid linear unit, x * sigmoid(x), the mlx.nn.silu formula.
func (a *Array) Silu(s *Stream) (*Array, error) {
	sig, err := a.Sigmoid(s)
	if err != nil {
		return nil, err
	}
	defer sig.Release()
	return a.Mul(s, sig)
}

// Gelu is the exact Gaussian error linear unit,
// x * (1 + erf(x / sqrt(2))) / 2, the mlx.nn.gelu formula.
func (a *Array) Gelu(s *Stream) (*Array, error) {
	inv, err := a.s.l.NewScalarFloat32(float32(math.Sqrt2))
	if err != nil {
		return nil, err
	}
	defer inv.Release()
	one, err := a.s.l.NewScalarFloat32(1)
	if err != nil {
		return nil, err
	}
	defer one.Release()
	two, err := a.s.l.NewScalarFloat32(2)
	if err != nil {
		return nil, err
	}
	defer two.Release()

	x, err := a.Div(s, inv)
	if err != nil {
		return nil, err
	}
	defer x.Release()
	e, err := x.Erf(s)
	if err != nil {
		return nil, err
	}
	defer e.Release()
	t, err := e.Add(s, one)
	if err != nil {
		return nil, err
	}
	defer t.Release()
	m, err := a.Mul(s, t)
	if err != nil {
		return nil, err
	}
	defer m.Release()
	return m.Div(s, two)
}

// GeluApprox is the tanh approximation mlx.nn.gelu_approx uses:
// 0.5*x*(1+tanh(sqrt(2/pi)*(t+0.044715*t^3))) with t = clip(x, -10, 10).
func (a *Array) GeluApprox(s *Stream) (*Array, error) {
	l := a.s.l
	mk := func(v float32) (*Array, error) { return l.NewScalarFloat32(v) }
	half, err := mk(0.5)
	if err != nil {
		return nil, err
	}
	defer half.Release()
	one, err := mk(1)
	if err != nil {
		return nil, err
	}
	defer one.Release()
	three, err := mk(3)
	if err != nil {
		return nil, err
	}
	defer three.Release()
	c, err := mk(0.044715)
	if err != nil {
		return nil, err
	}
	defer c.Release()
	k, err := mk(float32(math.Sqrt(2 / math.Pi)))
	if err != nil {
		return nil, err
	}
	defer k.Release()
	lo, err := mk(-10)
	if err != nil {
		return nil, err
	}
	defer lo.Release()
	hi, err := mk(10)
	if err != nil {
		return nil, err
	}
	defer hi.Release()

	t, err := a.Clip(s, lo, hi)
	if err != nil {
		return nil, err
	}
	defer t.Release()
	t3, err := t.Pow(s, three)
	if err != nil {
		return nil, err
	}
	defer t3.Release()
	ct3, err := t3.Mul(s, c)
	if err != nil {
		return nil, err
	}
	defer ct3.Release()
	inner, err := t.Add(s, ct3)
	if err != nil {
		return nil, err
	}
	defer inner.Release()
	scaled, err := inner.Mul(s, k)
	if err != nil {
		return nil, err
	}
	defer scaled.Release()
	th, err := scaled.Tanh(s)
	if err != nil {
		return nil, err
	}
	defer th.Release()
	u, err := th.Add(s, one)
	if err != nil {
		return nil, err
	}
	defer u.Release()
	hx, err := a.Mul(s, half)
	if err != nil {
		return nil, err
	}
	defer hx.Release()
	return hx.Mul(s, u)
}

// GeluFastApprox is x*sigmoid(1.702*x), mlx.nn.gelu_fast_approx.
func (a *Array) GeluFastApprox(s *Stream) (*Array, error) {
	k, err := a.s.l.NewScalarFloat32(1.702)
	if err != nil {
		return nil, err
	}
	defer k.Release()
	x, err := a.Mul(s, k)
	if err != nil {
		return nil, err
	}
	defer x.Release()
	sig, err := x.Sigmoid(s)
	if err != nil {
		return nil, err
	}
	defer sig.Release()
	return a.Mul(s, sig)
}
