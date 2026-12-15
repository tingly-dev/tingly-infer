package mlxgo

import (
	"fmt"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxplan"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxrt"
)

// graph executes the plan's forward pass on one MLX stream. It is not safe for
// concurrent use; Model confines it to its locked goroutine.
type graph struct {
	lib *mlxrt.Library
	s   *mlxrt.Stream
	p   *mlxplan.Plan
	w   *weights
	kv  []kvCache

	offset int
	scale  float32
	rope   ropeConfig
}

type ropeConfig struct {
	dims        int
	traditional bool
	base        float32
	scale       float32
}

func newGraph(lib *mlxrt.Library, s *mlxrt.Stream, p *mlxplan.Plan, w *weights) (*graph, error) {
	r, err := ropeFor(p)
	if err != nil {
		return nil, err
	}
	return &graph{
		lib: lib, s: s, p: p, w: w,
		kv:    make([]kvCache, len(p.Layers)),
		scale: float32(p.Attention.Scale),
		rope:  r,
	}, nil
}

// ropeFor translates the plan's rotary configuration. The plan supports more
// scaling modes than the graph implements, so an unhandled one fails here
// rather than silently using plain RoPE.
func ropeFor(p *mlxplan.Plan) (ropeConfig, error) {
	r := ropeConfig{
		dims:        p.Dims.HeadDim,
		traditional: p.Attention.Rope.Traditional,
		base:        float32(p.Attention.Rope.Theta),
		scale:       1,
	}
	if p.Attention.PartialRotaryFactor != 0 && p.Attention.PartialRotaryFactor != 1 {
		return ropeConfig{}, fmt.Errorf("mlxgo: partial rotary factor %v is unsupported", p.Attention.PartialRotaryFactor)
	}
	if s := p.Attention.Rope.Scaling; s != nil {
		switch s.Type {
		case "", "default":
		case "linear":
			if s.Factor <= 0 {
				return ropeConfig{}, fmt.Errorf("mlxgo: rope scaling factor %v", s.Factor)
			}
			r.scale = float32(1 / s.Factor)
		default:
			return ropeConfig{}, fmt.Errorf("mlxgo: rope scaling %q is not implemented (only default and linear)", s.Type)
		}
	}
	if r.dims <= 0 || r.dims%2 != 0 {
		return ropeConfig{}, fmt.Errorf("mlxgo: rotary dimension %d must be positive and even", r.dims)
	}
	return r, nil
}

// reset clears every layer's cache, as Prefill starts a new sequence.
func (g *graph) reset() {
	for i := range g.kv {
		g.kv[i].reset()
	}
	g.offset = 0
}

// forward runs the prompt or one token and returns the last position's logits
// in vocabulary order as float32.
func (g *graph) forward(tokens []int32) ([]float32, error) {
	if len(tokens) == 0 {
		return nil, fmt.Errorf("mlxgo: empty token sequence")
	}
	L := len(tokens)
	for _, t := range tokens {
		if t < 0 || int(t) >= g.p.Dims.Vocab {
			return nil, fmt.Errorf("mlxgo: token %d outside vocabulary %d", t, g.p.Dims.Vocab)
		}
	}
	offset := g.offset

	h, err := g.embed(tokens)
	if err != nil {
		return nil, err
	}
	defer func() { h.Release() }()

	mask, maskMode, err := g.mask(L, offset)
	if err != nil {
		return nil, err
	}
	if mask != nil {
		defer mask.Release()
	}

	for i := range g.w.layers {
		next, err := g.block(h, &g.w.layers[i], &g.kv[i], mask, maskMode, offset)
		if err != nil {
			return nil, err
		}
		h.Release()
		h = next
	}

	n, err := g.rms(h, g.w.norm)
	if err != nil {
		return nil, err
	}
	defer n.Release()

	last, err := n.Slice(g.s, mlxrt.Dims{0, int32(L - 1), 0}, mlxrt.Dims{1, int32(L), int32(g.p.Dims.Hidden)}, unitStride(3))
	if err != nil {
		return nil, err
	}
	defer last.Release()

	logits, err := g.head(last)
	if err != nil {
		return nil, err
	}
	defer logits.Release()

	f, err := logits.Astype(g.s, mlxrt.Float32)
	if err != nil {
		return nil, err
	}
	defer f.Release()
	out, err := f.Float32s(g.s)
	if err != nil {
		return nil, err
	}
	g.offset = offset + L
	return out, nil
}

// mask returns the attention mask and SDPA mask mode for L query positions at
// absolute position offset, mirroring mlx-lm's create_attention_mask: one query
// position with full attention passes no mask, a prompt with an empty cache
// uses the fused causal mode, and a prompt on top of a cache (chunked prefill)
// gets an explicit boolean mask. The graph only feeds Prefill (offset 0) and
// Step (L 1) today, but the offset branch keeps a caller-supplied future path
// correct.
func (g *graph) mask(L, offset int) (*mlxrt.Array, string, error) {
	switch {
	case L == 1:
		return nil, "", nil
	case offset == 0:
		return nil, "causal", nil
	}
	S := offset + L
	m, err := g.lib.NewBool(causalMask(L, offset), mlxrt.Dims{1, 1, int32(L), int32(S)})
	return m, "array", err
}

// causalMask is the boolean [L, S] lower-triangular mask with the query rows
// at absolute positions offset..offset+L-1, row-major, true = keep.
func causalMask(L, offset int) []bool {
	S := offset + L
	data := make([]bool, L*S)
	for i := 0; i < L; i++ {
		qpos := offset + i
		row := data[i*S : (i+1)*S]
		for j := 0; j <= qpos; j++ {
			row[j] = true
		}
	}
	return data
}

func (g *graph) embed(tokens []int32) (*mlxrt.Array, error) {
	idx, err := g.lib.NewInt32(tokens, mlxrt.Dims{1, int32(len(tokens))})
	if err != nil {
		return nil, err
	}
	defer idx.Release()

	e := &g.w.embed
	if !e.quant {
		return e.w.TakeAxis(g.s, idx, 0)
	}
	w, err := e.w.TakeAxis(g.s, idx, 0)
	if err != nil {
		return nil, err
	}
	defer w.Release()
	sc, err := e.scales.TakeAxis(g.s, idx, 0)
	if err != nil {
		return nil, err
	}
	defer sc.Release()
	bi, err := e.biases.TakeAxis(g.s, idx, 0)
	if err != nil {
		return nil, err
	}
	defer bi.Release()
	return w.Dequantize(g.s, sc, bi, e.group, e.bits, e.mode)
}

// head projects hidden states to vocabulary logits. A tied model multiplies by
// the embedding matrix, quantized or not, exactly as
// mlx.nn.Embedding.as_linear does.
func (g *graph) head(x *mlxrt.Array) (*mlxrt.Array, error) {
	if g.w.lmHead != nil {
		return g.linear(x, g.w.lmHead)
	}
	e := &g.w.embed
	if e.quant {
		return x.QuantizedMatmul(g.s, e.w, e.scales, e.biases, true, e.group, e.bits, e.mode)
	}
	wt, err := e.w.Transpose(g.s, mlxrt.Dims{1, 0})
	if err != nil {
		return nil, err
	}
	defer wt.Release()
	return x.Matmul(g.s, wt)
}

func (g *graph) linear(x *mlxrt.Array, m *matrix) (*mlxrt.Array, error) {
	var y *mlxrt.Array
	var err error
	if m.quant {
		y, err = x.QuantizedMatmul(g.s, m.w, m.scales, m.biases, true, m.group, m.bits, m.mode)
	} else {
		wt, terr := m.w.Transpose(g.s, mlxrt.Dims{1, 0})
		if terr != nil {
			return nil, terr
		}
		y, err = x.Matmul(g.s, wt)
		wt.Release()
	}
	if err != nil {
		return nil, err
	}
	if m.bias != nil {
		z, err := y.Add(g.s, m.bias)
		y.Release()
		return z, err
	}
	return y, nil
}

func (g *graph) rms(x, weight *mlxrt.Array) (*mlxrt.Array, error) {
	return g.lib.RMSNorm(g.s, x, weight, float32(g.p.Norm.Epsilon))
}

// heads reshapes a projection result [1, L, heads*dim] to [1, heads, L, dim].
func (g *graph) heads(x *mlxrt.Array, n, dim int) (*mlxrt.Array, error) {
	L := int32(0)
	if s, err := x.Shape(); err != nil {
		return nil, err
	} else {
		L = s[1]
	}
	r, err := x.Reshape(g.s, mlxrt.Dims{1, L, int32(n), int32(dim)})
	if err != nil {
		return nil, err
	}
	out, err := r.Transpose(g.s, mlxrt.Dims{0, 2, 1, 3})
	r.Release()
	return out, err
}

func (g *graph) block(x *mlxrt.Array, lw *layerWeights, kv *kvCache, mask *mlxrt.Array, maskMode string, offset int) (*mlxrt.Array, error) {
	n, err := g.rms(x, lw.inputNorm)
	if err != nil {
		return nil, err
	}
	attn, err := g.attention(n, lw, kv, mask, maskMode, offset)
	n.Release()
	if err != nil {
		return nil, err
	}
	defer attn.Release()

	h, err := x.Add(g.s, attn)
	if err != nil {
		return nil, err
	}
	defer h.Release()

	p, err := g.rms(h, lw.postNorm)
	if err != nil {
		return nil, err
	}
	mlp, err := g.mlp(p, lw)
	p.Release()
	if err != nil {
		return nil, err
	}
	defer mlp.Release()

	return h.Add(g.s, mlp)
}

func (g *graph) attention(x *mlxrt.Array, lw *layerWeights, kv *kvCache, mask *mlxrt.Array, maskMode string, offset int) (*mlxrt.Array, error) {
	q, err := g.linear(x, &lw.q)
	if err != nil {
		return nil, err
	}
	defer q.Release()
	k, err := g.linear(x, &lw.k)
	if err != nil {
		return nil, err
	}
	defer k.Release()
	v, err := g.linear(x, &lw.v)
	if err != nil {
		return nil, err
	}
	defer v.Release()

	qh, err := g.heads(q, g.p.Dims.Heads, g.p.Dims.HeadDim)
	if err != nil {
		return nil, err
	}
	defer func() { qh.Release() }()
	kh, err := g.heads(k, g.p.Dims.KVHeads, g.p.Dims.HeadDim)
	if err != nil {
		return nil, err
	}
	defer func() { kh.Release() }()
	vh, err := g.heads(v, g.p.Dims.KVHeads, g.p.Dims.HeadDim)
	if err != nil {
		return nil, err
	}
	defer vh.Release()

	if lw.qNorm != nil {
		qn, err := g.rms(qh, lw.qNorm)
		if err != nil {
			return nil, err
		}
		qh.Release()
		qh = qn
	}
	if lw.kNorm != nil {
		kn, err := g.rms(kh, lw.kNorm)
		if err != nil {
			return nil, err
		}
		kh.Release()
		kh = kn
	}

	qr, err := g.ropeAt(qh, offset)
	if err != nil {
		return nil, err
	}
	defer qr.Release()
	qrk, err := g.ropeAt(kh, offset)
	if err != nil {
		return nil, err
	}
	defer qrk.Release()

	keys, values, err := kv.update(g, qrk, vh)
	if err != nil {
		return nil, err
	}
	defer keys.Release()
	defer values.Release()

	out, err := g.lib.ScaledDotProductAttention(g.s, qr, keys, values, mlxrt.SDPAOptions{
		Scale:    g.scale,
		Mask:     mask,
		MaskMode: maskMode,
	})
	if err != nil {
		return nil, err
	}
	defer out.Release()

	merged, err := out.Transpose(g.s, mlxrt.Dims{0, 2, 1, 3})
	if err != nil {
		return nil, err
	}
	defer merged.Release()
	L := int32(0)
	if s, err := merged.Shape(); err != nil {
		return nil, err
	} else {
		L = s[1]
	}
	flat, err := merged.Reshape(g.s, mlxrt.Dims{1, L, int32(g.p.Dims.Heads * g.p.Dims.HeadDim)})
	if err != nil {
		return nil, err
	}
	defer flat.Release()
	return g.linear(flat, &lw.o)
}

func (g *graph) mlp(x *mlxrt.Array, lw *layerWeights) (*mlxrt.Array, error) {
	gate, err := g.linear(x, &lw.gate)
	if err != nil {
		return nil, err
	}
	defer gate.Release()
	up, err := g.linear(x, &lw.up)
	if err != nil {
		return nil, err
	}
	defer up.Release()

	act, err := gate.Silu(g.s)
	if err != nil {
		return nil, err
	}
	defer act.Release()
	prod, err := act.Mul(g.s, up)
	if err != nil {
		return nil, err
	}
	defer prod.Release()
	return g.linear(prod, &lw.down)
}

// ropeAt applies rotary embeddings at absolute position offset. mlx_fast_rope
// treats the scalar offset as the first position of the sequence, so the
// prefill's L rows get positions offset..offset+L-1.
func (g *graph) ropeAt(x *mlxrt.Array, offset int) (*mlxrt.Array, error) {
	return g.lib.FastRope(g.s, x, mlxrt.RopeOptions{
		Dims:        g.rope.dims,
		Traditional: g.rope.traditional,
		Base:        g.rope.base,
		Scale:       g.rope.scale,
		Offset:      offset,
	})
}
