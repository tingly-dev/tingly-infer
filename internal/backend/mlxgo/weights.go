package mlxgo

import (
	"fmt"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxplan"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxrt"
)

// floatDTypes are the checkpoint dtypes a full-precision weight, bias or norm
// may use. Quantized modules keep scales and biases in one of these.
var floatDTypes = []string{"float16", "bfloat16", "float32"}

// matrix is one linear or embedding module. A quantized module holds the
// packed uint32 weight plus its per-group scales and biases; an unquantized one
// holds just the weight. bias is the optional additive per-output bias.
type matrix struct {
	path string
	in   int
	out  int

	w       *mlxrt.Array
	scales  *mlxrt.Array
	biases  *mlxrt.Array
	bias    *mlxrt.Array
	dtype   mlxrt.Dtype
	quant   bool
	group   int
	bits    int
	mode    string
	scalesT string
}

func (m matrix) release() {
	for _, a := range []*mlxrt.Array{m.w, m.scales, m.biases, m.bias} {
		if a != nil {
			a.Release()
		}
	}
}

// layerWeights is one decoder block's parameters.
type layerWeights struct {
	inputNorm *mlxrt.Array
	postNorm  *mlxrt.Array
	qNorm     *mlxrt.Array // qwen3
	kNorm     *mlxrt.Array // qwen3

	q, k, v, o     matrix
	gate, up, down matrix
}

// weights is every parameter of the model.
type weights struct {
	embed  matrix
	lmHead *matrix // nil when embeddings are tied
	norm   *mlxrt.Array
	layers []layerWeights

	// owned lists every array in load order so Close can release them once.
	owned []*mlxrt.Array
}

func (w *weights) release() {
	for _, a := range w.owned {
		if a != nil {
			a.Release()
		}
	}
	w.owned = nil
}

// loader builds weights from a store, checking each tensor against the plan.
type loader struct {
	lib   *mlxrt.Library
	p     *mlxplan.Plan
	store *store
	w     *weights
}

func newLoader(lib *mlxrt.Library, p *mlxplan.Plan, s *store) *loader {
	return &loader{lib: lib, p: p, store: s, w: &weights{}}
}

func (l *loader) releaseAll() { l.w.release() }

// keep records an array so teardown can free it, then returns it.
func (l *loader) keep(a *mlxrt.Array) *mlxrt.Array {
	l.w.owned = append(l.w.owned, a)
	return a
}

// load reads every module the plan describes.
func (l *loader) load() (*weights, error) {
	p := l.p
	w := l.w

	var err error
	if w.embed, err = l.matrix("model.embed_tokens", p.Dims.Hidden, p.Dims.Vocab, false); err != nil {
		return nil, err
	}
	if !p.Dims.TieEmbeddings {
		m, err := l.matrix("lm_head", p.Dims.Hidden, p.Dims.Vocab, false)
		if err != nil {
			return nil, err
		}
		w.lmHead = &m
	}
	if w.norm, err = l.norm("model.norm", p.Dims.Hidden); err != nil {
		return nil, err
	}

	qDim := p.Dims.Heads * p.Dims.HeadDim
	kvDim := p.Dims.KVHeads * p.Dims.HeadDim
	w.layers = make([]layerWeights, len(p.Layers))
	for _, layer := range p.Layers {
		i := layer.Index
		pre := fmt.Sprintf("model.layers.%d", i)
		lw := &w.layers[i]
		if lw.inputNorm, err = l.norm(pre+".input_layernorm", p.Dims.Hidden); err != nil {
			return nil, err
		}
		if lw.postNorm, err = l.norm(pre+".post_attention_layernorm", p.Dims.Hidden); err != nil {
			return nil, err
		}
		if p.Attention.QKNorm {
			if lw.qNorm, err = l.norm(pre+".self_attn.q_norm", p.Dims.HeadDim); err != nil {
				return nil, err
			}
			if lw.kNorm, err = l.norm(pre+".self_attn.k_norm", p.Dims.HeadDim); err != nil {
				return nil, err
			}
		}
		if lw.q, err = l.matrix(pre+".self_attn.q_proj", p.Dims.Hidden, qDim, p.Attention.QKVBias); err != nil {
			return nil, err
		}
		if lw.k, err = l.matrix(pre+".self_attn.k_proj", p.Dims.Hidden, kvDim, p.Attention.QKVBias); err != nil {
			return nil, err
		}
		if lw.v, err = l.matrix(pre+".self_attn.v_proj", p.Dims.Hidden, kvDim, p.Attention.QKVBias); err != nil {
			return nil, err
		}
		if lw.o, err = l.matrix(pre+".self_attn.o_proj", qDim, p.Dims.Hidden, p.Attention.OBias); err != nil {
			return nil, err
		}
		if lw.gate, err = l.matrix(pre+".mlp.gate_proj", p.Dims.Hidden, p.Dims.Intermediate, p.MLP.Bias); err != nil {
			return nil, err
		}
		if lw.up, err = l.matrix(pre+".mlp.up_proj", p.Dims.Hidden, p.Dims.Intermediate, p.MLP.Bias); err != nil {
			return nil, err
		}
		if lw.down, err = l.matrix(pre+".mlp.down_proj", p.Dims.Intermediate, p.Dims.Hidden, p.MLP.Bias); err != nil {
			return nil, err
		}
	}
	return w, nil
}

// quantFor resolves one module's quantization from the plan: the model
// default, unless the plan records an embedding, lm_head or path override.
func quantFor(p *mlxplan.Plan, path string) mlxplan.QuantSpec {
	q := p.Quantization
	var spec mlxplan.QuantSpec
	if q.Enabled {
		spec = mlxplan.QuantSpec{Quantized: true, Bits: q.Bits, GroupSize: q.GroupSize, Mode: q.Mode}
	}
	switch path {
	case "model.embed_tokens":
		if q.Embedding != nil {
			return *q.Embedding
		}
	case "lm_head":
		if q.LMHead != nil {
			return *q.LMHead
		}
	default:
		if s, ok := q.Overrides[path]; ok {
			return s
		}
	}
	return spec
}

func (l *loader) matrix(path string, in, out int, bias bool) (matrix, error) {
	spec := quantFor(l.p, path)
	m := matrix{path: path, in: in, out: out}
	if !spec.Quantized {
		a, dt, err := l.store.array(l.lib, path+".weight", []int{out, in}, floatDTypes...)
		if err != nil {
			return matrix{}, err
		}
		m.w = l.keep(a)
		if m.dtype, err = dtypeOf(dt); err != nil {
			return matrix{}, fmt.Errorf("mlxgo: %s: %w", path, err)
		}
		if bias {
			b, err := l.biasTensor(path, out)
			if err != nil {
				return matrix{}, err
			}
			m.bias = b
		}
		return m, nil
	}

	mode := spec.Mode
	if mode == "" {
		mode = "affine"
	}
	if mode != "affine" {
		return matrix{}, fmt.Errorf("mlxgo: %s: quantization mode %q is unsupported (only affine)", path, mode)
	}
	if spec.Bits <= 0 || spec.Bits%2 != 0 || spec.Bits > 8 {
		return matrix{}, fmt.Errorf("mlxgo: %s: unsupported quantized bit width %d", path, spec.Bits)
	}
	if spec.GroupSize <= 0 || in%spec.GroupSize != 0 {
		return matrix{}, fmt.Errorf("mlxgo: %s: group size %d does not divide input %d", path, spec.GroupSize, in)
	}
	if in*spec.Bits%32 != 0 {
		return matrix{}, fmt.Errorf("mlxgo: %s: %d input columns at %d bits are not uint32-aligned", path, in, spec.Bits)
	}
	packed := in * spec.Bits / 32
	groups := in / spec.GroupSize

	w, _, err := l.store.array(l.lib, path+".weight", []int{out, packed}, "uint32")
	if err != nil {
		return matrix{}, err
	}
	m.w = l.keep(w)
	sc, sdt, err := l.store.array(l.lib, path+".scales", []int{out, groups}, floatDTypes...)
	if err != nil {
		return matrix{}, err
	}
	m.scales = l.keep(sc)
	m.scalesT = sdt
	bi, bdt, err := l.store.array(l.lib, path+".biases", []int{out, groups}, floatDTypes...)
	if err != nil {
		return matrix{}, err
	}
	if bdt != sdt {
		return matrix{}, fmt.Errorf("mlxgo: %s: scales are %s but biases are %s", path, sdt, bdt)
	}
	m.biases = l.keep(bi)
	if m.dtype, err = dtypeOf(sdt); err != nil {
		return matrix{}, fmt.Errorf("mlxgo: %s: %w", path, err)
	}
	m.quant, m.group, m.bits, m.mode = true, spec.GroupSize, spec.Bits, mode
	if bias {
		b, err := l.biasTensor(path, out)
		if err != nil {
			return matrix{}, err
		}
		m.bias = b
	}
	return m, nil
}

func (l *loader) biasTensor(path string, out int) (*mlxrt.Array, error) {
	a, _, err := l.store.array(l.lib, path+".bias", []int{out}, floatDTypes...)
	if err != nil {
		return nil, err
	}
	return l.keep(a), nil
}

func (l *loader) norm(path string, dim int) (*mlxrt.Array, error) {
	a, _, err := l.store.array(l.lib, path+".weight", []int{dim}, floatDTypes...)
	if err != nil {
		return nil, err
	}
	return l.keep(a), nil
}

func dtypeOf(name string) (mlxrt.Dtype, error) {
	switch name {
	case "float16":
		return mlxrt.Float16, nil
	case "bfloat16":
		return mlxrt.BFloat16, nil
	case "float32":
		return mlxrt.Float32, nil
	case "uint32":
		return mlxrt.Uint32, nil
	}
	return 0, fmt.Errorf("unsupported dtype %q", name)
}
