package mlxplan

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"sort"
	"strings"
)

// quantConfig is the parsed config.quantization / config.quantization_config.
// uniform applies to every linear and embedding module; overrides name module
// paths (without .weight) that differ, including explicit false (not
// quantized).
type quantConfig struct {
	uniform   QuantSpec
	overrides map[string]QuantSpec
}

// parseQuantization reads both config spellings and requires them to agree.
func (r *reader) parseQuantization() *quantConfig {
	var a, b *quantConfig
	if _, ok := r.raw["quantization"]; ok {
		a = r.parseQuantObject("quantization", false)
	}
	if _, ok := r.raw["quantization_config"]; ok {
		b = r.parseQuantObject("quantization_config", true)
	}
	if a != nil && b != nil {
		if !quantConfigsEqual(a, b) {
			r.problem("quantization_config", r.raw["quantization_config"], "disagrees with quantization %s", formatQuantConfig(a))
		}
		return a
	}
	if a != nil {
		return a
	}
	return b
}

func (r *reader) parseQuantObject(prefix string, transformers bool) *quantConfig {
	raw := r.raw[prefix]
	r.consume(prefix)
	if isNull(raw) {
		return nil
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		r.problem(prefix, raw, "expected an object")
		return nil
	}
	o := nestedReader{r: r, prefix: prefix, obj: obj}
	cfg := &quantConfig{}
	bits, bitsOK := o.integerValue("bits", true)
	group, groupOK := o.integerValue("group_size", true)
	mode := "affine"
	if v, ok := o.stringValue("mode"); ok {
		mode = v
	}
	if transformers {
		if v, ok := o.stringValue("quant_method"); ok && v != "mlx" {
			r.problem(prefix+".quant_method", obj["quant_method"], "unsupported quantization method %q (want mlx)", v)
		}
	}
	switch mode {
	case "affine":
	case "mxfp4", "nvfp4":
		r.problem(prefix+".mode", obj["mode"], "quantization mode %q is not supported (only affine)", mode)
	default:
		r.problem(prefix+".mode", obj["mode"], "unknown quantization mode %q (only affine)", mode)
	}
	if bitsOK && (bits < 2 || bits > 8) {
		r.problem(prefix+".bits", obj["bits"], "must be in [2, 8]")
	}
	if groupOK && group <= 0 {
		r.problem(prefix+".group_size", obj["group_size"], "must be positive")
	}
	cfg.uniform = QuantSpec{Quantized: true, Bits: bits, GroupSize: group, Mode: mode}

	for k, v := range obj {
		switch k {
		case "bits", "group_size", "mode":
			continue
		case "quant_method":
			if transformers {
				continue
			}
			r.problem(prefix+".quant_method", v, "quant_method belongs in quantization_config, not quantization")
			continue
		}
		path := strings.TrimSuffix(k, ".weight")
		spec, ok := r.parseQuantOverride(prefix+"."+k, v, cfg.uniform)
		if !ok {
			continue
		}
		if cfg.overrides == nil {
			cfg.overrides = map[string]QuantSpec{}
		}
		cfg.overrides[path] = spec
	}
	return cfg
}

// parseQuantOverride reads one per-module entry: an object with optional
// bits/group_size/mode, or false for an explicitly unquantized module.
func (r *reader) parseQuantOverride(key string, raw json.RawMessage, def QuantSpec) (QuantSpec, bool) {
	r.consume(key)
	if isNull(raw) {
		r.problem(key, raw, "expected an object or false")
		return QuantSpec{}, false
	}
	var b bool
	if err := json.Unmarshal(raw, &b); err == nil {
		if b {
			return def, true
		}
		return QuantSpec{Quantized: false}, true
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		r.problem(key, raw, "expected an object or false")
		return QuantSpec{}, false
	}
	o := nestedReader{r: r, prefix: key, obj: obj}
	out := def
	if v, ok := o.integerValue("bits", false); ok {
		out.Bits = v
		if v < 2 || v > 8 {
			r.problem(key+".bits", obj["bits"], "must be in [2, 8]")
		}
	}
	if v, ok := o.integerValue("group_size", false); ok {
		out.GroupSize = v
		if v <= 0 {
			r.problem(key+".group_size", obj["group_size"], "must be positive")
		}
	}
	if v, ok := o.stringValue("mode"); ok {
		out.Mode = v
		if v != "affine" {
			r.problem(key+".mode", obj["mode"], "quantization mode %q is not supported (only affine)", v)
		}
	}
	for k, v := range obj {
		switch k {
		case "bits", "group_size", "mode":
		default:
			r.problem(key+"."+k, v, "unknown quantization key")
		}
	}
	return out, true
}

func (o nestedReader) integerValue(k string, required bool) (int, bool) {
	raw, ok := o.obj[k]
	if !ok {
		if required {
			o.r.problem(o.key(k), nil, "required")
		}
		return 0, false
	}
	o.r.consume(o.key(k))
	v, err := parseInt(raw)
	if err != nil {
		o.r.problem(o.key(k), raw, "expected an integer")
		return 0, false
	}
	return v, true
}

func (o nestedReader) stringValue(k string) (string, bool) {
	raw, ok := o.obj[k]
	if !ok {
		return "", false
	}
	o.r.consume(o.key(k))
	v, err := parseString(raw)
	if err != nil {
		o.r.problem(o.key(k), raw, "expected a string")
		return "", false
	}
	return v, true
}

func quantConfigsEqual(a, b *quantConfig) bool {
	return a.uniform == b.uniform && maps.Equal(a.overrides, b.overrides)
}

func formatQuantConfig(c *quantConfig) string {
	if c == nil {
		return "null"
	}
	return fmt.Sprintf("bits=%d group_size=%d mode=%s (%d overrides)", c.uniform.Bits, c.uniform.GroupSize, c.uniform.Mode, len(c.overrides))
}

// modKind selects the shape and quantization rules for one weight module.
type modKind int

const (
	modNorm modKind = iota
	modLinear
	modEmbedding
	modLMHead
)

type module struct {
	path    string
	kind    modKind
	in, out int
	experts int  // >0: weight is [experts, out, in]
	bias    bool // checkpoint must carry <path>.bias of shape [out]
}

// modules is the complete set of weight modules the plan expects, in a stable
// order. It drives both shape validation and quantization inference, so a
// checkpoint with an unexpected module fails instead of being ignored.
func (p *Plan) modules() []module {
	h, v := p.Dims.Hidden, p.Dims.Vocab
	ms := []module{{path: "model.embed_tokens", kind: modEmbedding, in: h, out: v}}
	if !p.Dims.TieEmbeddings {
		ms = append(ms, module{path: "lm_head", kind: modLMHead, in: h, out: v})
	}
	qdim, kvdim := p.Dims.Heads*p.Dims.HeadDim, p.Dims.KVHeads*p.Dims.HeadDim
	for _, l := range p.Layers {
		pre := fmt.Sprintf("model.layers.%d", l.Index)
		ms = append(ms,
			module{path: pre + ".input_layernorm", kind: modNorm, in: h},
			module{path: pre + ".post_attention_layernorm", kind: modNorm, in: h},
		)
		if p.Norm.PreFeedforward {
			ms = append(ms, module{path: pre + ".pre_feedforward_layernorm", kind: modNorm, in: h})
		}
		if p.Norm.PostFeedforward {
			ms = append(ms, module{path: pre + ".post_feedforward_layernorm", kind: modNorm, in: h})
		}
		if p.Attention.QKNorm {
			ms = append(ms,
				module{path: pre + ".self_attn.q_norm", kind: modNorm, in: p.Dims.HeadDim},
				module{path: pre + ".self_attn.k_norm", kind: modNorm, in: p.Dims.HeadDim},
			)
		}
		ms = append(ms,
			module{path: pre + ".self_attn.q_proj", kind: modLinear, in: h, out: qdim, bias: p.Attention.QKVBias},
			module{path: pre + ".self_attn.k_proj", kind: modLinear, in: h, out: kvdim, bias: p.Attention.QKVBias},
			module{path: pre + ".self_attn.v_proj", kind: modLinear, in: h, out: kvdim, bias: p.Attention.QKVBias},
			module{path: pre + ".self_attn.o_proj", kind: modLinear, in: qdim, out: h, bias: p.Attention.OBias},
		)
		if l.MLP == "moe" {
			e := p.MLP.MoE
			ms = append(ms,
				module{path: pre + ".mlp.gate", kind: modLinear, in: h, out: e.Experts},
				module{path: pre + ".mlp.switch_mlp.gate_proj", kind: modLinear, in: h, out: e.Intermediate, experts: e.Experts},
				module{path: pre + ".mlp.switch_mlp.up_proj", kind: modLinear, in: h, out: e.Intermediate, experts: e.Experts},
				module{path: pre + ".mlp.switch_mlp.down_proj", kind: modLinear, in: e.Intermediate, out: h, experts: e.Experts},
			)
		} else {
			inter := p.Dims.Intermediate
			ms = append(ms,
				module{path: pre + ".mlp.gate_proj", kind: modLinear, in: h, out: inter, bias: p.MLP.Bias},
				module{path: pre + ".mlp.up_proj", kind: modLinear, in: h, out: inter, bias: p.MLP.Bias},
				module{path: pre + ".mlp.down_proj", kind: modLinear, in: inter, out: h, bias: p.MLP.Bias},
			)
		}
	}
	return append(ms, module{path: "model.norm", kind: modNorm, in: h})
}

func (p *Plan) applyWeights(headers map[string]Tensor) error {
	if headers == nil {
		if p.Architecture.Family == Gemma3 {
			return fmt.Errorf("mlxplan: gemma3 tie_word_embeddings is only visible in lm_head.weight; weight headers are required")
		}
		return p.quantFromConfigOnly()
	}
	for name := range headers {
		switch {
		case strings.Contains(name, ".mlp.experts."):
			return fmt.Errorf("mlxplan: %s: per-expert MoE weights are unsupported; mlx-community saves fused switch_mlp tensors", name)
		case strings.Contains(name, "shared_expert"):
			return fmt.Errorf("mlxplan: %s: shared-expert weights are unsupported by the qwen3_moe reference", name)
		}
	}

	_, hasLM := headers["lm_head.weight"]
	if p.Architecture.Family == Gemma3 {
		tie := !hasLM
		if p.cfgTie != nil && *p.cfgTie != tie {
			return fmt.Errorf("mlxplan: config tie_word_embeddings=%v but lm_head.weight is %s", *p.cfgTie, presence(hasLM))
		}
		p.Dims.TieEmbeddings = tie
	} else if p.Dims.TieEmbeddings && hasLM {
		p.Audit.Warnings = append(p.Audit.Warnings,
			"lm_head.weight is present but ignored because tie_word_embeddings is true")
	}

	seen := make(map[string]QuantSpec, len(p.Layers)*8)
	expectedBias := make(map[string]bool, len(p.Layers)*7)
	expectedTensor := make(map[string]bool, len(p.Layers)*10)
	for _, m := range p.modules() {
		t, ok := headers[m.path+".weight"]
		if !ok {
			return fmt.Errorf("mlxplan: checkpoint lacks %s.weight", m.path)
		}
		expectedTensor[m.path+".weight"] = true
		if m.kind == modNorm {
			switch t.DType {
			case "float16", "bfloat16", "float32":
			default:
				return fmt.Errorf("mlxplan: %s.weight has unsupported norm dtype %s", m.path, t.DType)
			}
			if len(t.Shape) != 1 || t.Shape[0] != m.in {
				return fmt.Errorf("mlxplan: %s.weight is %s%v, want a [%d] norm", m.path, t.DType, t.Shape, m.in)
			}
			continue
		}
		if m.bias {
			b, ok := headers[m.path+".bias"]
			if !ok {
				return fmt.Errorf("mlxplan: checkpoint lacks %s.bias, which the plan expects", m.path)
			}
			if len(b.Shape) != 1 || b.Shape[0] != m.out {
				return fmt.Errorf("mlxplan: %s.bias is %s%v, want a [%d] bias", m.path, b.DType, b.Shape, m.out)
			}
			switch b.DType {
			case "float16", "bfloat16", "float32":
			default:
				return fmt.Errorf("mlxplan: %s.bias has unsupported dtype %s", m.path, b.DType)
			}
			expectedBias[m.path] = true
			expectedTensor[m.path+".bias"] = true
		}
		spec, err := quantify(m, t, headers)
		if err != nil {
			return err
		}
		seen[m.path] = spec
		if spec.Quantized {
			expectedTensor[m.path+".scales"] = true
			expectedTensor[m.path+".biases"] = true
		}
	}
	// A tied model may still ship lm_head.weight; mlx-lm's sanitize drops it.
	allowExtra := map[string]bool{}
	if p.Dims.TieEmbeddings {
		allowExtra["lm_head.weight"] = true
	}
	for name := range headers {
		if !hasTensorSuffix(name) {
			continue
		}
		if expectedTensor[name] || allowExtra[name] {
			continue
		}
		return fmt.Errorf("mlxplan: checkpoint has %s, which the %s plan does not describe", name, p.Architecture.Family)
	}
	return p.resolveQuant(seen)
}

// hasTensorSuffix selects the tensor kinds the plan accounts for exactly.
// Other buffers (rotary frequencies, metadata tensors) are not shapes the
// graph builder takes.
func hasTensorSuffix(name string) bool {
	for _, suffix := range []string{".weight", ".scales", ".biases", ".bias"} {
		if strings.HasSuffix(name, suffix) {
			return true
		}
	}
	return false
}

func presence(ok bool) string {
	if ok {
		return "present"
	}
	return "absent"
}

// quantify derives one module's quantization from its packed weight, scales
// and biases. Only MLX affine quantization is representable.
func quantify(m module, t Tensor, headers map[string]Tensor) (QuantSpec, error) {
	prefix := make([]int, 0, 3)
	if m.experts > 0 {
		prefix = append(prefix, m.experts)
	}
	prefix = append(prefix, m.out)

	if t.DType != "uint32" {
		want := append(append([]int{}, prefix...), m.in)
		if !slices.Equal(t.Shape, want) {
			return QuantSpec{}, fmt.Errorf("mlxplan: %s.weight is %s%v, want the unquantized shape %v", m.path, t.DType, t.Shape, want)
		}
		switch t.DType {
		case "float16", "bfloat16", "float32":
		default:
			return QuantSpec{}, fmt.Errorf("mlxplan: %s.weight has unsupported dtype %s", m.path, t.DType)
		}
		return QuantSpec{Quantized: false}, nil
	}

	scales, ok := headers[m.path+".scales"]
	if !ok {
		return QuantSpec{}, fmt.Errorf("mlxplan: %s.weight is quantized but has no .scales", m.path)
	}
	biases, ok := headers[m.path+".biases"]
	if !ok {
		return QuantSpec{}, fmt.Errorf("mlxplan: %s.weight is quantized but has no .biases; only affine quantization is supported", m.path)
	}
	if len(t.Shape) != len(prefix)+1 || !slices.Equal(t.Shape[:len(prefix)], prefix) {
		return QuantSpec{}, fmt.Errorf("mlxplan: %s.weight is %s%v, want %v plus a packed last dimension", m.path, t.DType, t.Shape, prefix)
	}
	if len(scales.Shape) != len(t.Shape) || !slices.Equal(scales.Shape[:len(prefix)], prefix) {
		return QuantSpec{}, fmt.Errorf("mlxplan: %s.scales is %s%v, want %v plus one column per group", m.path, scales.DType, scales.Shape, prefix)
	}
	if !slices.Equal(biases.Shape, scales.Shape) {
		return QuantSpec{}, fmt.Errorf("mlxplan: %s.biases is %v, want the scales shape %v", m.path, biases.Shape, scales.Shape)
	}
	for _, aux := range []Tensor{scales, biases} {
		switch aux.DType {
		case "float16", "bfloat16", "float32":
		default:
			return QuantSpec{}, fmt.Errorf("mlxplan: %s has unsupported dtype %s", m.path, aux.DType)
		}
	}
	if m.in <= 0 {
		return QuantSpec{}, fmt.Errorf("mlxplan: %s has no logical input dimension", m.path)
	}
	packed := t.Shape[len(t.Shape)-1]
	if (32*packed)%m.in != 0 {
		return QuantSpec{}, fmt.Errorf("mlxplan: %s.weight packs %d columns for input %d; not a whole number of bits", m.path, packed, m.in)
	}
	bits := 32 * packed / m.in
	if bits < 2 || bits > 8 {
		return QuantSpec{}, fmt.Errorf("mlxplan: %s derives %d bits per weight, outside [2, 8]", m.path, bits)
	}
	cols := scales.Shape[len(scales.Shape)-1]
	if cols <= 0 || m.in%cols != 0 {
		return QuantSpec{}, fmt.Errorf("mlxplan: %s.scales has %d columns for input %d; group size is not an integer", m.path, cols, m.in)
	}
	return QuantSpec{Quantized: true, Bits: bits, GroupSize: m.in / cols, Mode: "affine"}, nil
}

// resolveQuant checks the observed module specs against config.quantization,
// or derives a default from the weights when the config has none.
func (p *Plan) resolveQuant(seen map[string]QuantSpec) error {
	var quantized []string
	for path, s := range seen {
		if s.Quantized {
			quantized = append(quantized, path)
		}
	}
	sort.Strings(quantized)

	if cfg := p.quant; cfg != nil {
		if len(quantized) == 0 {
			return fmt.Errorf("mlxplan: config declares %s but no checkpoint module is quantized", formatQuantConfig(cfg))
		}
		for path, got := range seen {
			want := cfg.uniform
			if o, ok := cfg.overrides[path]; ok {
				want = o
			}
			if want != got {
				return fmt.Errorf("mlxplan: %s weights say bits=%d group_size=%d quantized=%v, config says bits=%d group_size=%d quantized=%v",
					path, got.Bits, got.GroupSize, got.Quantized, want.Bits, want.GroupSize, want.Quantized)
			}
		}
		for path := range cfg.overrides {
			if _, ok := seen[path]; !ok {
				return fmt.Errorf("mlxplan: quantization names %s, but the checkpoint has no such module", path)
			}
		}
		p.setQuant(cfg.uniform, seen)
		return nil
	}

	if len(quantized) == 0 {
		p.Quantization = Quantization{}
		return nil
	}
	def := seen[quantized[0]]
	for _, path := range quantized[1:] {
		if seen[path] != def {
			return fmt.Errorf("mlxplan: checkpoint mixes quantization (%s is bits=%d group_size=%d, %s is bits=%d group_size=%d) and config.json has no quantization to choose a default",
				quantized[0], def.Bits, def.GroupSize, path, seen[path].Bits, seen[path].GroupSize)
		}
	}
	p.setQuant(def, seen)
	return nil
}

func (p *Plan) setQuant(def QuantSpec, seen map[string]QuantSpec) {
	q := Quantization{Enabled: def.Quantized, Bits: def.Bits, GroupSize: def.GroupSize, Mode: def.Mode}
	for path, spec := range seen {
		if spec == def {
			continue
		}
		switch path {
		case "model.embed_tokens":
			s := spec
			q.Embedding = &s
		case "lm_head":
			s := spec
			q.LMHead = &s
		default:
			if q.Overrides == nil {
				q.Overrides = map[string]QuantSpec{}
			}
			q.Overrides[path] = spec
		}
	}
	p.Quantization = q
}

// quantFromConfigOnly is the headers-less path: trust config.json, which
// cannot distinguish F16 from BF16 or verify the per-module overrides' bits,
// but still rejects an override that names no module.
func (p *Plan) quantFromConfigOnly() error {
	if p.quant == nil {
		p.Quantization = Quantization{}
		return nil
	}
	known := make(map[string]bool)
	for _, m := range p.modules() {
		if m.kind != modNorm {
			known[m.path] = true
		}
	}
	for path := range p.quant.overrides {
		if !known[path] {
			return fmt.Errorf("mlxplan: quantization names %s, but %s has no such module", path, p.Architecture.Family)
		}
	}
	q := Quantization{
		Enabled:   true,
		Bits:      p.quant.uniform.Bits,
		GroupSize: p.quant.uniform.GroupSize,
		Mode:      p.quant.uniform.Mode,
	}
	for path, spec := range p.quant.overrides {
		s := spec
		switch path {
		case "model.embed_tokens":
			q.Embedding = &s
		case "lm_head":
			q.LMHead = &s
		default:
			if q.Overrides == nil {
				q.Overrides = map[string]QuantSpec{}
			}
			q.Overrides[path] = s
		}
	}
	p.Quantization = q
	return nil
}
