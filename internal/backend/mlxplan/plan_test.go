package mlxplan

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite testdata/golden")

type headerEntry struct {
	DType string `json:"dtype"`
	Shape []int  `json:"shape"`
}

type headerFixture struct {
	Source  string                 `json:"source"`
	Tensors map[string]headerEntry `json:"tensors"`
}

func loadFixture(t *testing.T, family Family) ([]byte, map[string]Tensor) {
	t.Helper()
	cfg, err := os.ReadFile(filepath.Join("testdata", "configs", string(family)+".json"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join("testdata", "headers", string(family)+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var hf headerFixture
	if err := json.Unmarshal(b, &hf); err != nil {
		t.Fatal(err)
	}
	headers := make(map[string]Tensor, len(hf.Tensors))
	for name, e := range hf.Tensors {
		headers[name] = Tensor{DType: e.DType, Shape: e.Shape}
	}
	return cfg, headers
}

func TestRealConfigs(t *testing.T) {
	checks := map[Family]func(*testing.T, *Plan){
		Qwen2: func(t *testing.T, p *Plan) {
			if p.Dims.HeadDim != 64 {
				t.Errorf("head_dim = %d, want 64 (derived from hidden/heads)", p.Dims.HeadDim)
			}
			if !p.Attention.QKVBias || p.Attention.OBias {
				t.Errorf("bias = qkv:%v o:%v, want qkv:true o:false", p.Attention.QKVBias, p.Attention.OBias)
			}
			if !p.Dims.TieEmbeddings || p.Quantization.LMHead != nil {
				t.Errorf("tie=%v lm_head override=%v, want tied with no head", p.Dims.TieEmbeddings, p.Quantization.LMHead)
			}
			if !p.Quantization.Enabled || p.Quantization.Bits != 4 || p.Quantization.GroupSize != 64 {
				t.Errorf("quantization = %+v, want 4-bit group 64", p.Quantization)
			}
			if p.Tokenizer.PreTokenizer != "qwen2" {
				t.Errorf("pre_tokenizer = %q, want qwen2", p.Tokenizer.PreTokenizer)
			}
		},
		Qwen3: func(t *testing.T, p *Plan) {
			if !p.Attention.QKNorm {
				t.Error("qk_norm = false, want true")
			}
			if p.Dims.HeadDim != 128 || p.Dims.Layers != 28 {
				t.Errorf("dims head_dim=%d layers=%d, want 128/28", p.Dims.HeadDim, p.Dims.Layers)
			}
			if !p.Dims.TieEmbeddings {
				t.Error("tie_embeddings = false, want true")
			}
		},
		Qwen3MoE: func(t *testing.T, p *Plan) {
			m := p.MLP.MoE
			if m == nil || m.Experts != 128 || m.TopK != 8 || m.Intermediate != 768 {
				t.Fatalf("moe = %+v, want 128 experts top-8 intermediate 768", m)
			}
			for _, l := range p.Layers {
				if l.MLP != "moe" {
					t.Fatalf("layer %d mlp = %q, want moe", l.Index, l.MLP)
				}
			}
			if p.Dims.TieEmbeddings {
				t.Error("tie_embeddings = true, want false")
			}
		},
		Llama: func(t *testing.T, p *Plan) {
			s := p.Attention.Rope.Scaling
			if s == nil || s.Type != "llama3" || s.Factor != 32 || s.OriginalMaxPosition != 8192 {
				t.Fatalf("rope scaling = %+v, want llama3 factor 32 original 8192", s)
			}
			if !p.Dims.TieEmbeddings || p.Attention.QKVBias {
				t.Errorf("tie=%v qkv_bias=%v, want true/false", p.Dims.TieEmbeddings, p.Attention.QKVBias)
			}
			if p.Tokenizer.PreTokenizer != "" {
				t.Errorf("pre_tokenizer = %q, want empty (llama 2 and 3 differ)", p.Tokenizer.PreTokenizer)
			}
		},
		Mistral: func(t *testing.T, p *Plan) {
			if p.Architecture.Family != Mistral || p.Architecture.Module != "llama" {
				t.Errorf("architecture = %+v, want mistral through module llama", p.Architecture)
			}
			if p.Dims.TieEmbeddings || p.Quantization.LMHead != nil {
				t.Errorf("tie=%v lm_head=%v, want untied with the default quantization", p.Dims.TieEmbeddings, p.Quantization.LMHead)
			}
			if p.Attention.SlidingWindow != 0 {
				t.Errorf("sliding_window = %d, want inactive", p.Attention.SlidingWindow)
			}
		},
		Gemma3: func(t *testing.T, p *Plan) {
			if p.Norm.Type != "rmsnorm_offset" || !p.Norm.PreFeedforward || !p.Norm.PostFeedforward {
				t.Errorf("norm = %+v, want gemma3 offset with sandwich norms", p.Norm)
			}
			if p.Attention.SlidingWindow != 512 || p.Attention.SlidingWindowPattern != 6 {
				t.Errorf("sliding = %d pattern %d, want 512/6", p.Attention.SlidingWindow, p.Attention.SlidingWindowPattern)
			}
			if p.Layers[0].Attention != "sliding" || p.Layers[5].Attention != "full" {
				t.Errorf("layers 0/5 = %q/%q, want sliding/full", p.Layers[0].Attention, p.Layers[5].Attention)
			}
			if p.Attention.Scale != 0.0625 {
				t.Errorf("scale = %v, want 1/sqrt(256)", p.Attention.Scale)
			}
			if !p.Attention.QKNorm || !p.Dims.TieEmbeddings || !p.MLP.Gated || p.MLP.Act != "gelu_approx" {
				t.Errorf("qk_norm=%v tie=%v gated=%v act=%q", p.Attention.QKNorm, p.Dims.TieEmbeddings, p.MLP.Gated, p.MLP.Act)
			}
		},
	}

	for _, family := range []Family{Qwen2, Qwen3, Qwen3MoE, Llama, Mistral, Gemma3} {
		t.Run(string(family), func(t *testing.T) {
			cfg, headers := loadFixture(t, family)
			p, err := Parse(cfg, headers)
			if err != nil {
				t.Fatal(err)
			}
			checks[family](t, p)

			got, err := p.JSON()
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join("testdata", "golden", string(family)+".json")
			if *update {
				if err := os.WriteFile(path, got, 0o644); err != nil {
					t.Fatal(err)
				}
				return
			}
			want, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("golden mismatch for %s (rerun with -update)\nfirst diff:\n%s", family, firstDiff(want, got))
			}
			if len(p.Audit.Consumed) == 0 {
				t.Error("audit consumed no keys")
			}
			if len(p.Layers) != p.Dims.Layers {
				t.Errorf("%d layers, want %d", len(p.Layers), p.Dims.Layers)
			}
		})
	}
}

func firstDiff(want, got []byte) string {
	wl, gl := strings.Split(string(want), "\n"), strings.Split(string(got), "\n")
	for i := 0; i < len(wl) || i < len(gl); i++ {
		var w, g string
		if i < len(wl) {
			w = wl[i]
		}
		if i < len(gl) {
			g = gl[i]
		}
		if w != g {
			return "line " + itoa(i+1) + ":\n  want: " + w + "\n  got:  " + g
		}
	}
	return "files differ"
}

func itoa(i int) string {
	b, _ := json.Marshal(i)
	return string(b)
}

func configJSON(t *testing.T, base map[string]any, set map[string]any) []byte {
	t.Helper()
	m := make(map[string]any, len(base)+len(set))
	for k, v := range base {
		m[k] = v
	}
	for k, v := range set {
		if v == nil {
			delete(m, k)
		} else {
			m[k] = v
		}
	}
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func qwen2Base() map[string]any {
	return map[string]any{
		"model_type": "qwen2", "architectures": []string{"Qwen2ForCausalLM"},
		"hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
		"num_key_value_heads": 2, "intermediate_size": 256, "vocab_size": 512,
		"rms_norm_eps": 1e-6, "max_position_embeddings": 1024, "rope_theta": 10000.0,
		"hidden_act": "silu", "tie_word_embeddings": true,
	}
}

func llamaBase() map[string]any {
	m := qwen2Base()
	m["model_type"] = "llama"
	m["architectures"] = []string{"LlamaForCausalLM"}
	m["max_position_embeddings"] = 4096
	return m
}

func mistralBase() map[string]any {
	m := llamaBase()
	m["model_type"] = "mistral"
	m["architectures"] = []string{"MistralForCausalLM"}
	m["tie_word_embeddings"] = false
	return m
}

func qwen3Base() map[string]any {
	m := qwen2Base()
	m["model_type"] = "qwen3"
	m["architectures"] = []string{"Qwen3ForCausalLM"}
	m["head_dim"] = 32
	return m
}

func qwen3MoEBase() map[string]any {
	m := qwen3Base()
	m["model_type"] = "qwen3_moe"
	m["architectures"] = []string{"Qwen3MoeForCausalLM"}
	m["tie_word_embeddings"] = false
	m["num_experts"] = 4
	m["num_experts_per_tok"] = 2
	m["moe_intermediate_size"] = 64
	m["decoder_sparse_step"] = 1
	m["mlp_only_layers"] = []int{}
	m["norm_topk_prob"] = true
	return m
}

func gemma3Base() map[string]any {
	return map[string]any{
		"model_type": "gemma3_text", "architectures": []string{"Gemma3ForCausalLM"},
		"hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
		"num_key_value_heads": 1, "head_dim": 32, "intermediate_size": 256,
		"vocab_size": 512, "rms_norm_eps": 1e-6, "max_position_embeddings": 1024,
		"rope_theta": 1e6, "rope_local_base_freq": 10000.0,
		"query_pre_attn_scalar": 32.0, "sliding_window": 4,
		"sliding_window_pattern": 2, "hidden_activation": "gelu_pytorch_tanh",
	}
}

// headersFor builds a checkpoint header set for a plan, using def for every
// linear/embedding module and overrides where given.
func headersFor(t *testing.T, p *Plan, def QuantSpec, overrides map[string]QuantSpec) map[string]Tensor {
	t.Helper()
	h := map[string]Tensor{}
	add := func(path, dtype string, shape ...int) {
		h[path] = Tensor{DType: dtype, Shape: append([]int(nil), shape...)}
	}
	for _, m := range p.modules() {
		if m.kind == modNorm {
			add(m.path+".weight", "float16", m.in)
			continue
		}
		if m.bias {
			add(m.path+".bias", "float16", m.out)
		}
		spec, ok := overrides[m.path]
		if !ok {
			spec = def
		}
		prefix := []int{}
		if m.experts > 0 {
			prefix = append(prefix, m.experts)
		}
		prefix = append(prefix, m.out)
		if !spec.Quantized {
			add(m.path+".weight", "float16", append(prefix, m.in)...)
			continue
		}
		add(m.path+".weight", "uint32", append(prefix, m.in*spec.Bits/32)...)
		cols := m.in / spec.GroupSize
		add(m.path+".scales", "float16", append(prefix, cols)...)
		add(m.path+".biases", "float16", append(prefix, cols)...)
	}
	return h
}

func TestSyntheticEdgeCases(t *testing.T) {
	t.Run("missing head_dim is derived", func(t *testing.T) {
		cfg := configJSON(t, qwen2Base(), map[string]any{"head_dim": nil})
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		if p.Dims.HeadDim != 32 {
			t.Fatalf("head_dim = %d, want 32 (hidden 128 / heads 4)", p.Dims.HeadDim)
		}
	})

	t.Run("smollm2 metadata keys are ignored", func(t *testing.T) {
		cfg := configJSON(t, llamaBase(), map[string]any{
			"is_llama_config": true, "rope_interleaved": false,
		})
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, key := range []string{"is_llama_config", "rope_interleaved"} {
			found := false
			for _, got := range p.Audit.Ignored {
				found = found || got == key
			}
			if !found {
				t.Errorf("%s is not in Audit.Ignored %v", key, p.Audit.Ignored)
			}
		}
	})

	t.Run("proportional partial rope", func(t *testing.T) {
		cfg := configJSON(t, qwen2Base(), map[string]any{
			"rope_scaling": map[string]any{
				"type": "proportional", "factor": 2.0, "partial_rotary_factor": 0.5,
			},
		})
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		if p.Attention.PartialRotaryFactor != 0.5 {
			t.Errorf("partial_rotary_factor = %v, want 0.5", p.Attention.PartialRotaryFactor)
		}
		if s := p.Attention.Rope.Scaling; s == nil || s.Type != "proportional" || s.Factor != 2 {
			t.Fatalf("scaling = %+v", s)
		}
	})

	t.Run("llama layer_types sliding", func(t *testing.T) {
		cfg := configJSON(t, llamaBase(), map[string]any{
			"sliding_window": 8,
			"layer_types":    []string{"sliding_attention", "full_attention"},
		})
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		if p.Attention.SlidingWindow != 8 {
			t.Errorf("sliding_window = %d, want 8", p.Attention.SlidingWindow)
		}
		if p.Layers[0].Attention != "sliding" || p.Layers[1].Attention != "full" {
			t.Errorf("layers = %+v", p.Layers)
		}
	})

	t.Run("moe layers and headers", func(t *testing.T) {
		cfg := configJSON(t, qwen3MoEBase(), nil)
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		if p.MLP.MoE == nil || p.Layers[0].MLP != "moe" {
			t.Fatalf("moe = %+v layers = %+v", p.MLP.MoE, p.Layers)
		}
		p, err = Parse(cfg, headersFor(t, p, QuantSpec{Quantized: true, Bits: 4, GroupSize: 64, Mode: "affine"}, nil))
		if err != nil {
			t.Fatal(err)
		}
		if !p.Quantization.Enabled || p.Quantization.Bits != 4 {
			t.Errorf("quantization = %+v", p.Quantization)
		}
		if p.Quantization.LMHead != nil {
			t.Errorf("lm_head override = %+v, want nil (same as default)", p.Quantization.LMHead)
		}
	})

	t.Run("embedding at different bits", func(t *testing.T) {
		cfg := configJSON(t, qwen2Base(), map[string]any{
			"quantization": map[string]any{
				"bits": 4, "group_size": 64,
				"model.embed_tokens": map[string]any{"bits": 8, "group_size": 32},
			},
		})
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		def := QuantSpec{Quantized: true, Bits: 4, GroupSize: 64, Mode: "affine"}
		embed := QuantSpec{Quantized: true, Bits: 8, GroupSize: 32, Mode: "affine"}
		p, err = Parse(cfg, headersFor(t, p, def, map[string]QuantSpec{"model.embed_tokens": embed}))
		if err != nil {
			t.Fatal(err)
		}
		if p.Quantization.Embedding == nil || p.Quantization.Embedding.Bits != 8 || p.Quantization.Embedding.GroupSize != 32 {
			t.Fatalf("embedding override = %+v, want 8-bit group 32", p.Quantization.Embedding)
		}
		if p.Quantization.Bits != 4 || p.Quantization.GroupSize != 64 {
			t.Errorf("default = %d/%d, want 4/64", p.Quantization.Bits, p.Quantization.GroupSize)
		}
	})

	t.Run("lm_head at different bits", func(t *testing.T) {
		cfg := configJSON(t, mistralBase(), map[string]any{
			"quantization": map[string]any{
				"bits": 4, "group_size": 64,
				"lm_head": map[string]any{"bits": 8, "group_size": 32},
			},
		})
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		def := QuantSpec{Quantized: true, Bits: 4, GroupSize: 64, Mode: "affine"}
		head := QuantSpec{Quantized: true, Bits: 8, GroupSize: 32, Mode: "affine"}
		p, err = Parse(cfg, headersFor(t, p, def, map[string]QuantSpec{"lm_head": head}))
		if err != nil {
			t.Fatal(err)
		}
		if p.Quantization.LMHead == nil || p.Quantization.LMHead.Bits != 8 {
			t.Fatalf("lm_head override = %+v", p.Quantization.LMHead)
		}
	})
}

func TestUnsupported(t *testing.T) {
	cases := []struct {
		name string
		cfg  []byte
		want string
	}{
		{"unknown architecture", configJSON(t, qwen2Base(), map[string]any{"model_type": "gpt2"}), "unsupported architecture"},
		{"multimodal gemma3", configJSON(t, gemma3Base(), map[string]any{"model_type": "gemma3"}), "multimodal gemma3 wrapper"},
		{"unknown key", configJSON(t, qwen2Base(), map[string]any{"mystery_field": 3}), "unknown config key"},
		{"out-of-family key", configJSON(t, qwen2Base(), map[string]any{"num_experts": 8}), "not read by family qwen2"},
		{"longrope", configJSON(t, qwen2Base(), map[string]any{"rope_scaling": map[string]any{"type": "longrope", "factor": 2}}), "not supported"},
		{"unknown rope key", configJSON(t, qwen2Base(), map[string]any{"rope_scaling": map[string]any{"type": "linear", "factor": 2, "weird": 1}}), "not read by rope scaling type"},
		{"qwen sliding on", configJSON(t, qwen2Base(), map[string]any{"use_sliding_window": true}), "not implemented"},
		{"qwen3 missing head_dim", configJSON(t, qwen3Base(), map[string]any{"head_dim": nil}), "required by qwen3"},
		{"qwen2 head_dim differs", configJSON(t, qwen2Base(), map[string]any{"head_dim": 16}), "qwen2 derives head_dim"},
		{"qwen2 qkv bias off", configJSON(t, qwen2Base(), map[string]any{"attention_bias": false}), "always uses q/k/v bias"},
		{"moe shared expert", configJSON(t, qwen3MoEBase(), map[string]any{"shared_expert_intermediate_size": 64}), "shared experts"},
		{"gemma softcap", configJSON(t, gemma3Base(), map[string]any{"final_logit_softcapping": 30.0}), "final-logit softcapping"},
		{"mxfp4", configJSON(t, qwen2Base(), map[string]any{"quantization": map[string]any{"bits": 4, "group_size": 32, "mode": "mxfp4"}}), "not supported"},
		{"qwen3_moe rope scaling", configJSON(t, qwen3MoEBase(), map[string]any{"rope_scaling": map[string]any{"type": "linear", "factor": 2}}), "ignores rope_scaling"},
		{"negative layer count", configJSON(t, qwen2Base(), map[string]any{"num_hidden_layers": -1}), "must be in [1,"},
		{"absurd vocab size", configJSON(t, qwen2Base(), map[string]any{"vocab_size": maxVocab + 1}), "must be in [1,"},
		{"zero kv heads", configJSON(t, qwen2Base(), map[string]any{"num_key_value_heads": 0}), "num_key_value_heads"},
		{"all-sliding llama", configJSON(t, llamaBase(), map[string]any{"sliding_window": 8, "layer_types": []string{"sliding_attention", "sliding_attention"}}), "at least one full_attention"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse(tc.cfg, nil)
			if err == nil {
				t.Fatal("Parse succeeded, want an error")
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %q does not contain %q", err, tc.want)
			}
			var ue *UnsupportedError
			if !errors.As(err, &ue) {
				t.Logf("note: plain error, not UnsupportedError: %v", err)
			}
		})
	}
}

func TestWeightMismatches(t *testing.T) {
	t.Run("config quantization disagrees", func(t *testing.T) {
		cfg := configJSON(t, mistralBase(), map[string]any{
			"quantization": map[string]any{"bits": 4, "group_size": 64},
		})
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		h := headersFor(t, p, QuantSpec{Quantized: true, Bits: 8, GroupSize: 64, Mode: "affine"}, nil)
		_, err = Parse(cfg, h)
		if err == nil || !strings.Contains(err.Error(), "weights say bits=8") {
			t.Fatalf("err = %v, want a bits mismatch", err)
		}
	})

	t.Run("config quantization but float weights", func(t *testing.T) {
		cfg := configJSON(t, mistralBase(), map[string]any{
			"quantization": map[string]any{"bits": 4, "group_size": 64},
		})
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		_, err = Parse(cfg, headersFor(t, p, QuantSpec{Quantized: false}, nil))
		if err == nil || !strings.Contains(err.Error(), "no checkpoint module is quantized") {
			t.Fatalf("err = %v, want a quantization mismatch", err)
		}
	})

	t.Run("per-expert layout", func(t *testing.T) {
		cfg := configJSON(t, qwen3MoEBase(), nil)
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		h := headersFor(t, p, QuantSpec{Quantized: true, Bits: 4, GroupSize: 64, Mode: "affine"}, nil)
		h["model.layers.0.mlp.experts.0.gate_proj.weight"] = Tensor{DType: "uint32", Shape: []int{64, 16}}
		_, err = Parse(cfg, h)
		if err == nil || !strings.Contains(err.Error(), "per-expert") {
			t.Fatalf("err = %v, want a per-expert rejection", err)
		}
	})

	t.Run("unknown module override", func(t *testing.T) {
		cfg := configJSON(t, qwen2Base(), map[string]any{
			"quantization": map[string]any{
				"bits": 4, "group_size": 64,
				"model.nope": map[string]any{"bits": 8, "group_size": 32},
			},
		})
		// With no headers the override is checked against the module table
		// derived from the config itself.
		_, err := Parse(cfg, nil)
		if err == nil || !strings.Contains(err.Error(), "no such module") {
			t.Fatalf("err = %v, want an unknown-module rejection", err)
		}
	})

	t.Run("extra quantized module", func(t *testing.T) {
		cfg := configJSON(t, qwen2Base(), nil)
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		h := headersFor(t, p, QuantSpec{Quantized: true, Bits: 4, GroupSize: 64, Mode: "affine"}, nil)
		h["model.layers.0.extra.scales"] = Tensor{DType: "float16", Shape: []int{1, 1}}
		_, err = Parse(cfg, h)
		if err == nil || !strings.Contains(err.Error(), "does not describe") {
			t.Fatalf("err = %v, want an unknown quantized-module rejection", err)
		}
	})

	t.Run("extra layer despite fewer config layers", func(t *testing.T) {
		cfg := configJSON(t, qwen2Base(), nil)
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		h := headersFor(t, p, QuantSpec{Quantized: false}, nil)
		h["model.layers.2.mlp.down_proj.weight"] = Tensor{DType: "float16", Shape: []int{128, 256}}
		_, err = Parse(cfg, h)
		if err == nil || !strings.Contains(err.Error(), "does not describe") {
			t.Fatalf("err = %v, want an unexpected-module rejection", err)
		}
	})

	t.Run("missing expected bias", func(t *testing.T) {
		cfg, headers := loadFixture(t, Qwen2)
		delete(headers, "model.layers.0.self_attn.q_proj.bias")
		_, err := Parse(cfg, headers)
		if err == nil || !strings.Contains(err.Error(), "lacks model.layers.0.self_attn.q_proj.bias") {
			t.Fatalf("err = %v, want a missing-bias rejection", err)
		}
	})

	t.Run("unexpected bias", func(t *testing.T) {
		cfg := configJSON(t, mistralBase(), nil)
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		h := headersFor(t, p, QuantSpec{Quantized: true, Bits: 4, GroupSize: 64, Mode: "affine"}, nil)
		h["model.layers.0.self_attn.q_proj.bias"] = Tensor{DType: "float16", Shape: []int{128}}
		_, err = Parse(cfg, h)
		if err == nil || !strings.Contains(err.Error(), "does not describe") {
			t.Fatalf("err = %v, want an unexpected-bias rejection", err)
		}
	})

	t.Run("non-float norm dtype", func(t *testing.T) {
		cfg := configJSON(t, qwen2Base(), nil)
		p, err := Parse(cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		h := headersFor(t, p, QuantSpec{Quantized: false}, nil)
		h["model.norm.weight"] = Tensor{DType: "int8", Shape: []int{128}}
		_, err = Parse(cfg, h)
		if err == nil || !strings.Contains(err.Error(), "unsupported norm dtype") {
			t.Fatalf("err = %v, want a norm-dtype rejection", err)
		}
	})

	t.Run("gemma3 dataclass defaults", func(t *testing.T) {
		cfg, headers := loadFixture(t, Gemma3)
		var m map[string]any
		if err := json.Unmarshal(cfg, &m); err != nil {
			t.Fatal(err)
		}
		delete(m, "head_dim")
		delete(m, "rms_norm_eps")
		p, err := Parse(configJSON(t, m, nil), headers)
		if err != nil {
			t.Fatal(err)
		}
		if p.Dims.HeadDim != 256 || p.Norm.Epsilon != 1e-6 {
			t.Errorf("head_dim=%d eps=%v, want the gemma3_text dataclass defaults 256/1e-6", p.Dims.HeadDim, p.Norm.Epsilon)
		}
	})

	t.Run("gemma tie mismatch", func(t *testing.T) {
		cfg, headers := loadFixture(t, Gemma3)
		var m map[string]any
		if err := json.Unmarshal(cfg, &m); err != nil {
			t.Fatal(err)
		}
		m["tie_word_embeddings"] = false
		cfg = configJSON(t, m, nil)
		_, err := Parse(cfg, headers)
		if err == nil || !strings.Contains(err.Error(), "tie_word_embeddings=false") {
			t.Fatalf("err = %v, want a tie mismatch", err)
		}
	})
}

func TestLoad(t *testing.T) {
	dir := t.TempDir()
	cfg, headers := loadFixture(t, Qwen2)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	writeSafetensors(t, filepath.Join(dir, "model.safetensors"), headers)
	if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), []byte("{{ messages }}"), 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if p.Tokenizer.Template != "chat_template.jinja" {
		t.Errorf("template = %q, want chat_template.jinja", p.Tokenizer.Template)
	}
	if len(p.Audit.Warnings) != 1 || !strings.Contains(p.Audit.Warnings[0], "inactive") {
		t.Errorf("warnings = %v, want only the inactive sliding-window note", p.Audit.Warnings)
	}
}

func TestFindTemplate(t *testing.T) {
	cases := []struct {
		name  string
		files map[string]string
		want  string
	}{
		{"valid jinja", map[string]string{"chat_template.jinja": "{{ messages }}"}, "chat_template.jinja"},
		{"empty jinja falls through", map[string]string{
			"chat_template.jinja":   "  \n",
			"tokenizer_config.json": `{"chat_template": "{{ messages }}"}`,
		}, "tokenizer_config.json"},
		{"empty tokenizer template", map[string]string{"tokenizer_config.json": `{"chat_template": ""}`}, ""},
		{"null named template", map[string]string{"tokenizer_config.json": `{"chat_template": {"default": null}}`}, ""},
		{"named template", map[string]string{"tokenizer_config.json": `{"chat_template": {"default": "x", "tools": "y"}}`}, "tokenizer_config.json"},
		{"template list", map[string]string{"tokenizer_config.json": `{"chat_template": ["{{ messages }}"]}`}, "tokenizer_config.json"},
		{"no files", nil, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			for name, body := range tc.files {
				if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			if got := findTemplate(dir); got != tc.want {
				t.Errorf("findTemplate = %q, want %q", got, tc.want)
			}
		})
	}
}

// writeSafetensors writes a header-only safetensors shard; the plan never
// reads tensor data.
func writeSafetensors(t *testing.T, path string, tensors map[string]Tensor) {
	t.Helper()
	reverse := map[string]string{
		"float64": "F64", "float32": "F32", "float16": "F16", "bfloat16": "BF16",
		"int64": "I64", "int32": "I32", "uint32": "U32", "uint8": "U8", "bool": "BOOL",
	}
	hdr := map[string]any{"__metadata__": map[string]string{"format": "mlx"}}
	for name, tensor := range tensors {
		dt, ok := reverse[tensor.DType]
		if !ok {
			t.Fatalf("%s: no safetensors spelling for %s", name, tensor.DType)
		}
		hdr[name] = map[string]any{"dtype": dt, "shape": tensor.Shape, "data_offsets": []int{0, 0}}
	}
	b, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(b)))
	if err := os.WriteFile(path, append(out, b...), 0o644); err != nil {
		t.Fatal(err)
	}
}
