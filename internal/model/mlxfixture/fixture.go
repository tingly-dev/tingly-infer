// Package mlxfixture writes a tiny, self-consistent MLX model directory for
// tests: a one-layer qwen2 graph with float32 weights, a byte-level BPE
// tokenizer and a Jinja chat template. It needs no download and no native
// library; the weights are deterministic so a CPU mlx-c build can run them.
package mlxfixture

import (
	_ "embed"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
)

//go:embed tokenizer.json
var tokenizerJSON []byte

// Geometry of the fixture graph.
const (
	Hidden = 8
	Heads  = 2
	KV     = 1
	Dim    = 4
	Inter  = 16
	Vocab  = 288
	// EOS is <|eot_id|>, the tokenizer_config.json eos_token.
	EOS = 271
)

// Template is the fixture's chat template. It only uses the tokenizer's
// added tokens, so rendering and tokenization round-trip.
const Template = "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}\n\n{{ m['content'] }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant\n\n{% endif %}"

// Write populates dir with config.json, model.safetensors, tokenizer.json and
// tokenizer_config.json.
func Write(dir string) error {
	config := map[string]any{
		"architectures":           []string{"Qwen2ForCausalLM"},
		"attention_dropout":       0.0,
		"bos_token_id":            270,
		"eos_token_id":            EOS,
		"hidden_act":              "silu",
		"hidden_size":             Hidden,
		"initializer_range":       0.02,
		"intermediate_size":       Inter,
		"max_position_embeddings": 4096,
		"max_window_layers":       1,
		"model_type":              "qwen2",
		"num_attention_heads":     Heads,
		"num_hidden_layers":       1,
		"num_key_value_heads":     KV,
		"rms_norm_eps":            1e-6,
		"rope_theta":              10000.0,
		"sliding_window":          4096,
		"tie_word_embeddings":     true,
		"torch_dtype":             "float32",
		"use_cache":               true,
		"use_sliding_window":      false,
		"vocab_size":              Vocab,
	}
	tokCfg := map[string]any{
		"bos_token":     "<|begin_of_text|>",
		"eos_token":     "<|eot_id|>",
		"chat_template": Template,
	}
	if err := writeJSON(filepath.Join(dir, "config.json"), config); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(dir, "tokenizer_config.json"), tokCfg); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), tokenizerJSON, 0o644); err != nil {
		return err
	}
	return writeWeights(filepath.Join(dir, "model.safetensors"))
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

func writeWeights(path string) error {
	tensors := map[string][]float32{}
	shapes := map[string][]int{}
	add := func(name string, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(math.Sin(float64(i)*0.37+float64(len(name)))) * 0.15
		}
		tensors[name], shapes[name] = v, shape
	}
	norm := func(name string, n int) {
		v := make([]float32, n)
		for i := range v {
			v[i] = 1 + float32(math.Cos(float64(i)*0.21))*0.05
		}
		tensors[name], shapes[name] = v, []int{n}
	}
	add("model.embed_tokens.weight", Vocab, Hidden)
	norm("model.norm.weight", Hidden)
	pre := "model.layers.0"
	norm(pre+".input_layernorm.weight", Hidden)
	norm(pre+".post_attention_layernorm.weight", Hidden)
	add(pre+".self_attn.q_proj.weight", Heads*Dim, Hidden)
	add(pre+".self_attn.k_proj.weight", KV*Dim, Hidden)
	add(pre+".self_attn.v_proj.weight", KV*Dim, Hidden)
	add(pre+".self_attn.o_proj.weight", Hidden, Heads*Dim)
	add(pre+".self_attn.q_proj.bias", Heads*Dim)
	add(pre+".self_attn.k_proj.bias", KV*Dim)
	add(pre+".self_attn.v_proj.bias", KV*Dim)
	add(pre+".mlp.gate_proj.weight", Inter, Hidden)
	add(pre+".mlp.up_proj.weight", Inter, Hidden)
	add(pre+".mlp.down_proj.weight", Hidden, Inter)

	names := make([]string, 0, len(tensors))
	for n := range tensors {
		names = append(names, n)
	}
	sort.Strings(names)
	header := map[string]any{}
	var data []byte
	for _, n := range names {
		start := len(data)
		for _, f := range tensors[n] {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(f))
		}
		header[n] = map[string]any{"dtype": "F32", "shape": shapes[n], "data_offsets": []int{start, len(data)}}
	}
	h, err := json.Marshal(header)
	if err != nil {
		return err
	}
	for len(h)%8 != 0 {
		h = append(h, ' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	out = append(out, h...)
	out = append(out, data...)
	return os.WriteFile(path, out, 0o644)
}
