package mlxgo

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxplan"
)

// TestSyntheticGrowth runs a one-layer model of tiny dimensions with weights
// written by the test. It exercises the branches the committed references do
// not: unquantized f32 weights, an untied lm_head, attention/MLP biases, linear
// RoPE scaling, and KV growth past the 256-token block. The check is
// self-consistency, not parity: prefilling 320 tokens in one pass must match a
// 200-token prefill followed by 120 decode steps, which crosses the growth
// boundary and copies the valid prefix.
func TestSyntheticGrowth(t *testing.T) {
	library := openLib(t)
	const (
		hidden = 8
		heads  = 2
		kv     = 1
		dim    = 4
		inter  = 16
		vocab  = 16
	)
	p := &mlxplan.Plan{
		Format:       mlxplan.Format,
		Architecture: mlxplan.Architecture{Family: mlxplan.Qwen2, ModelType: "qwen2", Module: "qwen2", Class: "Qwen2ForCausalLM"},
		Dims:         mlxplan.Dims{Hidden: hidden, Layers: 1, Heads: heads, KVHeads: kv, HeadDim: dim, Intermediate: inter, Vocab: vocab},
		Attention: mlxplan.Attention{
			Scale:   math.Pow(dim, -0.5),
			Rope:    mlxplan.Rope{Theta: 10000, Scaling: &mlxplan.RopeScaling{Type: "linear", Factor: 2}},
			QKVBias: true, OBias: true,
		},
		Norm: mlxplan.Norm{Type: "rmsnorm", Epsilon: 1e-5},
		MLP:  mlxplan.MLP{Act: "silu", Gated: true, Bias: true},
		Layers: []mlxplan.Layer{
			{Index: 0, Attention: "full", MLP: "dense"},
		},
	}

	tensors := map[string][]float32{}
	shapes := map[string][]int{}
	add := func(name string, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(math.Sin(float64(i)*0.37)) * 0.15
		}
		tensors[name] = v
		shapes[name] = shape
	}
	addNorm := func(name string, n int) {
		v := make([]float32, n)
		for i := range v {
			v[i] = 1 + float32(math.Cos(float64(i)*0.21))*0.05
		}
		tensors[name] = v
		shapes[name] = []int{n}
	}
	add("model.embed_tokens.weight", vocab, hidden)
	add("lm_head.weight", vocab, hidden)
	addNorm("model.norm.weight", hidden)
	pre := "model.layers.0"
	addNorm(pre+".input_layernorm.weight", hidden)
	addNorm(pre+".post_attention_layernorm.weight", hidden)
	add(pre+".self_attn.q_proj.weight", heads*dim, hidden)
	add(pre+".self_attn.k_proj.weight", kv*dim, hidden)
	add(pre+".self_attn.v_proj.weight", kv*dim, hidden)
	add(pre+".self_attn.o_proj.weight", hidden, heads*dim)
	add(pre+".self_attn.q_proj.bias", heads*dim)
	add(pre+".self_attn.k_proj.bias", kv*dim)
	add(pre+".self_attn.v_proj.bias", kv*dim)
	add(pre+".self_attn.o_proj.bias", hidden)
	add(pre+".mlp.gate_proj.weight", inter, hidden)
	add(pre+".mlp.up_proj.weight", inter, hidden)
	add(pre+".mlp.down_proj.weight", hidden, inter)
	add(pre+".mlp.gate_proj.bias", inter)
	add(pre+".mlp.up_proj.bias", inter)
	add(pre+".mlp.down_proj.bias", hidden)

	dir := t.TempDir()
	if err := writeSafetensors(filepath.Join(dir, "model.safetensors"), tensors, shapes); err != nil {
		t.Fatal(err)
	}
	m, err := Open(dir, Options{Library: library, Plan: p})
	if err != nil {
		t.Fatalf("open synthetic model: %v", err)
	}
	defer m.Close()

	full := make([]int32, 320)
	for i := range full {
		full[i] = int32(i % vocab)
	}
	want, err := m.Prefill(full)
	if err != nil {
		t.Fatal(err)
	}

	must := func(tokens []int32) {
		t.Helper()
		if _, err := m.Prefill(tokens); err != nil {
			t.Fatal(err)
		}
	}
	// Prefill 200 tokens (capacity 256), then decode 120 more: the cache grows
	// at token 57 of the decode run, exercising copyPrefix.
	must(full[:200])
	var last []float32
	for _, tok := range full[200:] {
		if last, err = m.Step(tok); err != nil {
			t.Fatalf("step %d: %v", tok, err)
		}
	}
	if len(last) != vocab {
		t.Fatalf("got %d logits, want %d", len(last), vocab)
	}
	maxDiff := 0.0
	for i := range last {
		d := math.Abs(float64(last[i] - want[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("incremental vs full prefill over the KV block: max |diff| %g", maxDiff)
	if maxDiff > 1e-3 {
		t.Fatalf("incremental logits differ by %g; KV growth or offsets are wrong", maxDiff)
	}
	if argmax32(last) != argmax32(want) {
		t.Fatalf("argmax differs: incremental %d, full %d", argmax32(last), argmax32(want))
	}
}

// writeSafetensors writes f32 tensors as a single-shard safetensors file.
func writeSafetensors(path string, tensors map[string][]float32, shapes map[string][]int) error {
	header := map[string]any{}
	offset := 0
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		v := tensors[name]
		header[name] = map[string]any{
			"dtype": "F32", "shape": shapes[name],
			"data_offsets": []int{offset, offset + len(v)*4},
		}
		offset += len(v) * 4
	}
	hb, err := json.Marshal(header)
	if err != nil {
		return err
	}
	for len(hb)%8 != 0 {
		hb = append(hb, ' ')
	}
	var out []byte
	lenBuf := make([]byte, 8)
	binary.LittleEndian.PutUint64(lenBuf, uint64(len(hb)))
	out = append(out, lenBuf...)
	out = append(out, hb...)
	for _, name := range names {
		for _, f := range tensors[name] {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(f))
			out = append(out, b[:]...)
		}
	}
	if err := os.WriteFile(path, out, 0o644); err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	return nil
}
