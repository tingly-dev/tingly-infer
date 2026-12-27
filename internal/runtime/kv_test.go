package runtime

import (
	"errors"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/model"
)

func kvOptionSpec() model.Spec {
	return model.Spec{Info: model.Info{ID: model.QwenID, Sequences: true}, KV: model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}}
}

func TestKVTypeOptions(t *testing.T) {
	spec := kvOptionSpec()
	o, err := (CPUOptions{Backend: "llama", KVType: "q8_0"}).resolve(spec)
	if err != nil || o.KVType != model.KVTypeQ8_0 {
		t.Fatal(o.KVType, err)
	}
	o, err = (CPUOptions{Backend: "llama"}).resolve(spec)
	if err != nil || o.KVType != model.KVTypeF16 {
		t.Fatal("default", o.KVType, err)
	}
	if _, err := (CPUOptions{Backend: "llama", KVType: "q4_k"}).resolve(spec); err == nil {
		t.Fatal("accepted an unknown kv type")
	}
	// MLX owns a different KV layout and cannot quantize it.
	if _, err := (CPUOptions{Backend: "mlx", KVType: "q4_0"}).resolve(spec); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	// llama.cpp stores a quantized row as whole 32-element blocks.
	unaligned := spec
	unaligned.KV = model.KVGeometry{Blocks: 24, KVHeads: 1, KeyLength: 10, ValueLength: 10}
	if _, err := (CPUOptions{Backend: "llama", KVType: "q8_0"}).resolve(unaligned); !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "divisible by 32") {
		t.Fatal(err)
	}
	missing := spec
	missing.KV = model.KVGeometry{Blocks: 24}
	if _, err := (CPUOptions{Backend: "llama", KVType: "q8_0"}).resolve(missing); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	embed := spec
	embed.Info.Embedding, embed.Info.EmbeddingOnly = true, true
	if _, err := (CPUOptions{Backend: "llama", KVType: "q4_0"}).resolve(embed); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}

func TestKVStats(t *testing.T) {
	spec := kvOptionSpec()
	o, err := (CPUOptions{Backend: "llama", KVType: "q8_0", Context: 512, Parallel: 2, Sessions: 1}).resolve(spec)
	if err != nil {
		t.Fatal(err)
	}
	kv := kvStats(spec, o)
	if kv == nil || kv.Type != "q8_0" || kv.BytesPerToken != 6528 || kv.Slots != 3 ||
		kv.BytesPerSlot != 6528*512 || kv.Bytes != 6528*512*3 {
		t.Fatalf("%+v", kv)
	}
	// Slot bytes use the same 256-token padding as the planner and llama.cpp.
	small, err := (CPUOptions{Backend: "llama", KVType: "q8_0", Context: 128}).resolve(spec)
	if err != nil {
		t.Fatal(err)
	}
	if kv := kvStats(spec, small); kv == nil || kv.BytesPerSlot != 6528*256 {
		t.Fatalf("padded slot %+v", kv)
	}
	if kvStats(spec, CPUOptions{Backend: "mlx", Context: 512}) != nil {
		t.Fatal("MLX must not report a llama KV estimate")
	}
}
