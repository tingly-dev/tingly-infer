package runtime

import (
	"errors"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/model"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
)

func ownSpec() model.Spec {
	return model.Spec{Info: model.Info{ID: "own-test", NativeTokenizer: true, Sequences: true}}
}

// TestLlamaSurfaceAdmission covers the options that reach the llama.cpp
// loader. The binding selector is gone, so every admitted configuration uses
// the self-owned implementation.
func TestLlamaSurfaceAdmission(t *testing.T) {
	base := func() CPUOptions {
		return CPUOptions{Backend: "llama", Library: "/trusted/llama", Context: 512}
	}
	cases := []struct {
		name string
		edit func(*CPUOptions)
		want string
	}{
		{"default", func(o *CPUOptions) {}, ""},
		{"projector", func(o *CPUOptions) { o.MMProj = "/mall/proj.gguf" }, ""},
		{"adapter", func(o *CPUOptions) {
			o.Adapters = []backend.LoRA{{Name: "a", Path: "/mall/a.gguf", SHA256: strings.Repeat("a", 64)}}
		}, ""},
		{"offload", func(o *CPUOptions) { o.Sessions, o.OffloadMiB = 1, 16 }, ""},
		{"offload-layers", func(o *CPUOptions) { o.OffloadLayers = -2 }, ""},
		{"devices", func(o *CPUOptions) { o.OffloadLayers, o.Devices = -1, "MTL0" }, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			o := base()
			tc.edit(&o)
			_, err := o.resolve(ownSpec())
			if tc.want == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}

// TestLlamaExplicitCPULayers is the -offload-layers 0 regression: the CPU path
// must keep no device list, split or device ledger.
func TestLlamaExplicitCPULayers(t *testing.T) {
	o := CPUOptions{Backend: "llama", Library: "/trusted/llama", Context: 512, OffloadLayers: 0}
	resolved, err := o.resolve(ownSpec())
	if err != nil {
		t.Fatalf("offload-layers 0: %v", err)
	}
	cfg := resolved.config()
	if cfg.OffloadLayers != 0 || cfg.Devices != "" || cfg.Split != "" || cfg.SplitMode != "" || cfg.DeviceBudget != nil {
		t.Fatalf("CPU configuration changed: %+v", cfg)
	}
}

// TestLlamaModelSurfaces covers pooled embeddings (including encoder-only
// checkpoints), adapters, media, device placement and built-in templates.
func TestLlamaModelSurfaces(t *testing.T) {
	opts := CPUOptions{Backend: "llama", Library: "/trusted/llama", Context: 512}
	embedding := ownSpec()
	embedding.Embedding, embedding.EmbeddingDim, embedding.Pooling = true, 384, "mean"
	if _, err := opts.resolve(embedding); err != nil {
		t.Fatalf("embedding: %v", err)
	}
	encoder := ownSpec()
	encoder.Embedding, encoder.EmbeddingOnly = true, true
	encoder.EmbeddingDim, encoder.Pooling = 384, "cls"
	if _, err := opts.resolve(encoder); err != nil {
		t.Fatalf("embedding-only: %v", err)
	}
}

// TestLlamaAcceptsDeclaredBuiltinTemplate proves a checkpoint whose adapter
// selected a llama.cpp built-in renderer is admitted at resolution. The name
// is validated against the loaded library when the model opens.
func TestLlamaAcceptsDeclaredBuiltinTemplate(t *testing.T) {
	spec := ownSpec()
	spec.Program = &tpl.Program{Renderer: "llama", Builtin: "chatml"}
	opts := CPUOptions{Backend: "llama", Library: "/trusted/llama", Context: 512}
	if _, err := opts.resolve(spec); err != nil {
		t.Fatalf("declared built-in template rejected: %v", err)
	}
}

// TestSplitModeValidation covers the llama split modes at resolution: tensor
// with explicit devices is checked against llama.cpp's architecture list,
// auto reaches the engine as layer, and a single named device cannot split.
func TestSplitModeValidation(t *testing.T) {
	spec := ownSpec()
	opts := CPUOptions{Backend: "llama", Library: "/trusted/llama", Context: 512, OffloadLayers: -1, Devices: "CUDA0,CUDA1", SplitMode: "tensor"}
	if _, err := opts.resolve(spec); err != nil {
		t.Fatalf("tensor split rejected: %v", err)
	}
	deny := spec
	deny.Architecture = "deepseek2"
	if _, err := opts.resolve(deny); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("tensor split on deepseek2: %v", err)
	}
	opts.SplitMode = "auto"
	o, err := opts.resolve(spec)
	if err != nil || o.config().SplitMode != "layer" {
		t.Fatalf("auto: %v %q", err, o.config().SplitMode)
	}
	for _, bad := range []CPUOptions{
		{Backend: "llama", Library: "/l", Context: 512, OffloadLayers: -1, Devices: "CUDA0", SplitMode: "tensor"},
		{Backend: "llama", Library: "/l", Context: 512, OffloadLayers: -1, SplitMode: "columns"},
	} {
		if _, err := bad.resolve(spec); err == nil {
			t.Fatalf("accepted %+v", bad)
		}
	}
}
