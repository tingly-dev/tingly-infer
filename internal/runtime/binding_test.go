package runtime

import (
	"errors"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/model"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
)

func ownSpec() model.Spec {
	return model.Spec{Info: model.Info{ID: "own-test", NativeTokenizer: true, Sequences: true}}
}

func TestLlamaBindingValidation(t *testing.T) {
	base := func() CPUOptions {
		return CPUOptions{Backend: "llama", Library: "/trusted/llama", Context: 512}
	}
	cases := []struct {
		name string
		edit func(*CPUOptions)
		want string
	}{
		{"default", func(o *CPUOptions) {}, ""},
		{"yzma", func(o *CPUOptions) { o.LlamaBinding = "yzma" }, ""},
		{"own", func(o *CPUOptions) { o.LlamaBinding = "own" }, ""},
		{"unknown", func(o *CPUOptions) { o.LlamaBinding = "other" }, "unknown llama binding"},
		{"cpu", func(o *CPUOptions) { o.Backend, o.Library, o.LlamaBinding = "", "", "own" }, "requires the llama backend"},
		{"projector", func(o *CPUOptions) { o.LlamaBinding, o.MMProj = "own", "/mall/proj.gguf" }, "media input"},
		{"adapter", func(o *CPUOptions) {
			o.LlamaBinding = "own"
			o.Adapters = []backend.LoRA{{Name: "a"}}
		}, "LoRA adapters"},
		{"offload", func(o *CPUOptions) { o.LlamaBinding, o.Sessions, o.OffloadMiB = "own", 1, 16 }, "KV offload"},
		{"gpu-layers", func(o *CPUOptions) { o.LlamaBinding, o.GPULayers = "own", -2 }, ""},
		{"devices", func(o *CPUOptions) { o.LlamaBinding, o.GPULayers, o.GPUDevice = "own", -1, "MTL0" }, ""},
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
			if !errors.Is(err, ErrUnsupported) && tc.name != "unknown" {
				t.Fatalf("error %v does not wrap ErrUnsupported", err)
			}
		})
	}
}

// TestOwnBindingExplicitCPULayers is the -gpu-layers 0 regression: the own
// binding must keep the CPU path unchanged, with no device list, split or VRAM
// ledger, exactly like the default.
func TestOwnBindingExplicitCPULayers(t *testing.T) {
	o := CPUOptions{Backend: "llama", Library: "/trusted/llama", Context: 512, LlamaBinding: llamacpp.BindingOwn, GPULayers: 0}
	resolved, err := o.resolve(ownSpec())
	if err != nil {
		t.Fatalf("gpu-layers 0: %v", err)
	}
	cfg := resolved.config()
	if cfg.GPULayers != 0 || cfg.GPUDevice != "" || cfg.GPUSplit != "" || cfg.GPUSplitMode != "" || cfg.VRAM != nil {
		t.Fatalf("CPU configuration changed: %+v", cfg)
	}
}

func TestOwnBindingRefusesUnsupportedModelSurfaces(t *testing.T) {
	opts := CPUOptions{Backend: "llama", Library: "/trusted/llama", Context: 512, LlamaBinding: llamacpp.BindingOwn}
	cases := []struct {
		name string
		spec model.Spec
		want string
	}{
		{"embedding", func() model.Spec {
			s := ownSpec()
			s.Embedding = true
			return s
		}(), "embeddings"},
		{"embedding-only", func() model.Spec {
			s := ownSpec()
			s.EmbeddingOnly = true
			return s
		}(), "embedding-only"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := opts.resolve(tc.spec)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
			if !errors.Is(err, ErrUnsupported) {
				t.Fatalf("error %v does not wrap ErrUnsupported", err)
			}
		})
	}
}

// TestOwnBindingAcceptsDeclaredBuiltinTemplate proves the own binding now
// covers the last native surface: a checkpoint whose adapter selected a
// llama.cpp built-in renderer is admitted at resolution. The renderer name is
// validated against the loaded library when the model opens.
func TestOwnBindingAcceptsDeclaredBuiltinTemplate(t *testing.T) {
	spec := ownSpec()
	spec.Program = &tpl.Program{Renderer: "llama", Builtin: "chatml"}
	opts := CPUOptions{Backend: "llama", Library: "/trusted/llama", Context: 512, LlamaBinding: llamacpp.BindingOwn}
	if _, err := opts.resolve(spec); err != nil {
		t.Fatalf("declared built-in template rejected: %v", err)
	}
}
