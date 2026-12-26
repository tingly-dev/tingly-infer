package setup

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
)

// ModelConfig builds an infer.ModelConfig for the installed model using the
// resolved weights and runtime directories. Pass id as the route ID; empty uses
// the catalog name. Callers can adjust the returned config (Preload, KeepAlive,
// Options, Replicas and so on) before handing it to infer.NewManager. An MLX
// model's Path is its model directory and Options select the mlx backend
// with the installed MLX runtime; it loads on macOS arm64 only. A llama.cpp
// model installed with a GPU runtime requests GPU offload (OffloadLayers -1, or
// infer.AutoMetal on Metal); set Options.OffloadLayers to 0 to force the CPU.
func (r *Result) ModelConfig(id string) (infer.ModelConfig, error) {
	if r == nil {
		return infer.ModelConfig{}, errors.New("setup: nil result")
	}
	if r.Path == "" {
		return infer.ModelConfig{}, fmt.Errorf("setup: model %s has no installed weights", r.Model.Name)
	}
	if id == "" {
		id = r.Model.Name
	}
	cfg := infer.ModelConfig{ID: id}
	switch r.Model.Hardware {
	case catalog.HardwareSpeech:
		lib := r.RuntimeDir(RuntimeWhisper)
		if lib == "" {
			return cfg, fmt.Errorf("setup: model %s needs the whisper runtime, which was not installed", r.Model.Name)
		}
		cfg.Speech = &infer.SpeechModel{Path: r.Path, Library: lib}
	case catalog.HardwareImage:
		lib := r.RuntimeDir(RuntimeSDCPP)
		if lib == "" {
			return cfg, fmt.Errorf("setup: model %s needs the stable-diffusion.cpp runtime, which was not installed", r.Model.Name)
		}
		img := &infer.ImageModel{Diffusion: r.Path, Library: lib}
		for _, f := range r.Files {
			switch f.Role {
			case catalog.RoleTextEncoder:
				img.TextEncoder = f.Path
			case catalog.RoleVision:
				img.Vision = f.Path
			case catalog.RoleVAE:
				img.VAE = f.Path
			}
		}
		cfg.Image = img
	case catalog.HardwareMLX:
		lib := r.RuntimeDir(RuntimeMLX)
		if lib == "" {
			return cfg, fmt.Errorf("setup: model %s needs the MLX runtime (macOS arm64 only), which was not installed", r.Model.Name)
		}
		// The MLX backend serves the directory holding config.json, the
		// safetensors weights and the tokenizer files.
		cfg.Path = r.Dir
		cfg.Options = infer.CPUOptions{Backend: infer.BackendMLX, Library: lib}
	default:
		lib := r.RuntimeDir(RuntimeLlama)
		switch r.Model.Hardware {
		case catalog.HardwareVision, catalog.HardwareAudio, catalog.HardwareGPU:
			if lib == "" {
				return cfg, fmt.Errorf("setup: model %s needs the llama.cpp runtime, which was not installed", r.Model.Name)
			}
		}
		cfg.Path = r.Path
		cfg.Options = infer.CPUOptions{Library: lib, MMProj: r.Projector}
		if lib != "" {
			cfg.Options.OffloadLayers = offloadLayersFor(r.runtimeProfile(RuntimeLlama))
		}
	}
	return cfg, nil
}

// offloadLayersFor requests GPU offload for a GPU runtime: Metal plans unified
// memory itself, and CUDA or Vulkan use the Manager's automatic placement
// (one device, several devices, partial offload, then CPU). A cpu runtime
// keeps every layer on the host.
func offloadLayersFor(profile string) int {
	switch profile {
	case ProfileMetal:
		return infer.AutoMetal
	case ProfileCUDA, ProfileAMD:
		return -1
	}
	return 0
}

// runtimeProfile is the profile suffix of an installed runtime's target, for
// example cuda for linux-amd64-cuda.
func (r *Result) runtimeProfile(kind Runtime) string {
	rt, ok := r.Runtime(kind)
	if !ok || r.RuntimeDir(kind) == "" {
		return ""
	}
	if i := strings.LastIndexByte(rt.Target, '-'); i >= 0 {
		return rt.Target[i+1:]
	}
	return ""
}
