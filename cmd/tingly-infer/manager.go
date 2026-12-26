package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/limitread"
	"github.com/tingly-dev/tingly-infer/profile"
)

// placement overrides inherited GPU settings. Nil fields inherit.
type placement struct {
	Device *string `json:"devices"`
	Split  *string `json:"split"`
	Mode   *string `json:"split_mode"`
	Layers *int    `json:"offload_layers"`
	// CPUExperts and TensorOverrides keep tensors on the host or a device.
	CPUExperts      *int                   `json:"cpu_experts"`
	TensorOverrides []infer.TensorOverride `json:"tensor_overrides"`
	KV              *string                `json:"kv_placement"`
}

func (p placement) apply(o *infer.CPUOptions) {
	if p.Layers != nil {
		o.OffloadLayers = *p.Layers
		if o.OffloadLayers == 0 {
			o.Devices = ""
			o.Split = ""
			o.SplitMode = ""
			o.DeviceBudget = nil
			o.CPUExperts = 0
			o.TensorOverrides = nil
			o.KVPlacement = ""
		}
	}
	if p.Device != nil {
		o.Devices = *p.Device
		o.Split = ""
	}
	if p.Split != nil {
		o.Split = *p.Split
	}
	if p.Mode != nil {
		o.SplitMode = *p.Mode
	}
	if p.CPUExperts != nil {
		o.CPUExperts = *p.CPUExperts
	}
	if p.TensorOverrides != nil {
		o.TensorOverrides = p.TensorOverrides
	}
	if p.KV != nil {
		o.KVPlacement = *p.KV
	}
}

type registration struct {
	ID         string                `json:"id"`
	Path       string                `json:"path"`
	Adapters   []adapterRegistration `json:"adapters"`
	MMProj     string                `json:"mmproj,omitempty"`
	Image      *infer.ImageModel     `json:"image,omitempty"`
	Speech     *infer.SpeechModel    `json:"speech,omitempty"`
	Preload    bool                  `json:"preload"`
	Persistent bool                  `json:"persistent"`
	KeepAlive  string                `json:"keep_alive"`
	// KVType overrides the inherited llama.cpp KV cache element type.
	KVType *string `json:"kv_type,omitempty"`
	// Runtime overrides the per-model subset of the service runtime options.
	Runtime *modelRuntime `json:"runtime,omitempty"`
	placement
	// Isolation overrides the process-wide mode: "worker" or "in-process".
	Isolation *string `json:"isolation"`
	// Replicas lists one placement override per instance, applied on top of
	// the model's own placement. Empty means a single instance.
	Replicas []placement `json:"replicas"`
}

// maxModelsBytes bounds the model catalog. It lists paths and placements, not
// weights, so 8 MiB is room for thousands of entries and still a ceiling.
const maxModelsBytes = 8 << 20

func readModels(path string, base infer.CPUOptions, pinned bool) ([]infer.ModelConfig, error) {
	data, err := limitread.File(path, maxModelsBytes)
	if err != nil {
		return nil, err
	}
	var entries []registration
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err = dec.Decode(&entries); err != nil {
		return nil, err
	}
	if dec.Decode(new(any)) != io.EOF || len(entries) == 0 {
		return nil, errors.New("expected a nonempty JSON array of models")
	}
	return resolveModels(path, entries, base, pinned)
}

func parseKeepAlive(s string) (time.Duration, error) {
	if s == "" {
		return 0, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil || d < 0 {
		return 0, errors.New("invalid duration")
	}
	return d, nil
}

func resolveModels(path string, entries []registration, base infer.CPUOptions, pinned bool) ([]infer.ModelConfig, error) {
	return resolveModelsWith(path, entries, base, pinned, applyProfile)
}

// resolveModelsWith resolves paths, lifecycle and placement for every entry.
// check, when non-nil, validates each instance's effective options against the
// host devices; operator commands pass nil so a missing library is reported as
// a warning instead of aborting the whole resolution.
func resolveModelsWith(path string, entries []registration, base infer.CPUOptions, pinned bool, check func(*infer.CPUOptions, *infer.ModelConfig) error) ([]infer.ModelConfig, error) {
	var err error
	var configs []infer.ModelConfig
	for _, r := range entries {
		if r.Image != nil {
			if r.Path != "" {
				return nil, fmt.Errorf("model %q must set either path or image, not both", r.ID)
			}
			if len(r.Adapters) > 0 {
				return nil, fmt.Errorf("model %q: adapters are for a text model, not an image block", r.ID)
			}
			if r.MMProj != "" {
				return nil, fmt.Errorf("model %q: mmproj is for a text model, not an image block", r.ID)
			}
			if r.KVType != nil {
				return nil, fmt.Errorf("model %q: kv_type is for a text model, not an image block", r.ID)
			}
			if r.Runtime != nil {
				return nil, fmt.Errorf("model %q: runtime is for a text model, not an image block", r.ID)
			}
			for _, p := range []*string{&r.Image.Diffusion, &r.Image.TextEncoder, &r.Image.Vision, &r.Image.VAE, &r.Image.Library} {
				if *p != "" && !filepath.IsAbs(*p) {
					*p = filepath.Join(filepath.Dir(path), *p)
				}
			}
			cfg := infer.ModelConfig{Image: r.Image, ID: r.ID, Options: base, PinnedOnly: pinned, Preload: r.Preload, Persistent: r.Persistent}
			cfg.KeepAlive, err = parseKeepAlive(r.KeepAlive)
			if err != nil {
				return nil, fmt.Errorf("invalid keep_alive for %q", r.ID)
			}
			if r.Isolation != nil {
				hang := time.Duration(0)
				if cfg.Options.Isolation != nil {
					hang = cfg.Options.Isolation.HangTimeout
				}
				if *r.Isolation != "worker" {
					hang = 0
				}
				if cfg.Options.Isolation, err = isolation(*r.Isolation, hang); err != nil {
					return nil, fmt.Errorf("model %q: %w", r.ID, err)
				}
			}
			if len(r.Replicas) > infer.MaxReplicas {
				return nil, fmt.Errorf("at most %d replicas for %q", infer.MaxReplicas, r.ID)
			}
			r.placement.apply(&cfg.Options)
			for _, p := range r.Replicas {
				o := cfg.Options
				p.apply(&o)
				// GPU layers are a llama.cpp setting; image replicas carry
				// only their placement.
				cfg.Replicas = append(cfg.Replicas, infer.Replica{Devices: o.Devices, Split: o.Split, SplitMode: o.SplitMode})
			}
			configs = append(configs, cfg)
			continue
		}
		if r.Speech != nil {
			if r.Path != "" || r.Image != nil {
				return nil, fmt.Errorf("model %q must set exactly one of path, image or speech", r.ID)
			}
			if len(r.Adapters) > 0 || r.MMProj != "" || r.KVType != nil || r.Runtime != nil {
				return nil, fmt.Errorf("model %q: adapters, mmproj, kvType and runtime are for a text model, not a speech block", r.ID)
			}
			// whisper.cpp runs on the CPU in a worker; a llama.cpp placement
			// would be silently ignored, so reject it instead.
			placed := r.Device != nil || r.Split != nil || r.Mode != nil || r.Layers != nil
			for _, p := range r.Replicas {
				placed = placed || p.Device != nil || p.Split != nil || p.Mode != nil || p.Layers != nil
			}
			if placed {
				return nil, fmt.Errorf("model %q: placement is for llama.cpp models, not a speech block", r.ID)
			}
			if !filepath.IsAbs(r.Speech.Path) {
				r.Speech.Path = filepath.Join(filepath.Dir(path), r.Speech.Path)
			}
			if r.Speech.Library != "" && !filepath.IsAbs(r.Speech.Library) {
				r.Speech.Library = filepath.Join(filepath.Dir(path), r.Speech.Library)
			}
			cfg := infer.ModelConfig{Speech: r.Speech, ID: r.ID, Options: base, PinnedOnly: pinned, Preload: r.Preload, Persistent: r.Persistent}
			cfg.KeepAlive, err = parseKeepAlive(r.KeepAlive)
			if err != nil {
				return nil, fmt.Errorf("invalid keep_alive for %q", r.ID)
			}
			if r.Isolation != nil {
				hang := time.Duration(0)
				if cfg.Options.Isolation != nil {
					hang = cfg.Options.Isolation.HangTimeout
				}
				if *r.Isolation != "worker" {
					hang = 0
				}
				if cfg.Options.Isolation, err = isolation(*r.Isolation, hang); err != nil {
					return nil, fmt.Errorf("model %q: %w", r.ID, err)
				}
			}
			if len(r.Replicas) > infer.MaxReplicas {
				return nil, fmt.Errorf("at most %d replicas for %q", infer.MaxReplicas, r.ID)
			}
			for range r.Replicas {
				cfg.Replicas = append(cfg.Replicas, infer.Replica{})
			}
			configs = append(configs, cfg)
			continue
		}
		if r.Path == "" {
			return nil, errors.New("model path required")
		}
		if !filepath.IsAbs(r.Path) {
			r.Path = filepath.Join(filepath.Dir(path), r.Path)
		}
		if r.MMProj != "" && !filepath.IsAbs(r.MMProj) {
			r.MMProj = filepath.Join(filepath.Dir(path), r.MMProj)
		}
		cfg := infer.ModelConfig{Path: r.Path, ID: r.ID, Options: base, PinnedOnly: pinned, Preload: r.Preload, Persistent: r.Persistent}
		if r.KVType != nil && r.Runtime != nil && r.Runtime.KVType != nil {
			return nil, fmt.Errorf("model %q: set either kv_type or runtime.kv_type, not both", r.ID)
		}
		if err := checkAdapters(r.Adapters); err != nil {
			return nil, fmt.Errorf("model %q: %w", r.ID, err)
		}
		for _, a := range r.Adapters {
			if !filepath.IsAbs(a.Path) {
				a.Path = filepath.Join(filepath.Dir(path), a.Path)
			}
			cfg.Options.Adapters = append(cfg.Options.Adapters, infer.LoRA{Name: a.Name, Path: a.Path, SHA256: a.SHA256})
		}
		if r.MMProj != "" {
			cfg.Options.MMProj = r.MMProj
		}
		if r.KVType != nil {
			cfg.Options.KVType = infer.KVType(*r.KVType)
		}
		// A per-model override is layered over the service default before the
		// instance is validated, so an impossible combination fails at
		// resolve/validate time rather than on the model's first load.
		if err := r.Runtime.apply(&cfg.Options); err != nil {
			return nil, fmt.Errorf("model %q: runtime: %w", r.ID, err)
		}
		if r.KeepAlive != "" {
			cfg.KeepAlive, err = time.ParseDuration(r.KeepAlive)
			if err != nil || cfg.KeepAlive < 0 {
				return nil, fmt.Errorf("invalid keep_alive for %q", r.ID)
			}
		}
		if len(r.Replicas) > infer.MaxReplicas {
			return nil, fmt.Errorf("at most %d replicas for %q", infer.MaxReplicas, r.ID)
		}
		if r.Isolation != nil {
			hang := time.Duration(0)
			if cfg.Options.Isolation != nil {
				hang = cfg.Options.Isolation.HangTimeout
			}
			if *r.Isolation != "worker" {
				hang = 0
			}
			if cfg.Options.Isolation, err = isolation(*r.Isolation, hang); err != nil {
				return nil, fmt.Errorf("model %q: %w", r.ID, err)
			}
		}
		r.placement.apply(&cfg.Options)
		options := []*infer.CPUOptions{&cfg.Options}
		for _, p := range r.Replicas {
			o := cfg.Options
			p.apply(&o)
			options = append(options, &o)
		}
		for _, o := range options {
			if check == nil {
				continue
			}
			if err := check(o, &cfg); err != nil {
				return nil, err
			}
		}
		for _, o := range options[1:] {
			layers := o.OffloadLayers
			experts := o.CPUExperts
			cfg.Replicas = append(cfg.Replicas, infer.Replica{Devices: o.Devices, Split: o.Split, SplitMode: o.SplitMode, OffloadLayers: &layers,
				CPUExperts: &experts, TensorOverrides: o.TensorOverrides})
		}
		configs = append(configs, cfg)
	}
	return configs, nil
}

// applyProfile checks explicit devices against the device profile. Without a
// device the Manager places the model automatically among profile matches.
func applyProfile(o *infer.CPUOptions, cfg *infer.ModelConfig) error {
	if deviceProfile == "cpu" || o.OffloadLayers == 0 {
		return nil
	}
	devices, err := infer.LlamaDevices(o.Library)
	if err != nil {
		return err
	}
	if o.Devices == "" && o.OffloadLayers != infer.AutoMetal {
		cfg.AutoDevices, err = profile.Devices(deviceProfile, devices)
		return err
	}
	o.Devices, err = profile.Device(deviceProfile, o.Devices, devices)
	return err
}
