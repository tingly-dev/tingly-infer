package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/profile"
)

type registration struct {
	ID         string  `json:"id"`
	Path       string  `json:"path"`
	Preload    bool    `json:"preload"`
	Persistent bool    `json:"persistent"`
	KeepAlive  string  `json:"keep_alive"`
	Device     *string `json:"gpu_device"`
	Split      *string `json:"gpu_split"`
	Layers     *int    `json:"gpu_layers"`
}

func readModels(path string, base infer.CPUOptions, pinned bool) ([]infer.ModelConfig, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var entries []registration
	dec := json.NewDecoder(f)
	dec.DisallowUnknownFields()
	if err = dec.Decode(&entries); err != nil {
		return nil, err
	}
	if dec.Decode(new(any)) != io.EOF || len(entries) == 0 {
		return nil, errors.New("expected a nonempty JSON array of models")
	}
	return resolveModels(path, entries, base, pinned)
}

func resolveModels(path string, entries []registration, base infer.CPUOptions, pinned bool) ([]infer.ModelConfig, error) {
	var err error
	var configs []infer.ModelConfig
	for _, r := range entries {
		if r.Path == "" {
			return nil, errors.New("model path required")
		}
		if !filepath.IsAbs(r.Path) {
			r.Path = filepath.Join(filepath.Dir(path), r.Path)
		}
		cfg := infer.ModelConfig{Path: r.Path, ID: r.ID, Options: base, PinnedOnly: pinned, Preload: r.Preload, Persistent: r.Persistent}
		if r.KeepAlive != "" {
			cfg.KeepAlive, err = time.ParseDuration(r.KeepAlive)
			if err != nil || cfg.KeepAlive < 0 {
				return nil, fmt.Errorf("invalid keep_alive for %q", r.ID)
			}
		}
		o := &cfg.Options
		if r.Layers != nil {
			o.GPULayers = *r.Layers
			if o.GPULayers == 0 {
				o.GPUDevice = ""
				o.GPUSplit = ""
				o.VRAM = nil
			}
		}
		if r.Device != nil {
			o.GPUDevice = *r.Device
			o.GPUSplit = ""
		}
		if r.Split != nil {
			o.GPUSplit = *r.Split
		}
		if deviceProfile != "cpu" && o.GPULayers != 0 {
			devices, err := infer.LlamaGPUs(o.Library)
			if err != nil {
				return nil, err
			}
			o.GPUDevice, err = profile.Device(deviceProfile, o.GPUDevice, devices)
			if err != nil {
				return nil, err
			}
		}
		configs = append(configs, cfg)
	}
	return configs, nil
}
