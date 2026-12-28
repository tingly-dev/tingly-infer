package main

import (
	"fmt"
	"sort"
	"strings"
)

// Preset is one validation mode: the platform it targets, the llama.cpp
// runtime profile, the eval engine and the optional step groups.
type Preset struct {
	Name        string
	Description string
	// GOOS is the platform the preset runs on; empty means any (vdevice).
	GOOS string
	// Profile is the llama.cpp build profile (cpu, metal, cuda, amd).
	Profile string
	// Engine is the eval engine (llama or metal); empty skips the evals.
	Engine string
	// MLX adds the MLX runtime, tests and benchmark (Apple Silicon).
	MLX bool
	// GPU marks presets that offload layers to an accelerator.
	GPU bool
	// MultiGPU enables the multi-device checks when at least two devices
	// are present.
	MultiGPU bool
	// Simulated runs on vdevice profiles only; no native library is loaded.
	Simulated bool
	// VDevice is the simulated profile vdevice predict compares against;
	// empty records a skip.
	VDevice string
	// OffloadLayers is the serve smoke -offload-layers value.
	OffloadLayers int
	// CalibrateDevice is the -device for vdevice calibrate (empty: CPU).
	CalibrateDevice string
}

// Presets is the table of validation modes, keyed by name.
var Presets = map[string]Preset{
	"mac-metal": {
		Name: "mac-metal", Description: "Apple Silicon: llama.cpp Metal plus MLX",
		GOOS: "darwin", Profile: "metal", Engine: "metal", MLX: true, GPU: true,
		VDevice: "mac-m2max-32g", OffloadLayers: -2, CalibrateDevice: "MTL0",
	},
	"linux-cpu": {
		Name: "linux-cpu", Description: "Linux, llama.cpp CPU build",
		GOOS: "linux", Profile: "cpu", Engine: "llama", VDevice: "cpu-laptop-16g",
	},
	"linux-cuda": {
		Name: "linux-cuda", Description: "Linux NVIDIA: llama.cpp CUDA, single GPU plus multi-GPU checks when two or more devices are present",
		GOOS: "linux", Profile: "cuda", Engine: "llama", GPU: true, MultiGPU: true,
		VDevice: "rtx4060-8g-32g", OffloadLayers: -1, CalibrateDevice: "CUDA0",
	},
	"linux-vulkan": {
		Name: "linux-vulkan", Description: "Linux AMD and other Vulkan GPUs: llama.cpp amd (Vulkan) build",
		GOOS: "linux", Profile: "amd", Engine: "llama", GPU: true, MultiGPU: true,
		OffloadLayers: -1, CalibrateDevice: "Vulkan0",
	},
	"windows-cpu": {
		Name: "windows-cpu", Description: "Windows, llama.cpp CPU build",
		GOOS: "windows", Profile: "cpu", Engine: "llama", VDevice: "cpu-laptop-16g",
	},
	"windows-cuda": {
		Name: "windows-cuda", Description: "Windows NVIDIA: llama.cpp CUDA",
		GOOS: "windows", Profile: "cuda", Engine: "llama", GPU: true, MultiGPU: true,
		VDevice: "rtx4060-8g-32g", OffloadLayers: -1, CalibrateDevice: "CUDA0",
	},
	"vdevice": {
		Name: "vdevice", Description: "Simulated hardware only (vdevice profiles); no GPU or native library needed",
		Profile: "cpu", Simulated: true, VDevice: "2x-rtx4090-pcie4",
	},
}

// PresetNames lists the presets in a stable order.
func PresetNames() []string {
	names := make([]string, 0, len(Presets))
	for n := range Presets {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// DetectPreset maps the host to a preset: the OS plus the setup-detected
// llama.cpp profile (metal, cuda, amd or cpu).
func DetectPreset(goos, goarch, profile string) (Preset, string) {
	switch goos {
	case "darwin":
		if goarch == "arm64" {
			return Presets["mac-metal"], ""
		}
		return Preset{}, "Intel Macs have no pinned llama.cpp runtime; use --profile vdevice"
	case "linux":
		switch profile {
		case "cuda":
			return Presets["linux-cuda"], ""
		case "amd", "vulkan":
			return Presets["linux-vulkan"], ""
		}
		return Presets["linux-cpu"], ""
	case "windows":
		if profile == "cuda" {
			return Presets["windows-cuda"], ""
		}
		note := ""
		if profile == "amd" {
			note = "Windows AMD detected; validating the CPU build (no windows-vulkan preset)"
		}
		return Presets["windows-cpu"], note
	}
	return Preset{}, fmt.Sprintf("no preset for %s/%s; use --profile vdevice", goos, goarch)
}

// LookupPreset returns a preset by name, accepting a few aliases.
func LookupPreset(name string) (Preset, error) {
	n := strings.ToLower(strings.TrimSpace(name))
	switch n {
	case "mac", "metal", "darwin":
		n = "mac-metal"
	case "linux":
		n = "linux-cpu"
	case "cuda":
		n = "linux-cuda"
	case "vulkan", "amd", "linux-amd":
		n = "linux-vulkan"
	case "windows", "win":
		n = "windows-cpu"
	case "sim", "simulated":
		n = "vdevice"
	}
	p, ok := Presets[n]
	if !ok {
		return Preset{}, fmt.Errorf("unknown profile %q (want auto or one of %s)", name, strings.Join(PresetNames(), ", "))
	}
	return p, nil
}
