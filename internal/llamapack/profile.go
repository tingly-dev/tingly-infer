package llamapack

import (
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/metal"
)

// ProfileOf returns the device profile (cpu, metal, cuda or amd) of a runtime
// directory installed under its target triple, for example metal for
// lib/b13368/darwin-arm64-metal. It returns "" when the directory name is not
// a supported target, such as a hand-built llama.cpp checkout.
func ProfileOf(dir string) string {
	base := filepath.Base(filepath.Clean(strings.TrimSpace(dir)))
	if !contains(SupportedTargets, base) {
		return ""
	}
	return base[strings.LastIndexByte(base, '-')+1:]
}

// OffloadLayers is the layer offload a runtime directory's profile runs with
// by default, matching setup and serve: Metal plans unified memory itself
// (metal.Auto), CUDA and Vulkan offload every layer, and a cpu or unknown
// runtime keeps every layer on the host.
func OffloadLayers(dir string) int {
	switch ProfileOf(dir) {
	case "metal":
		return metal.Auto
	case "cuda", "amd":
		return -1
	}
	return 0
}
