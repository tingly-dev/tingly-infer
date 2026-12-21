package main

// ram.go connects configured models back to the embedded catalog so setup,
// plan and doctor can name the host RAM a catalog entry expects. The policy
// itself (minimum, recommendation, verdict) lives in package catalog.

import (
	"path/filepath"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
)

// catalogModelFor finds the catalog entry for a configured model. The service
// ID is the catalog short name when setup generated the file; otherwise the
// parent directory of the model file (models/<short-name>/model.gguf) supplies
// the hint.
func catalogModelFor(cat *catalog.Catalog, id, modelPath string) (*catalog.Model, bool) {
	if cat == nil {
		return nil, false
	}
	if id != "" {
		if m, ok := cat.Get(id); ok {
			return m, true
		}
	}
	if modelPath != "" {
		if m, ok := cat.Get(filepath.Base(filepath.Dir(modelPath))); ok {
			return m, true
		}
	}
	return nil, false
}

func configModelPath(cfg *infer.ModelConfig) string {
	if cfg == nil {
		return ""
	}
	if cfg.Path != "" {
		return cfg.Path
	}
	if cfg.Image != nil {
		return cfg.Image.Diffusion
	}
	if cfg.Speech != nil {
		return cfg.Speech.Path
	}
	return ""
}

// planRAM is the machine-readable RAM guidance attached to one plan result.
type planRAM struct {
	Model            string  `json:"model"`
	MinGiB           int     `json:"min_gib"`
	RecommendedGiB   int     `json:"recommended_gib"`
	HostTotalGiB     float64 `json:"host_total_gib,omitempty"`
	HostAvailableGiB float64 `json:"host_available_gib,omitempty"`
	Verdict          string  `json:"verdict"`
	Guidance         string  `json:"guidance"`
}

// planRAMGuidance returns nil when the model is not in the catalog.
func planRAMGuidance(cat *catalog.Catalog, id, modelPath string, total, available uint64, known bool) *planRAM {
	m, ok := catalogModelFor(cat, id, modelPath)
	if !ok {
		return nil
	}
	fit := m.CheckRAM(total, available, known)
	return &planRAM{
		Model:            m.Name,
		MinGiB:           fit.MinGiB,
		RecommendedGiB:   fit.RecommendedGiB,
		HostTotalGiB:     fit.HostTotalGiB,
		HostAvailableGiB: fit.HostAvailableGiB,
		Verdict:          string(fit.Verdict),
		Guidance:         fit.Describe(),
	}
}
