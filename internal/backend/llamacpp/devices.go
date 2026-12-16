package llamacpp

import (
	"strings"

	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// LlamaGPU describes a local GGML device. Memory is a snapshot before loading.
type LlamaGPU struct {
	Name                  string
	Backend               string
	Description           string
	FreeBytes, TotalBytes uint64
}

// LlamaGPUs loads the trusted library used by Load and enumerates its local
// GPU and integrated-GPU devices. RPC devices are excluded: offloading across
// a network backend is not part of the placement and ledger model.
func LlamaGPUs(lib string) ([]LlamaGPU, error) {
	l, err := OpenLibrary(lib)
	if err != nil {
		return nil, err
	}
	all, err := l.Devices()
	if err != nil {
		return nil, err
	}
	var devices []LlamaGPU
	for _, d := range all {
		if d.Type != llamabind.DeviceTypeGPU && d.Type != llamabind.DeviceTypeIGPU {
			continue
		}
		if strings.EqualFold(d.Backend, "RPC") {
			continue
		}
		devices = append(devices, LlamaGPU{
			Name: d.Name, Backend: d.Backend, Description: d.Description,
			FreeBytes: d.FreeBytes, TotalBytes: d.TotalBytes,
		})
	}
	return devices, nil
}
