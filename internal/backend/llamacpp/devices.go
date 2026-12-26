package llamacpp

import (
	"strings"

	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// Device describes a local GGML device. Memory is a snapshot before loading.
type Device struct {
	Name                  string
	Backend               string
	Description           string
	FreeBytes, TotalBytes uint64
}

// Devices loads the trusted library used by Load and enumerates its local
// GPU and integrated-GPU devices. RPC devices are excluded: offloading across
// a network backend is not part of the placement and ledger model.
func Devices(lib string) ([]Device, error) {
	l, err := OpenLibrary(lib)
	if err != nil {
		return nil, err
	}
	all, err := l.Devices()
	if err != nil {
		return nil, err
	}
	var devices []Device
	for _, d := range all {
		if d.Type != llamabind.DeviceTypeGPU && d.Type != llamabind.DeviceTypeIGPU {
			continue
		}
		if strings.EqualFold(d.Backend, "RPC") {
			continue
		}
		devices = append(devices, Device{
			Name: d.Name, Backend: d.Backend, Description: d.Description,
			FreeBytes: d.FreeBytes, TotalBytes: d.TotalBytes,
		})
	}
	return devices, nil
}
