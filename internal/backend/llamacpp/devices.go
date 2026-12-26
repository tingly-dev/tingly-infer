package llamacpp

import (
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/placement"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// Device describes a local GGML device. Memory is a snapshot before loading.
type Device struct {
	// ID is the stable device ID node/provider/stable-id, for example
	// local/ggml/0000:01:00.0; see placement.GGMLDeviceID. The device ledger
	// is keyed by it.
	ID          string
	Name        string
	Backend     string
	Description string
	// BusID is the PCI bus id GGML reports, empty when unknown.
	BusID                 string
	FreeBytes, TotalBytes uint64
}

// Unique drops devices that repeat an earlier device's stable ID, which
// happens when one card is registered by two backends (CUDA0 and Vulkan0
// share a PCI bus id). The vendor backend is kept over Vulkan; otherwise the
// first enumerated wins. Order is preserved.
func Unique(devices []Device) []Device {
	keep := map[string]int{} // ID -> index in out
	var out []Device
	for _, d := range devices {
		id := d.ID
		if id == "" {
			out = append(out, d)
			continue
		}
		i, ok := keep[id]
		if !ok {
			keep[id] = len(out)
			out = append(out, d)
			continue
		}
		if strings.EqualFold(out[i].Backend, "Vulkan") && !strings.EqualFold(d.Backend, "Vulkan") {
			out[i] = d
		}
	}
	return out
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
			ID: placement.GGMLDeviceID(d.BusID, d.Name), BusID: d.BusID,
			Name: d.Name, Backend: d.Backend, Description: d.Description,
			FreeBytes: d.FreeBytes, TotalBytes: d.TotalBytes,
		})
	}
	return devices, nil
}
