package setup

import (
	"strings"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// DeviceSourceVDevice marks devices from a simulated cluster in
// Device.Description.
const DeviceSourceVDevice = "vdevice"

// HostFromVDevice describes one node ("" is the first) of a simulated
// cluster as a Host, so Plan can be previewed or tested on hardware that is
// not present. The profile follows the first accelerator's backend (CUDA,
// Vulkan or Metal), otherwise cpu; Devices list the node's live accelerators
// with their current free memory. Experimental, like the vdevice package.
func HostFromVDevice(sim *vdevice.Sim, node string) (Host, error) {
	total, available, err := sim.Host(node)
	if err != nil {
		return Host{}, err
	}
	topo := sim.Topology()
	if node == "" {
		node = topo.Nodes[0].ID
	}
	h := Host{Profile: ProfileCPU, TotalRAM: total, AvailableRAM: available, RAMKnown: true}
	for _, n := range topo.Nodes {
		if n.ID == node {
			h.GOOS, h.GOARCH = n.OS, n.Arch
		}
	}
	for _, d := range topo.Devices {
		if d.Node != node || d.Kind == vdevice.KindCPU {
			continue
		}
		stable := d.PhysicalID
		if stable == "" {
			stable = d.Name
		}
		h.Devices = append(h.Devices, infer.Device{
			ID: d.Backend + "/" + stable, Name: d.Name, Backend: d.Backend, Kind: d.Kind,
			Description: DeviceSourceVDevice, TotalBytes: d.TotalBytes, FreeBytes: d.FreeBytes,
		})
	}
	if len(h.Devices) > 0 {
		switch strings.ToLower(h.Devices[0].Backend) {
		case "cuda":
			h.Profile = ProfileCUDA
		case "vulkan":
			h.Profile = ProfileAMD
		case "metal":
			h.Profile = ProfileMetal
		}
	}
	return h, nil
}
