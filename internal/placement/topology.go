package placement

import (
	"context"
	"slices"
)

// Node is one machine of a topology (multi-gpu §3.1). The local machine is
// "local".
type Node struct {
	ID           string `json:"id"`
	OS           string `json:"os,omitempty"`
	Arch         string `json:"arch,omitempty"`
	TotalRAM     uint64 `json:"total_ram"`
	AvailableRAM uint64 `json:"available_ram"`
}

// NodeDevice is a device of a topology: a planner Device plus where it
// lives and who reports it.
type NodeDevice struct {
	Device
	Node     string `json:"node"`
	Provider string `json:"provider"`
}

// Topology is the graph of nodes, devices and links a provider reports, at
// an epoch that increases whenever membership or the set of devices changes.
// Placements are bound to the epoch they were made at.
type Topology struct {
	Epoch   uint64       `json:"epoch"`
	Nodes   []Node       `json:"nodes"`
	Devices []NodeDevice `json:"devices"`
	Links   []Link       `json:"links,omitempty"`
}

// Has reports whether every named device (engine names, e.g. CUDA0) is live
// on node ("" matches any node).
func (t Topology) Has(node string, names []string) bool {
	for _, name := range names {
		if !slices.ContainsFunc(t.Devices, func(d NodeDevice) bool {
			return d.Name == name && (node == "" || d.Node == node)
		}) {
			return false
		}
	}
	return true
}

// OnNode lists the devices of one node.
func (t Topology) OnNode(node string) []Device {
	var out []Device
	for _, d := range t.Devices {
		if d.Node == node {
			out = append(out, d.Device)
		}
	}
	return out
}

// Provider is the single source of a topology (multi-gpu §3.1): ggml, mlx,
// host, remote or vdevice. Epoch is cheap and lets callers notice changes
// without building a snapshot.
type Provider interface {
	Name() string
	Topology(ctx context.Context) (Topology, error)
	Epoch() uint64
}
