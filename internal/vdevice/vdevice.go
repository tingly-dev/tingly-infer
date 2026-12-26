// Package vdevice adapts a simulated cluster (the public vdevice package) to
// the runtime's device and memory seams: the llama.cpp device listing used by
// automatic placement and the host memory probe used by memory-pressure
// eviction. See .design/vdevice.md. Experimental, like the public package.
package vdevice

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// LlamaDevices returns a replacement for llamacpp.Devices that lists the live
// GPU, integrated-GPU, unified and accelerator devices of one node ("" is the
// first), in scenario order, under their engine names. CPU devices are left
// out, as GGML's own listing does. The library argument is ignored.
func LlamaDevices(sim *vdevice.Sim, node string) func(lib string) ([]llamacpp.Device, error) {
	return func(string) ([]llamacpp.Device, error) {
		if _, _, err := sim.Host(node); err != nil {
			return nil, err
		}
		topo := sim.Topology()
		want := node
		if want == "" {
			want = topo.Nodes[0].ID
		}
		var out []llamacpp.Device
		for _, d := range topo.Devices {
			if d.Node != want || d.Kind == vdevice.KindCPU {
				continue
			}
			out = append(out, llamacpp.Device{ID: d.ID, BusID: d.PhysicalID, Name: d.Name, Backend: d.Backend, Description: d.Description, FreeBytes: d.FreeBytes, TotalBytes: d.TotalBytes})
		}
		return out, nil
	}
}

// Probe returns a host memory probe for one node ("" is the first). It never
// reports PSI or an OS pressure level.
func Probe(sim *vdevice.Sim, node string) memory.Probe { return probe{sim, node} }

type probe struct {
	sim  *vdevice.Sim
	node string
}

func (p probe) Read() (memory.Reading, error) {
	total, available, err := p.sim.Host(p.node)
	return memory.Reading{Total: total, Available: available}, err
}

var shared struct {
	mu   sync.Mutex
	sims map[string]*vdevice.Sim
}

// Shared returns the process-wide Sim for ref: a name given to Register, a
// built-in profile or a scenario file. The first use creates it from the
// profile or file; every later use (other models, the Manager's placement)
// shares its device state, as models on one machine share its hardware.
func Shared(ref string) (*vdevice.Sim, error) {
	if ref == "" {
		return nil, errors.New("vdevice: empty scenario reference")
	}
	if st, err := os.Stat(ref); err == nil && !st.IsDir() {
		// One file, however it is spelled, is one machine.
		if abs, err := filepath.Abs(ref); err == nil {
			ref = abs
		}
	}
	shared.mu.Lock()
	defer shared.mu.Unlock()
	if s := shared.sims[ref]; s != nil {
		return s, nil
	}
	sc, err := vdevice.LoadFile(ref)
	if err != nil {
		return nil, err
	}
	s, err := vdevice.New(sc)
	if err != nil {
		return nil, err
	}
	if shared.sims == nil {
		shared.sims = map[string]*vdevice.Sim{}
	}
	shared.sims[ref] = s
	return s, nil
}

// Register makes sim the shared Sim for ref, so callers can prepare a
// scenario (or keep a handle to inject faults) before models use it. It
// fails if ref is already in use; the returned function forgets it.
func Register(ref string, sim *vdevice.Sim) (func(), error) {
	if ref == "" || sim == nil {
		return nil, errors.New("vdevice: register needs a name and a Sim")
	}
	shared.mu.Lock()
	defer shared.mu.Unlock()
	if shared.sims[ref] != nil {
		return nil, fmt.Errorf("vdevice: %q is already in use", ref)
	}
	if shared.sims == nil {
		shared.sims = map[string]*vdevice.Sim{}
	}
	shared.sims[ref] = sim
	return func() {
		shared.mu.Lock()
		defer shared.mu.Unlock()
		if shared.sims[ref] == sim {
			delete(shared.sims, ref)
		}
	}, nil
}

// PlacementDevices lists one node's live accelerators ("" is the first) as
// planner devices, IDs in the planner's backend/stable-id form.
func PlacementDevices(sim *vdevice.Sim, node string) ([]placement.Device, error) {
	if _, _, err := sim.Host(node); err != nil {
		return nil, err
	}
	topo := sim.Topology()
	if node == "" {
		node = topo.Nodes[0].ID
	}
	var out []placement.Device
	for _, d := range topo.Devices {
		if d.Node != node || d.Kind == vdevice.KindCPU {
			continue
		}
		stable := cmp.Or(d.PhysicalID, d.Name)
		out = append(out, placement.Device{ID: d.Backend + "/" + stable, Name: d.Name, Backend: d.Backend, Kind: d.Kind, Description: d.Description, TotalBytes: d.TotalBytes, FreeBytes: d.FreeBytes})
	}
	return out, nil
}

// Portable returns the form of ref another process can open: the absolute
// path of a scenario file or a built-in profile name. A name given to
// Register exists only in this process and is an error.
func Portable(ref string) (string, error) {
	if st, err := os.Stat(ref); err == nil && !st.IsDir() {
		return filepath.Abs(ref)
	}
	if slices.Contains(vdevice.Profiles(), ref) {
		return ref, nil
	}
	return "", fmt.Errorf("vdevice: %q is registered in this process only; an isolated worker needs a profile or scenario file", ref)
}

// OpenWorker prepares the shared Sim of an isolated worker process in its
// life-th life (0 for the first start). Each worker builds its own Sim from
// the scenario to model time; the host's Sim stays the authority for memory.
// worker-crash and worker-hang faults fire in the first Count lives only, so
// a restarted worker recovers instead of failing forever.
func OpenWorker(ref string, life int) (*vdevice.Sim, error) {
	sc, err := vdevice.LoadFile(ref)
	if err != nil {
		return nil, err
	}
	kept := sc.Faults[:0]
	for _, f := range sc.Faults {
		if f.Kind == vdevice.FaultWorkerCrash || f.Kind == vdevice.FaultWorkerHang {
			if max(f.Count, 1) <= life {
				continue
			}
			f.Count = 1
		}
		kept = append(kept, f)
	}
	sc.Faults = kept
	s, err := vdevice.New(sc)
	if err != nil {
		return nil, err
	}
	if abs, err := filepath.Abs(ref); err == nil {
		if st, err := os.Stat(ref); err == nil && !st.IsDir() {
			ref = abs
		}
	}
	shared.mu.Lock()
	defer shared.mu.Unlock()
	if shared.sims == nil {
		shared.sims = map[string]*vdevice.Sim{}
	}
	shared.sims[ref] = s
	return s, nil
}

// Links lists the simulated interconnects between one node's devices ("" is
// the first) under their engine names, for the split-mode rules.
func Links(sim *vdevice.Sim, node string) []placement.Link {
	topo := sim.Topology()
	if node == "" && len(topo.Nodes) > 0 {
		node = topo.Nodes[0].ID
	}
	names := map[string]string{}
	for _, d := range topo.Devices {
		if d.Node == node && d.Kind != vdevice.KindCPU {
			names[d.ID] = d.Name
		}
	}
	var out []placement.Link
	for _, l := range topo.Links {
		a, okA := names[l.A]
		b, okB := names[l.B]
		if okA && okB {
			out = append(out, placement.Link{A: a, B: b, Kind: l.Kind, Bandwidth: l.Bandwidth})
		}
	}
	return out
}

// Provider is the multi-gpu device provider of a Sim (§3.6): every node, its
// accelerators and CPU, the links, and the Sim's epoch.
func Provider(sim *vdevice.Sim) placement.Provider { return provider{sim} }

type provider struct{ sim *vdevice.Sim }

func (provider) Name() string    { return vdevice.Provider }
func (p provider) Epoch() uint64 { return p.sim.Epoch() }

func (p provider) Topology(context.Context) (placement.Topology, error) {
	t := p.sim.Topology()
	out := placement.Topology{Epoch: t.Epoch}
	for _, n := range t.Nodes {
		out.Nodes = append(out.Nodes, placement.Node{ID: n.ID, OS: n.OS, Arch: n.Arch, TotalRAM: n.TotalRAM, AvailableRAM: n.AvailableRAM})
	}
	for _, d := range t.Devices {
		stable := cmp.Or(d.PhysicalID, d.Name)
		out.Devices = append(out.Devices, placement.NodeDevice{
			Device: placement.Device{ID: d.Backend + "/" + stable, Name: d.Name, Backend: d.Backend, Kind: d.Kind, Description: d.Description, TotalBytes: d.TotalBytes, FreeBytes: d.FreeBytes},
			Node:   d.Node, Provider: d.Provider,
		})
	}
	for _, l := range t.Links {
		out.Links = append(out.Links, placement.Link{A: l.A, B: l.B, Kind: l.Kind, Bandwidth: l.Bandwidth, Latency: l.Latency, Source: l.Source})
	}
	return out, nil
}
