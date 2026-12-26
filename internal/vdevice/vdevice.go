// Package vdevice adapts a simulated cluster (the public vdevice package) to
// the runtime's device and memory seams: the llama.cpp device listing used by
// automatic placement and the host memory probe used by memory-pressure
// eviction. See .design/vdevice.md. Experimental, like the public package.
package vdevice

import (
	"cmp"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// LlamaGPUs returns a replacement for llamacpp.LlamaGPUs that lists the live
// GPU, integrated-GPU, unified and accelerator devices of one node ("" is the
// first), in scenario order, under their engine names. CPU devices are left
// out, as GGML's own listing does. The library argument is ignored.
func LlamaGPUs(sim *vdevice.Sim, node string) func(lib string) ([]llamacpp.LlamaGPU, error) {
	return func(string) ([]llamacpp.LlamaGPU, error) {
		if _, _, err := sim.Host(node); err != nil {
			return nil, err
		}
		topo := sim.Topology()
		want := node
		if want == "" {
			want = topo.Nodes[0].ID
		}
		var out []llamacpp.LlamaGPU
		for _, d := range topo.Devices {
			if d.Node != want || d.Kind == vdevice.KindCPU {
				continue
			}
			out = append(out, llamacpp.LlamaGPU{Name: d.Name, Backend: d.Backend, Description: d.Description, FreeBytes: d.FreeBytes, TotalBytes: d.TotalBytes})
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
