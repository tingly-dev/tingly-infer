// Package vdevice adapts a simulated cluster (the public vdevice package) to
// the runtime's device and memory seams: the llama.cpp device listing used by
// automatic placement and the host memory probe used by memory-pressure
// eviction. See .design/vdevice.md. Experimental, like the public package.
package vdevice

import (
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/memory"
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
