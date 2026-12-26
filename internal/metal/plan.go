// Package metal plans llama.cpp offload. It does not load native libraries.
package metal

import (
	"fmt"
	"strings"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

const Auto = -2

func Matches(reg string) bool {
	return strings.EqualFold(reg, "MTL") || strings.EqualFold(reg, "Metal")
}

type Request struct {
	PhysicalBytes, TotalBytes, FreeBytes, FileBytes uint64
	Blocks, KVBytesPerToken                         uint64
	Window, Sequences                               int
}

// Plan is a conservative estimate in MiB, not a measurement of resident memory.
type Plan struct {
	Layers     int    `json:"layers"`
	Blocks     uint64 `json:"blocks"`
	Sequences  int    `json:"sequences"`
	KV         uint64 `json:"kv_per_sequence_mib"`
	Context    uint64 `json:"context_per_sequence_mib"`
	Host       uint64 `json:"unified_reservation_mib"`
	HostLimit  uint64 `json:"unified_limit_mib"`
	GPUWeights uint64 `json:"gpu_weights_mib"`
	GPU        uint64 `json:"working_set_mib"`
	GPULimit   uint64 `json:"working_set_limit_mib"`
}

// Ledger shares a unified memory envelope across auto-planned runtimes,
// including both snapshots during directory reload.
type Ledger struct {
	mu        sync.Mutex
	host, gpu uint64
}

func (l *Ledger) Reserve(r Request) (Plan, func(), error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	p, err := estimate(r, l.host, l.gpu)
	if err != nil {
		return Plan{}, nil, err
	}
	l.host += p.Host
	l.gpu += p.GPU
	return p, sync.OnceFunc(func() {
		l.mu.Lock()
		defer l.mu.Unlock()
		l.host -= p.Host
		l.gpu -= p.GPU
	}), nil
}

func mib(bytes uint64) uint64 { return (bytes + 1048575) >> 20 }

func estimate(r Request, hostUsed, gpuUsed uint64) (Plan, error) {
	if r.Blocks == 0 || r.Blocks > 65534 || r.KVBytesPerToken == 0 || r.KVBytesPerToken > 1<<40 || r.Window < 1 || r.Window > 8192 || r.Sequences < 1 || r.Sequences > 20 || r.FileBytes == 0 || r.FileBytes > 1<<60 {
		return Plan{}, fmt.Errorf("invalid Metal model geometry, specify -offload-layers explicitly")
	}
	if r.PhysicalBytes == 0 || r.TotalBytes == 0 {
		return Plan{}, fmt.Errorf("missing Metal memory information, specify -offload-layers explicitly")
	}
	p := Plan{Blocks: r.Blocks, Sequences: r.Sequences}
	p.HostLimit = (r.PhysicalBytes >> 20) * 3 / 4
	p.GPULimit = min(p.HostLimit, (r.TotalBytes>>20)*9/10)
	// Budget the configured K/V element type at padded context length and a
	// separate compute allowance.
	p.KV = mib(uint64((r.Window+255)&^255) * r.KVBytesPerToken)
	p.Context = p.KV + 256
	contexts := p.Context * uint64(r.Sequences)
	weights := mib(r.FileBytes)
	p.Host = weights + contexts
	if hostUsed >= p.HostLimit || p.Host > p.HostLimit-hostUsed {
		return Plan{}, fmt.Errorf("%w: Metal unified memory needs %d MiB, %d already reserved of %d", scheduler.ErrBusy, p.Host, hostUsed, p.HostLimit)
	}
	// Free already reflects current allocations. Do not subtract them twice.
	available := min((r.FreeBytes>>20)*9/10, p.GPULimit-min(gpuUsed, p.GPULimit))
	if available <= contexts {
		return Plan{}, fmt.Errorf("%w: Metal contexts need %d MiB of %d available", scheduler.ErrBusy, contexts, available)
	}
	room := available - contexts
	p.Layers = -1
	p.GPUWeights = weights
	if room < weights {
		// Approximate repeating layers with 20 percent slack for uneven blocks.
		per := (weights*6 + 5*r.Blocks - 1) / (5 * r.Blocks)
		p.Layers = int(room / per)
		if p.Layers == 0 {
			return Plan{}, fmt.Errorf("%w: no Metal layer fits in %d MiB", scheduler.ErrBusy, room)
		}
		p.GPUWeights = uint64(p.Layers) * per
	}
	p.GPU = p.GPUWeights + contexts
	return p, nil
}
