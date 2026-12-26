// Package placement is the single-node device planner shared by the Manager's
// automatic placement, the plan command and setup.Plan. It is a pure function
// of device rooms and a demand, so tests use fake devices and the planned
// vdevice simulator can feed it without a native library.
//
// Vocabulary follows .design/multi-gpu.md: a Device is a provider-agnostic
// accelerator, a Room is its usable memory after margins and ledger limits, a
// Partition splits layers over an ordered device group, a Placement is one
// instance's resolved layout, Level is the fit tier and Policy bounds the
// search. Only the single-node subset (none and layer partitions, partial
// offload, CPU) is implemented.
package placement

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
)

// Level is the fit tier, from best to worst.
type Level string

const (
	// LevelDevice holds the whole instance on one device.
	LevelDevice Level = "device"
	// LevelMultiDevice splits layers across devices of one backend.
	LevelMultiDevice Level = "multi-device"
	// LevelOffload keeps some layers on the host (partial offload).
	LevelOffload Level = "offload"
	// LevelCPU runs on the host only.
	LevelCPU Level = "cpu"
	// LevelMultiNode needs devices on other nodes. Reserved; never produced.
	LevelMultiNode Level = "multi-node"
	// LevelInsufficient means no known resource holds the instance.
	LevelInsufficient Level = "insufficient"
)

var order = map[Level]int{LevelDevice: 0, LevelMultiDevice: 1, LevelOffload: 2, LevelCPU: 3, LevelMultiNode: 4, LevelInsufficient: 5}

// Worse reports whether l is a worse tier than o.
func (l Level) Worse(o Level) bool { return order[l] > order[o] }

// Device kinds.
const (
	KindGPU     = "gpu"
	KindIGPU    = "igpu"
	KindUnified = "unified" // shares host memory, for example Apple Silicon
)

// Device is one accelerator on the local node. It does not depend on how it
// was discovered: llama.cpp enumeration, a system probe or a simulator.
type Device struct {
	// ID is stable across restarts when the provider knows a PCI bus id,
	// for example CUDA/0000:c1:00.0; otherwise backend/name.
	ID string `json:"id"`
	// Name is the engine device name passed to llama.cpp, for example CUDA0.
	// A pre-install probe has no engine name and uses its own label.
	Name        string `json:"name"`
	Backend     string `json:"backend"`
	Kind        string `json:"kind,omitempty"`
	Description string `json:"description,omitempty"`
	TotalBytes  uint64 `json:"total_bytes"`
	FreeBytes   uint64 `json:"free_bytes"`
}

// Room is the memory placement may use on one device, in MiB.
type Room struct {
	Name, Backend string
	FreeMiB       uint64 // usable now, after margins and ledger limits
	CapMiB        uint64 // usable if the device were empty; zero means FreeMiB
}

// MarginPercent of each device is kept free for drivers and CUDA contexts.
const MarginPercent = 10

// Usable converts a device snapshot to a room with the driver margin applied.
func Usable(d Device) Room {
	return Room{
		Name: d.Name, Backend: d.Backend,
		FreeMiB: d.FreeBytes >> 20 * (100 - MarginPercent) / 100,
		CapMiB:  d.TotalBytes >> 20 * (100 - MarginPercent) / 100,
	}
}

// Demand is the device-independent footprint of one instance in MiB.
type Demand struct {
	LayerMiB     uint64 // weights that follow the layer split (checkpoint)
	FixedMiB     uint64 // projector and adapters, charged whole
	KVMiB        uint64 // follows the layer ratio; kept on devices under offload
	WorkspaceMiB uint64 // charged in full to every device
	// Layers is the repeating block count. Zero means unknown: partial
	// offload then reports a Fraction instead of a layer count.
	Layers int
}

// Total is the footprint on a single device.
func (d Demand) Total() uint64 { return d.LayerMiB + d.FixedMiB + d.KVMiB + d.WorkspaceMiB }

// LayeredMiB approximates the weights of n of d.Layers repeating layers with
// 20 percent slack for uneven blocks, matching runtime.EstimateCapacity and
// the Metal planner.
func (d Demand) LayeredMiB(n int) uint64 {
	if d.Layers <= 0 || n < 0 || n >= d.Layers {
		return d.LayerMiB
	}
	l := uint64(d.Layers)
	return min(d.LayerMiB, (d.LayerMiB*6*uint64(n)+5*l-1)/(5*l))
}

// Shares divides split (the layer-following part) by ratios and adds the
// workspace to every device, matching the VRAM ledger.
func Shares(split, workspace uint64, ratios []uint64) []uint64 {
	var sum uint64
	for _, r := range ratios {
		sum += r
	}
	out := make([]uint64, len(ratios))
	for i, r := range ratios {
		if sum == 0 {
			out[i] = split + workspace
			continue
		}
		out[i] = uint64(float64(split)*float64(r)/float64(sum)+0.999999) + workspace
	}
	return out
}

// Partition is a layer split over an ordered device group.
type Partition struct {
	Kind    string   `json:"kind"` // none or layer
	Devices []string `json:"devices,omitempty"`
	Ratios  []uint64 `json:"ratios,omitempty"` // positive weights, empty for one device
}

// Placement is one instance's resolved layout.
type Placement struct {
	Level     Level     `json:"level"`
	Partition Partition `json:"partition"`
	Shares    []uint64  `json:"shares_mib,omitempty"` // estimated MiB per device
	// OffloadLayers is -1 for every layer, N for partial offload with a known
	// layer count, and 0 on the CPU or when the layer count is unknown.
	OffloadLayers int `json:"offload_layers"`
	// Fraction of the layer-following weights on devices: 1 full, 0 CPU.
	Fraction float64 `json:"fraction"`
	// HostMiB estimates weights left in host memory.
	HostMiB uint64 `json:"host_mib"`
}

// Policy bounds the automatic search. A manual placement bypasses it.
type Policy struct {
	// MaxLevel is the worst tier allowed; empty allows down to LevelCPU.
	MaxLevel Level
	// Avoid lists devices used by sibling replicas, tried last.
	Avoid []string
	// NoEvict degrades to a lower tier instead of reporting NoRoom.
	NoEvict bool
}

func (p Policy) allows(l Level) bool {
	limit := p.MaxLevel
	if limit == "" {
		limit = LevelCPU
	}
	return !l.Worse(limit)
}

// NoRoom reports that freeing memory held by idle instances on Devices would
// allow a better tier. Fallback is true when a lower tier fits now.
type NoRoom struct {
	Required, Available uint64
	Backend             string
	Devices             []string // candidates; evicting elsewhere cannot help
	Fallback            bool
}

func (e *NoRoom) Error() string {
	return fmt.Sprintf("automatic placement needs %d MiB, largest %s group offers %d MiB", e.Required, e.Backend, e.Available)
}

// Plan picks a placement in tier order: one device (the one with most free
// memory, avoiding sibling devices first), several devices of one backend
// split in proportion to the room left after workspaces, partial offload
// with the most layers, then CPU. It never mixes backends. When emptying
// idle instances would reach a better tier it returns *NoRoom, unless the
// policy says NoEvict.
func Plan(rooms []Room, d Demand, p Policy) (Placement, error) {
	if len(rooms) == 0 {
		if p.allows(LevelCPU) {
			return cpu(d), nil
		}
		return Placement{}, errors.New("automatic placement found no local GPU")
	}
	multi := p.allows(LevelMultiDevice)
	var backends []string
	for _, g := range rooms {
		if !slices.Contains(backends, g.Backend) {
			backends = append(backends, g.Backend)
		}
	}
	best := &NoRoom{Required: d.Total()}
	for _, g := range rooms {
		best.Devices = append(best.Devices, g.Name)
	}
	var capacity uint64 // the most any backend group offers when empty
	for _, b := range backends {
		var one, room uint64
		for _, g := range rooms {
			if g.Backend != b {
				continue
			}
			c := max(g.CapMiB, g.FreeMiB)
			one = max(one, c)
			if c > d.WorkspaceMiB {
				room += c - d.WorkspaceMiB
			}
		}
		if multi && room > 0 {
			one = max(one, room+d.WorkspaceMiB)
		}
		capacity = max(capacity, one)
	}
	split := d.LayerMiB + d.FixedMiB + d.KVMiB
	for _, pass := range []bool{true, false} {
		for _, b := range backends {
			group := backendGroup(rooms, b, pass, p.Avoid)
			if len(group) == 0 {
				continue
			}
			if d.Total() <= group[0].FreeMiB {
				return Placement{
					Level: LevelDevice, Partition: Partition{Kind: "none", Devices: []string{group[0].Name}},
					Shares: []uint64{d.Total()}, OffloadLayers: -1, Fraction: 1,
				}, nil
			}
			if !multi {
				if group[0].FreeMiB > best.Available {
					best.Available, best.Backend = group[0].FreeMiB, b
				}
				continue
			}
			var room uint64
			for n, g := range group {
				if g.FreeMiB > d.WorkspaceMiB {
					room += g.FreeMiB - d.WorkspaceMiB
				}
				if n == 0 || room < split {
					continue
				}
				pl := Placement{Level: LevelMultiDevice, Partition: Partition{Kind: "layer"}, OffloadLayers: -1, Fraction: 1}
				for _, g := range group[:n+1] {
					if g.FreeMiB <= d.WorkspaceMiB {
						continue
					}
					pl.Partition.Devices = append(pl.Partition.Devices, g.Name)
					pl.Partition.Ratios = append(pl.Partition.Ratios, g.FreeMiB-d.WorkspaceMiB)
				}
				if len(pl.Partition.Devices) > 1 {
					pl.Shares = Shares(split, d.WorkspaceMiB, pl.Partition.Ratios)
					return pl, nil
				}
			}
			if room+d.WorkspaceMiB > best.Available {
				best.Available, best.Backend = room+d.WorkspaceMiB, b
			}
		}
		if len(p.Avoid) == 0 {
			break
		}
	}

	var evict *NoRoom
	if d.Total() <= capacity {
		evict = best
	}
	var lower *Placement
	if p.allows(LevelOffload) {
		if off, ok := offload(rooms, backends, d, multi, false); ok {
			lower = &off
		} else if evict == nil {
			if _, ok := offload(rooms, backends, d, multi, true); ok {
				evict = best
			}
		}
	}
	if lower == nil && p.allows(LevelCPU) {
		c := cpu(d)
		lower = &c
	}
	if evict != nil && (!p.NoEvict || lower == nil) {
		evict.Fallback = lower != nil
		return Placement{}, evict
	}
	if lower != nil {
		return *lower, nil
	}
	return Placement{}, fmt.Errorf("automatic placement needs %d MiB, more than the %d MiB the allowed devices offer when empty", d.Total(), capacity)
}

func cpu(d Demand) Placement {
	return Placement{Level: LevelCPU, Partition: Partition{Kind: "none"}, HostMiB: d.LayerMiB + d.FixedMiB + d.KVMiB}
}

// backendGroup returns one backend's rooms sorted by descending free memory.
func backendGroup(rooms []Room, backend string, skipAvoid bool, avoid []string) []Room {
	var group []Room
	for _, g := range rooms {
		if g.Backend == backend && (!skipAvoid || !slices.Contains(avoid, g.Name)) {
			group = append(group, g)
		}
	}
	slices.SortStableFunc(group, func(x, y Room) int { return cmp.Compare(y.FreeMiB, x.FreeMiB) })
	return group
}

// offload finds the partial offload holding the most layers. Fixed weights,
// the whole KV cache and a workspace per device stay on the devices, as the
// ledger charges them; only layer weights move to the host. Ties prefer
// fewer devices. empty evaluates rooms as if the devices were empty.
func offload(rooms []Room, backends []string, d Demand, multi, empty bool) (Placement, bool) {
	if d.LayerMiB == 0 {
		return Placement{}, false
	}
	var best Placement
	var bestScore float64
	found := false
	for _, b := range backends {
		group := backendGroup(rooms, b, false, nil)
		if empty {
			for i := range group {
				group[i].FreeMiB = max(group[i].CapMiB, group[i].FreeMiB)
			}
			slices.SortStableFunc(group, func(x, y Room) int { return cmp.Compare(y.FreeMiB, x.FreeMiB) })
		}
		var room uint64
		var ratios []uint64
		var names []string
		for k, g := range group {
			if k > 0 && !multi {
				break
			}
			if g.FreeMiB <= d.WorkspaceMiB {
				break
			}
			room += g.FreeMiB - d.WorkspaceMiB
			ratios = append(ratios, g.FreeMiB-d.WorkspaceMiB)
			names = append(names, g.Name)
			if room <= d.FixedMiB+d.KVMiB {
				continue
			}
			avail := room - d.FixedMiB - d.KVMiB
			pl := Placement{Level: LevelOffload, Partition: Partition{Kind: "none", Devices: slices.Clone(names)}}
			var layered uint64
			if d.Layers > 0 {
				l := uint64(d.Layers)
				n := min(avail*5*l/(6*d.LayerMiB), l-1)
				if n == 0 {
					continue
				}
				pl.OffloadLayers = int(n)
				layered = d.LayeredMiB(int(n))
				pl.Fraction = float64(n) / float64(l)
			} else {
				// Unknown layer count: report the share of layer weights.
				layered = min(avail*5/6, d.LayerMiB-1)
				if layered == 0 {
					continue
				}
				pl.Fraction = float64(layered) / float64(d.LayerMiB)
			}
			pl.HostMiB = d.LayerMiB - min(layered, d.LayerMiB)
			if len(names) > 1 {
				pl.Partition.Kind = "layer"
				pl.Partition.Ratios = slices.Clone(ratios)
			}
			pl.Shares = Shares(layered+d.FixedMiB+d.KVMiB, d.WorkspaceMiB, ratios)
			if !found || pl.Fraction > bestScore {
				best, bestScore, found = pl, pl.Fraction, true
			}
		}
	}
	return best, found
}
