// Package placement is the single-node device planner shared by the Manager's
// automatic placement, the plan command and setup.Plan. It is a pure function
// of device rooms and a demand, so tests use fake devices and the planned
// vdevice simulator can feed it without a native library.
//
// Vocabulary follows .design/multi-gpu.md: a Device is a provider-agnostic
// accelerator, a Room is its usable memory after margins and ledger limits, a
// Partition splits layers over an ordered device group, a Placement is one
// instance's resolved layout, Level is the fit tier and Policy bounds the
// search. Only the single-node subset (none, layer, row and tensor
// partitions, partial offload, CPU) is implemented; split.go holds the
// split-mode rules.
package placement

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"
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

// LocalNode is the node part of every device ID on this host.
const LocalNode = "local"

// Device providers that appear in device IDs.
const (
	ProviderGGML = "ggml" // llama.cpp/GGML enumeration
	ProviderHost = "host" // pre-install system probe (nvidia-smi, sysfs)
)

// DeviceID joins the stable device ID node/provider/stable-id.
func DeviceID(node, provider, stable string) string {
	return node + "/" + provider + "/" + stable
}

// GGMLDeviceID is the ID of a local GGML device: the lower-case PCI bus id
// when GGML reports one (CUDA and Vulkan report the same id for one card),
// otherwise the lower-case engine name, which carries the backend index
// (cuda0, mtl0). It matches vdevice's stable-id fallback.
func GGMLDeviceID(busID, name string) string {
	stable := strings.ToLower(strings.TrimSpace(busID))
	if stable == "" {
		stable = strings.ToLower(name)
	}
	return DeviceID(LocalNode, ProviderGGML, stable)
}

// Device is one accelerator on the local node. It does not depend on how it
// was discovered: llama.cpp enumeration, a system probe or a simulator.
type Device struct {
	// ID is node/provider/stable-id, stable across restarts and enumeration
	// order when the provider knows a PCI bus id, for example
	// local/ggml/0000:c1:00.0; otherwise the stable part is the lower-case
	// engine name (local/ggml/cuda0). The device ledger is keyed by it.
	ID string `json:"id"`
	// PhysicalID is the PCI bus id when known. Two providers or backends
	// seeing the same card report the same PhysicalID.
	PhysicalID string `json:"physical_id,omitempty"`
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
	ID            string // stable device ID, the ledger key
	Name, Backend string
	Description   string // card model, compared by the split-mode rules
	FreeMiB       uint64 // usable now, after margins and ledger limits
	CapMiB        uint64 // usable if the device were empty; zero means FreeMiB
}

// MarginPercent of each device is kept free for drivers and CUDA contexts.
const MarginPercent = 10

// Usable converts a device snapshot to a room with the driver margin applied.
func Usable(d Device) Room {
	return Room{
		ID: d.ID, Name: d.Name, Backend: d.Backend, Description: d.Description,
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
	// BlockBytes are the exact weight bytes of each repeating layer from the
	// GGUF tensor table (index = layer) and OutputBytes the output layer.
	// When len(BlockBytes) == Layers the planner follows llama.cpp's layer
	// assignment: n_gpu_layers = n puts the output layer and the last n-1
	// repeating layers on devices, a layer split cuts those n layers
	// contiguously by tensor_split ratios, and KV follows its layer. LayerMiB
	// is then the MiB of all blocks plus the output layer. Without them the
	// planner uses the 20 percent slack approximation and keeps all KV on
	// devices.
	BlockBytes  []uint64
	OutputBytes uint64
	// HostMiB is weights that stay in host memory whatever the placement,
	// such as token embeddings (llama.cpp's input layer).
	HostMiB uint64
	// ExpertBytes are the routed-expert bytes of each repeating layer
	// (index = layer, zero for a dense layer), part of BlockBytes or of
	// LayerMiB; nil for a dense model. The expert tier keeps whole layers'
	// experts in host memory (llama.cpp --n-cpu-moe).
	ExpertBytes []uint64
}

// Total is the footprint on a single device.
func (d Demand) Total() uint64 { return d.LayerMiB + d.FixedMiB + d.KVMiB + d.WorkspaceMiB }

// Exact reports whether per-layer sizes from the tensor table are known.
func (d Demand) Exact() bool { return d.Layers > 0 && len(d.BlockBytes) == d.Layers }

// LayeredMiB is the layer weights on devices for n_gpu_layers = n (negative
// means every layer). With
// exact sizes that is the output layer plus the last n-1 repeating layers;
// otherwise n of d.Layers repeating layers with 20 percent slack for uneven
// blocks, matching the Metal planner.
func (d Demand) LayeredMiB(n int) uint64 {
	if d.Exact() {
		if n < 0 {
			n = d.Layers + 1 // -1: every layer
		}
		if n == 0 {
			return 0
		}
		var b uint64
		for _, l := range d.gpuLayers(n) {
			b += l
		}
		return mib(b)
	}
	if d.Layers <= 0 || n < 0 || n >= d.Layers {
		return d.LayerMiB
	}
	l := uint64(d.Layers)
	return min(d.LayerMiB, (d.LayerMiB*6*uint64(n)+5*l-1)/(5*l))
}

// gpuLayers lists the weight bytes of the n device layers in llama.cpp's
// order: repeating layers L-(n-1)..L-1, then the output layer.
func (d Demand) gpuLayers(n int) []uint64 {
	n = min(n, d.Layers+1)
	if n <= 0 {
		return nil
	}
	out := append([]uint64(nil), d.BlockBytes[d.Layers-(n-1):]...)
	return append(out, d.OutputBytes)
}

// kvBytesPerBlock is one repeating layer's share of the KV cache.
func (d Demand) kvBytesPerBlock() uint64 { return d.KVMiB << 20 / uint64(max(d.Layers, 1)) }

// DeviceMiB is the weights and KV each device of a layer split holds for
// n_gpu_layers = n, before projector, adapters and workspace. ratios are
// tensor_split weights; empty or one entry means one device. With exact sizes
// it reproduces llama.cpp's assignment (layer j of n goes to the first device
// whose cumulative split exceeds j/n); otherwise it divides proportionally.
func (d Demand) DeviceMiB(n int, ratios []uint64) []uint64 {
	if len(ratios) == 0 {
		ratios = []uint64{1}
	}
	out := make([]uint64, len(ratios))
	var sum uint64
	for _, r := range ratios {
		sum += r
	}
	if !d.Exact() {
		total := d.LayeredMiB(n) + d.KVMiB
		for i, r := range ratios {
			if sum == 0 {
				out[i] = total
				continue
			}
			out[i] = uint64(float64(total)*float64(r)/float64(sum) + 0.999999)
		}
		return out
	}
	layers := d.gpuLayers(n)
	bytes := make([]uint64, len(ratios))
	kv := d.kvBytesPerBlock()
	cum := make([]float64, len(ratios))
	var acc uint64
	for i, r := range ratios {
		acc += r
		cum[i] = float64(acc) / float64(max(sum, 1))
	}
	for j, b := range layers {
		k := 0
		if len(ratios) > 1 {
			f := float64(j) / float64(len(layers))
			for k < len(cum)-1 && cum[k] <= f {
				k++
			}
		}
		bytes[k] += b
		if j < len(layers)-1 {
			bytes[k] += kv // the output layer has no KV
		}
	}
	for i := range out {
		out[i] = mib(bytes[i])
	}
	return out
}

func mib(b uint64) uint64 { return (b + 1<<20 - 1) >> 20 }

// SplitShares estimates each device's MiB when every layer of d is offloaded
// with tensor_split ratios: weights and KV by DeviceMiB, projector and
// adapters by ratio, and a full workspace per device. Status and the
// simulator use it for the placement the planner or the user chose.
func (d Demand) SplitShares(ratios []uint64) []uint64 {
	return d.split(d.Layers+1, ratios)
}

func (d Demand) split(n int, ratios []uint64) []uint64 {
	if len(ratios) == 0 {
		ratios = []uint64{1}
	}
	out := d.DeviceMiB(n, ratios)
	fixed := []uint64{d.FixedMiB + d.WorkspaceMiB}
	if len(ratios) > 1 {
		fixed = Shares(d.FixedMiB, d.WorkspaceMiB, ratios)
	}
	for i := range out {
		out[i] += fixed[i]
	}
	return out
}

// Shares divides split (the layer-following part) by ratios and adds the
// workspace to every device, matching the device ledger.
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

// Partition splits an instance over an ordered device group.
type Partition struct {
	Kind    string   `json:"kind"` // none, layer, row or tensor (llama.cpp split_mode)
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
	// CPUExperts is how many blocks keep their routed experts in host
	// memory (the expert tier); every layer stays offloaded. Zero
	// otherwise; equal to the number of expert layers when every expert is
	// on the host.
	CPUExperts int `json:"cpu_experts,omitempty"`
	// Reason explains a split mode that differs from the request, or the
	// auto rule's choice.
	Reason string `json:"reason,omitempty"`
}

// Policy bounds the automatic search. A manual placement bypasses it.
type Policy struct {
	// MaxLevel is the worst tier allowed; empty allows down to LevelCPU.
	MaxLevel Level
	// Avoid lists devices used by sibling replicas, tried last.
	Avoid []string
	// NoEvict degrades to a lower tier instead of reporting NoRoom.
	NoEvict bool
	// SplitMode is the requested multi-device split: empty or layer, row,
	// tensor or auto (see ChooseSplit). Links and NoTensor feed its rules.
	SplitMode string
	Links     []Link
	NoTensor  string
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
//
// HostMiB is every byte left in host memory, on any tier: Demand.HostMiB
// (token embeddings, host experts, a host KV) plus the layers a partial
// offload keeps on the CPU.
func Plan(rooms []Room, d Demand, p Policy) (Placement, error) {
	pl, err := plan(rooms, d, p)
	if err == nil && (pl.Level == LevelDevice || pl.Level == LevelMultiDevice) {
		pl.HostMiB = d.HostMiB
	}
	return pl, err
}

func plan(rooms []Room, d Demand, p Policy) (Placement, error) {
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
			if d.Exact() {
				if pl, ok := exactMulti(group, d); ok {
					applySplit(&pl, group, p.SplitMode, p, d.WorkspaceMiB)
					return pl, nil
				}
			}
			var room uint64
			for n, g := range group {
				if g.FreeMiB > d.WorkspaceMiB {
					room += g.FreeMiB - d.WorkspaceMiB
				}
				if n == 0 || room < split || d.Exact() {
					continue
				}
				pl := Placement{Level: LevelMultiDevice, OffloadLayers: -1, Fraction: 1}
				var used []Room
				for _, g := range group[:n+1] {
					if g.FreeMiB <= d.WorkspaceMiB {
						continue
					}
					used = append(used, g)
					pl.Partition.Devices = append(pl.Partition.Devices, g.Name)
					pl.Partition.Ratios = append(pl.Partition.Ratios, g.FreeMiB-d.WorkspaceMiB)
				}
				if len(pl.Partition.Devices) > 1 {
					pl.Partition.Kind, pl.Reason = ChooseSplit(used, p.SplitMode, p.Links, p.NoTensor)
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
		// MoE first: attention and shared weights stay on the devices and
		// only routed experts move to the host, which costs far less than
		// moving whole layers. Eviction that reaches the expert tier is
		// preferred over a layer offload that fits now.
		if ex, ok := expertOffload(rooms, backends, d, multi, false, p); ok {
			lower = &ex
		} else {
			if evict == nil {
				if _, ok := expertOffload(rooms, backends, d, multi, true, p); ok {
					evict = best
				}
			}
			if off, ok := offload(rooms, backends, d, multi, false, p); ok {
				lower = &off
			} else if evict == nil {
				if _, ok := offload(rooms, backends, d, multi, true, p); ok {
					evict = best
				}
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
	return Placement{Level: LevelCPU, Partition: Partition{Kind: "none"}, HostMiB: d.LayerMiB + d.FixedMiB + d.KVMiB + d.HostMiB}
}

// layout splits n device layers of an exact demand over group. It first
// tries ratios proportional to each device's room after its workspace, as
// the approximate planner does; when uneven layers (typically the output
// layer on the last device) overflow a device it falls back to filling
// devices in order with whole layers. It returns the devices that received
// layers, their ratios (nil for one device; layer counts for the fallback)
// and the estimated MiB per device.
func layout(group []Room, d Demand, n int) (names []string, ratios, shares []uint64, ok bool) {
	var usable []Room
	for _, g := range group {
		if g.FreeMiB > d.WorkspaceMiB {
			usable = append(usable, g)
		}
	}
	if len(usable) == 0 {
		return nil, nil, nil, false
	}
	try := func(rs []uint64, gs []Room) bool {
		out := d.split(n, rs)
		for i := range rs {
			if out[i] > gs[i].FreeMiB {
				return false
			}
		}
		names, ratios, shares = nil, nil, out
		for _, g := range gs {
			names = append(names, g.Name)
		}
		if len(rs) > 1 {
			ratios = slices.Clone(rs)
		}
		return true
	}
	if len(usable) == 1 {
		ok = try([]uint64{1}, usable)
		return names, ratios, shares, ok
	}
	rs := make([]uint64, len(usable))
	var sum uint64
	for i, g := range usable {
		rs[i] = g.FreeMiB - d.WorkspaceMiB
		sum += rs[i]
	}
	if try(rs, usable) {
		return names, ratios, shares, true
	}
	// Fill in order: whole layers while each device's room lasts.
	layers := d.gpuLayers(n)
	kv := d.kvBytesPerBlock()
	counts := make([]uint64, len(usable))
	k := 0
	var used uint64
	for j := 0; j < len(layers); {
		if k == len(usable) {
			return nil, nil, nil, false
		}
		g := usable[k]
		fixed := d.FixedMiB*rs[k]/sum + 1
		b := layers[j]
		if j < len(layers)-1 {
			b += kv
		}
		if g.FreeMiB > d.WorkspaceMiB+fixed && mib(used+b) <= g.FreeMiB-d.WorkspaceMiB-fixed {
			used += b
			counts[k]++
			j++
			continue
		}
		k, used = k+1, 0
	}
	var gs []Room
	var cs []uint64
	for i, c := range counts {
		if c > 0 {
			gs, cs = append(gs, usable[i]), append(cs, c)
		}
	}
	ok = try(cs, gs)
	return names, ratios, shares, ok
}

// applySplit resolves the split mode of a multi-device placement built for a
// layer split. A row or tensor split cuts every layer by the ratios instead
// of assigning whole layers, so the device shares become proportional.
func applySplit(pl *Placement, group []Room, mode string, p Policy, workspace uint64) {
	if len(pl.Partition.Devices) < 2 {
		return
	}
	var used []Room
	for _, name := range pl.Partition.Devices {
		if i := slices.IndexFunc(group, func(r Room) bool { return r.Name == name }); i >= 0 {
			used = append(used, group[i])
		}
	}
	pl.Partition.Kind, pl.Reason = ChooseSplit(used, mode, p.Links, p.NoTensor)
	if pl.Partition.Kind != SplitLayer && len(pl.Shares) == len(pl.Partition.Ratios) {
		var total uint64
		for _, s := range pl.Shares {
			total += s - min(s, workspace)
		}
		pl.Shares = Shares(total, workspace, pl.Partition.Ratios)
	}
}

// exactMulti tries growing prefixes of one backend's group, sorted by free
// memory, for a full offload with exact layer sizes.
func exactMulti(group []Room, d Demand) (Placement, bool) {
	for k := 2; k <= len(group); k++ {
		names, ratios, shares, ok := layout(group[:k], d, d.Layers+1)
		if !ok || len(names) < 2 {
			continue
		}
		return Placement{
			Level: LevelMultiDevice, Partition: Partition{Kind: "layer", Devices: names, Ratios: ratios},
			Shares: shares, OffloadLayers: -1, Fraction: 1,
		}, true
	}
	return Placement{}, false
}

// exactOffload finds the deepest partial offload of an exact demand over a
// prefix of group (one device unless multi). n counts llama.cpp device
// layers including the output layer, so n = Layers leaves only the first
// repeating layer on the host. Ties prefer fewer devices.
func exactOffload(group []Room, d Demand, multi bool) (Placement, bool) {
	var best Placement
	found := false
	limit := 1
	if multi {
		limit = len(group)
	}
	for k := 1; k <= limit; k++ {
		for n := d.Layers; n >= 1; n-- {
			names, ratios, shares, ok := layout(group[:k], d, n)
			if !ok {
				continue
			}
			layered := d.LayeredMiB(n)
			pl := Placement{
				Level: LevelOffload, Partition: Partition{Kind: "none", Devices: names, Ratios: ratios},
				Shares: shares, OffloadLayers: n, Fraction: float64(layered) / float64(max(d.LayerMiB, 1)),
				HostMiB: d.LayerMiB - min(layered, d.LayerMiB) + d.HostMiB,
			}
			if len(names) > 1 {
				pl.Partition.Kind = "layer"
			}
			if !found || pl.Fraction > best.Fraction {
				best, found = pl, true
			}
			break
		}
	}
	return best, found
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

// groupRooms returns one backend's rooms by descending free memory; empty
// evaluates them as if the devices were empty.
func groupRooms(rooms []Room, b string, empty bool) []Room {
	group := backendGroup(rooms, b, false, nil)
	if empty {
		for i := range group {
			group[i].FreeMiB = max(group[i].CapMiB, group[i].FreeMiB)
		}
		slices.SortStableFunc(group, func(x, y Room) int { return cmp.Compare(y.FreeMiB, x.FreeMiB) })
	}
	return group
}

// ExpertLayers lists the layers that have routed experts.
func (d Demand) ExpertLayers() []int {
	var blocks []int
	for i, b := range d.ExpertBytes {
		if b > 0 && (d.Layers <= 0 || i < d.Layers) {
			blocks = append(blocks, i)
		}
	}
	return blocks
}

// WithHostExperts is d with the experts of the chosen layers moved to the
// host, and the moved bytes.
func (d Demand) WithHostExperts(chosen []int) (Demand, uint64) {
	var host uint64
	e := d
	e.ExpertBytes = nil
	if d.Exact() {
		e.BlockBytes = slices.Clone(d.BlockBytes)
	}
	for _, b := range chosen {
		moved := d.ExpertBytes[b]
		if d.Exact() {
			moved = min(moved, e.BlockBytes[b])
			e.BlockBytes[b] -= moved
		}
		host += moved
	}
	if d.Exact() {
		sum := d.OutputBytes
		for _, b := range e.BlockBytes {
			sum += b
		}
		e.LayerMiB = mib(sum)
	} else {
		e.LayerMiB -= min(mib(host), e.LayerMiB)
	}
	return e, host
}

// fullFit places every layer of d on one device of group or, with multi, on
// a growing prefix of it (exact layer layout or proportional room).
func fullFit(group []Room, d Demand, multi bool, mode string, p Policy) (Placement, bool) {
	if len(group) == 0 {
		return Placement{}, false
	}
	if d.Total() <= group[0].FreeMiB {
		return Placement{Partition: Partition{Kind: "none", Devices: []string{group[0].Name}}, Shares: []uint64{d.Total()}}, true
	}
	if !multi {
		return Placement{}, false
	}
	if d.Exact() {
		pl, ok := exactMulti(group, d)
		if ok {
			applySplit(&pl, group, mode, p, d.WorkspaceMiB)
		}
		return pl, ok
	}
	split := d.LayerMiB + d.FixedMiB + d.KVMiB
	var room uint64
	var used []Room
	var ratios []uint64
	for _, g := range group {
		if g.FreeMiB <= d.WorkspaceMiB {
			break
		}
		room += g.FreeMiB - d.WorkspaceMiB
		used = append(used, g)
		ratios = append(ratios, g.FreeMiB-d.WorkspaceMiB)
		if len(used) > 1 && room >= split {
			pl := Placement{Partition: Partition{Devices: names(used), Ratios: ratios}, Shares: Shares(split, d.WorkspaceMiB, ratios)}
			pl.Partition.Kind, pl.Reason = ChooseSplit(used, mode, p.Links, p.NoTensor)
			return pl, true
		}
	}
	return Placement{}, false
}

// expertOffload finds the placement that keeps the fewest layers' routed
// experts in host memory while every layer, the KV cache, fixed weights and
// a workspace per device stay on one device or a growing group of one
// backend (llama.cpp's --n-cpu-moe). The host layers are spread evenly
// (SpreadExperts) so a layer split loses experts on every device. It fails
// for dense models and when even every expert on the host leaves too much.
// A multi-device group keeps layer split under auto, like partial offload.
func expertOffload(rooms []Room, backends []string, d Demand, multi, empty bool, p Policy) (Placement, bool) {
	blocks := d.ExpertLayers()
	if len(blocks) == 0 {
		return Placement{}, false
	}
	mode := p.SplitMode
	if mode == SplitAuto {
		mode = SplitLayer
	}
	var best Placement
	found := false
	for _, b := range backends {
		group := groupRooms(rooms, b, empty)
		for n := 1; n <= len(blocks) && (!found || n < best.CPUExperts); n++ {
			e, host := d.WithHostExperts(SpreadExperts(n, blocks))
			pl, ok := fullFit(group, e, multi, mode, p)
			if !ok {
				continue
			}
			pl.Level, pl.OffloadLayers, pl.Fraction = LevelOffload, -1, 1
			pl.CPUExperts, pl.HostMiB = n, mib(host)+d.HostMiB
			best, found = pl, true
			break
		}
	}
	return best, found
}

func names(rooms []Room) []string {
	out := make([]string, len(rooms))
	for i, r := range rooms {
		out[i] = r.Name
	}
	return out
}

// SpreadExperts picks n of the blocks that have experts to keep on the host,
// evenly spaced, so that every device of a layer split loses a share of its
// experts proportional to its layers and the planned ratios stay valid. n at
// or above len(blocks) returns every block.
func SpreadExperts(n int, blocks []int) []int {
	if n <= 0 || len(blocks) == 0 {
		return nil
	}
	if n >= len(blocks) {
		return slices.Clone(blocks)
	}
	out := make([]int, n)
	for i := range n {
		out[i] = blocks[(2*i+1)*len(blocks)/(2*n)]
	}
	return out
}

// offload finds the partial offload holding the most layers. Fixed weights,
// the whole KV cache and a workspace per device stay on the devices, as the
// ledger charges them; only layer weights move to the host. Ties prefer
// fewer devices. empty evaluates rooms as if the devices were empty. A
// multi-device offload keeps layer split unless the policy explicitly asks
// for row or tensor: auto only weighs full placements.
func offload(rooms []Room, backends []string, d Demand, multi, empty bool, p Policy) (Placement, bool) {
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
		if d.Exact() {
			if pl, ok := exactOffload(group, d, multi); ok && (!found || pl.Fraction > bestScore) {
				mode := p.SplitMode
				if mode == SplitAuto {
					mode = SplitLayer
				}
				applySplit(&pl, group, mode, p, d.WorkspaceMiB)
				best, bestScore, found = pl, pl.Fraction, true
			}
			continue
		}
		var room uint64
		var ratios []uint64
		var names []string
		var used []Room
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
			used = append(used, g)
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
			pl.HostMiB = d.LayerMiB - min(layered, d.LayerMiB) + d.HostMiB
			if len(names) > 1 {
				mode := p.SplitMode
				if mode == SplitAuto {
					mode = SplitLayer
				}
				pl.Partition.Kind, pl.Reason = ChooseSplit(used, mode, p.Links, p.NoTensor)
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
