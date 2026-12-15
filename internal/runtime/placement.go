package runtime

import (
	"cmp"
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/device/metal"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// workspaceMiB is the per-sequence compute allowance shared with the Metal
// planner. It is an initial guess to be calibrated with measured placements.
const workspaceMiB = 256

// DevicePlacement compares the admission estimate with GGML free memory
// observed around loading. Measured is FreeBefore-FreeAfter and only covers
// weights and contexts created during load, not KV created on demand.
type DevicePlacement struct {
	Name          string `json:"name"`
	EstimatedMiB  uint64 `json:"estimated_mib"`
	FreeBeforeMiB uint64 `json:"free_before_mib"`
	FreeAfterMiB  uint64 `json:"free_after_mib"`
	MeasuredMiB   uint64 `json:"measured_mib"`
	TotalMiB      uint64 `json:"total_mib"`
}

// PlacementStatus records how one llama GPU instance was placed.
type PlacementStatus struct {
	Auto      bool              `json:"auto"`
	SplitMode string            `json:"split_mode,omitempty"`
	Split     string            `json:"split,omitempty"`
	Devices   []DevicePlacement `json:"devices"`
}

// demand is the estimated footprint of one instance, in MiB, before it is
// divided between devices. Weights and KV follow the layer ratio, while each
// device keeps a full workspace per sequence, matching the VRAM ledger.
type demand struct {
	weights, kv, workspace uint64
}

func (d demand) share(ratio float64) uint64 {
	return uint64(float64(d.weights+d.kv)*ratio+0.999999) + d.workspace
}

func (d demand) total() uint64 { return d.weights + d.kv + d.workspace }

func estimateDemand(fileBytes uint64, spec model.Spec, o CPUOptions) demand {
	weights := mib(fileBytes)
	if o.GPULayers > 0 && spec.KV.Blocks > 0 && uint64(o.GPULayers) < spec.KV.Blocks {
		// Partial offload: approximate repeating layers with 20 percent slack.
		weights = min(weights, (weights*6*uint64(o.GPULayers)+5*spec.KV.Blocks-1)/(5*spec.KV.Blocks))
	}
	sequences := uint64(o.Parallel + o.Sessions + o.PrefixSlots)
	if sequences == 0 {
		sequences = 1
	}
	kv := mib(uint64((o.Context+255)&^255)*spec.KV.BytesPerToken(o.KVType)) * sequences
	return demand{weights: weights, kv: kv, workspace: workspaceMiB * sequences}
}

func mib(bytes uint64) uint64 { return (bytes + 1<<20 - 1) >> 20 }

// ErrNoPlacement reports that no allowed device group can hold an automatic
// placement. It wraps ErrBusy so that the Manager may evict an idle GPU model.
type ErrNoPlacement struct {
	Required, Available uint64
	Backend             string
	Devices             []string // candidates; evicting elsewhere cannot help
}

func (e *ErrNoPlacement) Error() string {
	return fmt.Sprintf("%s: automatic placement needs %d MiB, largest %s group offers %d MiB", scheduler.ErrBusy, e.Required, e.Backend, e.Available)
}
func (e *ErrNoPlacement) Unwrap() error { return scheduler.ErrBusy }

// gpuView is the information placement uses, so tests can supply fake devices.
type gpuView struct {
	Name, Backend string
	FreeMiB       uint64 // usable after margins and ledger limits
	CapMiB        uint64 // usable if the device were empty, zero means FreeMiB
}

type choice struct {
	names  []string
	ratios []uint64 // positive layer weights in device order, empty for one device
	shares []uint64 // estimated MiB per device
}

// choosePlacement prefers one device, the one with the most usable memory,
// to spread load and avoid cross-device traffic. Devices used by sibling
// replicas are tried last. If no single device fits, it adds devices in
// descending free order within one backend and splits layers in proportion
// to the room left after workspaces. It never mixes backends.
func choosePlacement(devices []gpuView, d demand, avoid []string, multi bool) (choice, error) {
	var backends []string
	for _, g := range devices {
		if !slices.Contains(backends, g.Backend) {
			backends = append(backends, g.Backend)
		}
	}
	best := &ErrNoPlacement{Required: d.total()}
	var capacity uint64 // the most any backend group could offer when empty
	for _, b := range backends {
		var one, room uint64
		for _, g := range devices {
			if g.Backend != b {
				continue
			}
			c := max(g.CapMiB, g.FreeMiB)
			one = max(one, c)
			if c > d.workspace {
				room += c - d.workspace
			}
		}
		if multi && room > 0 {
			one = max(one, room+d.workspace)
		}
		capacity = max(capacity, one)
	}
	for _, g := range devices {
		best.Devices = append(best.Devices, g.Name)
	}
	for _, pass := range []bool{true, false} {
		for _, b := range backends {
			var group []gpuView
			for _, g := range devices {
				if g.Backend == b && (!pass || !slices.Contains(avoid, g.Name)) {
					group = append(group, g)
				}
			}
			if len(group) == 0 {
				continue
			}
			slices.SortStableFunc(group, func(x, y gpuView) int { return cmp.Compare(y.FreeMiB, x.FreeMiB) })
			if d.total() <= group[0].FreeMiB {
				return choice{names: []string{group[0].Name}, shares: []uint64{d.total()}}, nil
			}
			if !multi {
				if group[0].FreeMiB > best.Available {
					best.Available, best.Backend = group[0].FreeMiB, b
				}
				continue
			}
			var room uint64
			for n, g := range group {
				if g.FreeMiB > d.workspace {
					room += g.FreeMiB - d.workspace
				}
				if n == 0 || room < d.weights+d.kv {
					continue
				}
				c := choice{}
				for _, g := range group[:n+1] {
					if g.FreeMiB <= d.workspace {
						continue
					}
					c.names = append(c.names, g.Name)
					c.ratios = append(c.ratios, g.FreeMiB-d.workspace)
				}
				for _, r := range c.ratios {
					c.shares = append(c.shares, d.share(float64(r)/float64(room)))
				}
				if len(c.names) > 1 {
					return c, nil
				}
			}
			if room+d.workspace > best.Available {
				best.Available, best.Backend = room+d.workspace, b
			}
		}
		if len(avoid) == 0 {
			break
		}
	}
	if len(devices) == 0 {
		return choice{}, errors.New("automatic placement found no local llama GPU")
	}
	if d.total() > capacity {
		// Unloading other models cannot help, so this is not ErrBusy.
		return choice{}, fmt.Errorf("automatic placement needs %d MiB, more than the %d MiB the allowed devices offer when empty", d.total(), capacity)
	}
	return choice{}, best
}

// autoPlacement reports whether the Manager should choose devices itself.
// Explicit devices, CPU loads and the Metal planner always take precedence.
func autoPlacement(o CPUOptions) bool {
	return o.backendName() == "llama" && o.GPUDevice == "" && o.GPULayers != 0 && o.GPULayers != metal.Auto
}

// place fills GPUDevice and GPUSplit from current free memory.
func place(gpus []llamacpp.LlamaGPU, allowed, avoid []string, fileBytes uint64, spec model.Spec, o CPUOptions) (CPUOptions, error) {
	var views []gpuView
	for _, g := range gpus {
		if len(allowed) > 0 && !slices.Contains(allowed, g.Name) {
			continue
		}
		free := g.FreeBytes >> 20 * 9 / 10 // keep a 10 percent margin for drivers
		capacity := g.TotalBytes >> 20 * 9 / 10
		if o.VRAM != nil {
			free = min(free, o.VRAM.Remaining(g.Name))
			capacity = min(capacity, o.VRAM.Limit())
		}
		views = append(views, gpuView{Name: g.Name, Backend: g.Backend, FreeMiB: free, CapMiB: capacity})
	}
	d := estimateDemand(fileBytes, spec, o)
	// Multiple devices require an explicit layer count, which -1 and N provide.
	c, err := choosePlacement(views, d, avoid, o.GPULayers == -1 || o.GPULayers > 0)
	if err != nil {
		return o, err
	}
	o.GPUDevice = strings.Join(c.names, ",")
	o.GPUSplit = ""
	if len(c.ratios) > 1 {
		parts := make([]string, len(c.ratios))
		for i, r := range c.ratios {
			parts[i] = strconv.FormatUint(r, 10)
		}
		o.GPUSplit = strings.Join(parts, ",")
	} else if o.GPUSplitMode == "row" {
		o.GPUSplitMode = "" // one device needs no split
	}
	return o, nil
}

// placementStatus combines the estimate for the resolved options with the
// driver snapshots taken by the backend. It returns nil for CPU loads.
func placementStatus(path string, spec model.Spec, o CPUOptions, mem []backend.DeviceMemory) *PlacementStatus {
	if len(mem) == 0 {
		return nil
	}
	p := &PlacementStatus{SplitMode: o.GPUSplitMode, Split: o.GPUSplit}
	if len(mem) > 1 && p.SplitMode == "" {
		p.SplitMode = "layer"
	}
	var size uint64
	if st, err := os.Stat(path); err == nil {
		size = uint64(st.Size())
	}
	d := estimateDemand(size, spec, o)
	ratios, err := llamacpp.LayerRatios(o.GPUDevice, o.GPUSplit, o.GPULayers)
	if err != nil || len(ratios) != len(mem) {
		ratios = nil
	}
	var sum float64
	for _, r := range ratios {
		sum += float64(r)
	}
	for i, m := range mem {
		share := d.total()
		if len(mem) > 1 && ratios != nil {
			share = d.share(float64(ratios[i]) / sum)
		}
		p.Devices = append(p.Devices, DevicePlacement{
			Name: m.Name, EstimatedMiB: share, TotalMiB: m.TotalBytes >> 20,
			FreeBeforeMiB: m.FreeBefore >> 20, FreeAfterMiB: m.FreeAfter >> 20,
			MeasuredMiB: (m.FreeBefore - min(m.FreeAfter, m.FreeBefore)) >> 20,
		})
	}
	return p
}
