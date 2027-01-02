// Package sim is the simulated inference engine of vdevice V1: a
// backend.Engine that runs the real template, tokenizer, admission, caches
// and device ledger, but replaces the model graph with modelled time on
// simulated devices. Prefill and decode durations follow a roofline over the
// placement's devices (.design/vdevice.md §6.3) and serialize with other work
// queued on the same simulated device; prefix and session hits shorten
// prefill because the simulated KV state remembers its tokens. Output tokens
// are deterministic filler text. Experimental, like the vdevice package.
package sim

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// Backend is the Engine.Backend name reported by simulated instances.
const Backend = "sim"

// Config is a resolved placement on one simulated node. Devices, Shares and
// WeightMiB are parallel, in placement order.
type Config struct {
	Sim  *vdevice.Sim
	Node string // "" is the first node
	// Devices are engine names (CUDA0) on Node; empty runs on the CPU.
	Devices []string
	// Ratios split the offloaded layers between Devices; nil splits evenly.
	Ratios []float32
	// Layers is the repeating block count and OffloadLayers how many of them
	// run on Devices (-1 all); the rest run on the node's CPU.
	Layers, OffloadLayers int
	// SplitMode is the resolved llama split over several Devices: "" or
	// layer pipelines the layers; row and tensor run every offloaded layer
	// on all Devices at once and pay reductions on their links.
	SplitMode string
	// Shares are the bytes each device holds (weights, KV and workspace,
	// as the placement estimated them); the device allocator turns them into
	// simulated usage. HostBytes are held in host RAM by CPU layers.
	Shares    []uint64
	HostBytes uint64
	// HostExpertBytes are the routed-expert weights of offloaded layers kept
	// in host memory (CPU experts); part of HostBytes. Each token reads the
	// routed share of them on the CPU, serially with the device stage.
	HostExpertBytes uint64
	// KVOnHost keeps the KV cache and the attention on the node's CPU
	// (llama.cpp offload_kqv = false).
	KVOnHost  bool
	FileBytes uint64
	KVType    model.KVType
	Context   int
	// DeviceBudget, when valid, is charged WeightMiB per device on load and one
	// context per active sequence, like the llama backend.
	DeviceBudget *memory.DeviceBudget
	WeightMiB    []uint64
	// Tag labels the allocations in the simulator trace (the model ID);
	// engine faults select instances by it.
	Tag string
	// Batch merges the steps of concurrent sequences, as llama.cpp's
	// continuous batching does: a step reads the weights once for all of
	// them. Without it sequences take turns on the devices.
	Batch bool
	// Worker marks an engine inside an isolated worker process: a
	// worker-crash fault ends the process through Exit (default os.Exit)
	// and a hang ignores cancellation, so the host's watchdog sees real
	// failures. Accounted means the host already charged the simulator for
	// this placement (Charge), so the engine only models time.
	Worker    bool
	Accounted bool
	Exit      func(code int)
}

// ErrCrashed is returned by an in-process engine where a worker-crash fault
// fires; an isolated worker exits instead.
var ErrCrashed = errors.New("sim: simulated worker crash")

// ErrHung is returned once a hang-load or worker-hang stall ends.
var ErrHung = errors.New("sim: simulated hang")

// CrashExitCode is the exit status of an isolated worker that crashed on a
// worker-crash fault.
const CrashExitCode = 3

// filler is the text the engine "generates", cycled from a prompt-dependent
// offset so concurrent requests stay deterministic.
const filler = "The simulated device answers with steady filler text while the scheduler, caches and memory ledger run for real. " +
	"Each token costs the time the modelled hardware would need to read the weights and the cache. "

type engine struct {
	cfg     Config
	ids     []string // device IDs of the pipeline, CPU last when present
	segs    []segment
	work    workload
	filler  []int
	account *memory.Account
	batch   batcher
}

// Charge claims a placement's memory on the simulated devices: Shares on
// Devices and HostBytes on the node's CPU. The isolated host calls it for a
// worker that runs with Accounted; Load calls it otherwise. The returned
// release is idempotent; the memory report is what Engine.Memory would be.
func Charge(cfg Config) (release func(), mem []backend.DeviceMemory, err error) {
	devices, cpu, _, err := resolve(cfg)
	if err != nil {
		return nil, nil, err
	}
	held, after, err := charge(cfg, devices, cpu)
	if err != nil {
		return nil, nil, err
	}
	mem = make([]backend.DeviceMemory, len(devices))
	for i, d := range devices {
		mem[i] = backend.DeviceMemory{ID: d.ID, Name: d.Name, FreeBefore: d.FreeBytes, FreeAfter: after[i], TotalBytes: d.TotalBytes}
	}
	return releaser(held), mem, nil
}

func releaser(held []*vdevice.Allocation) func() {
	return func() {
		for _, a := range held {
			a.Release()
		}
	}
}

// resolve finds the placement's devices, the CPU and the node on the
// simulator's current topology.
func resolve(cfg Config) ([]vdevice.DeviceState, vdevice.DeviceState, vdevice.Topology, error) {
	if cfg.Sim == nil {
		return nil, vdevice.DeviceState{}, vdevice.Topology{}, errors.New("sim: no simulated cluster")
	}
	if len(cfg.Shares) != len(cfg.Devices) {
		return nil, vdevice.DeviceState{}, vdevice.Topology{}, errors.New("sim: shares do not match devices")
	}
	topo := cfg.Sim.Topology()
	node := cfg.Node
	if node == "" {
		node = topo.Nodes[0].ID
	}
	if !slices.ContainsFunc(topo.Nodes, func(n vdevice.NodeState) bool { return n.ID == node }) {
		return nil, vdevice.DeviceState{}, topo, fmt.Errorf("sim: unknown node %q", node)
	}
	// Devices on Node go by engine name; any live device also by
	// node/name, so a placement may span nodes (layer pipeline over links).
	byName := map[string]vdevice.DeviceState{}
	var cpu vdevice.DeviceState
	for _, d := range topo.Devices {
		if d.Kind == vdevice.KindCPU {
			if d.Node == node {
				cpu = d
			}
			continue
		}
		byName[d.Node+"/"+d.Name] = d
		if d.Node == node {
			byName[d.Name] = d
		}
	}
	devices := make([]vdevice.DeviceState, len(cfg.Devices))
	for i, name := range cfg.Devices {
		d, ok := byName[name]
		if !ok {
			return nil, cpu, topo, fmt.Errorf("%w: sim: device %s on node %s is unknown or lost", contracts.ErrBackend, name, node)
		}
		devices[i] = d
	}
	if cpu.ID == "" {
		return nil, cpu, topo, fmt.Errorf("sim: node %s has no CPU device", node)
	}
	return devices, cpu, topo, nil
}

// charge allocates the shares and host bytes, rolling back on failure, and
// reports each device's free bytes after its allocation.
func charge(cfg Config, devices []vdevice.DeviceState, cpu vdevice.DeviceState) ([]*vdevice.Allocation, []uint64, error) {
	var held []*vdevice.Allocation
	after := make([]uint64, len(devices))
	for i, d := range devices {
		a, err := cfg.Sim.Alloc(d.ID, cfg.Shares[i], cfg.Tag)
		if err != nil {
			releaser(held)()
			return nil, nil, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		held = append(held, a)
		st, _, _ := cfg.Sim.Device(d.ID)
		after[i] = st.FreeBytes
	}
	if cfg.HostBytes > 0 {
		a, err := cfg.Sim.Alloc(cpu.ID, cfg.HostBytes, cfg.Tag)
		if err != nil {
			releaser(held)()
			return nil, nil, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		held = append(held, a)
	}
	return held, after, nil
}

// Load places the model on the simulated devices: it waits the modelled load
// time, charges the device ledger and the simulated allocators, and returns an
// engine whose Decode spends modelled time.
func Load(spec model.Spec, cfg Config) (*backend.Engine, error) {
	if cfg.Sim == nil {
		return nil, errors.New("sim: no simulated cluster")
	}
	if spec.Tokens == nil {
		return nil, errors.New("sim: the checkpoint has no tokenizer")
	}
	if spec.EmbeddingOnly {
		return nil, fmt.Errorf("%w: sim: embedding-only models are not simulated", contracts.ErrBackend)
	}
	if cfg.DeviceBudget != nil && len(cfg.WeightMiB) != len(cfg.Devices) {
		return nil, errors.New("sim: shares do not match devices")
	}
	switch cfg.SplitMode {
	case "", "layer", "row", "tensor":
	default:
		return nil, fmt.Errorf("sim: unknown split mode %q", cfg.SplitMode)
	}
	devices, cpu, topo, err := resolve(cfg)
	if err != nil {
		return nil, err
	}
	cfg.SplitMode = appliedSplit(cfg.SplitMode, devices)
	e := newEngine(spec, cfg, devices, cpu, topo)
	e.batch.e = e

	var held []*vdevice.Allocation
	var lease *memory.Reservation
	fail := func(err error) (*backend.Engine, error) {
		releaser(held)()
		lease.Release()
		return nil, err
	}
	mem := make([]backend.DeviceMemory, len(devices))
	for i, d := range devices {
		mem[i] = backend.DeviceMemory{ID: d.ID, Name: d.Name, FreeBefore: d.FreeBytes, TotalBytes: d.TotalBytes}
	}
	if memory.Valid(cfg.DeviceBudget) && len(devices) > 0 {
		charges := make([]memory.DeviceCharge, len(devices))
		for i, d := range devices {
			id := d.ID
			charges[i] = memory.DeviceCharge{ID: id, Name: d.Name, WeightMiB: cfg.WeightMiB[i], FreeBytes: func() uint64 {
				s, _, _ := cfg.Sim.Device(id)
				return s.FreeBytes
			}}
		}
		if lease, err = memory.ReserveDevices(cfg.DeviceBudget, charges); err != nil {
			return nil, err
		}
		e.account = lease.Account()
	}
	if cfg.Accounted {
		// The host charged its own Sim and reports the measurement; this
		// copy saw no allocation.
		mem = nil
	} else {
		var after []uint64
		if held, after, err = charge(cfg, devices, cpu); err != nil {
			return fail(err)
		}
		for i := range mem {
			mem[i].FreeAfter = after[i]
		}
	}

	// Loading reads the weights from disk and initializes every device.
	// Memory is claimed first, so a load that cannot fit fails at once.
	load := loadTime(cfg.FileBytes, e.segs, topo, len(devices))
	act := cfg.Sim.Engine(cfg.Tag, e.ids, vdevice.PhaseLoad)
	if act.Crash {
		return fail(e.crash())
	}
	if act.Hang {
		time.Sleep(cfg.Sim.Scale(act.Stall))
		return fail(fmt.Errorf("%w: %w while loading", contracts.ErrBackend, ErrHung))
	}
	time.Sleep(cfg.Sim.Scale(time.Duration(float64(load) * cmp.Or(act.Slowdown, 1))))

	words, err := spec.Tokens.Encode(filler, false)
	if err != nil || len(words) == 0 {
		return fail(fmt.Errorf("sim: encode filler: %v", err))
	}
	e.filler = words
	chat := generation.Prepare(spec, cfg.Context, nil)
	chat.VocabSize = spec.Tokens.Size()
	chat.Decode = e.decode
	closed := false
	return &backend.Engine{
		Chat:      chat,
		Backend:   Backend,
		Device:    strings.Join(cfg.Devices, ","),
		SplitMode: cfg.SplitMode,
		Resident:  len(devices) > 0,
		Account:   e.account,
		Memory:    mem,
		NewState:  func() cache.State { return &State{account: e.account, kvBytes: uint64(e.work.kv)} },
		Close: func() error {
			if !closed {
				closed = true
				releaser(held)()
				lease.Release()
			}
			return nil
		},
	}, nil
}

// newEngine builds the cost model of a placement: the pipeline segments and
// the workload, with host experts and a host KV moved to the node's CPU.
// Load and Predict share it.
func newEngine(spec model.Spec, cfg Config, devices []vdevice.DeviceState, cpu vdevice.DeviceState, topo vdevice.Topology) *engine {
	e := &engine{cfg: cfg, work: newWorkload(spec, cfg.FileBytes, cfg.KVType)}
	e.segs, e.ids = layout(cfg, devices, cpu, topo.Links)
	if (cfg.HostExpertBytes > 0 || cfg.KVOnHost) && len(devices) > 0 {
		bw, eff := cpu.MemBandwidth, cpu.MemEfficiency
		if bw == 0 {
			bw = defaultCPUBandwidth
		}
		if !(eff > 0 && eff <= 1) {
			eff = 0.7
		}
		tf, ceff := cpu.TFLOPS, cpu.ComputeEfficiency
		if tf == 0 {
			tf = defaultCPUTFLOPS
		}
		if !(ceff > 0 && ceff <= 1) {
			ceff = 0.5
		}
		e.work = e.work.withHost(float64(cfg.HostExpertBytes), bw*eff, tf*1e12*ceff)
		e.work.kvHost = cfg.KVOnHost
	}
	return e
}

// segments lays out the pipeline: the offloaded layers over the devices by
// ratio, then the remaining layers on the CPU.
func segments(devices []vdevice.DeviceState, ratios []float32, layers, offloadLayers int, cpu vdevice.DeviceState, links []vdevice.LinkState) ([]segment, []string) {
	onDevice := 1.0
	switch {
	case len(devices) == 0 || offloadLayers == 0:
		onDevice = 0
	case offloadLayers > 0 && layers > 0 && offloadLayers < layers:
		onDevice = float64(offloadLayers) / float64(layers)
	}
	var sum float64
	for i := range devices {
		if i < len(ratios) {
			sum += float64(ratios[i])
		}
	}
	var segs []segment
	var ids []string
	add := func(d vdevice.DeviceState, frac, defBW, defTF float64) {
		bw := d.MemBandwidth
		if bw == 0 {
			bw = defBW
		}
		tf := d.TFLOPS
		if tf == 0 {
			tf = defTF
		}
		mem, comp := d.MemEfficiency, d.ComputeEfficiency
		if !(mem > 0 && mem <= 1) {
			mem = 0.7
		}
		if !(comp > 0 && comp <= 1) {
			comp = 0.5
		}
		segs = append(segs, segment{id: d.ID, frac: frac, bw: bw * mem, flops: tf * 1e12 * comp})
		ids = append(ids, d.ID)
	}
	if onDevice > 0 {
		for i, d := range devices {
			share := 1 / float64(len(devices))
			if sum > 0 && i < len(ratios) {
				share = float64(ratios[i]) / sum
			}
			add(d, onDevice*share, defaultDeviceBandwidth, defaultDeviceTFLOPS)
		}
	}
	if onDevice < 1 {
		add(cpu, 1-onDevice, defaultCPUBandwidth, defaultCPUTFLOPS)
	}
	for i := range segs[:len(segs)-1] {
		a, b := segs[i].id, segs[i+1].id
		segs[i].linkBW, segs[i].linkLt = defaultLinkBW, defaultLinkLatency
		if na, nb := nodeOf(a), nodeOf(b); na != nb {
			// Across machines the node link carries the activations,
			// unless the scenario links the two devices directly.
			segs[i].linkBW, segs[i].linkLt = defaultNodeLinkBW, defaultNodeLinkLatency
			a, b = na, nb
			for _, l := range links {
				if (l.A == segs[i].id && l.B == segs[i+1].id) || (l.B == segs[i].id && l.A == segs[i+1].id) {
					a, b = segs[i].id, segs[i+1].id
				}
			}
		}
		segs[i].linkA, segs[i].linkB = a, b
		for _, l := range links {
			if (l.A == a && l.B == b) || (l.B == a && l.A == b) {
				if l.Bandwidth > 0 {
					segs[i].linkBW = l.Bandwidth
				}
				segs[i].linkLt = l.Latency
			}
		}
	}
	return segs, ids
}

// Reduction costs of a row/tensor stage by link kind [inferred, see
// .design/vdevice.md §6.3]. Consumer GPUs on PCIe have no peer-to-peer
// access, so llama.cpp stages every reduction through host memory (device
// to host, host to device) and synchronizes the streams around it; NVLink
// and shared memory copy peer to peer with a light event wait.
const (
	stagedSyncOverhead = 30 * time.Microsecond
	peerSyncOverhead   = 4 * time.Microsecond
)

// linkSync is how a reduction crosses a link of the given kind: the number
// of copies of the activations and the fixed synchronization cost.
func linkSync(kind string) (copies float64, overhead time.Duration) {
	switch kind {
	case "nvlink", "same-memory":
		return 1, peerSyncOverhead
	}
	return 2, stagedSyncOverhead
}

// parallelize turns the device segments of a row or tensor split into one
// parallel stage. syncs is the number of reductions per step over the
// stage; each costs what the most expensive link between any two members
// costs for one token of activations (an unlisted pair is PCIe with the
// default figures): its copies over the link bandwidth and latency plus the
// synchronization overhead (linkSync). The last member keeps its link to
// the CPU segment, if any.
func parallelize(group []segment, syncs float64, links []vdevice.LinkState) {
	var bw float64
	var lt, over time.Duration
	var copies, worst float64
	for i := range group {
		for j := i + 1; j < len(group); j++ {
			pbw, plt, kind := float64(defaultLinkBW), defaultLinkLatency, "pcie"
			for _, l := range links {
				if (l.A == group[i].id && l.B == group[j].id) || (l.B == group[i].id && l.A == group[j].id) {
					if l.Bandwidth > 0 {
						pbw = l.Bandwidth
					}
					plt, kind = l.Latency, l.Kind
				}
			}
			c, o := linkSync(kind)
			// Compare pairs at a typical activation of a few KiB.
			if cost := c*(4096/pbw+plt.Seconds()) + o.Seconds(); copies == 0 || cost > worst {
				bw, lt, copies, over, worst = pbw, plt, c, o, cost
			}
		}
	}
	for i := range group {
		group[i].parallel = true
		group[i].syncs = syncs
		group[i].syncBW, group[i].syncLt = bw, lt
		group[i].syncCopies, group[i].syncOverhead = copies, over
	}
}

// appliedSplit mirrors llama.cpp: the row split needs a backend split
// buffer (ggml_backend_split_buffer_type), which only SYCL devices have.
// A row request on any other backend falls back to layer, as the planner and
// the llama backend do, instead of asking for an unsupported buffer.
func appliedSplit(mode string, devices []vdevice.DeviceState) string {
	if len(devices) < 2 || mode != "row" {
		return mode
	}
	for _, d := range devices {
		if !placement.RowSupported(d.Backend) {
			return "layer"
		}
	}
	return mode
}

// layout is the pipeline of a placement: segments, with a row or tensor
// split's device segments turned into one parallel stage.
func layout(cfg Config, devices []vdevice.DeviceState, cpu vdevice.DeviceState, links []vdevice.LinkState) ([]segment, []string) {
	segs, ids := segments(devices, cfg.Ratios, cfg.Layers, cfg.OffloadLayers, cpu, links)
	// Without offloaded layers there are no device segments to parallelize.
	if len(devices) > 1 && len(segs) >= len(devices) && (cfg.SplitMode == "row" || cfg.SplitMode == "tensor") {
		reductions := 2.0 // tensor: after attention and after the FFN of each block
		if cfg.SplitMode == "row" {
			reductions = 4 // row gathers every split matmul on the main device [inferred]
		}
		var onDevice float64 // share of the layers the stage runs
		for _, sg := range segs[:len(devices)] {
			onDevice += sg.frac
		}
		parallelize(segs[:len(devices)], float64(max(cfg.Layers, 1))*reductions*onDevice, links)
	}
	return segs, ids
}

// loadTime is reading the weights and initializing the devices. Every node
// reads its own share of the layers from its own disk, in parallel, so a
// pipeline across machines loads as fast as its slowest node.
func loadTime(fileBytes uint64, segs []segment, topo vdevice.Topology, devices int) time.Duration {
	share := map[string]float64{}
	for _, sg := range segs {
		share[nodeOf(sg.id)] += sg.frac
	}
	var read time.Duration
	for _, n := range topo.Nodes {
		if f := share[n.ID]; f > 0 && n.Disk > 0 {
			read = max(read, seconds(f*float64(fileBytes)/n.Disk))
		}
	}
	return read + time.Duration(devices)*deviceInit
}

// nodeOf is the node of a device ID (node/vdevice/stable).
func nodeOf(id string) string {
	node, _, _ := strings.Cut(id, "/")
	return node
}

// State is the simulated KV of one sequence: the tokens it has evaluated.
type State struct {
	tokens  []int
	account *memory.Account
	lease   *memory.Reservation
	leased  bool
	kvBytes uint64 // per token, sizes offload payloads
}

const offloadMagic = "vdevice-kv\x00"

// Offload hands the KV tier a payload as large as the real cache would be,
// so host and disk offload budgets behave as on hardware.
func (s *State) Offload(id string) ([]int, []byte, error) {
	if len(s.tokens) == 0 {
		return nil, nil, errors.New("no KV to offload")
	}
	header := offloadMagic + id + "\x00"
	data := make([]byte, max(uint64(len(header)), uint64(len(s.tokens))*s.kvBytes))
	copy(data, header)
	return slices.Clone(s.tokens), data, nil
}

// Restore accepts a payload this engine offloaded for the same id.
func (s *State) Restore(id string, tokens []int, data []byte, _ func()) error {
	header := offloadMagic + id + "\x00"
	if len(s.tokens) > 0 || len(data) < len(header) || string(data[:len(header)]) != header {
		return errors.New("sim: KV payload from another model or state")
	}
	s.tokens = slices.Clone(tokens)
	return nil
}

func (s *State) Match(ids []int) int { return cache.ReusablePrefix(s.tokens, ids) }
func (s *State) Retained() int       { return len(s.tokens) }

// Dispose returns the sequence's context to the device ledger.
func (s *State) Dispose() {
	s.lease.Release()
	s.lease, s.leased, s.tokens = nil, false, nil
}

// crash ends an isolated worker's process, or fails the call in process.
func (e *engine) crash() error {
	if e.cfg.Worker {
		exit := e.cfg.Exit
		if exit == nil {
			exit = os.Exit
		}
		fmt.Fprintf(os.Stderr, "sim: simulated worker crash (model %s)\n", e.cfg.Tag)
		exit(CrashExitCode)
	}
	return fmt.Errorf("%w: %w", contracts.ErrBackend, ErrCrashed)
}

// stall waits out a hang. In process the caller may give up; an isolated
// worker ignores cancellation, as a wedged native engine would.
func (e *engine) stall(ctx context.Context, d time.Duration) error {
	d = e.cfg.Sim.Scale(d)
	if e.cfg.Worker {
		time.Sleep(d)
	} else if err := sleep(ctx, d); err != nil {
		return err
	}
	return fmt.Errorf("%w: %w", contracts.ErrBackend, ErrHung)
}

func sleep(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// adjusted returns the segments with throttle and slow-link faults in
// effect applied.
func (e *engine) adjusted() []segment {
	segs := slices.Clone(e.segs)
	for i := range segs {
		if v, err := e.cfg.Sim.Speed(segs[i].id); err == nil && v != 1 {
			segs[i].bw *= v
			segs[i].flops *= v
		}
		if i < len(segs)-1 {
			f, extra := e.cfg.Sim.LinkSpeed(segs[i].linkA, segs[i].linkB)
			segs[i].linkBW *= f
			segs[i].linkLt += extra
		}
	}
	return segs
}

// run executes one sequence's part of a step: it reports the step to the
// simulator (which may fire an engine fault), then waits for the modelled
// time, alone or merged with concurrent sequences when batching.
func (e *engine) run(ctx context.Context, l lane) error {
	act := e.cfg.Sim.Engine(e.cfg.Tag, e.ids, vdevice.PhaseDecode)
	switch {
	case act.Crash:
		return e.crash()
	case act.Hang:
		return e.stall(ctx, act.Stall)
	case act.OOM != nil:
		return fmt.Errorf("%w: decode: %v", contracts.ErrBackend, act.OOM)
	}
	if e.cfg.Batch {
		return e.batch.join(ctx, l)
	}
	return e.wait(ctx, e.work.step(e.adjusted(), []lane{l}))
}

// wait sleeps until the simulated work queued on the pipeline finishes.
func (e *engine) wait(ctx context.Context, d time.Duration) error {
	w, err := e.cfg.Sim.Occupy(e.ids, d)
	if err != nil {
		return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	return sleep(ctx, w)
}

// gather is how long a batch step waits for concurrent sequences to join.
// Under testing/synctest every runnable sequence joins before it elapses,
// so batches are deterministic; the wait counts toward the step's time.
const gather = 50 * time.Microsecond

// batcher merges the lanes of concurrent sequences into shared steps. The
// first sequence to arrive leads the step: it waits for the others to join,
// runs the step and wakes them; no goroutine outlives the requests.
type batcher struct {
	e       *engine
	mu      sync.Mutex
	pending []*pending
	leading bool
}

type pending struct {
	ctx  context.Context
	l    lane
	done chan error
}

func (b *batcher) join(ctx context.Context, l lane) error {
	p := &pending{ctx: ctx, l: l, done: make(chan error, 1)}
	b.mu.Lock()
	b.pending = append(b.pending, p)
	lead := !b.leading
	b.leading = true
	b.mu.Unlock()
	if lead {
		// The leader finishes the step it started, so followers are never
		// left without one; it reports its own cancellation afterwards.
		b.step()
		if err := <-p.done; err != nil {
			return err
		}
		return ctx.Err()
	}
	select {
	case err := <-p.done:
		return err
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (b *batcher) step() {
	time.Sleep(gather)
	b.mu.Lock()
	batch := b.pending
	b.pending, b.leading = nil, false
	b.mu.Unlock()
	// A sequence whose caller gave up costs nothing (the leader still runs
	// the step for the others).
	lanes := make([]lane, 0, len(batch))
	for _, p := range batch {
		if p.ctx.Err() == nil {
			lanes = append(lanes, p.l)
		}
	}
	e := b.e
	var w time.Duration
	var err error
	if len(lanes) > 0 {
		w, err = e.cfg.Sim.Occupy(e.ids, e.work.step(e.adjusted(), lanes))
	}
	if err != nil {
		err = fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	} else {
		time.Sleep(w - min(w, gather))
	}
	for _, p := range batch {
		p.done <- err
	}
}

func (e *engine) decode(ctx context.Context, ids []int, limit int, state cache.State, opts generation.Sampling, yield func(sampling.Result) error) (int, error) {
	if len(ids) == 0 {
		return 0, fmt.Errorf("%w: sim: empty prompt", contracts.ErrBackend)
	}
	st, _ := state.(*State)
	if st == nil {
		// A stateless request still holds one context while it runs.
		st = &State{account: e.account}
		defer st.Dispose()
	}
	if !st.leased {
		if act := e.cfg.Sim.Engine(e.cfg.Tag, e.ids, vdevice.PhaseContext); act.OOM != nil {
			return 0, fmt.Errorf("%w: context: %v", contracts.ErrBackend, act.OOM)
		}
	}
	if !st.leased && st.account != nil {
		lease, err := st.account.Contexts(1)
		if err != nil {
			return 0, err
		}
		st.lease, st.leased = lease, true
	}
	reused := 0
	if len(st.tokens) > 0 {
		// The last prompt token is always evaluated to produce logits.
		reused = min(st.Match(ids), len(ids)-1)
	}
	st.tokens = append(st.tokens[:reused], ids[reused:]...)
	if err := e.run(ctx, lane{n: len(ids) - reused, past: reused}); err != nil {
		st.tokens = st.tokens[:reused]
		return 0, err
	}
	h := fnv.New64a()
	for _, id := range ids {
		fmt.Fprint(h, id, ",")
	}
	sum := h.Sum64()
	sc := e.cfg.Sim.Scenario()
	if n := sc.Output.Length(sc.Seed, sum); n >= 0 {
		limit = min(limit, n)
	}
	next := int(sum % uint64(len(e.filler)))
	for i := range limit {
		if err := e.run(ctx, lane{n: 1, past: len(ids) + i, decode: true}); err != nil {
			return 0, err
		}
		tok := e.filler[next%len(e.filler)]
		for skip := 0; slices.Contains(opts.StopIDs, tok) && skip < len(e.filler); skip++ {
			next++
			tok = e.filler[next%len(e.filler)]
		}
		next++
		st.tokens = append(st.tokens, tok)
		if err := yield(sampling.Result{ID: tok}); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				return reused, nil
			}
			return 0, err
		}
	}
	return reused, nil
}
