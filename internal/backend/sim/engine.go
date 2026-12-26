// Package sim is the simulated inference engine of vdevice V1: a
// backend.Engine that runs the real template, tokenizer, admission, caches
// and VRAM ledger, but replaces the model graph with modelled time on
// simulated devices. Prefill and decode durations follow a roofline over the
// placement's devices (.design/vdevice.md §6.3) and serialize with other work
// queued on the same simulated device; prefix and session hits shorten
// prefill because the simulated KV state remembers its tokens. Output tokens
// are deterministic filler text. Experimental, like the vdevice package.
package sim

import (
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"slices"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/vdevice"
	"github.com/townsendmerino/goinfer/decoder"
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
	// Shares are the bytes each device holds (weights, KV and workspace,
	// as the placement estimated them); the device allocator turns them into
	// simulated usage. HostBytes are held in host RAM by CPU layers.
	Shares    []uint64
	HostBytes uint64
	FileBytes uint64
	KVType    model.KVType
	Context   int
	// VRAM, when valid, is charged WeightMiB per device on load and one
	// context per active sequence, like the llama backend.
	VRAM      *memory.VRAMBudget
	WeightMiB []uint64
	// Tag labels the allocations in the simulator trace (the model ID).
	Tag string
}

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
}

// Load places the model on the simulated devices: it waits the modelled load
// time, charges the VRAM ledger and the simulated allocators, and returns an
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
	if len(cfg.Shares) != len(cfg.Devices) || cfg.VRAM != nil && len(cfg.WeightMiB) != len(cfg.Devices) {
		return nil, errors.New("sim: shares do not match devices")
	}
	e := &engine{cfg: cfg, work: newWorkload(spec, cfg.FileBytes, cfg.KVType)}
	topo := cfg.Sim.Topology()
	node := cfg.Node
	if node == "" {
		node = topo.Nodes[0].ID
	}
	var nodeState *vdevice.NodeState
	for i := range topo.Nodes {
		if topo.Nodes[i].ID == node {
			nodeState = &topo.Nodes[i]
		}
	}
	if nodeState == nil {
		return nil, fmt.Errorf("sim: unknown node %q", node)
	}
	byName := map[string]vdevice.DeviceState{}
	var cpu vdevice.DeviceState
	for _, d := range topo.Devices {
		if d.Node != node {
			continue
		}
		if d.Kind == vdevice.KindCPU {
			cpu = d
		} else {
			byName[d.Name] = d
		}
	}
	devices := make([]vdevice.DeviceState, len(cfg.Devices))
	for i, name := range cfg.Devices {
		d, ok := byName[name]
		if !ok {
			return nil, fmt.Errorf("%w: sim: device %s on node %s is unknown or lost", contracts.ErrBackend, name, node)
		}
		devices[i] = d
	}
	if cpu.ID == "" {
		return nil, fmt.Errorf("sim: node %s has no CPU device", node)
	}
	e.segs, e.ids = segments(devices, cfg.Ratios, cfg.Layers, cfg.OffloadLayers, cpu, topo.Links)

	var held []*vdevice.Allocation
	var lease *memory.Reservation
	fail := func(err error) (*backend.Engine, error) {
		for _, a := range held {
			a.Release()
		}
		lease.Release()
		return nil, err
	}
	mem := make([]backend.DeviceMemory, len(devices))
	for i, d := range devices {
		mem[i] = backend.DeviceMemory{Name: d.Name, FreeBefore: d.FreeBytes, TotalBytes: d.TotalBytes}
	}
	if memory.Valid(cfg.VRAM) && len(devices) > 0 {
		charges := make([]memory.DeviceCharge, len(devices))
		for i, d := range devices {
			id := d.ID
			charges[i] = memory.DeviceCharge{Name: d.Name, WeightMiB: cfg.WeightMiB[i], FreeBytes: func() uint64 {
				s, _, _ := cfg.Sim.Device(id)
				return s.FreeBytes
			}}
		}
		var err error
		if lease, err = memory.ReserveDevices(cfg.VRAM, charges); err != nil {
			return nil, err
		}
		e.account = lease.Account()
	}
	for i, d := range devices {
		a, err := cfg.Sim.Alloc(d.ID, cfg.Shares[i], cfg.Tag)
		if err != nil {
			return fail(fmt.Errorf("%w: %v", contracts.ErrBackend, err))
		}
		held = append(held, a)
		after, _, _ := cfg.Sim.Device(d.ID)
		mem[i].FreeAfter = after.FreeBytes
	}
	if cfg.HostBytes > 0 {
		a, err := cfg.Sim.Alloc(cpu.ID, cfg.HostBytes, cfg.Tag)
		if err != nil {
			return fail(fmt.Errorf("%w: %v", contracts.ErrBackend, err))
		}
		held = append(held, a)
	}

	// Loading reads the weights from disk and initializes every device.
	// Memory is claimed first, so a load that cannot fit fails at once.
	time.Sleep(cfg.Sim.Scale(seconds(float64(cfg.FileBytes)/nodeState.Disk) + time.Duration(len(devices))*deviceInit))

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
		Chat:     chat,
		Backend:  Backend,
		Device:   strings.Join(cfg.Devices, ","),
		Resident: len(devices) > 0,
		Account:  e.account,
		Memory:   mem,
		NewState: func() cache.State { return &State{account: e.account, kvBytes: uint64(e.work.kv)} },
		Close: func() error {
			if !closed {
				closed = true
				for _, a := range held {
					a.Release()
				}
				lease.Release()
			}
			return nil
		},
	}, nil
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
		segs[i].linkBW, segs[i].linkLt = defaultLinkBW, defaultLinkLatency
		for _, l := range links {
			if (l.A == segs[i].id && l.B == segs[i+1].id) || (l.B == segs[i].id && l.A == segs[i+1].id) {
				if l.Bandwidth > 0 {
					segs[i].linkBW = l.Bandwidth
				}
				segs[i].linkLt = l.Latency
			}
		}
	}
	return segs, ids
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

// Dispose returns the sequence's context to the VRAM ledger.
func (s *State) Dispose() {
	s.lease.Release()
	s.lease, s.leased, s.tokens = nil, false, nil
}

// wait sleeps until the simulated work queued on the pipeline finishes.
func (e *engine) wait(ctx context.Context, d time.Duration) error {
	w, err := e.cfg.Sim.Occupy(e.ids, d)
	if err != nil {
		return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	t := time.NewTimer(w)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

func (e *engine) decode(ctx context.Context, ids []int, limit int, state cache.State, sampling generation.Sampling, yield func(decoder.SampleInfo) error) (int, error) {
	if len(ids) == 0 {
		return 0, fmt.Errorf("%w: sim: empty prompt", contracts.ErrBackend)
	}
	st, _ := state.(*State)
	if st == nil {
		// A stateless request still holds one context while it runs.
		st = &State{account: e.account}
		defer st.Dispose()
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
	if err := e.wait(ctx, e.work.prefill(e.segs, len(ids)-reused, reused)); err != nil {
		st.tokens = st.tokens[:reused]
		return 0, err
	}
	h := fnv.New64a()
	for _, id := range ids {
		fmt.Fprint(h, id, ",")
	}
	next := int(h.Sum64() % uint64(len(e.filler)))
	for i := range limit {
		if err := e.wait(ctx, e.work.decode(e.segs, len(ids)+i)); err != nil {
			return 0, err
		}
		tok := e.filler[next%len(e.filler)]
		for skip := 0; slices.Contains(sampling.StopIDs, tok) && skip < len(e.filler); skip++ {
			next++
			tok = e.filler[next%len(e.filler)]
		}
		next++
		st.tokens = append(st.tokens, tok)
		if err := yield(decoder.SampleInfo{ID: tok}); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				return reused, nil
			}
			return 0, err
		}
	}
	return reused, nil
}
