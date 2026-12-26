package vdevice

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sync"
	"time"
)

// ErrOutOfMemory matches every allocation failure caused by lack of memory,
// real or injected. Use errors.As with *OOMError for the details.
var ErrOutOfMemory = errors.New("vdevice: out of device memory")

// ErrDeviceLost reports an allocation on a device that is currently lost.
var ErrDeviceLost = errors.New("vdevice: device lost")

// ErrNodeGone reports a node that left the cluster (node-leave).
var ErrNodeGone = errors.New("vdevice: node left the cluster")

// ErrUnreachable reports work spanning nodes that a partition separates.
var ErrUnreachable = errors.New("vdevice: nodes partitioned")

// OOMError describes a failed allocation.
type OOMError struct {
	Device             string // device ID
	Requested, Charged uint64 // bytes asked for and bytes the allocator would use
	Free               uint64 // bytes free when it failed
	Injected           bool   // an oom fault, not real exhaustion
}

func (e *OOMError) Error() string {
	why := "insufficient memory"
	if e.Injected {
		why = "injected fault"
	}
	return fmt.Sprintf("%s on %s: need %d bytes, %d free (%s)", ErrOutOfMemory, e.Device, e.Charged, e.Free, why)
}

// Is makes errors.Is(err, ErrOutOfMemory) true.
func (e *OOMError) Is(target error) bool { return target == ErrOutOfMemory }

// Option configures a Sim.
type Option func(*Sim)

// WithClock replaces time.Now. Inside a testing/synctest bubble the default
// is already virtual and deterministic.
func WithClock(now func() time.Time) Option { return func(s *Sim) { s.now = now } }

// Sim is the simulated hardware of one scenario and the single authority for
// its device state. It is safe for concurrent use.
type Sim struct {
	mu      sync.Mutex
	sc      Scenario
	now     func() time.Time
	start   time.Time
	epoch   uint64
	nodes   []*nodeState
	timed   []timedFault
	counted []*countedFault
	stepped []Fault               // afterSteps faults not yet due
	armed   []*armedFault         // engine faults waiting for their point
	slow    map[[2]string][]Fault // slow-link faults in effect, by sorted endpoint pair
	parts   map[[2]string]int     // partitions in effect, by sorted node pair
	order   uint64
	allocs  int
	steps   int
	mSteps  map[string]int // steps per model
	seq     uint64
	trace   []Event
}

// armedFault is an engine fault whose trigger fired; it waits for an engine
// to reach its phase Left more times.
type armedFault struct {
	f    Fault
	left int
}

type nodeState struct {
	id       string
	gone     bool   // left the cluster (node-leave)
	gen      uint64 // bumped on leave, invalidating older scheduled joins
	spec     Node
	pressure uint64 // host bytes taken by host-pressure faults
	cpu      *devState
	devs     []*devState
}

type devState struct {
	node     *nodeState
	spec     Device
	id       string
	kind     string
	lost     bool
	away     bool   // lost because its node left; the node's join brings it back
	gen      uint64 // bumped on loss, invalidating older allocations and reverts
	used     uint64
	external uint64
	oom      int
	allocs   int
	until    time.Time     // queued work ends here
	busy     time.Duration // total simulated work, unscaled
	throttle []float64     // speed factors of throttle faults in effect
}

// speed is the product of the throttles in effect.
func (d *devState) speed() float64 {
	v := 1.0
	for _, f := range d.throttle {
		v *= f
	}
	return v
}

type timedFault struct {
	at    time.Duration
	order uint64
	f     Fault
	gen   uint64 // for reverts: the device generation they belong to
	undo  bool
}

type countedFault struct {
	f   Fault
	dev *devState // nil counts attempts on every device
}

// New validates the scenario and starts its clock.
func New(sc Scenario, opts ...Option) (*Sim, error) {
	if err := sc.Validate(); err != nil {
		return nil, err
	}
	s := &Sim{sc: sc, now: time.Now, slow: map[[2]string][]Fault{}, parts: map[[2]string]int{}, mSteps: map[string]int{}}
	for _, o := range opts {
		o(s)
	}
	s.start = s.now()
	for n, node := range sc.Nodes {
		ns := &nodeState{id: sc.NodeID(n), spec: node}
		ns.cpu = &devState{node: ns, id: DeviceID(ns.id, "cpu"), kind: KindCPU, spec: Device{Name: CPUName, Backend: "CPU", Kind: KindCPU, Memory: node.RAM, MemBandwidth: node.MemBandwidth, TFLOPS: node.TFLOPS, Efficiency: node.CPUEfficiency}}
		for _, d := range node.Devices {
			kind := d.Kind
			if kind == "" {
				kind = KindGPU
			}
			ns.devs = append(ns.devs, &devState{node: ns, spec: d, id: DeviceID(ns.id, d.StableID()), kind: kind})
		}
		s.nodes = append(s.nodes, ns)
	}
	for _, f := range sc.Faults {
		if f.At != nil {
			s.schedule(time.Duration(*f.At), f, 0, false)
			continue
		}
		if f.AfterSteps > 0 {
			s.stepped = append(s.stepped, f)
			continue
		}
		c := &countedFault{f: f}
		if f.Device != "" {
			c.dev = s.lookup(f.Device)
		}
		s.counted = append(s.counted, c)
	}
	return s, nil
}

// MustNew is New for scenarios known to be valid; it panics otherwise.
func MustNew(sc Scenario, opts ...Option) *Sim {
	s, err := New(sc, opts...)
	if err != nil {
		panic(err)
	}
	return s
}

// Scenario returns the scenario the Sim was built from.
func (s *Sim) Scenario() Scenario { return s.sc }

func (s *Sim) lookup(ref string) *devState {
	r, err := s.sc.resolve(ref)
	if err != nil {
		return nil
	}
	if r.dev < 0 {
		return s.nodes[r.node].cpu
	}
	return s.nodes[r.node].devs[r.dev]
}

func (s *Sim) elapsed() time.Duration { return s.now().Sub(s.start) }

func (s *Sim) schedule(at time.Duration, f Fault, gen uint64, undo bool) {
	s.order++
	t := timedFault{at: at, order: s.order, f: f, gen: gen, undo: undo}
	i, _ := slices.BinarySearchFunc(s.timed, t, func(a, b timedFault) int {
		if a.at != b.at {
			if a.at < b.at {
				return -1
			}
			return 1
		}
		return int(a.order) - int(b.order)
	})
	s.timed = slices.Insert(s.timed, i, t)
}

// advance applies every timed fault that is due. Callers hold mu.
func (s *Sim) advance() {
	now := s.elapsed()
	for len(s.timed) > 0 && s.timed[0].at <= now {
		t := s.timed[0]
		s.timed = s.timed[1:]
		switch {
		case t.undo:
			s.revert(t)
		case t.f.Kind == FaultNodeJoin && t.gen != 0:
			if n := s.node(t.f.Node); n.gen == t.gen {
				s.apply(t.f, t.at)
			}
		case t.gen != 0 && s.lookup(t.f.Device).gen != t.gen:
			// The return scheduled by a device-lost "for": the device came
			// back or was lost again since, so this outage already ended.
		default:
			s.apply(t.f, t.at)
		}
	}
}

// fireCounted applies count-triggered faults whose threshold was reached.
func (s *Sim) fireCounted() {
	at := s.elapsed()
	kept := s.counted[:0]
	var due []Fault
	for _, c := range s.counted {
		n := s.allocs
		if c.dev != nil {
			n = c.dev.allocs
		}
		if n >= c.f.AfterAllocs {
			due = append(due, c.f)
		} else {
			kept = append(kept, c)
		}
	}
	s.counted = kept
	for _, f := range due {
		s.apply(f, at)
	}
}

func (s *Sim) apply(f Fault, at time.Duration) {
	if engineFault(f) {
		n := max(f.Count, 1)
		s.armed = append(s.armed, &armedFault{f: f, left: n})
		s.record(Event{At: Duration(at), Kind: f.Kind, Device: s.devID(f.Device), Tag: f.Model, Detail: fmt.Sprintf("armed for %d %s", n, engineWhere(f))})
		return
	}
	if f.Kind == FaultSlowLink {
		k := s.linkKey(f.Device+f.Node, f.Peer)
		s.slow[k] = append(s.slow[k], f)
		s.record(Event{At: Duration(at), Kind: f.Kind, Device: k[0], Node: k[1], Detail: linkDetail(f)})
		if f.For > 0 {
			s.schedule(at+time.Duration(f.For), f, 0, true)
		}
		return
	}
	switch f.Kind {
	case FaultNodeLeave, FaultNodeJoin, FaultPartition:
		s.applyNode(f, at)
		return
	}
	if f.Kind == FaultHostPressure {
		n := s.nodes[0]
		if i, err := s.sc.nodeIndex(f.Node); err == nil {
			n = s.nodes[i]
		}
		n.pressure += uint64(f.Bytes)
		s.record(Event{At: Duration(at), Kind: f.Kind, Node: n.id, Bytes: uint64(f.Bytes), Free: u(s.hostFree(n))})
		if f.For > 0 {
			s.schedule(at+time.Duration(f.For), f, 0, true)
		}
		return
	}
	d := s.lookup(f.Device)
	switch f.Kind {
	case FaultDeviceLost:
		if d.lost {
			s.record(Event{At: Duration(at), Kind: f.Kind, Device: d.id, Detail: "already lost"})
			return
		}
		d.lost, d.used, d.external, d.oom = true, 0, 0, 0
		d.gen++
		s.epoch++
		s.record(Event{At: Duration(at), Kind: f.Kind, Device: d.id})
		if f.For > 0 {
			s.schedule(at+time.Duration(f.For), Fault{Kind: FaultDeviceReturn, Device: d.id}, d.gen, false)
		}
	case FaultDeviceReturn:
		if !d.lost {
			s.record(Event{At: Duration(at), Kind: f.Kind, Device: d.id, Detail: "not lost"})
			return
		}
		if d.node.gone {
			d.away = true // comes back with its node
			s.record(Event{At: Duration(at), Kind: f.Kind, Device: d.id, Detail: "node gone; returns with it"})
			return
		}
		d.lost = false
		s.epoch++
		s.record(Event{At: Duration(at), Kind: f.Kind, Device: d.id, Free: u(s.free(d))})
	case FaultOOM:
		d.oom += max(f.Count, 1)
		s.record(Event{At: Duration(at), Kind: f.Kind, Device: d.id, Detail: fmt.Sprintf("next %d allocations fail", max(f.Count, 1))})
	case FaultThrottle:
		d.throttle = append(d.throttle, f.Factor)
		s.record(Event{At: Duration(at), Kind: f.Kind, Device: d.id, Detail: fmt.Sprintf("speed %g", d.speed())})
		if f.For > 0 {
			s.schedule(at+time.Duration(f.For), f, 0, true)
		}
	case FaultExternalAlloc:
		if d.lost {
			s.record(Event{At: Duration(at), Kind: f.Kind, Device: d.id, Detail: "device lost"})
			return
		}
		d.external += uint64(f.Bytes)
		s.record(Event{At: Duration(at), Kind: f.Kind, Device: d.id, Bytes: uint64(f.Bytes), Free: u(s.free(d))})
		if f.For > 0 {
			s.schedule(at+time.Duration(f.For), f, d.gen, true)
		}
	}
}

func (s *Sim) revert(t timedFault) {
	f := t.f
	switch f.Kind {
	case FaultHostPressure:
		n := s.nodes[0]
		if i, err := s.sc.nodeIndex(f.Node); err == nil {
			n = s.nodes[i]
		}
		n.pressure -= min(n.pressure, uint64(f.Bytes))
		s.record(Event{At: Duration(t.at), Kind: f.Kind + "-end", Node: n.id, Bytes: uint64(f.Bytes), Free: u(s.hostFree(n))})
		return
	case FaultPartition:
		k := nodePair(f.Node, f.Peer)
		if s.parts[k]--; s.parts[k] <= 0 {
			delete(s.parts, k)
		}
		s.epoch++
		s.record(Event{At: Duration(t.at), Kind: f.Kind + "-end", Node: k[0], Detail: "peer " + k[1]})
		return
	case FaultSlowLink:
		k := s.linkKey(f.Device+f.Node, f.Peer)
		if i := slices.IndexFunc(s.slow[k], func(g Fault) bool { return g.Factor == f.Factor && g.Latency == f.Latency }); i >= 0 {
			s.slow[k] = slices.Delete(s.slow[k], i, i+1)
		}
		if len(s.slow[k]) == 0 {
			delete(s.slow, k)
		}
		s.record(Event{At: Duration(t.at), Kind: f.Kind + "-end", Device: k[0], Node: k[1]})
		return
	case FaultThrottle:
		d := s.lookup(f.Device)
		if i := slices.Index(d.throttle, f.Factor); i >= 0 {
			d.throttle = slices.Delete(d.throttle, i, i+1)
		}
		s.record(Event{At: Duration(t.at), Kind: f.Kind + "-end", Device: d.id, Detail: fmt.Sprintf("speed %g", d.speed())})
		return
	}
	d := s.lookup(f.Device)
	if d.gen != t.gen { // the device was lost meanwhile, taking the allocation with it
		return
	}
	d.external -= min(d.external, uint64(f.Bytes))
	s.record(Event{At: Duration(t.at), Kind: f.Kind + "-end", Device: d.id, Bytes: uint64(f.Bytes), Free: u(s.free(d))})
}

// Inject applies a fault now, ignoring its trigger. For still schedules the
// revert relative to now.
func (s *Sim) Inject(f Fault) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.sc.checkFault(f); err != nil {
		return fmt.Errorf("vdevice: %w", err)
	}
	s.advance()
	s.apply(f, s.elapsed())
	return nil
}

func sub(a, b uint64) uint64 {
	if b >= a {
		return 0
	}
	return a - b
}

// hostFree is node RAM not reserved, not used by CPU or shared-memory
// devices and not taken by host pressure.
func (s *Sim) hostFree(n *nodeState) uint64 {
	if n.gone {
		return 0
	}
	used := n.cpu.used + n.pressure
	for _, d := range n.devs {
		if d.kind == KindUnified || d.kind == KindIGPU {
			used += d.used + d.external
		}
	}
	return sub(uint64(n.spec.RAM-n.spec.RAMReserved), used)
}

func (s *Sim) free(d *devState) uint64 {
	if d.lost {
		return 0
	}
	if d.kind == KindCPU {
		return s.hostFree(d.node)
	}
	free := sub(uint64(d.spec.Memory-d.spec.Reserved), d.used+d.external)
	if d.kind == KindUnified || d.kind == KindIGPU {
		free = min(free, s.hostFree(d.node))
	}
	return free
}

// Allocation is memory held on one simulated device.
type Allocation struct {
	sim      *Sim
	dev      *devState
	gen      uint64
	bytes    uint64
	tag      string
	released bool
}

// Bytes is the amount charged, after the device allocator.
func (a *Allocation) Bytes() uint64 { return a.bytes }

// Device is the device ID.
func (a *Allocation) Device() string { return a.dev.id }

// Release returns the memory. It is idempotent, and a no-op once the device
// has been lost since the allocation.
func (a *Allocation) Release() {
	s := a.sim
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	if a.released {
		return
	}
	a.released = true
	if a.dev.gen != a.gen {
		s.record(Event{At: Duration(s.elapsed()), Kind: "free", Device: a.dev.id, Tag: a.tag, Bytes: a.bytes, Detail: "device lost since allocation"})
		return
	}
	a.dev.used -= min(a.dev.used, a.bytes)
	s.record(Event{At: Duration(s.elapsed()), Kind: "free", Device: a.dev.id, Tag: a.tag, Bytes: a.bytes, Free: u(s.free(a.dev))})
}

// Alloc charges request bytes, scaled by the device allocator, to the device
// named by ref (a full ID, node/name, or a unique name or stable ID). The
// tag labels the allocation in the trace. It fails with *OOMError or
// ErrDeviceLost.
func (s *Sim) Alloc(ref string, request uint64, tag string) (*Allocation, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	r, err := s.sc.resolve(ref)
	if err != nil {
		return nil, err
	}
	d := s.nodes[r.node].cpu
	if r.dev >= 0 {
		d = s.nodes[r.node].devs[r.dev]
	}
	s.allocs++
	d.allocs++
	defer s.fireCounted()
	at := Duration(s.elapsed())
	if d.lost {
		s.record(Event{At: at, Kind: "alloc-failed", Device: d.id, Tag: tag, Bytes: request, Detail: "device lost"})
		return nil, fmt.Errorf("%w: %s", ErrDeviceLost, d.id)
	}
	factor := d.spec.Allocator.Factor
	if factor == 0 {
		factor = 1
	}
	charged := float64(request)*factor + float64(d.spec.Allocator.Overhead)
	if charged >= math.MaxUint64 {
		charged = math.MaxUint64
	}
	need := uint64(math.Ceil(charged))
	free := s.free(d)
	var oom *OOMError
	switch {
	case d.oom > 0:
		d.oom--
		oom = &OOMError{Device: d.id, Requested: request, Charged: need, Free: free, Injected: true}
	case need > free:
		oom = &OOMError{Device: d.id, Requested: request, Charged: need, Free: free}
	}
	if oom != nil {
		detail := "oom: insufficient memory"
		if oom.Injected {
			detail = "oom: injected"
		}
		s.record(Event{At: at, Kind: "alloc-failed", Device: d.id, Tag: tag, Bytes: need, Free: u(free), Detail: detail})
		return nil, oom
	}
	d.used += need
	s.record(Event{At: at, Kind: "alloc", Device: d.id, Tag: tag, Bytes: need, Free: u(s.free(d))})
	return &Allocation{sim: s, dev: d, gen: d.gen, bytes: need, tag: tag}, nil
}

// Epoch increases whenever the set of live devices changes.
func (s *Sim) Epoch() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	return s.epoch
}

// Topology is a snapshot in the shape of multi-gpu §3.7: live devices only,
// CPU devices included, links whose ends are all live.
type Topology struct {
	Scenario string        `json:"scenario,omitempty"`
	Epoch    uint64        `json:"epoch"`
	Nodes    []NodeState   `json:"nodes"`
	Devices  []DeviceState `json:"devices"`
	Links    []LinkState   `json:"links,omitempty"`
}

// NodeState is one machine in a snapshot.
type NodeState struct {
	ID           string `json:"id"`
	OS           string `json:"os,omitempty"`
	Arch         string `json:"arch,omitempty"`
	TotalRAM     uint64 `json:"total_ram"`
	AvailableRAM uint64 `json:"available_ram"`
	// Disk is the weight read throughput in bytes/s, default applied.
	Disk float64 `json:"disk"`
}

// DeviceState is one live device in a snapshot. TotalBytes is the device
// capacity; FreeBytes excludes reserved, used and external memory.
type DeviceState struct {
	ID            string  `json:"id"` // node/vdevice/stable-id
	Node          string  `json:"node"`
	Provider      string  `json:"provider"`
	Name          string  `json:"name"` // engine name, e.g. CUDA0
	Backend       string  `json:"backend"`
	Kind          string  `json:"kind"`
	PhysicalID    string  `json:"physical_id,omitempty"`
	Description   string  `json:"description,omitempty"`
	TotalBytes    uint64  `json:"total_bytes"`
	FreeBytes     uint64  `json:"free_bytes"`
	UsedBytes     uint64  `json:"used_bytes"`
	ExternalBytes uint64  `json:"external_bytes,omitempty"`
	MemBandwidth  float64 `json:"mem_bandwidth,omitempty"` // bytes/s, peak
	TFLOPS        float64 `json:"tflops,omitempty"`        // dense FP16, peak
	// MemEfficiency and ComputeEfficiency are the achieved fractions of
	// the peaks, defaults applied.
	MemEfficiency     float64 `json:"mem_efficiency"`
	ComputeEfficiency float64 `json:"compute_efficiency"`
	// Busy is the total simulated work queued on the device (unscaled).
	Busy time.Duration `json:"busy_ns,omitempty"`
	// Speed is the fraction of the modelled speed the device runs at (below
	// 1 while throttled).
	Speed float64 `json:"speed"`
}

// LinkState is a link between live endpoints, which are node or device IDs.
// Bandwidth and Latency include slow-link faults in effect.
type LinkState struct {
	A         string        `json:"a"`
	B         string        `json:"b"`
	Kind      string        `json:"kind"`
	Bandwidth float64       `json:"bandwidth,omitempty"` // bytes/s
	Latency   time.Duration `json:"latency,omitempty"`
	Source    string        `json:"source"` // always "simulated"
}

func (s *Sim) state(d *devState) DeviceState {
	return DeviceState{
		ID: d.id, Node: d.node.id, Provider: Provider, Name: d.spec.Name, Backend: d.spec.Backend, Kind: d.kind,
		PhysicalID: d.spec.Stable, Description: d.spec.Description,
		TotalBytes: uint64(d.spec.Memory), FreeBytes: s.free(d), UsedBytes: d.used, ExternalBytes: d.external,
		MemBandwidth: float64(d.spec.MemBandwidth), TFLOPS: d.spec.TFLOPS,
		MemEfficiency: cmp.Or(d.spec.Efficiency.Memory, 0.7), ComputeEfficiency: cmp.Or(d.spec.Efficiency.Compute, 0.5),
		Busy: d.busy, Speed: d.speed(),
	}
}

// Scale applies the scenario's TimeScale to a simulated duration.
func (s *Sim) Scale(d time.Duration) time.Duration {
	if s.sc.TimeScale == 0 {
		return d
	}
	return time.Duration(float64(d) * s.sc.TimeScale)
}

// Occupy queues d of simulated work that needs all the given devices at
// once, after work already queued on any of them, and returns how long the
// caller should wait from now (scaled by TimeScale). Work from different
// callers on a shared device therefore serializes, as on real hardware. It
// fails with ErrDeviceLost when one of the devices is lost.
func (s *Sim) Occupy(refs []string, d time.Duration) (time.Duration, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	now := s.now()
	start := now
	devs := make([]*devState, 0, len(refs))
	for _, ref := range refs {
		if _, err := s.sc.resolve(ref); err != nil {
			return 0, err
		}
		dev := s.lookup(ref)
		if dev.lost {
			return 0, fmt.Errorf("%w: %s", ErrDeviceLost, dev.id)
		}
		for _, other := range devs {
			if s.partitioned(other.node, dev.node) {
				return 0, fmt.Errorf("%w: %s and %s", ErrUnreachable, other.node.id, dev.node.id)
			}
		}
		if dev.until.After(start) {
			start = dev.until
		}
		devs = append(devs, dev)
	}
	end := start.Add(s.Scale(d))
	for _, dev := range devs {
		dev.until = end
		dev.busy += d
	}
	return end.Sub(now), nil
}

// Topology returns the current snapshot.
func (s *Sim) Topology() Topology {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	t := Topology{Scenario: s.sc.Name, Epoch: s.epoch}
	for _, n := range s.nodes {
		if n.gone {
			continue
		}
		t.Nodes = append(t.Nodes, NodeState{ID: n.id, OS: n.spec.OS, Arch: n.spec.Arch, TotalRAM: uint64(n.spec.RAM), AvailableRAM: s.hostFree(n), Disk: cmp.Or(float64(n.spec.Disk), 2e9)})
		t.Devices = append(t.Devices, s.state(n.cpu))
		for _, d := range n.devs {
			if !d.lost {
				t.Devices = append(t.Devices, s.state(d))
			}
		}
	}
	end := func(ref string) (string, *nodeState, bool) {
		for _, n := range s.nodes {
			if n.id == ref {
				return ref, n, !n.gone
			}
		}
		d := s.lookup(ref)
		return d.id, d.node, !d.lost
	}
	for _, l := range s.sc.Links {
		a, na, okA := end(l.A)
		b, nb, okB := end(l.B)
		if okA && okB && !s.partitioned(na, nb) {
			factor, extra := s.linkSpeed(s.linkKey(l.A, l.B))
			t.Links = append(t.Links, LinkState{A: a, B: b, Kind: l.Kind, Bandwidth: float64(l.Bandwidth) * factor, Latency: time.Duration(l.Latency) + extra, Source: "simulated"})
		}
	}
	return t
}

// Device returns the state of one device, lost or not; lost devices report
// zero free bytes.
func (s *Sim) Device(ref string) (DeviceState, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	if _, err := s.sc.resolve(ref); err != nil {
		return DeviceState{}, false, err
	}
	d := s.lookup(ref)
	return s.state(d), d.lost, nil
}

// Host reports total and available host memory of a node ("" is the first).
func (s *Sim) Host(node string) (total, available uint64, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	i, err := s.sc.nodeIndex(node)
	if err != nil {
		return 0, 0, err
	}
	n := s.nodes[i]
	if n.gone {
		return uint64(n.spec.RAM), 0, fmt.Errorf("%w: %s", ErrNodeGone, n.id)
	}
	return uint64(n.spec.RAM), s.hostFree(n), nil
}

// Event is one entry of the trace. At is the simulated time since New; for
// timed faults it is the scheduled time even when applied later.
type Event struct {
	Seq    uint64   `json:"seq"`
	At     Duration `json:"at"`
	Kind   string   `json:"kind"` // alloc, alloc-failed, free, or a fault kind ("-end" for a revert)
	Epoch  uint64   `json:"epoch"`
	Device string   `json:"device,omitempty"`
	Node   string   `json:"node,omitempty"`
	Tag    string   `json:"tag,omitempty"`
	Bytes  uint64   `json:"bytes,omitempty"`
	Free   *uint64  `json:"free,omitempty"` // free bytes on Device (or Node's host) afterwards; nil when not applicable
	Detail string   `json:"detail,omitempty"`
}

func u(v uint64) *uint64 { return &v }

func (s *Sim) record(e Event) {
	s.seq++
	e.Seq, e.Epoch = s.seq, s.epoch
	s.trace = append(s.trace, e)
}

// Trace returns a copy of the events so far, after applying due faults.
func (s *Sim) Trace() []Event {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	return slices.Clone(s.trace)
}

// WriteTrace writes the trace as JSON lines, suitable for golden files.
func (s *Sim) WriteTrace(w io.Writer) error {
	enc := json.NewEncoder(w)
	for _, e := range s.Trace() {
		if err := enc.Encode(e); err != nil {
			return err
		}
	}
	return nil
}

// devID is the full ID of a device reference, or "" for none.
func (s *Sim) devID(ref string) string {
	if ref == "" {
		return ""
	}
	if d := s.lookup(ref); d != nil {
		return d.id
	}
	return ""
}

func engineWhere(f Fault) string {
	switch {
	case f.Kind == FaultSlowLoad || f.Kind == FaultHangLoad || f.Phase == PhaseLoad:
		return "loads"
	case f.Phase == PhaseContext:
		return "context claims"
	}
	return "steps"
}

func (s *Sim) linkKey(a, b string) [2]string {
	a, _ = s.sc.endpoint(a)
	b, _ = s.sc.endpoint(b)
	if b < a {
		a, b = b, a
	}
	return [2]string{a, b}
}

func linkDetail(f Fault) string {
	return fmt.Sprintf("bandwidth x%g, latency +%s", cmp.Or(f.Factor, 1), time.Duration(f.Latency))
}

// linkSpeed is the bandwidth factor and added latency of the slow-link
// faults on a canonical pair. Callers hold mu.
func (s *Sim) linkSpeed(k [2]string) (float64, time.Duration) {
	factor, extra := 1.0, time.Duration(0)
	for _, f := range s.slow[k] {
		factor *= cmp.Or(f.Factor, 1)
		extra += time.Duration(f.Latency)
	}
	return factor, extra
}

// Speed reports the fraction of its modelled speed a device runs at: 1
// normally, lower while throttled.
func (s *Sim) Speed(ref string) (float64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	if _, err := s.sc.resolve(ref); err != nil {
		return 0, err
	}
	return s.lookup(ref).speed(), nil
}

// LinkSpeed reports the fraction of its bandwidth the link between two
// endpoints (device references or node IDs) keeps and the latency added to
// it, from slow-link faults in effect. Unknown endpoints report (1, 0).
func (s *Sim) LinkSpeed(a, b string) (float64, time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	return s.linkSpeed(s.linkKey(a, b))
}

// EngineAction is what a simulated engine must do at a point it reported to
// Engine. The zero value means "carry on".
type EngineAction struct {
	// Slowdown multiplies the load time (slow-load); 0 means 1.
	Slowdown float64
	// Hang stalls the engine for Stall and then fails (hang-load,
	// worker-hang). Crash ends the engine's process when it runs in an
	// isolated worker and fails the call otherwise (worker-crash).
	Hang  bool
	Stall time.Duration
	Crash bool
	// OOM fails the call with an out-of-memory error (oom in the context or
	// decode phase).
	OOM *OOMError
}

// defaultStall is how long hang faults stall without a "for".
const defaultStall = 24 * time.Hour

// Engine reports that an engine running model on the given devices (IDs or
// references) reached phase (PhaseLoad, PhaseContext or PhaseDecode), and
// returns the armed engine faults that fire there, consuming them. Each
// decode-phase call is one step for afterSteps triggers.
func (s *Sim) Engine(model string, devices []string, phase string) EngineAction {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.advance()
	at := s.elapsed()
	ids := make([]string, 0, len(devices))
	for _, ref := range devices {
		ids = append(ids, s.devID(ref))
	}
	var act EngineAction
	kept := s.armed[:0]
	for _, a := range s.armed {
		f := a.f
		fires := (f.Model == "" || f.Model == model) && faultPhase(f) == phase
		if fires && f.Kind == FaultOOM {
			fires = slices.Contains(ids, s.devID(f.Device))
		}
		if fires {
			switch f.Kind {
			case FaultSlowLoad:
				act.Slowdown = cmp.Or(act.Slowdown, 1) * f.Factor
			case FaultHangLoad, FaultWorkerHang:
				act.Hang, act.Stall = true, cmp.Or(time.Duration(f.For), defaultStall)
			case FaultWorkerCrash:
				act.Crash = true
			case FaultOOM:
				d := s.lookup(f.Device)
				act.OOM = &OOMError{Device: d.id, Free: s.free(d), Injected: true}
			}
			s.record(Event{At: Duration(at), Kind: f.Kind + "-fired", Device: s.devID(f.Device), Tag: model, Detail: phase})
			a.left--
		}
		if a.left > 0 {
			kept = append(kept, a)
		}
	}
	s.armed = kept
	// Step triggers count this step; what they arm fires from the next one.
	if phase == PhaseDecode {
		s.steps++
		s.mSteps[model]++
		kept := s.stepped[:0]
		var due []Fault
		for _, f := range s.stepped {
			n := s.steps
			if f.Model != "" {
				n = s.mSteps[f.Model]
			}
			if n >= f.AfterSteps {
				due = append(due, f)
			} else {
				kept = append(kept, f)
			}
		}
		s.stepped = kept
		for _, f := range due {
			s.apply(f, at)
		}
	}
	return act
}

// faultPhase is the engine phase an engine fault fires in.
func faultPhase(f Fault) string {
	switch f.Kind {
	case FaultSlowLoad, FaultHangLoad:
		return PhaseLoad
	case FaultWorkerCrash, FaultWorkerHang:
		return cmp.Or(f.Phase, PhaseDecode)
	}
	return f.Phase
}

func nodePair(a, b string) [2]string {
	if b < a {
		a, b = b, a
	}
	return [2]string{a, b}
}

// node finds a node by ID ("" is the first).
func (s *Sim) node(id string) *nodeState {
	i, err := s.sc.nodeIndex(id)
	if err != nil {
		return s.nodes[0]
	}
	return s.nodes[i]
}

// partitioned reports that a partition separates two distinct nodes.
func (s *Sim) partitioned(a, b *nodeState) bool {
	return a != nil && b != nil && a != b && s.parts[nodePair(a.id, b.id)] > 0
}

// applyNode applies node-leave, node-join and partition.
func (s *Sim) applyNode(f Fault, at time.Duration) {
	n := s.node(f.Node)
	all := append([]*devState{n.cpu}, n.devs...)
	switch f.Kind {
	case FaultNodeLeave:
		if n.gone {
			s.record(Event{At: Duration(at), Kind: f.Kind, Node: n.id, Detail: "already gone"})
			return
		}
		n.gone, n.pressure = true, 0
		n.gen++
		for _, d := range all {
			// A device already lost keeps its own fate (and a pending return,
			// which then waits for the node, see FaultDeviceReturn).
			if d.lost {
				continue
			}
			d.lost, d.away, d.used, d.external, d.oom = true, true, 0, 0, 0
			d.gen++
		}
		s.epoch++
		s.record(Event{At: Duration(at), Kind: f.Kind, Node: n.id})
		if f.For > 0 {
			s.schedule(at+time.Duration(f.For), Fault{Kind: FaultNodeJoin, Node: n.id}, n.gen, false)
		}
	case FaultNodeJoin:
		if !n.gone {
			s.record(Event{At: Duration(at), Kind: f.Kind, Node: n.id, Detail: "not gone"})
			return
		}
		n.gone = false
		for _, d := range all {
			if d.away {
				d.lost, d.away = false, false
			}
		}
		s.epoch++
		s.record(Event{At: Duration(at), Kind: f.Kind, Node: n.id, Free: u(s.hostFree(n))})
	case FaultPartition:
		k := nodePair(f.Node, f.Peer)
		s.parts[k]++
		s.epoch++
		s.record(Event{At: Duration(at), Kind: f.Kind, Node: k[0], Detail: "peer " + k[1]})
		if f.For > 0 {
			s.schedule(at+time.Duration(f.For), f, 0, true)
		}
	}
}
