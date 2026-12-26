package vdevice

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"

	"go.yaml.in/yaml/v3"
)

// Provider is the device provider name of simulated devices (multi-gpu §3.1).
const Provider = "vdevice"

// Device kinds. A simulated device reports the kind of the hardware it
// stands in for; Provider, not Kind, marks it as simulated.
const (
	KindGPU     = "gpu"     // discrete GPU with its own memory
	KindIGPU    = "igpu"    // integrated GPU sharing host memory
	KindUnified = "unified" // unified memory (Apple Silicon); allocations also use host RAM
	KindCPU     = "cpu"     // host CPU; every node has an implicit one
	KindAccel   = "accel"   // other accelerator
)

// Fault kinds (.design/vdevice.md §7). Device and host faults act on the
// Sim's own state; engine faults (slow-load, hang-load, worker-crash,
// worker-hang and oom in the context or decode phase) are armed by their
// trigger and fire when a simulated engine reaches the matching point (see
// Sim.Engine).
const (
	FaultDeviceLost    = "device-lost"    // device disappears; its allocations are gone; epoch++
	FaultDeviceReturn  = "device-return"  // a lost device comes back empty; epoch++
	FaultOOM           = "oom"            // the next Count allocations (Phase load) or engine steps on Device fail
	FaultExternalAlloc = "external-alloc" // another process takes Bytes on Device
	FaultHostPressure  = "host-pressure"  // another process takes Bytes of host RAM on Node
	FaultThrottle      = "throttle"       // Device runs at Factor of its speed
	FaultSlowLink      = "slow-link"      // the link Device|Node-Peer keeps Factor of its bandwidth and gains Latency
	FaultSlowLoad      = "slow-load"      // the next Count loads of Model take Factor times longer
	FaultHangLoad      = "hang-load"      // the next Count loads of Model stall for For (default a day), then fail
	FaultWorkerCrash   = "worker-crash"   // the engine running Model dies at its next load or step
	FaultWorkerHang    = "worker-hang"    // the engine running Model stops responding at its next load or step
	FaultNodeLeave     = "node-leave"     // Node leaves the cluster with all its devices; epoch++
	FaultNodeJoin      = "node-join"      // a node that left comes back empty; epoch++
	FaultPartition     = "partition"      // Node and Peer (node IDs) cannot reach each other; epoch++
)

// Phases of oom, worker-crash and worker-hang faults.
const (
	PhaseLoad    = "load"    // while loading (oom: an allocation fails)
	PhaseContext = "context" // when a sequence claims its KV context
	PhaseDecode  = "decode"  // at an engine step (prefill or one token)
)

var faultKinds = []string{FaultDeviceLost, FaultDeviceReturn, FaultOOM, FaultExternalAlloc, FaultHostPressure,
	FaultThrottle, FaultSlowLink, FaultSlowLoad, FaultHangLoad, FaultWorkerCrash, FaultWorkerHang,
	FaultNodeLeave, FaultNodeJoin, FaultPartition}

// engineFault reports whether a fault is armed for an engine rather than
// applied to the Sim's own state.
func engineFault(f Fault) bool {
	switch f.Kind {
	case FaultSlowLoad, FaultHangLoad, FaultWorkerCrash, FaultWorkerHang:
		return true
	case FaultOOM:
		return f.Phase == PhaseContext || f.Phase == PhaseDecode
	}
	return false
}

// Scenario is a simulated cluster: nodes with devices, links between them and
// a fault script. The zero values of optional fields are documented per field.
type Scenario struct {
	// Name identifies the scenario in traces and status output.
	Name string `json:"name,omitempty" yaml:"name,omitempty"`
	// Extends names a built-in profile used as the base. Fields set here
	// override it: Name, Description and Seed replace; Links replace the
	// base list when non-empty; Faults are appended. Nodes, when non-empty,
	// replace the base nodes and drop the base links and faults, which name
	// base devices.
	Extends     string `json:"extends,omitempty" yaml:"extends,omitempty"`
	Description string `json:"description,omitempty" yaml:"description,omitempty"`
	// Seed feeds every pseudo-random choice, so a scenario is reproducible.
	Seed uint64 `json:"seed,omitempty" yaml:"seed,omitempty"`
	// TimeScale multiplies every simulated duration (work on devices,
	// loading) before the caller waits for it: 0.01 runs a hundred times
	// faster than the modelled hardware. Zero means 1. Fault times are not
	// scaled.
	TimeScale float64 `json:"timeScale,omitempty" yaml:"timeScale,omitempty"`
	Nodes     []Node  `json:"nodes,omitempty" yaml:"nodes,omitempty"`
	Links     []Link  `json:"links,omitempty" yaml:"links,omitempty"`
	Faults    []Fault `json:"faults,omitempty" yaml:"faults,omitempty"`
	// Output, when set, makes the simulated engine end each answer after a
	// length drawn from Min..Max (seeded by the prompt), as if the model
	// emitted end-of-turn; otherwise answers run to max_tokens.
	Output *OutputLength `json:"output,omitempty" yaml:"output,omitempty"`
}

// OutputLength is the range of simulated answer lengths in tokens.
type OutputLength struct {
	Min int `json:"min" yaml:"min"`
	Max int `json:"max" yaml:"max"`
}

// Length picks the answer length for a prompt hash, deterministically.
func (o *OutputLength) Length(seed, hash uint64) int {
	if o == nil {
		return -1
	}
	span := uint64(o.Max - o.Min + 1)
	x := (hash ^ seed) * 0x9e3779b97f4a7c15
	return o.Min + int(x%span)
}

// Node is one machine running Infer. A single-node scenario may leave ID
// empty, which means "local".
type Node struct {
	ID   string `json:"id,omitempty" yaml:"id,omitempty"`
	OS   string `json:"os,omitempty" yaml:"os,omitempty"`
	Arch string `json:"arch,omitempty" yaml:"arch,omitempty"`
	// RAM is total host memory; RAMReserved is kept by the OS and other
	// programs. The implicit CPU device offers RAM-RAMReserved.
	RAM         Bytes `json:"ram" yaml:"ram"`
	RAMReserved Bytes `json:"ramReserved,omitempty" yaml:"ramReserved,omitempty"`
	// MemBandwidth is host memory bandwidth, used by CPU segments, and
	// TFLOPS the CPU's dense FP16 throughput.
	MemBandwidth Rate    `json:"memBandwidth,omitempty" yaml:"memBandwidth,omitempty"`
	TFLOPS       float64 `json:"tflops,omitempty" yaml:"tflops,omitempty"`
	// CPUEfficiency is the fraction of MemBandwidth and TFLOPS the CPU
	// reaches (defaults as for devices); calibration fits it.
	CPUEfficiency Efficiency `json:"cpuEfficiency,omitzero" yaml:"cpuEfficiency,omitempty"`
	// Disk is the read throughput for loading weights; zero means 2GB/s.
	Disk    Rate     `json:"disk,omitempty" yaml:"disk,omitempty"`
	Devices []Device `json:"devices,omitempty" yaml:"devices,omitempty"`
}

// Device is one simulated accelerator. Devices are listed in engine order.
type Device struct {
	// Name is the engine-visible name, such as CUDA0 or MTL0, unique per node.
	Name string `json:"name" yaml:"name"`
	// Stable is the stable identifier (PCI bus ID when the hardware has
	// one). Empty uses the lower-cased Name. The device ID is
	// node/vdevice/stable.
	Stable      string `json:"stable,omitempty" yaml:"stable,omitempty"`
	Backend     string `json:"backend" yaml:"backend"`
	Kind        string `json:"kind,omitempty" yaml:"kind,omitempty"` // default gpu
	Description string `json:"description,omitempty" yaml:"description,omitempty"`
	// Memory is the device capacity; Reserved is held by the driver,
	// display or OS and never allocatable.
	Memory   Bytes `json:"memory" yaml:"memory"`
	Reserved Bytes `json:"reserved,omitempty" yaml:"reserved,omitempty"`
	// MemBandwidth and TFLOPS (dense FP16 peak) drive the timing model of
	// the simulated engine; Efficiency scales the peaks to what kernels
	// achieve.
	MemBandwidth Rate       `json:"memBandwidth,omitempty" yaml:"memBandwidth,omitempty"`
	TFLOPS       float64    `json:"tflops,omitempty" yaml:"tflops,omitempty"`
	Efficiency   Efficiency `json:"efficiency,omitzero" yaml:"efficiency,omitempty"`
	Allocator    Allocator  `json:"allocator,omitzero" yaml:"allocator,omitempty"`
}

// Efficiency is the fraction of peak bandwidth and compute that inference
// kernels reach. Zero fields mean 0.7 for memory and 0.5 for compute.
type Efficiency struct {
	Memory  float64 `json:"memory,omitempty" yaml:"memory,omitempty"`
	Compute float64 `json:"compute,omitempty" yaml:"compute,omitempty"`
}

// Allocator models how much an allocation really costs compared with the
// request, so estimates and "measured" usage can deliberately disagree.
type Allocator struct {
	// Factor scales every request; zero means 1. Below 1 the driver uses
	// less than estimated, above 1 an estimate undershoots.
	Factor float64 `json:"factor,omitempty" yaml:"factor,omitempty"`
	// Overhead is added once per allocation (a context's driver cost).
	Overhead Bytes `json:"overhead,omitempty" yaml:"overhead,omitempty"`
}

// Link connects two endpoints: node IDs or device references (see Ref).
type Link struct {
	A         string   `json:"a" yaml:"a"`
	B         string   `json:"b" yaml:"b"`
	Kind      string   `json:"kind" yaml:"kind"` // same-memory, nvlink, pcie, tb-rdma, tb-ip, ethernet, wifi, wan
	Bandwidth Rate     `json:"bandwidth,omitempty" yaml:"bandwidth,omitempty"`
	Latency   Duration `json:"latency,omitempty" yaml:"latency,omitempty"`
}

// Fault is one scripted event. Exactly one trigger, At, AfterAllocs or
// AfterSteps, must be set in a scenario; Sim.Inject ignores triggers and
// applies at once.
type Fault struct {
	Kind string `json:"kind" yaml:"kind"`
	// Device is a device reference for device faults; Node selects the
	// node for host-pressure (empty means the first node) and the node
	// faults. Peer is the other end of slow-link (a device reference or node
	// ID) and of partition (a node ID).
	Device string `json:"device,omitempty" yaml:"device,omitempty"`
	Node   string `json:"node,omitempty" yaml:"node,omitempty"`
	Peer   string `json:"peer,omitempty" yaml:"peer,omitempty"`
	// Model limits engine faults to instances whose model ID (the
	// allocation tag) is Model; empty matches every model.
	Model string `json:"model,omitempty" yaml:"model,omitempty"`
	// Phase selects when oom (load, context or decode; default load),
	// worker-crash and worker-hang (load or decode; default decode) fire.
	Phase string `json:"phase,omitempty" yaml:"phase,omitempty"`
	// At fires the fault this long after the Sim was created.
	At *Duration `json:"at,omitempty" yaml:"at,omitempty"`
	// AfterAllocs fires the fault once this many allocation attempts have
	// been made (on Device when set, otherwise on any device).
	AfterAllocs int `json:"afterAllocs,omitempty" yaml:"afterAllocs,omitempty"`
	// AfterSteps fires the fault once simulated engines have run this many
	// steps of Model, or of any model. A step is one sequence's prefill or
	// one of its tokens, so a batched step of four sequences counts four.
	AfterSteps int `json:"afterSteps,omitempty" yaml:"afterSteps,omitempty"`
	// For reverts device-lost, external-alloc, host-pressure, throttle,
	// slow-link, node-leave (as node-join) and partition after this long; zero keeps the
	// fault in effect. For hang-load and worker-hang it is how long the
	// engine stalls (default a day).
	For Duration `json:"for,omitempty" yaml:"for,omitempty"`
	// Bytes is the amount taken by external-alloc and host-pressure.
	Bytes Bytes `json:"bytes,omitempty" yaml:"bytes,omitempty"`
	// Count is how many times an oom, slow-load, hang-load, worker-crash or
	// worker-hang fires; zero means 1.
	Count int `json:"count,omitempty" yaml:"count,omitempty"`
	// Factor is the remaining speed for throttle and the remaining
	// bandwidth for slow-link (0 < Factor <= 1), and the load time
	// multiplier for slow-load (>= 1).
	Factor float64 `json:"factor,omitempty" yaml:"factor,omitempty"`
	// Latency is added to the link by slow-link.
	Latency Duration `json:"latency,omitempty" yaml:"latency,omitempty"`
}

// Trigger reports which trigger a fault uses: "at", "afterAllocs",
// "afterSteps", or "" when none or more than one is set.
func (f Fault) trigger() string {
	var set []string
	if f.At != nil {
		set = append(set, "at")
	}
	if f.AfterAllocs > 0 {
		set = append(set, "afterAllocs")
	}
	if f.AfterSteps > 0 {
		set = append(set, "afterSteps")
	}
	if len(set) != 1 {
		return ""
	}
	return set[0]
}

// Load parses a YAML (or JSON) scenario, resolves Extends and validates it.
// Unknown fields are errors.
func Load(data []byte) (Scenario, error) { return load(data, true) }

func load(data []byte, extends bool) (Scenario, error) {
	var s Scenario
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	if err := dec.Decode(&s); err != nil {
		if errors.Is(err, io.EOF) {
			return Scenario{}, errors.New("vdevice: empty scenario")
		}
		return Scenario{}, fmt.Errorf("vdevice: %w", err)
	}
	if s.Extends != "" && !extends {
		return Scenario{}, errors.New("vdevice: a built-in profile must not extend another")
	}
	if s.Extends != "" {
		base, err := Profile(s.Extends)
		if err != nil {
			return Scenario{}, err
		}
		s = s.over(base)
	}
	if err := s.Validate(); err != nil {
		return Scenario{}, err
	}
	return s, nil
}

// LoadFile reads a scenario file, or a built-in profile when path names one
// (see Profiles) and no such file exists.
func LoadFile(path string) (Scenario, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) && slices.Contains(Profiles(), path) {
		return Profile(path)
	}
	if err != nil {
		return Scenario{}, fmt.Errorf("vdevice: %w", err)
	}
	return Load(data)
}

// over applies s on top of base.
func (s Scenario) over(base Scenario) Scenario {
	out := base
	out.Extends = s.Extends
	if s.Name != "" {
		out.Name = s.Name
	}
	if s.Description != "" {
		out.Description = s.Description
	}
	if s.Seed != 0 {
		out.Seed = s.Seed
	}
	if s.TimeScale != 0 {
		out.TimeScale = s.TimeScale
	}
	if s.Output != nil {
		out.Output = s.Output
	}
	baseFaults := slices.Clone(base.Faults)
	if len(s.Nodes) > 0 {
		// The base links and faults name the base devices.
		out.Nodes, out.Links, baseFaults = s.Nodes, nil, nil
	}
	if len(s.Links) > 0 {
		out.Links = s.Links
	}
	out.Faults = append(baseFaults, s.Faults...)
	return out
}

// NodeID returns the effective ID of node i ("local" for an unnamed single node).
func (s Scenario) NodeID(i int) string {
	if s.Nodes[i].ID == "" {
		return "local"
	}
	return s.Nodes[i].ID
}

// StableID returns the effective stable identifier of d.
func (d Device) StableID() string {
	if d.Stable != "" {
		return d.Stable
	}
	return strings.ToLower(d.Name)
}

// DeviceID is the multi-gpu device ID shape node/provider/stable-id.
func DeviceID(node, stable string) string { return node + "/" + Provider + "/" + stable }

// CPUName is the engine name of every node's implicit CPU device.
const CPUName = "CPU"

type devRef struct {
	node, dev int // dev == -1 is the implicit CPU device
}

// resolve finds a device by full ID, node/name, node/stable, or a bare name
// or stable ID that is unique across the scenario.
func (s Scenario) resolve(ref string) (devRef, error) {
	var hits []devRef
	add := func(r devRef) {
		if !slices.Contains(hits, r) {
			hits = append(hits, r)
		}
	}
	for n := range s.Nodes {
		node := s.NodeID(n)
		match := func(name, stable string) bool {
			return ref == DeviceID(node, stable) || ref == node+"/"+name || ref == node+"/"+stable || ref == name || ref == stable
		}
		if match(CPUName, "cpu") {
			add(devRef{n, -1})
		}
		for d, dev := range s.Nodes[n].Devices {
			if match(dev.Name, dev.StableID()) {
				add(devRef{n, d})
			}
		}
	}
	switch len(hits) {
	case 0:
		return devRef{}, fmt.Errorf("vdevice: unknown device %q", ref)
	case 1:
		return hits[0], nil
	}
	return devRef{}, fmt.Errorf("vdevice: device %q is ambiguous; use node/name or the full ID", ref)
}

func (s Scenario) nodeIndex(id string) (int, error) {
	if id == "" {
		return 0, nil
	}
	for n := range s.Nodes {
		if s.NodeID(n) == id {
			return n, nil
		}
	}
	return 0, fmt.Errorf("vdevice: unknown node %q", id)
}

// Validate reports the first inconsistency in the scenario.
func (s Scenario) Validate() error {
	if len(s.Nodes) == 0 {
		return errors.New("vdevice: scenario needs at least one node")
	}
	if !(s.TimeScale >= 0) || math.IsInf(s.TimeScale, 0) {
		return errors.New("vdevice: timeScale must be a finite nonnegative number")
	}
	nodes := map[string]bool{}
	ids := map[string]bool{}
	for n, node := range s.Nodes {
		id := s.NodeID(n)
		if node.ID == "" && len(s.Nodes) > 1 {
			return errors.New("vdevice: every node needs an id in a multi-node scenario")
		}
		if strings.Contains(id, "/") || nodes[id] {
			return fmt.Errorf("vdevice: node id %q is duplicate or contains '/'", id)
		}
		nodes[id] = true
		if node.RAM == 0 || node.RAMReserved >= node.RAM {
			return fmt.Errorf("vdevice: node %s needs ram above ramReserved", id)
		}
		if !finite(node.TFLOPS) || !finite(float64(node.MemBandwidth)) || !finite(float64(node.Disk)) {
			return fmt.Errorf("vdevice: node %s: negative tflops, bandwidth or disk", id)
		}
		if e := node.CPUEfficiency; !(e.Memory >= 0 && e.Memory <= 1) || !(e.Compute >= 0 && e.Compute <= 1) {
			return fmt.Errorf("vdevice: node %s: cpuEfficiency must be within 0..1", id)
		}
		names := map[string]bool{CPUName: true}
		ids[DeviceID(id, "cpu")] = true
		for _, d := range node.Devices {
			where := id + "/" + d.Name
			if d.Name == "" || strings.Contains(d.Name, "/") || names[d.Name] {
				return fmt.Errorf("vdevice: device %q on node %s: name empty, duplicate, reserved or contains '/'", d.Name, id)
			}
			names[d.Name] = true
			full := DeviceID(id, d.StableID())
			if strings.Contains(d.StableID(), "/") || ids[full] {
				return fmt.Errorf("vdevice: device %s: stable id %q duplicate or contains '/'", where, d.StableID())
			}
			ids[full] = true
			switch d.Kind {
			case "", KindGPU, KindIGPU, KindUnified, KindAccel:
			default:
				return fmt.Errorf("vdevice: device %s: kind %q not one of gpu, igpu, unified, accel (cpu is implicit)", where, d.Kind)
			}
			if d.Backend == "" {
				return fmt.Errorf("vdevice: device %s needs a backend", where)
			}
			if d.Memory == 0 || d.Reserved >= d.Memory {
				return fmt.Errorf("vdevice: device %s needs memory above reserved", where)
			}
			if !finite(d.Allocator.Factor) || !finite(d.TFLOPS) || !finite(float64(d.MemBandwidth)) {
				return fmt.Errorf("vdevice: device %s: negative allocator factor, tflops or bandwidth", where)
			}
			if e := d.Efficiency; !(e.Memory >= 0 && e.Memory <= 1) || !(e.Compute >= 0 && e.Compute <= 1) {
				return fmt.Errorf("vdevice: device %s: efficiency must be within 0..1", where)
			}
		}
	}
	for i, l := range s.Links {
		for _, end := range []string{l.A, l.B} {
			if nodes[end] {
				continue
			}
			if _, err := s.resolve(end); err != nil {
				return fmt.Errorf("vdevice: link %d: %w", i, err)
			}
		}
		if l.A == l.B || l.Kind == "" || l.Bandwidth < 0 || l.Latency < 0 {
			return fmt.Errorf("vdevice: link %d (%s-%s) needs distinct ends, a kind and nonnegative bandwidth and latency", i, l.A, l.B)
		}
	}
	if o := s.Output; o != nil && (o.Min < 1 || o.Max < o.Min) {
		return errors.New("vdevice: output needs 1 <= min <= max")
	}
	for i, f := range s.Faults {
		if err := s.checkFault(f); err != nil {
			return fmt.Errorf("vdevice: fault %d: %w", i, err)
		}
		if f.trigger() == "" {
			return fmt.Errorf("vdevice: fault %d (%s) needs exactly one trigger: at, afterAllocs or afterSteps", i, f.Kind)
		}
		if f.At != nil && *f.At < 0 {
			return fmt.Errorf("vdevice: fault %d: negative at", i)
		}
	}
	return nil
}

// finite reports a finite nonnegative number.
func finite(v float64) bool { return v >= 0 && !math.IsInf(v, 0) }

// checkFault validates a fault without its trigger.
func (s Scenario) checkFault(f Fault) error {
	if !slices.Contains(faultKinds, f.Kind) {
		return fmt.Errorf("kind %q not supported (supported: %s)", f.Kind, strings.Join(faultKinds, ", "))
	}
	if f.For < 0 || f.Count < 0 || f.AfterAllocs < 0 || f.AfterSteps < 0 || f.Latency < 0 || !finite(f.Factor) {
		return errors.New("negative for, count, afterAllocs, afterSteps, latency or factor")
	}
	// fields lists the optional fields a kind accepts beyond kind and trigger.
	fields := map[string]string{
		FaultDeviceLost: "device for", FaultDeviceReturn: "device", FaultOOM: "device count phase model",
		FaultExternalAlloc: "device bytes for", FaultHostPressure: "node bytes for",
		FaultThrottle: "device factor for", FaultSlowLink: "device node peer factor latency for",
		FaultSlowLoad: "model factor count", FaultHangLoad: "model count for",
		FaultWorkerCrash: "model phase count", FaultWorkerHang: "model phase count for",
		FaultNodeLeave: "node for", FaultNodeJoin: "node", FaultPartition: "node peer for",
	}[f.Kind]
	allowed := strings.Fields(fields)
	for name, set := range map[string]bool{
		"device": f.Device != "", "node": f.Node != "", "peer": f.Peer != "", "model": f.Model != "",
		"phase": f.Phase != "", "for": f.For != 0, "bytes": f.Bytes != 0, "count": f.Count != 0,
		"factor": f.Factor != 0, "latency": f.Latency != 0,
	} {
		if set && !slices.Contains(allowed, name) {
			return fmt.Errorf("%s does not take %s", f.Kind, name)
		}
	}
	device := func() (devRef, error) {
		if f.Device == "" {
			return devRef{}, fmt.Errorf("%s needs a device", f.Kind)
		}
		return s.resolve(f.Device)
	}
	node := func(id string) error {
		if id == "" {
			return nil
		}
		_, err := s.nodeIndex(id)
		return err
	}
	switch f.Kind {
	case FaultHostPressure:
		if f.Bytes == 0 {
			return errors.New("host-pressure needs bytes")
		}
		return node(f.Node)
	case FaultOOM:
		if _, err := device(); err != nil {
			return err
		}
		if f.Phase != "" && f.Phase != PhaseLoad && f.Phase != PhaseContext && f.Phase != PhaseDecode {
			return fmt.Errorf("oom phase %q is not load, context or decode", f.Phase)
		}
		if f.Model != "" && !engineFault(f) {
			return errors.New("oom in the load phase counts allocations and does not take model")
		}
	case FaultDeviceLost, FaultDeviceReturn, FaultExternalAlloc, FaultThrottle:
		r, err := device()
		if err != nil {
			return err
		}
		if r.dev < 0 && f.Kind != FaultThrottle {
			return fmt.Errorf("%s does not apply to the CPU device; use host-pressure", f.Kind)
		}
		if f.Kind == FaultExternalAlloc && f.Bytes == 0 {
			return errors.New("external-alloc needs bytes")
		}
		if f.Kind == FaultThrottle && !(f.Factor > 0 && f.Factor <= 1) {
			return errors.New("throttle needs 0 < factor <= 1")
		}
	case FaultSlowLink:
		if (f.Device == "") == (f.Node == "") || f.Peer == "" {
			return errors.New("slow-link needs one end in device or node, and peer")
		}
		if _, ok := s.endpoint(f.Device + f.Node); !ok {
			return fmt.Errorf("unknown link end %q", f.Device+f.Node)
		}
		if _, ok := s.endpoint(f.Peer); !ok {
			return fmt.Errorf("unknown link end %q", f.Peer)
		}
		if f.Factor == 0 && f.Latency == 0 || f.Factor > 1 {
			return errors.New("slow-link needs 0 < factor <= 1 or a latency")
		}
	case FaultSlowLoad:
		if f.Factor < 1 {
			return errors.New("slow-load needs factor >= 1")
		}
	case FaultWorkerCrash, FaultWorkerHang:
		if f.Phase != "" && f.Phase != PhaseLoad && f.Phase != PhaseDecode {
			return fmt.Errorf("%s phase %q is not load or decode", f.Kind, f.Phase)
		}
	case FaultNodeLeave, FaultNodeJoin, FaultPartition:
		if f.Node == "" {
			return fmt.Errorf("%s needs a node", f.Kind)
		}
		if err := node(f.Node); err != nil {
			return err
		}
		if f.Kind == FaultPartition {
			if f.Peer == "" || f.Peer == f.Node || node(f.Peer) != nil {
				return errors.New("partition needs a peer node other than node")
			}
		}
	}
	return nil
}

// endpoint resolves a link end, a node ID or a device reference, to its
// canonical ID.
func (s Scenario) endpoint(ref string) (string, bool) {
	for n := range s.Nodes {
		if s.NodeID(n) == ref {
			return ref, true
		}
	}
	r, err := s.resolve(ref)
	if err != nil {
		return "", false
	}
	node := s.NodeID(r.node)
	if r.dev < 0 {
		return DeviceID(node, "cpu"), true
	}
	return DeviceID(node, s.Nodes[r.node].Devices[r.dev].StableID()), true
}
