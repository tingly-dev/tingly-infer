// Package vdevice simulates inference hardware: machines, devices, links and
// host memory, with scripted faults and a deterministic event trace. It is the
// "vdevice" device provider of .design/multi-gpu.md §3.6 and lets placement,
// the device ledger, memory-pressure eviction and fault recovery be tested and
// previewed without the hardware. See .design/vdevice.md.
//
// Experimental: the package, the scenario file format and the built-in
// profiles may change in any release without notice.
//
// A Scenario describes the hardware and the faults; Profile returns a built-in
// one such as "2x-rtx4090-pcie4", and Load parses a YAML or JSON scenario
// file. New turns a scenario into a Sim, the single authority for simulated
// device state:
//
//	sim, err := vdevice.New(vdevice.MustProfile("2x-rtx4090-pcie4"))
//	a, err := sim.Alloc("CUDA0", 6<<30, "qwen") // charged through the device allocator
//	defer a.Release()
//	topo := sim.Topology()                       // devices, links, free bytes, epoch
//
// The Sim reads time through its clock (time.Now by default), so inside a
// testing/synctest bubble scheduled faults fire at exact virtual times and
// two runs of a scenario produce the same trace. Faults are applied lazily
// when the Sim is next used; the trace records their scheduled time.
//
// The package depends only on the standard library and go.yaml.in/yaml/v3.
// Adapters that plug a Sim into the runtime live in internal/vdevice.
package vdevice
