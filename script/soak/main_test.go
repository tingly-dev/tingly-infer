package main

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/vdevice"
)

const exposition = `# HELP tingly_infer_process_goroutines goroutines
# TYPE tingly_infer_process_goroutines gauge
tingly_infer_process_goroutines 42
# HELP tingly_infer_process_rss_bytes rss
# TYPE tingly_infer_process_rss_bytes gauge
tingly_infer_process_rss_bytes 1048576
# HELP tingly_infer_process_open_fds fds
# TYPE tingly_infer_process_open_fds gauge
tingly_infer_process_open_fds 11
# HELP tingly_infer_process_heap_alloc_bytes heap
# TYPE tingly_infer_process_heap_alloc_bytes gauge
tingly_infer_process_heap_alloc_bytes 2048
# HELP tingly_infer_sessions sessions
# TYPE tingly_infer_sessions gauge
tingly_infer_sessions{model="chat",replica="0"} 1
tingly_infer_sessions{model="chat",replica="1"} 2
# HELP tingly_infer_prefix_cache_entries entries
# TYPE tingly_infer_prefix_cache_entries gauge
tingly_infer_prefix_cache_entries{model="chat",replica="0"} 3
# HELP tingly_infer_prefix_cache_slots slots
# TYPE tingly_infer_prefix_cache_slots gauge
tingly_infer_prefix_cache_slots{model="chat",replica="0"} 4
# HELP tingly_infer_kv_offload_entries offload entries
# TYPE tingly_infer_kv_offload_entries gauge
tingly_infer_kv_offload_entries{model="chat",replica="0"} 1
# HELP tingly_infer_kv_offload_ram_bytes offload ram
# TYPE tingly_infer_kv_offload_ram_bytes gauge
tingly_infer_kv_offload_ram_bytes{model="chat",replica="0"} 1024
# HELP tingly_infer_kv_offload_disk_bytes offload disk
# TYPE tingly_infer_kv_offload_disk_bytes gauge
tingly_infer_kv_offload_disk_bytes{model="chat",replica="0"} 0
# HELP tingly_infer_kv_offloads_total offloads
# TYPE tingly_infer_kv_offloads_total counter
tingly_infer_kv_offloads_total{model="chat",replica="0"} 5
# HELP tingly_infer_admission_active active
# TYPE tingly_infer_admission_active gauge
tingly_infer_admission_active{model="chat",replica="0"} 1
tingly_infer_admission_active{model="chat",replica="1"} 2
# HELP tingly_infer_admission_queued queued
# TYPE tingly_infer_admission_queued gauge
tingly_infer_admission_queued{model="chat",replica="0"} 0
# HELP tingly_infer_requests_total requests
# TYPE tingly_infer_requests_total counter
tingly_infer_requests_total{model="chat",replica="0",outcome="ok"} 7
tingly_infer_requests_total{model="chat",replica="0",outcome="error"} 0
tingly_infer_requests_total{model="chat",replica="0",outcome="busy"} 1
tingly_infer_requests_total{model="chat",replica="0",outcome="canceled"} 2
# HELP tingly_infer_model_state state
# TYPE tingly_infer_model_state gauge
tingly_infer_model_state{model="chat",replica="0",state="idle"} 0
tingly_infer_model_state{model="chat",replica="0",state="running"} 1
`

func TestParseMetricsAggregatesReplicas(t *testing.T) {
	var smp sample
	if err := parseMetrics(exposition, &smp); err != nil {
		t.Fatal(err)
	}
	if smp.Goroutines != 42 || smp.RSSBytes != 1048576 || smp.OpenFDs != 11 || smp.HeapAllocBytes != 2048 {
		t.Fatal("process gauges", smp)
	}
	m := smp.Models["chat"]
	if m.Sessions != 3 || m.Active != 3 || m.Queued != 0 {
		t.Fatal("replica aggregation", m)
	}
	if !m.PrefixPresent || m.PrefixEntries != 3 || m.PrefixSlots != 4 {
		t.Fatal("prefix", m)
	}
	if m.OffloadRAMBytes != 1024 || m.Offloads != 5 || m.OffloadEntries != 1 {
		t.Fatal("offload", m)
	}
	if m.State != "running" {
		t.Fatal("state", m.State)
	}
	if smp.Server["ok"] != 7 || smp.Server["canceled"] != 2 || smp.Server["busy"] != 1 {
		t.Fatal("server outcomes", smp.Server)
	}
	if smp.ledgerPresent() {
		t.Fatal("metrics alone must not invent a ledger")
	}
}

func TestApplyHealthAggregatesLedger(t *testing.T) {
	const body = `{"status":"ready","generation":3,"models":{"chat":{
		"state":"idle","leases":0,
		"replicas":[
			{"state":"idle","runtime":{"sessions":1,"device_budget":{"limit_mib":100,"reserved_mib":5}}},
			{"state":"running","runtime":{"sessions":2,"device_budget":{"limit_mib":100,"reserved_mib":7}}}
		]}}}`
	var h healthBody
	if err := json.Unmarshal([]byte(body), &h); err != nil {
		t.Fatal(err)
	}
	smp := sample{Models: map[string]modelSample{"chat": {Sessions: 3}}}
	applyHealth(&smp, h)
	m := smp.Models["chat"]
	if m.State != "idle" || m.LedgerReserved != 12 || m.LedgerLimit != 100 {
		t.Fatalf("ledger %+v", m)
	}
	if !smp.ledgerPresent() || smp.ledgerReserved() != 12 {
		t.Fatal("ledger should be visible", smp.ledgerReserved())
	}
}

func TestServiceYAML(t *testing.T) {
	o := options{model: "/models/q8.gguf", secondModel: "/models/q4.gguf", replicas: 2, context: 512,
		parallel: 2, queue: 8, sessions: 2, requestRing: 16}
	initial := serviceYAML(o, 1234, false, o.parallel, o.queue)
	for _, want := range []string{"port: 1234", "requestRing: 16", "count: 2", "sessionTTL: 15s", "path: \"/models/q8.gguf\""} {
		if !strings.Contains(initial, want) {
			t.Fatalf("initial config missing %q:\n%s", want, initial)
		}
	}
	if strings.Contains(initial, secondID) {
		t.Fatal("second model must only appear after the reload")
	}
	reloaded := serviceYAML(o, 1234, true, o.parallel, o.queue)
	if !strings.Contains(reloaded, secondID) || !strings.Contains(reloaded, "/models/q4.gguf") {
		t.Fatalf("reload config missing the second model:\n%s", reloaded)
	}
	noSessions := serviceYAML(options{model: "/m.gguf", context: 512, parallel: 1, sessions: 0}, 1, false, 1, 0)
	if strings.Contains(noSessions, "sessionTTL") {
		t.Fatalf("sessionTTL must be omitted when sessions are disabled:\n%s", noSessions)
	}
}

func TestValidateEmbeddingNeedsExclusiveRuntime(t *testing.T) {
	base := options{model: "/m.gguf", duration: 30 * time.Second, interval: 5 * time.Second, reloadAt: 10 * time.Second, settle: 20 * time.Second,
		replicas: 1, clients: 1, parallel: 1, context: 512, sessions: 2, requestRing: 16, dryRun: true}
	o := base
	o.embedModel, o.lib = "/e.gguf", "/lib"
	if err := o.validate(); err == nil || !strings.Contains(err.Error(), "-sessions 0") {
		t.Fatalf("expected host-wide option rejection, got %v", err)
	}
	o.sessions, o.offloadMiB = 0, 0
	if err := o.validate(); err != nil {
		t.Fatal(err)
	}
}

func TestCheckRing(t *testing.T) {
	s := &soak{samples: []sample{
		{Ring: ringSample{Enabled: true, Capacity: 8, Stored: 8, Dropped: 0}},
		{Ring: ringSample{Enabled: true, Capacity: 8, Stored: 8, Dropped: 4}},
	}}
	if msg := s.checkRing(); msg != "" {
		t.Fatal(msg)
	}
	s.samples[1].Ring.Stored = 9
	if msg := s.checkRing(); !strings.Contains(msg, "exceeds capacity") {
		t.Fatal(msg)
	}
	s.samples[1].Ring.Stored = 8
	s.samples[0].Ring.Dropped = 4
	s.samples[1].Ring.Dropped = 2
	if msg := s.checkRing(); !strings.Contains(msg, "backwards") {
		t.Fatal(msg)
	}
	s.samples[1].Ring.Enabled = false
	if msg := s.checkRing(); !strings.Contains(msg, "not enabled") {
		t.Fatal(msg)
	}
}

func TestEvaluateFlagsGoroutineGrowth(t *testing.T) {
	tr := &traffic{}
	tr.sent.Store(100)
	tr.ok.Store(90)
	tr.canceled.Store(10)
	base := sample{Goroutines: 10, OpenFDs: 9, Ring: ringSample{Enabled: true, Capacity: 8, Stored: 0},
		Models: map[string]modelSample{"chat": {}}, Server: map[string]float64{}}
	o := options{sessions: 2, settle: 20 * time.Second, interval: 10 * time.Second, goroutineΔ: 4, fdΔ: 4, noReload: true}
	s := &soak{o: o, traffic: tr, baseline: base, final: base, samples: []sample{base, base}, exitCode: 0, initialGeneration: 1}
	s.final = base
	s.evaluate()
	for _, c := range s.checks {
		if c.Status == "FAIL" {
			t.Fatalf("unexpected failure %s: %s", c.Name, c.Detail)
		}
	}
	s.final.Goroutines = 20
	s.checks = nil
	s.evaluate()
	found := false
	for _, c := range s.checks {
		if c.Name == "goroutines" && c.Status == "FAIL" {
			found = true
		}
	}
	if !found {
		t.Fatal("goroutine growth was not failed")
	}
}

func TestValidateRejectsUnassertableSettings(t *testing.T) {
	base := options{model: "/m.gguf", duration: 30 * time.Second, interval: 5 * time.Second, reloadAt: 10 * time.Second,
		settle: 20 * time.Second, replicas: 1, clients: 1, parallel: 1, context: 512, requestRing: 16, dryRun: true}
	for _, mutate := range []func(*options) string{
		func(o *options) string { o.settle = 15 * time.Second; return "settle" },
		func(o *options) string { o.requestRing = 0; return "request-ring" },
	} {
		o := base
		want := mutate(&o)
		if err := o.validate(); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: got %v", want, err)
		}
	}
}

func TestWithoutEnv(t *testing.T) {
	env := withoutEnv([]string{"A=1", "TINGLY_INFER_API_KEY=k", "B=2"}, "TINGLY_INFER_API_KEY")
	if len(env) != 2 || env[0] != "A=1" || env[1] != "B=2" {
		t.Fatal(env)
	}
}

func TestOffloadBoundsUseSeparateBudgets(t *testing.T) {
	tr := &traffic{}
	tr.sent.Store(100)
	tr.ok.Store(100)
	base := sample{Goroutines: 10, OpenFDs: 9, Ring: ringSample{Enabled: true, Capacity: 8},
		Models: map[string]modelSample{"chat": {OffloadRAMBytes: 10 << 20, OffloadDiskBytes: 30 << 20}}, Server: map[string]float64{}}
	o := options{sessions: 2, settle: 20 * time.Second, goroutineΔ: 4, fdΔ: 4, noReload: true,
		offloadMiB: 10, offloadDisk: 30, replicas: 1}
	s := &soak{o: o, traffic: tr, baseline: base, final: base, samples: []sample{base}, initialGeneration: 1}
	s.evaluate()
	for _, c := range s.checks {
		if c.Name == "kv_offload_bounded" && c.Status != "PASS" {
			t.Fatalf("equal budgets should pass: %s", c.Detail)
		}
	}
	// A 30 MiB RAM peak is over the 10 MiB RAM budget even though the disk
	// budget allows it.
	s.checks = nil
	s.final.Models["chat"] = modelSample{OffloadRAMBytes: 30 << 20, OffloadDiskBytes: 30 << 20}
	s.samples = []sample{s.final}
	s.evaluate()
	found := false
	for _, c := range s.checks {
		if c.Name == "kv_offload_bounded" && c.Status == "FAIL" {
			found = true
		}
	}
	if !found {
		t.Fatal("RAM overrun was not failed against its own budget")
	}
}

func TestServerErrorsAllowStaleSessions(t *testing.T) {
	tr := &traffic{}
	tr.sent.Store(10)
	tr.ok.Store(9)
	tr.stale.Store(1)
	base := sample{Goroutines: 10, OpenFDs: 9, Ring: ringSample{Enabled: true, Capacity: 8},
		Models: map[string]modelSample{"chat": {}}, Server: map[string]float64{"error": 1}}
	o := options{sessions: 2, settle: 20 * time.Second, goroutineΔ: 4, fdΔ: 4, noReload: true}
	s := &soak{o: o, traffic: tr, baseline: base, final: base, samples: []sample{base}, initialGeneration: 1}
	s.evaluate()
	for _, c := range s.checks {
		if c.Name == "server_errors" && c.Status != "PASS" {
			t.Fatalf("stale 409 should be allowed: %s", c.Detail)
		}
	}
	tr.stale.Store(0)
	s.checks = nil
	s.evaluate()
	found := false
	for _, c := range s.checks {
		if c.Name == "server_errors" && c.Status == "FAIL" {
			found = true
		}
	}
	if !found {
		t.Fatal("an unexplained server error was not failed")
	}
}

func TestSoakVDeviceScenario(t *testing.T) {
	o := options{vdevice: "2x-rtx4090-pcie4", faultEvery: time.Minute, duration: 5 * time.Minute, parallel: 2}
	path, err := soakScenario(o, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	sc, err := vdevice.LoadFile(path)
	if err != nil || len(sc.Faults) != 4 || sc.Faults[0].Kind != vdevice.FaultDeviceLost || time.Duration(sc.Faults[0].For) != 30*time.Second {
		t.Fatal(sc.Faults, err)
	}
	if !strings.Contains(batchLine(o, 2), "batch: true") || batchLine(options{}, 2) != "" {
		t.Fatal("simulated GPUs need batching for parallel requests")
	}
	cpu := o
	cpu.vdevice = "cpu-laptop-16g"
	if _, err := soakScenario(cpu, t.TempDir()); err == nil {
		t.Fatal("nothing to lose on a CPU-only machine")
	}
}
