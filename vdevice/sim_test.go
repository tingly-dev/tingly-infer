package vdevice

import (
	"bytes"
	"errors"
	"flag"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"
)

var update = flag.Bool("update", false, "rewrite golden traces")

func dur(d time.Duration) *Duration { v := Duration(d); return &v }

func free(t *testing.T, s *Sim, ref string) uint64 {
	t.Helper()
	d, _, err := s.Device(ref)
	if err != nil {
		t.Fatal(err)
	}
	return d.FreeBytes
}

func TestAllocAccounting(t *testing.T) {
	sc := Scenario{Nodes: []Node{{RAM: 32 * GiB, RAMReserved: 4 * GiB, Devices: []Device{
		{Name: "CUDA0", Backend: "CUDA", Memory: 8 * GiB, Reserved: GiB, Allocator: Allocator{Factor: 0.5, Overhead: 100 * MiB}},
	}}}}
	s := MustNew(sc)
	if got := free(t, s, "CUDA0"); got != uint64(7*GiB) {
		t.Fatal(got)
	}
	a, err := s.Alloc("CUDA0", uint64(4*GiB), "m")
	if err != nil {
		t.Fatal(err)
	}
	if a.Bytes() != uint64(2*GiB+100*MiB) || a.Device() != "local/vdevice/cuda0" {
		t.Fatal(a.Bytes(), a.Device())
	}
	if got := free(t, s, "CUDA0"); got != uint64(5*GiB-100*MiB) {
		t.Fatal(got)
	}
	_, err = s.Alloc("CUDA0", uint64(20*GiB), "big")
	var oom *OOMError
	if !errors.As(err, &oom) || !errors.Is(err, ErrOutOfMemory) || oom.Injected || oom.Free != uint64(5*GiB-100*MiB) {
		t.Fatal(err)
	}
	a.Release()
	a.Release() // idempotent
	if got := free(t, s, "CUDA0"); got != uint64(7*GiB) {
		t.Fatal(got)
	}
	// Discrete devices do not touch host memory; the CPU device does.
	if _, avail, _ := s.Host(""); avail != uint64(28*GiB) {
		t.Fatal(avail)
	}
	c, err := s.Alloc("CPU", uint64(3*GiB), "cpu-tail")
	if err != nil {
		t.Fatal(err)
	}
	if _, avail, _ := s.Host("local"); avail != uint64(25*GiB) {
		t.Fatal(avail)
	}
	c.Release()
	if _, err := s.Alloc("CUDA9", 1, "x"); err == nil {
		t.Fatal("unknown device accepted")
	}
	if _, _, err := s.Host("elsewhere"); err == nil {
		t.Fatal("unknown node accepted")
	}
}

func TestUnifiedMemorySharesHost(t *testing.T) {
	s := MustNew(MustProfile("mac-m2pro-32g"))
	total, avail, _ := s.Host("")
	if total != uint64(32*GiB) || avail != uint64(28*GiB) || free(t, s, "MTL0") != uint64(21845*MiB) {
		t.Fatal(total, avail)
	}
	a, err := s.Alloc("MTL0", uint64(20*GiB), "m")
	if err != nil {
		t.Fatal(err)
	}
	if _, avail, _ := s.Host(""); avail != uint64(8*GiB) {
		t.Fatal(avail)
	}
	// Host use by CPU-side memory shrinks what Metal can still take.
	if _, err := s.Alloc("CPU", uint64(7*GiB), "kv-offload"); err != nil {
		t.Fatal(err)
	}
	if got := free(t, s, "MTL0"); got != uint64(1*GiB) {
		t.Fatal(got)
	}
	a.Release()
}

func TestTimedFaults(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sc := MustProfile("2x-rtx4090-pcie4")
		sc.Faults = []Fault{
			{Kind: FaultDeviceLost, Device: "CUDA1", At: dur(time.Minute), For: Duration(30 * time.Second)},
			{Kind: FaultExternalAlloc, Device: "CUDA0", Bytes: 10 * GiB, At: dur(10 * time.Second), For: Duration(time.Minute)},
			{Kind: FaultHostPressure, Bytes: 100 * GiB, At: dur(5 * time.Second)},
		}
		s := MustNew(sc)
		held, err := s.Alloc("CUDA1", uint64(10*GiB), "m")
		if err != nil {
			t.Fatal(err)
		}
		c0 := free(t, s, "CUDA0")
		time.Sleep(10 * time.Second)
		if got := free(t, s, "CUDA0"); got != c0-uint64(10*GiB) {
			t.Fatal("external allocation not applied", got)
		}
		if _, avail, _ := s.Host(""); avail != uint64(20*GiB) {
			t.Fatal("host pressure not applied", avail)
		}
		time.Sleep(50 * time.Second)
		if s.Epoch() != 1 || len(s.Topology().Devices) != 2 {
			t.Fatal("CUDA1 not lost", s.Topology())
		}
		if _, err := s.Alloc("CUDA1", 1, "m2"); !errors.Is(err, ErrDeviceLost) {
			t.Fatal(err)
		}
		held.Release() // memory went with the device
		time.Sleep(30 * time.Second)
		d, lost, _ := s.Device("CUDA1")
		if lost || s.Epoch() != 2 || d.UsedBytes != 0 || d.FreeBytes != uint64(24*GiB-300*MiB) {
			t.Fatal("CUDA1 did not come back empty", d, lost)
		}
		if got := free(t, s, "CUDA0"); got != c0 {
			t.Fatal("external allocation not reverted", got)
		}
	})
}

func TestCountedAndInjectedFaults(t *testing.T) {
	sc := MustProfile("rtx4060-8g-32g")
	sc.Faults = []Fault{{Kind: FaultOOM, Device: "CUDA0", AfterAllocs: 2}}
	s := MustNew(sc)
	for i := range 2 {
		a, err := s.Alloc("CUDA0", uint64(MiB), "ok")
		if err != nil {
			t.Fatal(i, err)
		}
		a.Release()
	}
	var oom *OOMError
	if _, err := s.Alloc("CUDA0", uint64(MiB), "third"); !errors.As(err, &oom) || !oom.Injected {
		t.Fatal("third allocation should hit the injected oom", err)
	}
	if _, err := s.Alloc("CUDA0", uint64(MiB), "fourth"); err != nil {
		t.Fatal("oom fault should fire once", err)
	}
	if err := s.Inject(Fault{Kind: FaultDeviceLost, Device: "CUDA0"}); err != nil {
		t.Fatal(err)
	}
	if err := s.Inject(Fault{Kind: FaultDeviceLost, Device: "CUDA0"}); err != nil {
		t.Fatal(err)
	}
	if s.Epoch() != 1 {
		t.Fatal("losing a lost device must not bump the epoch")
	}
	if err := s.Inject(Fault{Kind: "melt", Device: "CUDA0"}); err == nil {
		t.Fatal("unknown fault injected")
	}
	if err := s.Inject(Fault{Kind: FaultDeviceReturn, Device: "CUDA0"}); err != nil || s.Epoch() != 2 {
		t.Fatal(err)
	}
}

// goldenScenario exercises every fault kind and trigger.
func goldenScenario(t *testing.T) []byte {
	sc, err := Load([]byte(`
extends: rtx3090-rtx4060-pcie
name: golden
seed: 1
faults:
  - {kind: external-alloc, device: CUDA0, bytes: 4GiB, at: 30s, for: 1m}
  - {kind: oom, device: CUDA1, afterAllocs: 1}
  - {kind: device-lost, device: CUDA1, at: 2m, for: 1m}
  - {kind: host-pressure, bytes: 50GiB, at: 90s, for: 10s}
`))
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	synctest.Test(t, func(t *testing.T) {
		s := MustNew(sc)
		a, _ := s.Alloc("CUDA0", uint64(12*GiB), "large")
		b, _ := s.Alloc("CUDA1", uint64(4*GiB), "small")
		if _, err := s.Alloc("CUDA1", uint64(MiB), "after-oom"); err == nil {
			t.Error("expected the injected oom")
		}
		time.Sleep(45 * time.Second)
		if _, err := s.Alloc("CUDA0", uint64(10*GiB), "squeezed"); err == nil {
			t.Error("external allocation should leave no room")
		}
		time.Sleep(2 * time.Minute)
		b.Release()
		time.Sleep(2 * time.Minute)
		a.Release()
		if err := s.WriteTrace(&buf); err != nil {
			t.Fatal(err)
		}
	})
	return buf.Bytes()
}

func TestGoldenTrace(t *testing.T) {
	first, second := goldenScenario(t), goldenScenario(t)
	if !bytes.Equal(first, second) {
		t.Fatalf("trace not deterministic:\n%s\n---\n%s", first, second)
	}
	path := filepath.Join("testdata", "golden.jsonl")
	if *update {
		if err := os.MkdirAll("testdata", 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, first, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err, "(run go test ./vdevice -run TestGoldenTrace -update)")
	}
	if !bytes.Equal(first, want) {
		t.Fatalf("trace differs from %s (rerun with -update if intended):\n%s", path, first)
	}
}

// TestConcurrentUse is meaningful under -race: allocations, releases,
// snapshots and injections from many goroutines balance out.
func TestConcurrentUse(t *testing.T) {
	s := MustNew(MustProfile("2x-rtx4090-pcie4"))
	start := free(t, s, "CUDA0")
	done := make(chan struct{})
	for i := range 8 {
		go func() {
			defer func() { done <- struct{}{} }()
			for range 100 {
				a, err := s.Alloc("CUDA0", uint64(MiB), "w")
				if err != nil {
					t.Error(err)
					return
				}
				_ = s.Topology()
				if i == 0 {
					_ = s.Inject(Fault{Kind: FaultExternalAlloc, Device: "CUDA1", Bytes: MiB})
				}
				a.Release()
			}
		}()
	}
	for range 8 {
		<-done
	}
	if got := free(t, s, "CUDA0"); got != start {
		t.Fatal("allocations did not balance", got, start)
	}
	if d, _, _ := s.Device("CUDA1"); d.ExternalBytes != uint64(100*MiB) {
		t.Fatal(d.ExternalBytes)
	}
}

func TestReviewRegressions(t *testing.T) {
	// A return scheduled by "for" must not end a later outage early.
	synctest.Test(t, func(t *testing.T) {
		sc := MustProfile("2x-rtx4090-pcie4")
		sc.Faults = []Fault{{Kind: FaultDeviceLost, Device: "CUDA1", At: dur(0), For: Duration(10 * time.Minute)}}
		s := MustNew(sc)
		time.Sleep(time.Minute)
		_ = s.Inject(Fault{Kind: FaultDeviceReturn, Device: "CUDA1"})
		time.Sleep(time.Minute)
		_ = s.Inject(Fault{Kind: FaultDeviceLost, Device: "CUDA1"})
		time.Sleep(10 * time.Minute)
		if _, lost, _ := s.Device("CUDA1"); !lost || s.Epoch() != 3 {
			t.Fatal("stale scheduled return revived the device", lost, s.Epoch())
		}
	})
	// External memory on a unified device is host memory too.
	s := MustNew(MustProfile("mac-m2pro-32g"))
	if err := s.Inject(Fault{Kind: FaultExternalAlloc, Device: "MTL0", Bytes: 20 * GiB}); err != nil {
		t.Fatal(err)
	}
	if _, avail, _ := s.Host(""); avail != uint64(8*GiB) {
		t.Fatal(avail)
	}
	// A full device records free 0 instead of omitting it.
	s = MustNew(Scenario{Nodes: []Node{{RAM: GiB, Devices: []Device{{Name: "X", Backend: "CUDA", Memory: GiB}}}}})
	if _, err := s.Alloc("X", uint64(GiB), "all"); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := s.WriteTrace(&buf); err != nil || !bytes.Contains(buf.Bytes(), []byte(`"free":0`)) {
		t.Fatal(buf.String(), err)
	}
	// Own nodes drop the base links and faults, which name base devices.
	if _, err := Load([]byte("extends: 2x-rtx4090-pcie4\nnodes: [{ram: 8GiB, devices: [{name: CUDA0, backend: CUDA, memory: 4GiB}]}]\n")); err != nil {
		t.Fatal(err)
	}
}

func TestOccupySerializesAndScales(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sc := MustProfile("2x-rtx4090-pcie4")
		sc.TimeScale = 0.5
		s := MustNew(sc)
		w1, err := s.Occupy([]string{"CUDA0"}, time.Second)
		if err != nil || w1 != 500*time.Millisecond {
			t.Fatal(w1, err)
		}
		// Work needing both cards queues behind CUDA0's.
		w2, _ := s.Occupy([]string{"CUDA0", "CUDA1"}, time.Second)
		if w2 != time.Second {
			t.Fatal(w2)
		}
		// CUDA1 alone now waits for the shared step too.
		w3, _ := s.Occupy([]string{"CUDA1"}, 0)
		if w3 != time.Second {
			t.Fatal(w3)
		}
		time.Sleep(2 * time.Second)
		if w, _ := s.Occupy([]string{"CUDA1"}, time.Second); w != 500*time.Millisecond {
			t.Fatal("idle device should start now", w)
		}
		if d, _, _ := s.Device("CUDA0"); d.Busy != 2*time.Second {
			t.Fatal(d.Busy)
		}
		_ = s.Inject(Fault{Kind: FaultDeviceLost, Device: "CUDA1"})
		if _, err := s.Occupy([]string{"CUDA0", "CUDA1"}, time.Second); !errors.Is(err, ErrDeviceLost) {
			t.Fatal(err)
		}
		if _, err := s.Occupy([]string{"nope"}, time.Second); err == nil {
			t.Fatal("unknown device accepted")
		}
	})
}
