package vdevice

import (
	"errors"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func TestEngineFaults(t *testing.T) {
	sc, err := Load([]byte(`
extends: 2x-rtx4090-pcie4
faults:
  - {kind: slow-load, model: big, factor: 3, count: 2, at: 0s}
  - {kind: hang-load, model: stuck, for: 5m, at: 0s}
  - {kind: worker-crash, model: big, afterSteps: 3}
  - {kind: worker-hang, afterSteps: 5}
  - {kind: oom, device: CUDA1, phase: decode, at: 1m}
  - {kind: oom, device: CUDA0, phase: context, model: small, at: 0s}
`))
	if err != nil {
		t.Fatal(err)
	}
	synctest.Test(t, func(t *testing.T) {
		s := MustNew(sc)
		both := []string{"CUDA0", "CUDA1"}
		for range 2 {
			if a := s.Engine("big", both, PhaseLoad); a.Slowdown != 3 || a.Hang || a.Crash {
				t.Fatalf("%+v", a)
			}
		}
		if a := s.Engine("big", both, PhaseLoad); a != (EngineAction{}) {
			t.Fatalf("slow-load fired three times: %+v", a)
		}
		if a := s.Engine("stuck", nil, PhaseLoad); !a.Hang || a.Stall != 5*time.Minute {
			t.Fatalf("%+v", a)
		}
		// Context OOM matches model and device.
		if a := s.Engine("big", both, PhaseContext); a.OOM != nil {
			t.Fatal("context oom fired for another model")
		}
		if a := s.Engine("small", []string{"CUDA1"}, PhaseContext); a.OOM != nil {
			t.Fatal("context oom fired on another device")
		}
		if a := s.Engine("small", []string{"local/vdevice/0000:01:00.0"}, PhaseContext); a.OOM == nil || !a.OOM.Injected || !errors.Is(a.OOM, ErrOutOfMemory) {
			t.Fatalf("%+v", a)
		}
		// worker-crash counts only big's steps: two of other models do not count.
		s.Engine("small", nil, PhaseDecode)
		s.Engine("small", nil, PhaseDecode)
		s.Engine("big", both, PhaseDecode)
		s.Engine("big", both, PhaseDecode)
		if a := s.Engine("big", both, PhaseDecode); a.Crash || a.Hang {
			t.Fatalf("armed fault fired at its own arming step: %+v", a)
		}
		// Armed at step 3 of big (5 steps overall, so worker-hang is armed too).
		a := s.Engine("big", both, PhaseDecode)
		if !a.Crash || !a.Hang || a.Stall != defaultStall {
			t.Fatalf("%+v", a)
		}
		time.Sleep(time.Minute)
		if a := s.Engine("small", []string{"CUDA0"}, PhaseDecode); a.OOM != nil {
			t.Fatal("decode oom on CUDA0")
		}
		if a := s.Engine("small", []string{"CUDA1"}, PhaseDecode); a.OOM == nil {
			t.Fatal("decode oom did not fire")
		}
		var kinds []string
		for _, e := range s.Trace() {
			kinds = append(kinds, e.Kind)
		}
		got := strings.Join(kinds, " ")
		want := "slow-load hang-load oom slow-load-fired slow-load-fired hang-load-fired oom-fired worker-crash worker-hang worker-crash-fired worker-hang-fired oom oom-fired"
		if got != want {
			t.Fatalf("trace\n got %s\nwant %s", got, want)
		}
	})
}

func TestThrottleAndSlowLink(t *testing.T) {
	sc, err := Load([]byte(`
extends: 2x-rtx4090-pcie4
faults:
  - {kind: throttle, device: CUDA1, factor: 0.5, at: 10s, for: 20s}
  - {kind: throttle, device: CUDA1, factor: 0.5, at: 20s}
  - {kind: slow-link, device: CUDA0, peer: CUDA1, factor: 0.25, latency: 1ms, at: 0s, for: 1m}
`))
	if err != nil {
		t.Fatal(err)
	}
	synctest.Test(t, func(t *testing.T) {
		s := MustNew(sc)
		speed := func() float64 {
			v, err := s.Speed("CUDA1")
			if err != nil {
				t.Fatal(err)
			}
			return v
		}
		if f, l := s.LinkSpeed("CUDA1", "local/vdevice/0000:01:00.0"); f != 0.25 || l != time.Millisecond {
			t.Fatal(f, l)
		}
		if l := s.Topology().Links[0]; l.Bandwidth != 25e9*0.25 || l.Latency != time.Millisecond+10*time.Microsecond {
			t.Fatalf("%+v", l)
		}
		if speed() != 1 {
			t.Fatal(speed())
		}
		time.Sleep(15 * time.Second)
		if speed() != 0.5 {
			t.Fatal(speed())
		}
		time.Sleep(10 * time.Second) // second throttle stacks
		if speed() != 0.25 {
			t.Fatal(speed())
		}
		time.Sleep(10 * time.Second) // first one ends
		if speed() != 0.5 || s.Topology().Devices[2].Speed != 0.5 {
			t.Fatal(speed())
		}
		time.Sleep(time.Minute)
		if f, l := s.LinkSpeed("CUDA0", "CUDA1"); f != 1 || l != 0 {
			t.Fatal(f, l)
		}
	})
}

func TestFaultValidation(t *testing.T) {
	base := "extends: 2x-rtx4090-pcie4\nfaults:\n  - "
	for name, f := range map[string]string{
		"throttle factor":      "{kind: throttle, device: CUDA0, factor: 2, at: 0s}",
		"throttle no factor":   "{kind: throttle, device: CUDA0, at: 0s}",
		"lose cpu":             "{kind: device-lost, device: CPU, at: 0s}",
		"slow-load factor":     "{kind: slow-load, factor: 0.5, at: 0s}",
		"slow-link no peer":    "{kind: slow-link, device: CUDA0, factor: 0.5, at: 0s}",
		"slow-link both ends":  "{kind: slow-link, device: CUDA0, node: local, peer: CUDA1, factor: 0.5, at: 0s}",
		"slow-link nothing":    "{kind: slow-link, device: CUDA0, peer: CUDA1, at: 0s}",
		"slow-link bad peer":   "{kind: slow-link, device: CUDA0, peer: CUDA7, factor: 0.5, at: 0s}",
		"crash phase":          "{kind: worker-crash, phase: context, at: 0s}",
		"crash device":         "{kind: worker-crash, device: CUDA0, at: 0s}",
		"oom phase":            "{kind: oom, device: CUDA0, phase: prefill, at: 0s}",
		"load oom model":       "{kind: oom, device: CUDA0, model: m, at: 0s}",
		"lost with factor":     "{kind: device-lost, device: CUDA0, factor: 0.5, at: 0s}",
		"three triggers":       "{kind: worker-crash, at: 0s, afterAllocs: 1, afterSteps: 1}",
		"steps and allocs":     "{kind: worker-crash, afterAllocs: 1, afterSteps: 1}",
		"negative latency":     "{kind: slow-link, device: CUDA0, peer: CUDA1, latency: -1s, at: 0s}",
		"external with model":  "{kind: external-alloc, device: CUDA0, bytes: 1GiB, model: m, at: 0s}",
		"pressure with factor": "{kind: host-pressure, bytes: 1GiB, factor: 0.5, at: 0s}",
	} {
		if _, err := Load([]byte(base + f)); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := Load([]byte(base + "{kind: slow-link, node: local, peer: CUDA1, latency: 2ms, afterSteps: 9}")); err != nil {
		t.Fatal(err)
	}
	if _, err := Load([]byte("extends: cpu-laptop-16g\noutput: {min: 9, max: 3}")); err == nil {
		t.Fatal("bad output range accepted")
	}
	o := &OutputLength{Min: 4, Max: 6}
	seen := map[int]bool{}
	for h := range uint64(64) {
		n := o.Length(1, h)
		if n < 4 || n > 6 || n != o.Length(1, h) {
			t.Fatal(n)
		}
		seen[n] = true
	}
	if len(seen) != 3 || (*OutputLength)(nil).Length(1, 2) != -1 {
		t.Fatal(seen)
	}
}

func TestNodeFaults(t *testing.T) {
	sc, err := Load([]byte(`
extends: 4x-mac-studio-tb5
faults:
  - {kind: node-leave, node: mac2, at: 1m, for: 2m}
  - {kind: partition, node: mac1, peer: mac3, at: 5m, for: 1m}
`))
	if err != nil {
		t.Fatal(err)
	}
	synctest.Test(t, func(t *testing.T) {
		s := MustNew(sc)
		links := len(s.Topology().Links)
		if _, err := s.Alloc("mac2/MTL0", uint64(GiB), "m"); err != nil {
			t.Fatal(err)
		}
		time.Sleep(time.Minute)
		topo := s.Topology()
		if topo.Epoch != 1 || len(topo.Nodes) != 3 || slices.ContainsFunc(topo.Devices, func(d DeviceState) bool { return d.Node == "mac2" }) {
			t.Fatalf("mac2 still present: %+v", topo)
		}
		if len(topo.Links) >= links {
			t.Fatalf("links to mac2 kept: %d of %d", len(topo.Links), links)
		}
		if _, err := s.Alloc("mac2/CPU", 1, "m"); !errors.Is(err, ErrDeviceLost) {
			t.Fatal(err)
		}
		if _, _, err := s.Host("mac2"); !errors.Is(err, ErrNodeGone) {
			t.Fatal(err)
		}
		if _, err := s.Occupy([]string{"mac1/MTL0", "mac2/MTL0"}, time.Millisecond); !errors.Is(err, ErrDeviceLost) {
			t.Fatal(err)
		}
		time.Sleep(2 * time.Minute) // joins back, empty
		if d, lost, _ := s.Device("mac2/MTL0"); lost || d.UsedBytes != 0 || s.Epoch() != 2 {
			t.Fatalf("%+v lost=%v epoch=%d", d, lost, s.Epoch())
		}
		time.Sleep(2 * time.Minute)
		if _, err := s.Occupy([]string{"mac1/MTL0", "mac3/MTL0"}, time.Millisecond); !errors.Is(err, ErrUnreachable) {
			t.Fatal("partitioned nodes worked together:", err)
		}
		if _, err := s.Occupy([]string{"mac1/MTL0", "mac2/MTL0"}, time.Millisecond); err != nil {
			t.Fatal(err)
		}
		for _, l := range s.Topology().Links {
			if (strings.HasPrefix(l.A, "mac1") && strings.HasPrefix(l.B, "mac3")) || (strings.HasPrefix(l.A, "mac3") && strings.HasPrefix(l.B, "mac1")) {
				t.Fatalf("partitioned link listed: %+v", l)
			}
		}
		time.Sleep(time.Minute)
		if _, err := s.Occupy([]string{"mac1/MTL0", "mac3/MTL0"}, time.Millisecond); err != nil || s.Epoch() != 4 {
			t.Fatal(err, s.Epoch())
		}
	})
	for _, bad := range []string{
		"{kind: node-leave, at: 0s}",
		"{kind: node-leave, node: nowhere, at: 0s}",
		"{kind: partition, node: mac1, at: 0s}",
		"{kind: partition, node: mac1, peer: mac1, at: 0s}",
		"{kind: node-join, node: mac1, for: 1m, at: 0s}",
	} {
		if _, err := Load([]byte("extends: 4x-mac-studio-tb5\nfaults:\n  - " + bad)); err == nil {
			t.Errorf("%s accepted", bad)
		}
	}
}

func TestNodeJoinKeepsDeviceFaults(t *testing.T) {
	sc, err := Load([]byte(`
extends: 2x-rtx4090-pcie4
faults:
  - {kind: device-lost, device: CUDA0, at: 1s}
  - {kind: device-lost, device: CUDA1, at: 1s, for: 2s}
  - {kind: node-leave, node: local, at: 2s, for: 3s}
`))
	if err != nil {
		t.Fatal(err)
	}
	synctest.Test(t, func(t *testing.T) {
		s := MustNew(sc)
		time.Sleep(4 * time.Second) // CUDA1's return comes while the node is away
		if _, lost, _ := s.Device("CUDA1"); !lost {
			t.Fatal("CUDA1 returned on a gone node")
		}
		time.Sleep(2 * time.Second) // node joins
		if _, lost, _ := s.Device("CUDA0"); !lost {
			t.Fatal("node-join revived a device lost for good")
		}
		if _, lost, _ := s.Device("CUDA1"); lost {
			t.Fatal("CUDA1 did not come back with its node")
		}
		if _, lost, _ := s.Device("CPU"); lost {
			t.Fatal("CPU did not come back with its node")
		}
	})
}
