package sim

import (
	"context"
	"errors"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

func withFaults(sc vdevice.Scenario, faults ...vdevice.Fault) vdevice.Scenario {
	sc.Faults = faults
	return sc
}

func at(d time.Duration) *vdevice.Duration { v := vdevice.Duration(d); return &v }

func discard(sampling.Result) error { return nil }

// TestBatchingGain: four concurrent decodes share each step's weight read,
// so a batched engine finishes much sooner than one that takes turns, and
// exactly as the batched cost model says.
func TestBatchingGain(t *testing.T) {
	spec := fixtureSpec(t)
	run := func(batch bool) time.Duration {
		var took time.Duration
		synctest.Test(t, func(t *testing.T) {
			s := vdevice.MustNew(oneCard())
			e := load(t, s, spec, Config{Batch: batch})
			start := time.Now()
			var wg sync.WaitGroup
			for range 4 {
				wg.Go(func() {
					if _, err := e.Chat.Decode(t.Context(), prompt(100), 16, nil, generation.Sampling{}, discard); err != nil {
						t.Error(err)
					}
				})
			}
			wg.Wait()
			took = time.Since(start)
		})
		return took
	}
	serial, batched := run(false), run(true)
	if !(batched*2 < serial) {
		t.Fatalf("batched %v vs serial %v: no batching gain", batched, serial)
	}
	// Same prompts: one merged prefill step of four lanes, then 16 decode
	// steps of four lanes each.
	w := newWorkload(spec, 1e9, "")
	segs := []segment{{frac: 1, bw: 100e9, flops: 100e12}}
	pre := lane{n: 100}
	want := max(gather, w.step(segs, []lane{pre, pre, pre, pre}))
	for i := range 16 {
		d := lane{n: 1, past: 100 + i, decode: true}
		want += max(gather, w.step(segs, []lane{d, d, d, d}))
	}
	if batched != want {
		t.Fatalf("batched took %v, want %v", batched, want)
	}
}

func TestThrottleSlowsDecode(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(withFaults(oneCard(), vdevice.Fault{Kind: vdevice.FaultThrottle, Device: "CUDA0", Factor: 0.5, At: at(time.Hour)}))
		e := load(t, s, spec, Config{})
		step := func() time.Duration {
			start := time.Now()
			if _, err := e.Chat.Decode(t.Context(), prompt(10), 1, nil, generation.Sampling{}, discard); err != nil {
				t.Fatal(err)
			}
			return time.Since(start)
		}
		before := step()
		time.Sleep(time.Hour)
		if after := step(); after < 2*before-time.Microsecond || after > 2*before+time.Microsecond {
			t.Fatalf("throttled %v, before %v", after, before)
		}
	})
}

func TestSlowLinkCostsTime(t *testing.T) {
	spec := fixtureSpec(t)
	two := vdevice.MustProfile("2x-rtx4090-pcie4")
	measure := func(sc vdevice.Scenario) time.Duration {
		var took time.Duration
		synctest.Test(t, func(t *testing.T) {
			s := vdevice.MustNew(sc)
			e := load(t, s, spec, Config{Devices: []string{"CUDA0", "CUDA1"}, Shares: []uint64{1 << 30, 1 << 30}})
			start := time.Now()
			if _, err := e.Chat.Decode(t.Context(), prompt(2000), 1, nil, generation.Sampling{}, discard); err != nil {
				t.Fatal(err)
			}
			took = time.Since(start)
		})
		return took
	}
	base := measure(two)
	slow := measure(withFaults(two, vdevice.Fault{Kind: vdevice.FaultSlowLink, Device: "CUDA0", Peer: "CUDA1", Factor: 0.01, Latency: vdevice.Duration(5 * time.Millisecond), At: at(0)}))
	if slow < base+10*time.Millisecond {
		t.Fatalf("slow link %v, base %v", slow, base)
	}
}

func TestEngineFaultsInProcess(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(withFaults(oneCard(),
			vdevice.Fault{Kind: vdevice.FaultSlowLoad, Model: "m", Factor: 4, At: at(0)},
			vdevice.Fault{Kind: vdevice.FaultWorkerCrash, Model: "m", AfterSteps: 3},
			vdevice.Fault{Kind: vdevice.FaultOOM, Device: "CUDA0", Phase: vdevice.PhaseContext, At: at(time.Hour)},
			vdevice.Fault{Kind: vdevice.FaultWorkerHang, Model: "m", At: at(2 * time.Hour), For: vdevice.Duration(time.Minute)},
		))
		start := time.Now()
		e := load(t, s, spec, Config{Tag: "m"})
		if got := time.Since(start); got != 4*(time.Second+deviceInit) {
			t.Fatal("slow load took", got)
		}
		// Prefill + 2 tokens = 3 steps arm the crash, which fires at the 4th.
		_, err := e.Chat.Decode(t.Context(), prompt(10), 5, nil, generation.Sampling{}, discard)
		if !errors.Is(err, ErrCrashed) || !errors.Is(err, contracts.ErrBackend) {
			t.Fatal(err)
		}
		if _, err := e.Chat.Decode(t.Context(), prompt(10), 2, nil, generation.Sampling{}, discard); err != nil {
			t.Fatal("crash fired twice:", err)
		}
		time.Sleep(time.Hour)
		if _, err := e.Chat.Decode(t.Context(), prompt(10), 2, e.NewState(), generation.Sampling{}, discard); err == nil || !errors.Is(err, vdevice.ErrOutOfMemory) && !errors.Is(err, contracts.ErrBackend) {
			t.Fatal("context oom:", err)
		}
		time.Sleep(time.Hour)
		start = time.Now()
		if _, err := e.Chat.Decode(t.Context(), prompt(10), 2, nil, generation.Sampling{}, discard); !errors.Is(err, ErrHung) {
			t.Fatal(err)
		}
		if got := time.Since(start); got != time.Minute {
			t.Fatal("hang lasted", got)
		}
		// In process a hang gives way to cancellation.
		s.Inject(vdevice.Fault{Kind: vdevice.FaultWorkerHang, Model: "m"})
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		if _, err := e.Chat.Decode(ctx, prompt(10), 2, nil, generation.Sampling{}, discard); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatal(err)
		}
	})
}

func TestWorkerCrashExits(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(withFaults(oneCard(), vdevice.Fault{Kind: vdevice.FaultWorkerCrash, Phase: vdevice.PhaseLoad, At: at(0)}))
		code := -1
		cfg := Config{Sim: s, Devices: []string{"CUDA0"}, Shares: []uint64{1 << 30}, FileBytes: 1e9, Layers: 24, OffloadLayers: -1, Context: 4096,
			Worker: true, Accounted: true, Exit: func(c int) { code = c }}
		if _, err := Load(spec, cfg); err == nil || code != CrashExitCode {
			t.Fatal(code, err)
		}
		if d, _, _ := s.Device("CUDA0"); d.UsedBytes != 0 {
			t.Fatal("an accounted worker allocated", d.UsedBytes)
		}
		cfg.Sim, cfg.Exit = vdevice.MustNew(oneCard()), nil
		e, err := Load(spec, cfg)
		if err != nil || e.Memory != nil {
			t.Fatal("an accounted engine reports no measurement of its own", err)
		}
	})
}

func TestOutputLength(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		sc := oneCard()
		sc.Output = &vdevice.OutputLength{Min: 3, Max: 5}
		e := load(t, vdevice.MustNew(sc), spec, Config{})
		for i := range 10 {
			n := 0
			if _, err := e.Chat.Decode(t.Context(), prompt(10+i), 100, nil, generation.Sampling{}, func(sampling.Result) error { n++; return nil }); err != nil {
				t.Fatal(err)
			}
			if n < 3 || n > 5 {
				t.Fatal(n)
			}
		}
	})
}

func TestChargeForIsolatedHost(t *testing.T) {
	s := vdevice.MustNew(oneCard())
	release, mem, err := Charge(Config{Sim: s, Devices: []string{"CUDA0"}, Shares: []uint64{3 << 30}, HostBytes: 1 << 30, Tag: "w"})
	if err != nil {
		t.Fatal(err)
	}
	if len(mem) != 1 || mem[0].FreeBefore-mem[0].FreeAfter != 3<<30 {
		t.Fatalf("%+v", mem)
	}
	if d, _, _ := s.Device("CUDA0"); d.UsedBytes != 3<<30 {
		t.Fatal(d.UsedBytes)
	}
	release()
	release()
	if d, _, _ := s.Device("CUDA0"); d.UsedBytes != 0 {
		t.Fatal(d.UsedBytes)
	}
	if _, _, err := Charge(Config{Sim: s, Devices: []string{"CUDA0"}, Shares: []uint64{9 << 30}}); !errors.Is(err, contracts.ErrBackend) {
		t.Fatal(err)
	}
}

// A sequence cancelled before its batch step runs adds no cost to it.
func TestBatchDropsCancelledLanes(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(oneCard())
		e := &engine{cfg: Config{Sim: s, Batch: true}, work: newWorkload(spec, 1e9, ""),
			segs: []segment{{id: "local/vdevice/cuda0", frac: 1, bw: 100e9, flops: 100e12}}, ids: []string{"local/vdevice/cuda0"}}
		e.batch.e = e
		big := lane{n: 4000}
		done, cancel := context.WithCancel(t.Context())
		cancel()
		start := time.Now()
		var wg sync.WaitGroup
		wg.Go(func() {
			if err := e.batch.join(t.Context(), lane{n: 10}); err != nil {
				t.Error(err)
			}
		})
		wg.Go(func() {
			if err := e.batch.join(done, big); !errors.Is(err, context.Canceled) {
				t.Error(err)
			}
		})
		wg.Wait()
		want := max(gather, e.work.step(e.segs, []lane{{n: 10}}))
		if got := time.Since(start); got != want {
			t.Fatalf("took %v, want %v (cancelled lane charged)", got, want)
		}
	})
}
