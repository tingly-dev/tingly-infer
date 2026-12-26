package runtime

import (
	"context"
	"os"
	"sync"
	"sync/atomic"
	"time"

	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
)

// MemoryPressurePolicy configures reaction to OS memory pressure. Percentages
// are of total host memory. Zero values are invalid when Enabled is true;
// start from DefaultMemoryPressurePolicy and override fields. Enabled=false
// (YAML `memoryPressure: off`, flag `-memory-pressure=off`) disables the
// monitor completely. CriticalPercent 0 disables the critical level, so
// Persistent and Preload models are never unloaded by pressure.
type MemoryPressurePolicy struct {
	Enabled         bool
	LowPercent      float64
	HighPercent     float64
	CriticalPercent float64
	Interval        time.Duration
	Cooldown        time.Duration
	// VDevice reads host memory from a simulated machine (a vdevice profile,
	// scenario file or registered name; its first node) instead of the OS,
	// so host-pressure faults drive the controller. Experimental.
	VDevice string
}

// DefaultMemoryPressurePolicy returns the conservative local default: act
// below 10% available RAM, resume normal above 20%, and allow protected idle
// models to unload only below 5%. Sampling every 5s is a cheap procfs/sysctl
// read; a 30s cooldown bounds repeated actions so pressure cannot thrash.
func DefaultMemoryPressurePolicy() MemoryPressurePolicy {
	c := memory.DefaultConfig()
	return MemoryPressurePolicy{
		Enabled: c.Enabled, LowPercent: c.LowPercent, HighPercent: c.HighPercent,
		CriticalPercent: c.CriticalPercent, Interval: c.Interval, Cooldown: c.Cooldown,
	}
}

func (p MemoryPressurePolicy) config() memory.Config {
	return memory.Config{
		Enabled: p.Enabled, LowPercent: p.LowPercent, HighPercent: p.HighPercent,
		CriticalPercent: p.CriticalPercent, Interval: p.Interval, Cooldown: p.Cooldown,
	}
}

// Validate rejects thresholds that break hysteresis or sampling bounds. A
// disabled policy is valid regardless of the other fields.
func (p MemoryPressurePolicy) Validate() error { return p.config().Validate() }

// MemoryPressureStatus is the /healthz and /metrics view of the OS memory
// pressure monitor. It never carries model paths or prompt data.
type MemoryPressureStatus struct {
	Enabled             bool        `json:"enabled"`
	State               string      `json:"state"`
	AvailableBytes      uint64      `json:"available_bytes,omitempty"`
	TotalBytes          uint64      `json:"total_bytes,omitempty"`
	AvailablePercent    float64     `json:"available_percent,omitempty"`
	LowPercent          float64     `json:"low_percent,omitempty"`
	HighPercent         float64     `json:"high_percent,omitempty"`
	CriticalPercent     float64     `json:"critical_percent,omitempty"`
	Interval            string      `json:"interval,omitempty"`
	Cooldown            string      `json:"cooldown,omitempty"`
	LastProbe           time.Time   `json:"last_probe,omitempty"`
	LastAction          time.Time   `json:"last_action,omitempty"`
	Actions             uint64      `json:"actions"`
	ProbeErrors         uint64      `json:"probe_errors"`
	Transitions         uint64      `json:"transitions"`
	UnloadsPressure     uint64      `json:"unloads_pressure"`
	UnloadsCritical     uint64      `json:"unloads_critical"`
	PrefixEvictions     uint64      `json:"prefix_evictions"`
	OffloadedEvictions  uint64      `json:"offloaded_evictions"`
	OffloadedBytesFreed uint64      `json:"offloaded_bytes_freed"`
	PSI                 *memory.PSI `json:"psi,omitempty"`
	OSPressure          string      `json:"os_pressure,omitempty"`
	Error               string      `json:"error,omitempty"`
}

type pressureCounters struct {
	unloadsPressure     atomic.Uint64
	unloadsCritical     atomic.Uint64
	prefixEvictions     atomic.Uint64
	offloadedEvictions  atomic.Uint64
	offloadedBytesFreed atomic.Uint64
}

type memoryPressureRunner struct {
	m       *Manager
	probe   memory.Probe
	ctrl    *memory.Controller
	cfg     memory.Config
	launch  bool
	stopCh  chan struct{}
	done    chan struct{}
	stopOne sync.Once
	counter pressureCounters
}

func newMemoryPressureRunner(m *Manager, cfg memory.Config, probe memory.Probe, launch bool) (*memoryPressureRunner, error) {
	ctrl, err := memory.NewController(cfg)
	if err != nil {
		return nil, err
	}
	return &memoryPressureRunner{
		m: m, probe: probe, ctrl: ctrl, cfg: cfg, launch: launch && cfg.Enabled && probe != nil,
		stopCh: make(chan struct{}), done: make(chan struct{}),
	}, nil
}

func (r *memoryPressureRunner) start() {
	if !r.launch {
		return
	}
	go func() {
		defer close(r.done)
		r.tick(time.Now())
		ticker := time.NewTicker(r.cfg.Interval)
		defer ticker.Stop()
		for {
			select {
			case <-r.stopCh:
				return
			case now := <-ticker.C:
				r.tick(now)
			}
		}
	}()
}

func (r *memoryPressureRunner) stop() {
	if !r.launch {
		return
	}
	r.stopOne.Do(func() {
		close(r.stopCh)
		<-r.done
	})
}

func (r *memoryPressureRunner) tick(now time.Time) {
	reading, err := r.probe.Read()
	if err != nil {
		r.ctrl.Fail(now, err)
		return
	}
	decision := r.ctrl.Observe(reading, now)
	if decision.Act {
		r.m.relieveMemoryPressure(decision, r)
	}
}

func (r *memoryPressureRunner) status() MemoryPressureStatus {
	s := r.ctrl.Status()
	return MemoryPressureStatus{
		Enabled: s.Enabled, State: string(s.State),
		AvailableBytes: s.AvailableBytes, TotalBytes: s.TotalBytes, AvailablePercent: s.AvailablePercent,
		LowPercent: s.LowPercent, HighPercent: s.HighPercent, CriticalPercent: s.CriticalPercent,
		Interval: s.Interval, Cooldown: s.Cooldown,
		LastProbe: s.LastProbe, LastAction: s.LastAction,
		Actions: s.Actions, ProbeErrors: s.ProbeErrors, Transitions: s.Transitions,
		UnloadsPressure: r.counter.unloadsPressure.Load(), UnloadsCritical: r.counter.unloadsCritical.Load(),
		PrefixEvictions: r.counter.prefixEvictions.Load(), OffloadedEvictions: r.counter.offloadedEvictions.Load(),
		OffloadedBytesFreed: r.counter.offloadedBytesFreed.Load(),
		PSI:                 s.PSI, OSPressure: s.OSPressure, Error: s.Error,
	}
}

// SetMemoryPressure configures and starts OS memory pressure monitoring. Call
// it after building the Manager and before serving; a later call replaces and
// stops the previous monitor. A disabled policy stops monitoring and reports
// state "off". Monitoring only unloads idle model replicas plus idle prefix
// and host-offloaded KV; live explicit sessions are kept, but an explicit
// session whose KV was offloaded into host RAM becomes stale when pressure
// releases that copy.
func (m *Manager) SetMemoryPressure(p MemoryPressurePolicy) error {
	var probe memory.Probe
	if p.VDevice != "" && p.Enabled {
		s, err := vdev.Shared(p.VDevice)
		if err != nil {
			return err
		}
		probe = vdev.Probe(s, "")
	}
	_, err := m.configureMemoryPressure(p, probe, true)
	return err
}

// configureMemoryPressure builds a runner, installs it and optionally starts
// its loop. Tests pass launch=false and drive tick directly for determinism.
func (m *Manager) configureMemoryPressure(p MemoryPressurePolicy, probe memory.Probe, launch bool) (*memoryPressureRunner, error) {
	cfg := p.config()
	if cfg.Enabled && probe == nil {
		probe = memory.NewProbe()
	}
	runner, err := newMemoryPressureRunner(m, cfg, probe, launch)
	if err != nil {
		return nil, err
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil, ErrClosed
	}
	m.pressureMu.Lock()
	old := m.pressure
	m.pressure = runner
	m.pressureMu.Unlock()
	// Start while holding m.mu so Close cannot observe the new runner between
	// installation and launch (stop before start would wait on a done channel
	// that only a launched loop closes).
	runner.start()
	m.mu.Unlock()
	if old != nil {
		old.stop()
	}
	return runner, nil
}

// MemoryPressureStatus reports the current OS memory pressure monitor state.
// A Manager without a configured monitor reports state "off".
func (m *Manager) MemoryPressureStatus() MemoryPressureStatus {
	m.pressureMu.Lock()
	r := m.pressure
	m.pressureMu.Unlock()
	if r == nil {
		return MemoryPressureStatus{State: string(memory.StateOff)}
	}
	return r.status()
}

func (m *Manager) stopPressure() {
	m.pressureMu.Lock()
	r := m.pressure
	m.pressureMu.Unlock()
	if r != nil {
		r.stop()
	}
}

// relieveMemoryPressure applies one pressure relief round: idle prefix caches
// and host-resident offloaded KV are dropped first, then the least recently
// used idle replicas are unloaded until claimed relief reaches the high
// watermark. Serving replicas are never unloaded, and Persistent or Preload
// replicas are skipped below the critical level.
func (m *Manager) relieveMemoryPressure(d memory.Decision, r *memoryPressureRunner) {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return
	}
	var prefixEvicted, offloadedEvicted int
	var offloadedBytes int64
	for _, e := range m.all {
		if e.ep == nil || e.ep.remote != nil {
			// Isolated replicas keep their KV in the worker process; the host
			// cannot inspect or flush it. Unloading the idle model releases it.
			continue
		}
		if e.ep.prefixes != nil {
			prefixEvicted += e.ep.prefixes.FlushIdle()
		}
		if e.ep.tier != nil {
			n, bytes := e.ep.tier.DropHost()
			offloadedEvicted += n
			offloadedBytes += bytes
		}
	}
	m.mu.Unlock()
	if prefixEvicted > 0 {
		r.counter.prefixEvictions.Add(uint64(prefixEvicted))
	}
	if offloadedEvicted > 0 {
		r.counter.offloadedEvictions.Add(uint64(offloadedEvicted))
	}
	if offloadedBytes > 0 {
		r.counter.offloadedBytesFreed.Add(uint64(offloadedBytes))
	}

	// Re-read after releasing caches so model unloads only happen if memory is
	// still below the recovery target. A fresh probe reading that changed is
	// authoritative; only add the released bytes as a lower bound when the
	// probe has not moved yet (or failed), so the estimate can never mask a
	// lower fresh reading.
	available, total, high := d.Reading.Available, d.Reading.Total, d.HighPercent
	applyEstimate := true
	var freshReading memory.Reading
	haveFresh := false
	if fresh, err := r.probe.Read(); err == nil && fresh.Total > 0 {
		freshReading, haveFresh = fresh, true
		available, total = fresh.Available, fresh.Total
		applyEstimate = fresh.Available == d.Reading.Available && fresh.Total == d.Reading.Total
	}
	// A critical decision that recovers into the pressure band after cache
	// release must not unload Persistent/Preload replicas: only stay critical
	// while the fresh reading is still below the critical threshold.
	level := d.Level
	if haveFresh && level == memory.StateCritical && r.cfg.CriticalPercent > 0 {
		if pct, ok := freshReading.AvailablePercent(); !ok || pct >= r.cfg.CriticalPercent && freshReading.OSPressure != "critical" {
			level = memory.StatePressure
		}
	}
	if available > total {
		available = total
	}
	if applyEstimate && offloadedBytes > 0 {
		estimated := d.Reading.Available
		if estimated > total {
			estimated = total
		}
		if uint64(offloadedBytes) >= total-estimated {
			estimated = total
		} else {
			estimated += uint64(offloadedBytes)
		}
		if estimated > available {
			available = estimated
		}
	}
	if total == 0 || high <= 0 || available >= total {
		applog.Debug(context.Background(), "memory_pressure_action", "level", string(level),
			"available_percent", d.AvailablePercent, "prefix_evicted", prefixEvicted,
			"offloaded_evicted", offloadedEvicted, "offloaded_bytes", offloadedBytes)
		return
	}
	targetFloat := float64(total) * high / 100
	target := uint64(targetFloat)
	if targetFloat >= float64(total) {
		target = total
	}
	if available >= target {
		applog.Info(context.Background(), "memory_pressure_action", "level", string(level),
			"available_percent", d.AvailablePercent, "prefix_evicted", prefixEvicted,
			"offloaded_evicted", offloadedEvicted, "offloaded_bytes", offloadedBytes)
		return
	}
	need := target - available
	var freed uint64
	var unloaded []string
	for freed < need {
		victim := m.nextPressureVictim(level)
		if victim == nil {
			break
		}
		size := pressureFootprint(victim)
		id, ok := m.unloadIdleForPressure(victim, level)
		if !ok {
			continue
		}
		unloaded = append(unloaded, id)
		if level == memory.StateCritical {
			r.counter.unloadsCritical.Add(1)
		} else {
			r.counter.unloadsPressure.Add(1)
		}
		if size == 0 {
			// Unknown footprint: unload at most one replica per round so a
			// missing/unresolvable path cannot drain every idle model at once.
			break
		}
		if size > ^uint64(0)-freed {
			freed = ^uint64(0)
		} else {
			freed += size
		}
	}
	fields := []any{"level", string(level), "available_percent", d.AvailablePercent,
		"prefix_evicted", prefixEvicted, "offloaded_evicted", offloadedEvicted,
		"offloaded_bytes", offloadedBytes, "unloaded", unloaded}
	if prefixEvicted+offloadedEvicted+len(unloaded) > 0 {
		applog.Info(context.Background(), "memory_pressure_action", fields...)
	} else {
		applog.Debug(context.Background(), "memory_pressure_action", fields...)
	}
}

// pressureCandidate reports whether e is a loaded, idle replica that pressure
// relief may unload. Serving (leased), loading, unloading, held-by-reload and
// removed replicas are never candidates. Protected replicas are only
// candidates at the critical level.
func pressureCandidate(e *managed, level memory.PressureState) bool {
	if e.ep == nil || e.pending != nil || e.unloading || e.status.Leases != 0 || e.hold != nil {
		return false
	}
	if e.svc == nil || e.svc.removed {
		return false
	}
	if level != memory.StateCritical && (e.svc.config.Persistent || e.svc.config.Preload) {
		return false
	}
	return true
}

func pressureModelLess(a, b *managed) bool {
	if a.svc.config.ID != b.svc.config.ID {
		return a.svc.config.ID < b.svc.config.ID
	}
	return a.index < b.index
}

// nextPressureVictim requires no lock and returns the least recently used
// candidate, or nil.
func (m *Manager) nextPressureVictim(level memory.PressureState) *managed {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil
	}
	var best *managed
	for _, e := range m.all {
		if !pressureCandidate(e, level) {
			continue
		}
		if best == nil || e.status.LastRelease.Before(best.status.LastRelease) ||
			e.status.LastRelease.Equal(best.status.LastRelease) && pressureModelLess(e, best) {
			best = e
		}
	}
	return best
}

// unloadIdleForPressure rechecks e under the lifecycle gate and unloads it.
// It returns false when the replica became busy or left the candidate set, or
// when the backend close failed; the latter is still detached by retire, but
// callers must not credit its footprint as freed memory.
func (m *Manager) unloadIdleForPressure(e *managed, level memory.PressureState) (string, bool) {
	m.gate.Lock()
	defer m.gate.Unlock()
	m.mu.Lock()
	if m.closed || !pressureCandidate(e, level) {
		m.mu.Unlock()
		return "", false
	}
	id := e.svc.config.ID
	if err := m.retire(e); err != nil { // requires gate and mu, returns with mu unlocked
		return id, false
	}
	return id, true
}

// pressureFootprint estimates how much host memory unloading e can release
// from the checkpoint's file sizes. It is a conservative upper bound (shared
// mappings and GPU-resident weights may make the real release smaller).
func pressureFootprint(e *managed) uint64 {
	if e.svc == nil {
		return 0
	}
	var total uint64
	add := func(path string) {
		if path == "" {
			return
		}
		if st, err := os.Stat(path); err == nil && st.Mode().IsRegular() && st.Size() > 0 {
			total += uint64(st.Size())
		}
	}
	if e.svc.image != nil {
		for _, f := range e.svc.image.Files {
			if f.Size > 0 {
				total += uint64(f.Size)
			}
		}
		return total
	}
	if e.svc.speech != nil {
		if e.svc.speech.Size > 0 {
			total += uint64(e.svc.speech.Size)
		}
		return total
	}
	add(e.svc.config.Path)
	add(e.svc.config.Options.MMProj)
	for _, a := range e.svc.config.Options.Adapters {
		add(a.Path)
	}
	return total
}
