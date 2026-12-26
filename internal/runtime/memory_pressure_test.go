package runtime

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/memory"
)

type fakePressureProbe struct {
	mu      sync.Mutex
	reading memory.Reading
	queue   []memory.Reading
	err     error
	reads   int
}

func (p *fakePressureProbe) set(available, total uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.reading = memory.Reading{Available: available, Total: total}
}

// script queues successive readings, consumed before the steady reading.
func (p *fakePressureProbe) script(readings ...memory.Reading) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.queue = append(p.queue, readings...)
}

func (p *fakePressureProbe) Read() (memory.Reading, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.reads++
	if len(p.queue) > 0 {
		r := p.queue[0]
		p.queue = p.queue[1:]
		return r, p.err
	}
	return p.reading, p.err
}

func pressurePolicy() MemoryPressurePolicy {
	return MemoryPressurePolicy{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: time.Second, Cooldown: 30 * time.Second}
}

func loadTestModel(t *testing.T, m *Manager, id string) *managed {
	t.Helper()
	e := m.one(id)
	if _, err := m.acquire(t.Context(), e); err != nil {
		t.Fatal(err)
	}
	m.release(e)
	return e
}

func sizedModelFile(t *testing.T, size int) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, bytes.Repeat([]byte{'a'}, size), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestMemoryPressureUnloadsLRUIdleOnlyAndProtectsSticky(t *testing.T) {
	m := fakeManager(t, 0, "a", "b", "c", "sticky")
	defer m.Close()
	base := time.Unix(100, 0)
	path := sizedModelFile(t, 60)
	for i, id := range []string{"a", "b", "c", "sticky"} {
		e := loadTestModel(t, m, id)
		e.svc.config.Path = path
		e.status.LastRelease = base.Add(time.Duration(i) * time.Second)
	}
	m.one("sticky").svc.config.Persistent = true

	probe := &fakePressureProbe{}
	probe.set(90, 1000) // 9% < 10% low; target 20% = 200 bytes, need 110
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(time.Unix(1000, 0))

	status := m.Status()
	if status["a"].State != "registered" || status["b"].State != "registered" {
		t.Fatalf("oldest idle models not unloaded: %+v", status)
	}
	if status["c"].State != "idle" || status["sticky"].State != "idle" {
		t.Fatalf("unloaded past target or ignored sticky: %+v", status)
	}
	ps := m.MemoryPressureStatus()
	if ps.State != "pressure" || ps.UnloadsPressure != 2 || ps.UnloadsCritical != 0 || ps.Actions != 1 {
		t.Fatalf("pressure status: %+v", ps)
	}
}

func TestMemoryPressureProtectsStickyUntilCritical(t *testing.T) {
	m := fakeManager(t, 0, "sticky", "idle")
	defer m.Close()
	base := time.Unix(200, 0)
	path := sizedModelFile(t, 100)
	sticky := loadTestModel(t, m, "sticky")
	sticky.svc.config.Path = path
	sticky.svc.config.Persistent = true
	sticky.status.LastRelease = base
	idle := loadTestModel(t, m, "idle")
	idle.svc.config.Path = path
	idle.status.LastRelease = base.Add(time.Second)

	probe := &fakePressureProbe{}
	probe.set(90, 1000) // pressure, need 110: only the 100-byte idle model is eligible
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(base.Add(10 * time.Second))
	if s := m.Status(); s["idle"].State != "registered" || s["sticky"].State != "idle" {
		t.Fatalf("pressure level must keep sticky: %+v", s)
	}
	if ps := m.MemoryPressureStatus(); ps.UnloadsPressure != 1 || ps.UnloadsCritical != 0 {
		t.Fatalf("counters: %+v", ps)
	}
	// Crossing the critical watermark escalates immediately (inside cooldown)
	// and may now unload the idle sticky model.
	probe.set(40, 1000)
	runner.tick(base.Add(11 * time.Second))
	if s := m.Status(); s["sticky"].State != "registered" {
		t.Fatalf("critical did not unload sticky: %+v", s)
	}
	if ps := m.MemoryPressureStatus(); ps.State != "critical" || ps.UnloadsCritical != 1 || ps.UnloadsPressure != 1 {
		t.Fatalf("critical counters: %+v", ps)
	}
}

func TestMemoryPressureNeverUnloadsServingModel(t *testing.T) {
	m := fakeManager(t, 0, "busy", "idle")
	defer m.Close()
	base := time.Unix(300, 0)
	path := sizedModelFile(t, 100)
	busy := m.one("busy")
	busy.svc.config.Path = path
	// Keep a lease on busy while loading idle.
	if _, err := m.acquire(t.Context(), busy); err != nil {
		t.Fatal(err)
	}
	busy.status.LastRelease = base // oldest, but serving
	idle := loadTestModel(t, m, "idle")
	idle.svc.config.Path = path
	idle.status.LastRelease = base.Add(time.Second)

	probe := &fakePressureProbe{}
	probe.set(90, 1000)
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(base.Add(10 * time.Second))
	if s := m.Status(); s["busy"].State != "running" || s["busy"].Unloads != 0 || s["idle"].State != "registered" {
		t.Fatalf("serving model was unloaded or idle kept: %+v", s)
	}
	// Even at critical, a serving model is never unloaded.
	probe.set(40, 1000)
	runner.tick(base.Add(11 * time.Second))
	if s := m.Status(); s["busy"].State != "running" || s["busy"].Unloads != 0 {
		t.Fatalf("critical unloaded a serving model: %+v", s)
	}
	if ps := m.MemoryPressureStatus(); ps.UnloadsPressure != 1 || ps.UnloadsCritical != 0 || ps.State != "critical" {
		t.Fatalf("counters: %+v", ps)
	}
	m.release(busy)
}

type pressureKV struct{ tokens []int }

func (k *pressureKV) Dispose()            {}
func (k *pressureKV) Retained() int       { return len(k.tokens) }
func (k *pressureKV) Match(ids []int) int { return cache.ReusablePrefix(k.tokens, ids) }
func (k *pressureKV) Offload(id string) ([]int, []byte, error) {
	if len(k.tokens) == 0 {
		return nil, nil, errors.New("empty")
	}
	data := append([]byte(id+"|"), make([]byte, len(k.tokens))...)
	for i, tok := range k.tokens {
		data[len(id)+1+i] = byte(tok)
	}
	return slices.Clone(k.tokens), data, nil
}
func (k *pressureKV) Restore(id string, tokens []int, data []byte, _ func()) error {
	if !bytes.HasPrefix(data, []byte(id+"|")) {
		return errors.New("fingerprint mismatch")
	}
	k.tokens = slices.Clone(tokens)
	return nil
}

func TestMemoryPressureReleasesCachesAndOffloadedKV(t *testing.T) {
	tier, err := cache.NewTier(cache.OffloadConfig{HostBytes: 1 << 20, Fingerprint: "model-test"})
	if err != nil {
		t.Fatal(err)
	}
	defer tier.Close()
	pool := cache.New(1, 2, time.Minute, func() cache.State { return &pressureKV{} })
	pool.SetTier(tier)
	defer pool.Close()
	fill := func(scope string, ids []int) {
		k, state := pool.TakePrefix(cache.PrefixKey{Scope: scope}, cache.Identity{}, ids, nil)
		if state == nil {
			t.Fatal("no prefix lease")
		}
		state.(*pressureKV).tokens = slices.Clone(ids)
		pool.Finish(k, true, len(ids), 0)
	}
	fill("alice", []int{1, 2, 3, 4})
	fill("bob", []int{10, 11, 12, 13}) // evicts alice into host offload RAM
	if stats := tier.Stats(); stats.HostBytes == 0 || stats.Entries != 1 {
		t.Fatalf("setup did not offload: %+v", stats)
	}
	if pool.PrefixStats().Entries != 1 {
		t.Fatalf("setup prefix entries: %+v", pool.PrefixStats())
	}

	m := fakeManager(t, 0, "m")
	defer m.Close()
	e := m.one("m")
	e.svc.config.Path = sizedModelFile(t, 100)
	e.prepare = func() (loader, error) {
		return func([]string, bool) (*endpoint, error) {
			return &endpoint{prefixes: pool, tier: tier, close: func() error { return nil }}, nil
		}, nil
	}
	loadTestModel(t, m, "m")
	probe := &fakePressureProbe{}
	probe.set(90, 1000)
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(time.Unix(400, 0))

	ps := m.MemoryPressureStatus()
	if ps.PrefixEvictions != 1 || ps.OffloadedEvictions != 1 || ps.OffloadedBytesFreed == 0 {
		t.Fatalf("cache relief counters: %+v", ps)
	}
	if p := pool.PrefixStats(); p.Entries != 0 {
		t.Fatalf("idle prefix survived: %+v", p)
	}
	if s := tier.Stats(); s.HostBytes != 0 || s.Entries != 0 {
		t.Fatalf("offloaded host RAM survived: %+v", s)
	}
	// /metrics exposes both eviction kinds.
	var b strings.Builder
	if err := m.WriteMetrics(&b); err != nil {
		t.Fatal(err)
	}
	samples := parseMetrics(t, b.String())
	if metricValue(t, samples, "tingly_infer_memory_pressure_evictions_total", "kind", "prefix") != 1 ||
		metricValue(t, samples, "tingly_infer_memory_pressure_evictions_total", "kind", "offloaded") != 1 ||
		metricValue(t, samples, "tingly_infer_memory_pressure_offloaded_bytes_freed_total") == 0 {
		t.Fatalf("metrics missing eviction counters:\n%s", b.String())
	}
}

func TestMemoryPressureFreshReadingNotDoubleCounted(t *testing.T) {
	tier, err := cache.NewTier(cache.OffloadConfig{HostBytes: 1 << 20, Fingerprint: "test"})
	if err != nil {
		t.Fatal(err)
	}
	defer tier.Close()
	pool := cache.New(1, 2, time.Minute, func() cache.State { return &pressureKV{} })
	pool.SetTier(tier)
	defer pool.Close()
	fill := func(scope string, ids []int) {
		k, state := pool.TakePrefix(cache.PrefixKey{Scope: scope}, cache.Identity{}, ids, nil)
		if state == nil {
			t.Fatal("no prefix lease")
		}
		state.(*pressureKV).tokens = slices.Clone(ids)
		pool.Finish(k, true, len(ids), 0)
	}
	// A 25-byte host-offloaded copy exists when pressure triggers.
	fill("alice", make([]int, 20))
	fill("bob", []int{1, 2, 3, 4})
	if stats := tier.Stats(); stats.HostBytes != 25 {
		t.Fatalf("offloaded bytes: %+v", stats)
	}

	m := fakeManager(t, 0, "a", "b")
	defer m.Close()
	base := time.Unix(450, 0)
	path := sizedModelFile(t, 70)
	for i, id := range []string{"a", "b"} {
		e := m.one(id)
		e.svc.config.Path = path
		e.prepare = func() (loader, error) {
			return func([]string, bool) (*endpoint, error) {
				return &endpoint{prefixes: pool, tier: tier, close: func() error { return nil }}, nil
			}, nil
		}
		loadTestModel(t, m, id)
		e.status.LastRelease = base.Add(time.Duration(i) * time.Second)
	}
	probe := &fakePressureProbe{}
	// The trigger read is 90/1000; the fresh read after releasing 25 bytes is
	// 115/1000. Double counting would reach 140 and unload only one model.
	probe.script(memory.Reading{Available: 90, Total: 1000}, memory.Reading{Available: 115, Total: 1000})
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(base.Add(10 * time.Second))
	s := m.Status()
	if s["a"].State != "registered" || s["b"].State != "registered" {
		t.Fatalf("double-counted freed bytes skipped an unload: %+v", s)
	}
	if ps := m.MemoryPressureStatus(); ps.UnloadsPressure != 2 || ps.OffloadedBytesFreed != 25 {
		t.Fatalf("counters: %+v", ps)
	}
}

func TestMemoryPressureFreshLowerReadingNotMasked(t *testing.T) {
	tier, err := cache.NewTier(cache.OffloadConfig{HostBytes: 1 << 20, Fingerprint: "test"})
	if err != nil {
		t.Fatal(err)
	}
	defer tier.Close()
	pool := cache.New(1, 2, time.Minute, func() cache.State { return &pressureKV{} })
	pool.SetTier(tier)
	defer pool.Close()
	fill := func(scope string, ids []int) {
		k, state := pool.TakePrefix(cache.PrefixKey{Scope: scope}, cache.Identity{}, ids, nil)
		if state == nil {
			t.Fatal("no prefix lease")
		}
		state.(*pressureKV).tokens = slices.Clone(ids)
		pool.Finish(k, true, len(ids), 0)
	}
	fill("alice", make([]int, 300))
	fill("bob", []int{1, 2, 3, 4})
	if stats := tier.Stats(); stats.HostBytes < 300 {
		t.Fatalf("offloaded bytes: %+v", stats)
	}

	m := fakeManager(t, 0, "a", "b")
	defer m.Close()
	base := time.Unix(460, 0)
	path := sizedModelFile(t, 100)
	for i, id := range []string{"a", "b"} {
		e := m.one(id)
		e.svc.config.Path = path
		e.prepare = func() (loader, error) {
			return func([]string, bool) (*endpoint, error) {
				return &endpoint{prefixes: pool, tier: tier, close: func() error { return nil }}, nil
			}, nil
		}
		loadTestModel(t, m, id)
		e.status.LastRelease = base.Add(time.Duration(i) * time.Second)
	}
	probe := &fakePressureProbe{}
	// The fresh probe moved from 90 to 95 (still below low): trust it instead
	// of adding the 305 released offload bytes and skipping model unloads.
	probe.script(memory.Reading{Available: 90, Total: 1000}, memory.Reading{Available: 95, Total: 1000})
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(base.Add(10 * time.Second))
	s := m.Status()
	if s["a"].State != "registered" || s["b"].State != "registered" {
		t.Fatalf("fresh lower reading was masked: %+v", s)
	}
	if ps := m.MemoryPressureStatus(); ps.UnloadsPressure != 2 || ps.OffloadedBytesFreed < 300 {
		t.Fatalf("counters: %+v", ps)
	}
}

func TestMemoryPressureCriticalActionDowngradesOnFreshReading(t *testing.T) {
	m := fakeManager(t, 0, "sticky", "idle")
	defer m.Close()
	base := time.Unix(470, 0)
	path := sizedModelFile(t, 100)
	sticky := m.one("sticky")
	sticky.svc.config.Path = path
	sticky.svc.config.Persistent = true
	loadTestModel(t, m, "sticky")
	sticky.status.LastRelease = base
	idle := loadTestModel(t, m, "idle")
	idle.svc.config.Path = path
	idle.status.LastRelease = base.Add(time.Second)

	probe := &fakePressureProbe{}
	// Trigger is 4% (critical), but the fresh read after cache release is 8%
	// (above critical 5%, still below low 10% and target 20%).
	probe.script(memory.Reading{Available: 40, Total: 1000}, memory.Reading{Available: 80, Total: 1000})
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(base.Add(10 * time.Second))
	s := m.Status()
	if s["sticky"].State != "idle" || s["idle"].State != "registered" {
		t.Fatalf("critical action over-unloaded protected model: %+v", s)
	}
	if ps := m.MemoryPressureStatus(); ps.UnloadsPressure != 1 || ps.UnloadsCritical != 0 {
		t.Fatalf("counters: %+v", ps)
	}
}

func TestMemoryPressureCloseErrorNotCredited(t *testing.T) {
	m := fakeManager(t, 0, "m")
	defer m.Close()
	m.one("m").svc.config.Path = sizedModelFile(t, 100)
	m.one("m").prepare = func() (loader, error) {
		return func([]string, bool) (*endpoint, error) {
			return &endpoint{close: func() error { return errors.New("close failed") }}, nil
		}, nil
	}
	loadTestModel(t, m, "m")
	probe := &fakePressureProbe{}
	probe.set(90, 1000)
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(time.Unix(480, 0))
	if s := m.Status(); s["m"].State != "registered" || s["m"].Unloads != 1 {
		t.Fatalf("model not detached: %+v", s)
	}
	if ps := m.MemoryPressureStatus(); ps.UnloadsPressure != 0 || ps.UnloadsCritical != 0 {
		t.Fatalf("failed close was credited as an unload: %+v", ps)
	}
}

func TestMemoryPressureUnknownFootprintBounded(t *testing.T) {
	m := fakeManager(t, 0, "a", "b")
	defer m.Close()
	base := time.Unix(490, 0)
	a := loadTestModel(t, m, "a") // no Path: footprint unknown
	a.status.LastRelease = base
	b := loadTestModel(t, m, "b")
	b.status.LastRelease = base.Add(time.Second)
	probe := &fakePressureProbe{}
	probe.set(90, 1000)
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(base.Add(10 * time.Second))
	s := m.Status()
	if s["a"].State != "registered" || s["b"].State != "idle" {
		t.Fatalf("unknown footprint drained more than one idle model: %+v", s)
	}
	if ps := m.MemoryPressureStatus(); ps.UnloadsPressure != 1 {
		t.Fatalf("counters: %+v", ps)
	}
}

func TestMemoryPressureTransitionsHealthAndMetrics(t *testing.T) {
	m := fakeManager(t, 0, "m")
	defer m.Close()
	loadTestModel(t, m, "m")
	m.handler = m.newHandler()
	base := time.Unix(500, 0)
	probe := &fakePressureProbe{reading: memory.Reading{Available: 300, Total: 1000}}
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	step := func(available uint64, dt time.Duration) {
		t.Helper()
		probe.set(available, 1000)
		runner.tick(base.Add(dt))
	}
	step(300, time.Second)
	if ps := m.MemoryPressureStatus(); ps.State != "normal" || ps.Actions != 0 || ps.UnloadsPressure != 0 {
		t.Fatalf("normal: %+v", ps)
	}
	step(90, 2*time.Second)
	ps := m.MemoryPressureStatus()
	if ps.State != "pressure" || ps.Actions != 1 || ps.UnloadsPressure != 1 || ps.AvailableBytes != 90 || ps.TotalBytes != 1000 {
		t.Fatalf("pressure: %+v", ps)
	}
	// Throttled: still low inside cooldown commits no second action.
	step(90, 3*time.Second)
	if ps := m.MemoryPressureStatus(); ps.Actions != 1 || ps.UnloadsPressure != 1 {
		t.Fatalf("throttled: %+v", ps)
	}
	// Hysteresis band keeps pressure state without acting.
	step(150, 4*time.Second)
	if ps := m.MemoryPressureStatus(); ps.State != "pressure" || ps.Actions != 1 {
		t.Fatalf("band: %+v", ps)
	}
	// Recovery above high resumes normal.
	step(210, 5*time.Second)
	if ps := m.MemoryPressureStatus(); ps.State != "normal" {
		t.Fatalf("recovery: %+v", ps)
	}
	// Band after normal does not trigger.
	step(150, 6*time.Second)
	if ps := m.MemoryPressureStatus(); ps.State != "normal" || ps.Actions != 1 {
		t.Fatalf("normal band: %+v", ps)
	}

	// /healthz reports the same state and counters.
	w := httptest.NewRecorder()
	m.ServeHTTP(w, httptest.NewRequest("GET", "/healthz", nil))
	if w.Code != 200 {
		t.Fatalf("healthz status %d: %s", w.Code, w.Body.String())
	}
	var body struct {
		MemoryPressure MemoryPressureStatus `json:"memory_pressure"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if body.MemoryPressure.State != "normal" || body.MemoryPressure.Actions != 1 || body.MemoryPressure.UnloadsPressure != 1 {
		t.Fatalf("healthz: %+v\n%s", body.MemoryPressure, w.Body.String())
	}

	// /metrics exposes state gauges and counters.
	w = httptest.NewRecorder()
	m.ServeHTTP(w, httptest.NewRequest("GET", "/metrics", nil))
	if w.Code != 200 {
		t.Fatal(w.Code)
	}
	samples := parseMetrics(t, w.Body.String())
	if metricValue(t, samples, "tingly_infer_memory_pressure_state", "state", "normal") != 1 ||
		metricValue(t, samples, "tingly_infer_memory_pressure_state", "state", "pressure") != 0 ||
		metricValue(t, samples, "tingly_infer_memory_pressure_available_bytes") != 150 ||
		metricValue(t, samples, "tingly_infer_memory_pressure_total_bytes") != 1000 ||
		metricValue(t, samples, "tingly_infer_memory_pressure_actions_total") != 1 ||
		metricValue(t, samples, "tingly_infer_memory_pressure_unloads_total", "level", "pressure") != 1 ||
		metricValue(t, samples, "tingly_infer_memory_pressure_unloads_total", "level", "critical") != 0 {
		t.Fatalf("metrics mismatch:\n%s", w.Body.String())
	}
	// Re-entering pressure after normal acts immediately (throttle reset).
	step(90, 7*time.Second)
	if ps := m.MemoryPressureStatus(); ps.State != "pressure" || ps.Actions != 2 {
		t.Fatalf("re-entry: %+v", ps)
	}
}

func TestMemoryPressureDropsNonFinitePSIFromHealthz(t *testing.T) {
	m := fakeManager(t, 0, "m")
	defer m.Close()
	loadTestModel(t, m, "m")
	m.handler = m.newHandler()
	probe := &fakePressureProbe{reading: memory.Reading{
		Available: 500, Total: 1000,
		PSI: &memory.PSI{Some: memory.PSIStat{Avg10: math.NaN()}, Full: memory.PSIStat{Avg60: math.Inf(1)}},
	}}
	runner, err := m.configureMemoryPressure(pressurePolicy(), probe, false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(time.Unix(600, 0))
	ps := m.MemoryPressureStatus()
	if ps.PSI != nil || ps.State != "normal" {
		t.Fatalf("non-finite PSI survived: %+v", ps)
	}
	if _, err := json.Marshal(ps); err != nil {
		t.Fatalf("status JSON: %v", err)
	}
	w := httptest.NewRecorder()
	m.ServeHTTP(w, httptest.NewRequest("GET", "/healthz", nil))
	if w.Code != 200 || !json.Valid(w.Body.Bytes()) {
		t.Fatalf("healthz %d: %s", w.Code, w.Body.String())
	}
	var body struct {
		MemoryPressure MemoryPressureStatus `json:"memory_pressure"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if body.MemoryPressure.PSI != nil || body.MemoryPressure.State != "normal" {
		t.Fatalf("healthz carried PSI: %+v\n%s", body.MemoryPressure, w.Body.String())
	}
	w = httptest.NewRecorder()
	m.ServeHTTP(w, httptest.NewRequest("GET", "/metrics", nil))
	if w.Code != 200 {
		t.Fatalf("metrics %d: %s", w.Code, w.Body.String())
	}
}

func TestMemoryPressureMonitorLifecycle(t *testing.T) {
	m := fakeManager(t, 0, "m")
	probe := &atomicProbe{reading: memory.Reading{Available: 500, Total: 1000}}
	policy := pressurePolicy()
	policy.Interval = 2 * time.Millisecond
	if _, err := m.configureMemoryPressure(policy, probe, true); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(2 * time.Second)
	for probe.reads.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if probe.reads.Load() == 0 {
		t.Fatal("monitor never probed")
	}
	// Replacing with a disabled policy stops the loop and reports off.
	off := MemoryPressurePolicy{Enabled: false}
	if _, err := m.configureMemoryPressure(off, probe, true); err != nil {
		t.Fatal(err)
	}
	got := probe.reads.Load()
	if ps := m.MemoryPressureStatus(); ps.State != "off" || ps.Enabled {
		t.Fatalf("disabled status: %+v", ps)
	}
	time.Sleep(15 * time.Millisecond)
	if probe.reads.Load() != got {
		t.Fatalf("monitor kept probing after disable: %d -> %d", got, probe.reads.Load())
	}
	if err := m.SetMemoryPressure(MemoryPressurePolicy{Enabled: true, LowPercent: 20, HighPercent: 10, CriticalPercent: 5, Interval: time.Second}); err == nil {
		t.Fatal("accepted invalid policy")
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if err := m.SetMemoryPressure(pressurePolicy()); !errors.Is(err, ErrClosed) {
		t.Fatalf("SetMemoryPressure after Close = %v, want ErrClosed", err)
	}
}

type atomicProbe struct {
	reading memory.Reading
	reads   atomic.Int64
}

func (p *atomicProbe) Read() (memory.Reading, error) {
	p.reads.Add(1)
	return p.reading, nil
}
