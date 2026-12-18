package memory

import (
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"
	"time"
)

func reading(available, total uint64) Reading {
	return Reading{Available: available, Total: total}
}

func TestPressureConfigValidate(t *testing.T) {
	if err := DefaultConfig().Validate(); err != nil {
		t.Fatal(err)
	}
	if err := (Config{Enabled: false, LowPercent: -1}).Validate(); err != nil {
		t.Fatalf("disabled config rejected: %v", err)
	}
	for _, bad := range []Config{
		{Enabled: false, LowPercent: math.NaN()},
		{Enabled: false, HighPercent: math.Inf(1)},
		{Enabled: false, CriticalPercent: math.NaN()},
	} {
		if bad.Validate() == nil {
			t.Errorf("accepted non-finite disabled config %+v", bad)
		}
	}
	for _, bad := range []Config{
		{Enabled: true, LowPercent: 0, HighPercent: 20, CriticalPercent: 5, Interval: time.Second},
		{Enabled: true, LowPercent: 100, HighPercent: 120, CriticalPercent: 5, Interval: time.Second},
		{Enabled: true, LowPercent: 20, HighPercent: 20, CriticalPercent: 5, Interval: time.Second},
		{Enabled: true, LowPercent: 10, HighPercent: 5, CriticalPercent: 1, Interval: time.Second},
		{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: -1, Interval: time.Second},
		{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 10, Interval: time.Second},
		{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: 0},
		{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: time.Second, Cooldown: -1},
		{Enabled: true, LowPercent: math.NaN(), HighPercent: 20, CriticalPercent: 5, Interval: time.Second},
		{Enabled: true, LowPercent: 10, HighPercent: math.NaN(), CriticalPercent: 5, Interval: time.Second},
		{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: math.NaN(), Interval: time.Second},
		{Enabled: true, LowPercent: 10, HighPercent: math.Inf(1), CriticalPercent: 5, Interval: time.Second},
	} {
		if bad.Validate() == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
}

func TestControllerHysteresisAndThrottle(t *testing.T) {
	cfg := Config{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: time.Second, Cooldown: 30 * time.Second}
	c, err := NewController(cfg)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Unix(1000, 0)
	step := func(available uint64, dt time.Duration) Decision {
		now = now.Add(dt)
		return c.Observe(reading(available, 1000), now)
	}
	// Normal reading commits no action.
	if d := step(300, time.Second); d.State != StateNormal || d.Act {
		t.Fatalf("normal: %+v", d)
	}
	// Crossing below low enters pressure and acts immediately.
	if d := step(90, time.Second); d.State != StatePressure || !d.Act || d.Level != StatePressure {
		t.Fatalf("enter pressure: %+v", d)
	}
	// Still low inside cooldown: state pressure, no thrash.
	if d := step(80, time.Second); d.State != StatePressure || d.Act {
		t.Fatalf("throttled: %+v", d)
	}
	// Inside the hysteresis band: state stays pressure, no action.
	if d := step(150, time.Second); d.State != StatePressure || d.Act {
		t.Fatalf("hysteresis band: %+v", d)
	}
	// Recovering to high resumes normal operation.
	if d := step(200, time.Second); d.State != StateNormal || d.Act {
		t.Fatalf("recover: %+v", d)
	}
	// Band after normal does not trigger: hysteresis works in both directions.
	if d := step(150, time.Second); d.State != StateNormal || d.Act {
		t.Fatalf("band after normal: %+v", d)
	}
	// Re-entering pressure after normal acts at once despite the old cooldown.
	if d := step(90, time.Second); d.State != StatePressure || !d.Act || d.Level != StatePressure {
		t.Fatalf("re-enter: %+v", d)
	}
	// Escalation to critical is immediate even inside cooldown.
	if d := step(40, time.Second); d.State != StateCritical || !d.Act || d.Level != StateCritical {
		t.Fatalf("escalate: %+v", d)
	}
	// Remaining critical inside cooldown is throttled.
	if d := step(40, time.Second); d.State != StateCritical || d.Act {
		t.Fatalf("critical throttle: %+v", d)
	}
	// After cooldown another critical round is requested.
	if d := step(40, 28*time.Second); d.State != StateCritical || d.Act {
		t.Fatalf("critical cooldown boundary: %+v", d)
	}
	if d := step(40, time.Second); d.State != StateCritical || !d.Act || d.Level != StateCritical {
		t.Fatalf("critical after cooldown: %+v", d)
	}
	// Rising out of critical but still below low downgrades to pressure.
	if d := step(80, time.Second); d.State != StatePressure || d.Act {
		t.Fatalf("critical to pressure: %+v", d)
	}
	s := c.Status()
	if s.State != StatePressure || s.Actions != 4 || s.Transitions == 0 || s.AvailablePercent != 8 || s.LowPercent != 10 || s.HighPercent != 20 {
		t.Fatalf("status: %+v", s)
	}
}

func TestControllerCriticalOscillationRespectsCooldown(t *testing.T) {
	cfg := Config{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: time.Second, Cooldown: 30 * time.Second}
	c, err := NewController(cfg)
	if err != nil {
		t.Fatal(err)
	}
	base := time.Unix(2000, 0)
	at := func(d time.Duration, available uint64) Decision {
		return c.Observe(reading(available, 1000), base.Add(d))
	}
	// First action is pressure at t=0.
	if d := at(0, 70); d.State != StatePressure || !d.Act || d.Level != StatePressure {
		t.Fatalf("pressure entry: %+v", d)
	}
	// First escalation to critical from a pressure action is immediate.
	if d := at(time.Second, 40); d.State != StateCritical || !d.Act || d.Level != StateCritical {
		t.Fatalf("first escalation: %+v", d)
	}
	// Rising back above critical (but still below low) downgrades to pressure
	// without acting inside cooldown.
	if d := at(2*time.Second, 70); d.State != StatePressure || d.Act {
		t.Fatalf("downgrade: %+v", d)
	}
	// Dropping below critical again must NOT bypass cooldown merely because
	// the previous reading state was pressure.
	if d := at(3*time.Second, 40); d.State != StateCritical || d.Act {
		t.Fatalf("oscillation bypassed cooldown: %+v", d)
	}
	// A second oscillation is still throttled inside the same cooldown.
	if d := at(4*time.Second, 70); d.State != StatePressure || d.Act {
		t.Fatalf("second downgrade: %+v", d)
	}
	if d := at(5*time.Second, 40); d.State != StateCritical || d.Act {
		t.Fatalf("second oscillation bypassed cooldown: %+v", d)
	}
	// Once cooldown elapses from the last critical action (t=1s), another
	// critical round is allowed.
	if d := at(30*time.Second, 40); d.State != StateCritical || d.Act {
		t.Fatalf("acted before cooldown elapsed: %+v", d)
	}
	if d := at(31*time.Second, 40); d.State != StateCritical || !d.Act || d.Level != StateCritical {
		t.Fatalf("critical after cooldown: %+v", d)
	}
	if ps := c.Status(); ps.Actions != 3 {
		t.Fatalf("actions: %+v", ps)
	}
}

func TestControllerPressureRepeatsAfterCooldown(t *testing.T) {
	cfg := Config{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: time.Second, Cooldown: 10 * time.Second}
	c, _ := NewController(cfg)
	now := time.Unix(0, 0)
	if d := c.Observe(reading(95, 1000), now); d.State != StatePressure || !d.Act {
		t.Fatalf("first: %+v", d)
	}
	for _, dt := range []time.Duration{time.Second, 8 * time.Second} {
		now = now.Add(dt)
		if d := c.Observe(reading(95, 1000), now); d.Act {
			t.Fatalf("acted inside cooldown at %v: %+v", now, d)
		}
	}
	now = now.Add(time.Second)
	if d := c.Observe(reading(95, 1000), now); !d.Act || d.Level != StatePressure {
		t.Fatalf("cooldown elapsed: %+v", d)
	}
	if c.Status().Actions != 2 {
		t.Fatal(c.Status())
	}
}

func TestControllerCriticalDisabled(t *testing.T) {
	cfg := Config{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 0, Interval: time.Second, Cooldown: 0}
	c, err := NewController(cfg)
	if err != nil {
		t.Fatal(err)
	}
	d := c.Observe(reading(1, 1000), time.Unix(0, 0))
	if d.State != StatePressure || !d.Act || d.Level != StatePressure {
		t.Fatalf("critical should be disabled: %+v", d)
	}
	// Even an OS critical report cannot escalate when the threshold is off.
	d = c.Observe(Reading{Available: 1, Total: 1000, OSPressure: "critical"}, time.Unix(1, 0))
	if d.State == StateCritical || d.Level == StateCritical {
		t.Fatalf("escalated with critical disabled: %+v", d)
	}
}

func TestControllerOSPressure(t *testing.T) {
	c, _ := NewController(Config{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: time.Second, Cooldown: time.Minute})
	now := time.Unix(0, 0)
	d := c.Observe(Reading{Available: 500, Total: 1000, OSPressure: "warning"}, now)
	if d.State != StatePressure || !d.Act || d.Level != StatePressure {
		t.Fatalf("os warning: %+v", d)
	}
	d = c.Observe(Reading{Available: 500, Total: 1000, OSPressure: "warning"}, now.Add(time.Second))
	if d.State != StatePressure || d.Act {
		t.Fatalf("os warning throttled: %+v", d)
	}
	d = c.Observe(Reading{Available: 500, Total: 1000, OSPressure: "critical"}, now.Add(2*time.Second))
	if d.State != StateCritical || !d.Act || d.Level != StateCritical {
		t.Fatalf("os critical: %+v", d)
	}
	d = c.Observe(Reading{Available: 900, Total: 1000, OSPressure: "normal"}, now.Add(3*time.Second))
	if d.State != StateNormal || d.Act {
		t.Fatalf("os recovery: %+v", d)
	}
}

func TestControllerDisabledAndErrors(t *testing.T) {
	c, err := NewController(Config{Enabled: false})
	if err != nil {
		t.Fatal(err)
	}
	if d := c.Observe(reading(1, 1000), time.Unix(0, 0)); d.State != StateOff || d.Act {
		t.Fatalf("disabled: %+v", d)
	}
	s := c.Status()
	if s.State != StateOff || s.Enabled {
		t.Fatalf("status: %+v", s)
	}

	c, _ = NewController(Config{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: time.Second, Cooldown: time.Second})
	c.Fail(time.Unix(1, 0), errors.New("procfs gone"))
	if s := c.Status(); s.ProbeErrors != 1 || s.Error != "procfs gone" || s.State != StateUnknown || !s.LastProbe.Equal(time.Unix(1, 0)) {
		t.Fatalf("fail status: %+v", s)
	}
	if d := c.Observe(reading(5, 0), time.Unix(2, 0)); d.Act || d.State != StateUnknown {
		t.Fatalf("zero total: %+v", d)
	}
	if s := c.Status(); s.ProbeErrors != 2 || s.Error == "" {
		t.Fatalf("zero total status: %+v", s)
	}
	d := c.Observe(Reading{Available: 500, Total: 1000, PSI: &PSI{Some: PSIStat{Avg10: 1.5}}}, time.Unix(3, 0))
	if d.State != StateNormal {
		t.Fatal(d)
	}
	s = c.Status()
	if s.AvailableBytes != 500 || s.TotalBytes != 1000 || s.AvailablePercent != 50 || s.PSI == nil || s.PSI.Some.Avg10 != 1.5 || s.LastProbe.IsZero() {
		t.Fatalf("reading status: %+v", s)
	}
}

func TestControllerZeroTotalPreservesLastReading(t *testing.T) {
	c, err := NewController(Config{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: time.Second, Cooldown: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Unix(10, 0)
	if d := c.Observe(Reading{Available: 800, Total: 1000, PSI: &PSI{Some: PSIStat{Avg10: 0.5}}}, t0); d.State != StateNormal {
		t.Fatalf("good reading: %+v", d)
	}
	t1 := time.Unix(11, 0)
	if d := c.Observe(Reading{Available: 500, Total: 0}, t1); d.Act || d.State != StateNormal {
		t.Fatalf("zero total: %+v", d)
	}
	s := c.Status()
	if s.AvailableBytes != 800 || s.TotalBytes != 1000 || s.AvailablePercent != 80 ||
		s.ProbeErrors != 1 || s.Error == "" || !s.LastProbe.Equal(t1) ||
		s.PSI == nil || s.PSI.Some.Avg10 != 0.5 {
		t.Fatalf("zero-total reading erased last good sample: %+v", s)
	}
}

func TestControllerDropsNonFinitePSI(t *testing.T) {
	c, err := NewController(Config{Enabled: true, LowPercent: 10, HighPercent: 20, CriticalPercent: 5, Interval: time.Second, Cooldown: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	for _, psi := range []*PSI{
		{Some: PSIStat{Avg10: math.NaN()}},
		{Full: PSIStat{Avg60: math.Inf(1)}},
		{Some: PSIStat{Avg300: math.Inf(-1)}},
		{Some: PSIStat{Avg10: -1}},
	} {
		d := c.Observe(Reading{Available: 500, Total: 1000, PSI: psi}, time.Unix(0, 0))
		if d.State != StateNormal {
			t.Fatalf("non-finite PSI changed state: %+v", d)
		}
		if d.Reading.PSI != nil {
			t.Fatalf("decision kept non-finite PSI: %+v", d.Reading.PSI)
		}
		s := c.Status()
		if s.PSI != nil {
			t.Fatalf("status kept non-finite PSI: %+v", s.PSI)
		}
		if !finiteNumber(s.AvailablePercent) {
			t.Fatalf("non-finite status percent: %+v", s)
		}
		body, err := json.Marshal(s)
		if err != nil {
			t.Fatalf("status JSON: %v", err)
		}
		if strings.Contains(string(body), "NaN") || strings.Contains(string(body), "Inf") {
			t.Fatalf("status JSON carried non-finite PSI: %s", body)
		}
	}
	// A directly constructed controller with non-finite thresholds still
	// produces JSON-safe status output.
	if body, err := json.Marshal((&Controller{cfg: Config{LowPercent: math.NaN(), HighPercent: math.Inf(1)}}).Status()); err != nil {
		t.Fatalf("zero-value controller status JSON: %v", err)
	} else if strings.Contains(string(body), "NaN") || strings.Contains(string(body), "Inf") {
		t.Fatalf("status JSON carried non-finite thresholds: %s", body)
	}
}

func TestParseVMStat(t *testing.T) {
	text := `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               1234.
Pages active:                            56789.
Pages inactive:                           4321.
Pages speculative:                         987.
Pages wired down:                        22222.
`
	v, err := ParseVMStat(text)
	if err != nil {
		t.Fatal(err)
	}
	if v.PageSize != 16384 || v.FreePages != 1234 || v.InactivePages != 4321 || v.SpeculativePages != 987 {
		t.Fatalf("%+v", v)
	}
	// Header without page size is accepted; missing counters fail.
	if v, err := ParseVMStat("Pages free: 1\nPages inactive: 2\nPages speculative: 3\n"); err != nil || v.PageSize != 0 {
		t.Fatal(v, err)
	}
	for _, bad := range []string{"", "Pages free: 1\nPages inactive: 2\n", "Pages free: nope\nPages inactive: 2\nPages speculative: 3\n"} {
		if _, err := ParseVMStat(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}

func TestReadingAvailablePercent(t *testing.T) {
	if _, ok := (Reading{Total: 0}).AvailablePercent(); ok {
		t.Fatal("zero total")
	}
	if p, ok := (Reading{Available: 25, Total: 100}).AvailablePercent(); !ok || p != 25 {
		t.Fatal(p, ok)
	}
	if p, _ := (Reading{Available: math.MaxUint64, Total: math.MaxUint64}).AvailablePercent(); p < 99.9 || p > 100 {
		t.Fatal(p)
	}
}
