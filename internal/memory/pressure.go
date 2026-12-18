package memory

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"time"
)

// PressureState is the hysteresis state of OS memory pressure monitoring.
type PressureState string

const (
	StateOff      PressureState = "off"
	StateUnknown  PressureState = "unknown"
	StateNormal   PressureState = "normal"
	StatePressure PressureState = "pressure"
	StateCritical PressureState = "critical"
)

// PSIStat is one Linux pressure-stall line from /proc/pressure/memory.
// Avg10, Avg60 and Avg300 are the stall percentages over the window;
// TotalMicros counts cumulative stall microseconds since boot.
type PSIStat struct {
	Avg10       float64 `json:"avg10"`
	Avg60       float64 `json:"avg60"`
	Avg300      float64 `json:"avg300"`
	TotalMicros uint64  `json:"total_us"`
}

// PSI holds the "some" and "full" memory stall lines. Zero values mean the
// kernel did not report that line.
type PSI struct {
	Some PSIStat `json:"some"`
	Full PSIStat `json:"full"`
}

// Reading is one host memory observation. Available is the memory the OS
// believes the process can allocate without swapping. OSPressure is the
// normalized OS-reported memory pressure ("normal", "warning" or "critical")
// when the platform exposes one (macOS); it is empty on Linux and Windows.
type Reading struct {
	Available  uint64 `json:"available_bytes"`
	Total      uint64 `json:"total_bytes"`
	PSI        *PSI   `json:"psi,omitempty"`
	OSPressure string `json:"os_pressure,omitempty"`
}

// AvailablePercent returns available memory as a percentage of total. The
// second result is false when the probe did not report a usable total.
func (r Reading) AvailablePercent() (float64, bool) {
	if r.Total == 0 {
		return 0, false
	}
	return float64(r.Available) / float64(r.Total) * 100, true
}

// Probe samples host memory. Implementations are safe for concurrent reads and
// never require cgo.
type Probe interface {
	Read() (Reading, error)
}

// Config controls the OS memory pressure state machine. Percentages are of
// total host memory. CriticalPercent == 0 disables the critical level, so
// protected models are never unloaded.
type Config struct {
	Enabled         bool
	LowPercent      float64
	HighPercent     float64
	CriticalPercent float64
	Interval        time.Duration
	Cooldown        time.Duration
}

// DefaultConfig is the conservative local-deployment default: enter pressure
// when less than 10% of RAM is available, resume normal operation at 20%, and
// allow protected idle models to unload only below 5%. Sampling every 5s is
// cheap (one procfs/sysctl read) and 30s bounds how often actions repeat.
func DefaultConfig() Config {
	return Config{
		Enabled:         true,
		LowPercent:      10,
		HighPercent:     20,
		CriticalPercent: 5,
		Interval:        5 * time.Second,
		Cooldown:        30 * time.Second,
	}
}

// Validate rejects thresholds that could not drive hysteresis or would make
// sampling thrash. A disabled config is always valid.
func (c Config) Validate() error {
	if !c.Enabled {
		return nil
	}
	finite := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
	if !finite(c.LowPercent) || c.LowPercent <= 0 || c.LowPercent >= 100 {
		return fmt.Errorf("memory pressure low percent must be in (0, 100), got %g", c.LowPercent)
	}
	if !finite(c.HighPercent) || c.HighPercent <= c.LowPercent || c.HighPercent > 100 {
		return fmt.Errorf("memory pressure high percent must be greater than low percent and at most 100, got %g", c.HighPercent)
	}
	if !finite(c.CriticalPercent) || c.CriticalPercent < 0 || c.CriticalPercent >= c.LowPercent {
		return fmt.Errorf("memory pressure critical percent must be 0 or in (0, low percent), got %g", c.CriticalPercent)
	}
	if c.Interval <= 0 || c.Interval > time.Hour {
		return fmt.Errorf("memory pressure interval must be in (0, 1h], got %s", c.Interval)
	}
	if c.Cooldown < 0 || c.Cooldown > 24*time.Hour {
		return fmt.Errorf("memory pressure cooldown must be in [0, 24h], got %s", c.Cooldown)
	}
	return nil
}

// Decision is the outcome of feeding one Reading to a Controller. Act requests
// one relief round at Level. HighPercent is the recovery watermark, so callers
// can target it when deciding how much memory to free.
type Decision struct {
	State            PressureState
	Act              bool
	Level            PressureState
	AvailablePercent float64
	HighPercent      float64
	Reading          Reading
}

// Status is a snapshot of the controller state and thresholds.
type Status struct {
	Enabled          bool          `json:"enabled"`
	State            PressureState `json:"state"`
	AvailableBytes   uint64        `json:"available_bytes"`
	TotalBytes       uint64        `json:"total_bytes"`
	AvailablePercent float64       `json:"available_percent"`
	LowPercent       float64       `json:"low_percent,omitempty"`
	HighPercent      float64       `json:"high_percent,omitempty"`
	CriticalPercent  float64       `json:"critical_percent,omitempty"`
	Interval         string        `json:"interval,omitempty"`
	Cooldown         string        `json:"cooldown,omitempty"`
	LastProbe        time.Time     `json:"last_probe,omitempty"`
	LastAction       time.Time     `json:"last_action,omitempty"`
	Actions          uint64        `json:"actions"`
	ProbeErrors      uint64        `json:"probe_errors"`
	Transitions      uint64        `json:"transitions"`
	PSI              *PSI          `json:"psi,omitempty"`
	OSPressure       string        `json:"os_pressure,omitempty"`
	Error            string        `json:"error,omitempty"`
}

// Controller is the pure, clock-injected hysteresis and throttle state machine
// for OS memory pressure. It performs no I/O and is safe for concurrent use.
type Controller struct {
	mu          sync.Mutex
	cfg         Config
	state       PressureState
	reading     Reading
	hasReading  bool
	lastProbe   time.Time
	lastAction  time.Time
	lastLevel   PressureState
	acted       bool
	actions     uint64
	probeErrors uint64
	transitions uint64
	lastErr     string
}

// NewController validates cfg and returns a controller in the off or unknown
// state.
func NewController(cfg Config) (*Controller, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	state := StateUnknown
	if !cfg.Enabled {
		state = StateOff
	}
	return &Controller{cfg: cfg, state: state}, nil
}

// Config returns the controller's configuration.
func (c *Controller) Config() Config {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cfg
}

// Observe feeds one probe Reading at logical time now and returns the state and
// whether a relief round should run.
//
// Hysteresis: crossing below LowPercent enters pressure, crossing below
// CriticalPercent escalates to critical, and the state returns to normal only
// once available memory is at least HighPercent again (or macOS reports normal
// pressure). While in the [LowPercent, HighPercent) band after entering
// pressure the state stays pressure, but no further action is requested.
//
// Throttling: actions repeat at most once per Cooldown while still below the
// watermark. Escalating from pressure to critical is immediate; returning to
// normal resets the throttle so a later dip acts at once.
func (c *Controller) Observe(r Reading, now time.Time) Decision {
	c.mu.Lock()
	defer c.mu.Unlock()
	r = cloneReading(r)
	c.reading, c.hasReading, c.lastProbe, c.lastErr = r, true, now, ""
	if !c.cfg.Enabled {
		c.state = StateOff
		return Decision{State: StateOff, Reading: r}
	}
	pct, ok := r.AvailablePercent()
	if !ok {
		c.probeErrors++
		c.lastErr = "probe reported zero total memory"
		return Decision{State: c.state, Reading: r}
	}
	critActive := c.cfg.CriticalPercent > 0
	osCrit := critActive && r.OSPressure == "critical"
	osWarn := r.OSPressure == "warning" || (r.OSPressure == "critical" && !critActive)
	belowCrit := critActive && (pct < c.cfg.CriticalPercent || osCrit)
	belowLow := pct < c.cfg.LowPercent || osWarn || osCrit

	prev := c.state
	next := prev
	switch {
	case belowCrit:
		next = StateCritical
	case belowLow:
		next = StatePressure
	case pct >= c.cfg.HighPercent && r.OSPressure != "warning" && r.OSPressure != "critical":
		next = StateNormal
	case prev == StatePressure || prev == StateCritical:
		next = StatePressure // hysteresis band between low and high
	default:
		next = StateNormal
	}
	if next != prev {
		c.transitions++
		c.state = next
	}
	if next == StateNormal {
		c.acted, c.lastLevel = false, ""
	}
	var level PressureState
	switch {
	case next == StateCritical && belowCrit:
		level = StateCritical
	case belowLow && next != StateNormal:
		level = StatePressure
	}
	decision := Decision{State: next, AvailablePercent: pct, HighPercent: c.cfg.HighPercent, Reading: r}
	if level != "" {
		allowed := !c.acted || now.Sub(c.lastAction) >= c.cfg.Cooldown
		if level == StateCritical && prev != StateCritical {
			allowed = true
		}
		if allowed {
			decision.Act, decision.Level = true, level
			c.acted = true
			c.lastAction = now
			c.lastLevel = level
			c.actions++
		}
	}
	return decision
}

// Fail records a probe error at now. The previous state is kept so a
// transient read failure does not flap the policy or trigger actions.
func (c *Controller) Fail(now time.Time, err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.probeErrors++
	c.lastProbe = now
	if err == nil {
		err = errors.New("probe failed")
	}
	c.lastErr = err.Error()
}

// Status returns a snapshot of the controller.
func (c *Controller) Status() Status {
	c.mu.Lock()
	defer c.mu.Unlock()
	s := Status{
		Enabled: c.cfg.Enabled, State: c.state,
		AvailableBytes: c.reading.Available, TotalBytes: c.reading.Total,
		LowPercent: c.cfg.LowPercent, HighPercent: c.cfg.HighPercent, CriticalPercent: c.cfg.CriticalPercent,
		LastProbe: c.lastProbe, LastAction: c.lastAction,
		Actions: c.actions, ProbeErrors: c.probeErrors, Transitions: c.transitions,
		OSPressure: c.reading.OSPressure, Error: c.lastErr,
	}
	if c.cfg.Enabled {
		s.Interval, s.Cooldown = c.cfg.Interval.String(), c.cfg.Cooldown.String()
	}
	if c.hasReading {
		if pct, ok := c.reading.AvailablePercent(); ok {
			s.AvailablePercent = pct
		}
		if c.reading.PSI != nil {
			psi := *c.reading.PSI
			s.PSI = &psi
		}
	}
	return s
}

func cloneReading(r Reading) Reading {
	if r.PSI != nil {
		psi := *r.PSI
		r.PSI = &psi
	}
	return r
}
