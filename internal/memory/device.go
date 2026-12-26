package memory

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// MaxDeviceMiB bounds every device limit (2^40 MiB).
const MaxDeviceMiB = 1 << 40

// DeviceBudget is a shared admission ledger for device memory, in MiB per
// device. Pass the same pointer to independent runtimes to account for their
// combined reservations.
//
// The ledger is keyed by the stable device ID (node/provider/stable-id, for
// example local/ggml/0000:01:00.0), not by the engine name: the same card
// enumerated as CUDA0 and Vulkan0 is one ledger entry, and an ID survives a
// change in enumeration order. A charge that only knows an engine name (an
// image or isolated model given -devices CUDA0) uses the ID learned from an
// earlier charge or room with that name, and the name itself otherwise.
//
// Every device shares one default limit; SetDeviceLimit overrides it for one
// device, addressed by ID or engine name.
type DeviceBudget struct {
	mu             sync.Mutex
	limit, context uint64
	limits         map[string]uint64 // by ID or engine name
	used           map[string]uint64 // by ledger key
	ids            map[string]string // engine name -> ID
	names          map[string]string // ID -> engine name, for status
}

// NewDeviceBudget creates a ledger with one per-device limit and the MiB
// charged per sequence context.
func NewDeviceBudget(limitMiB, contextMiB uint64) (*DeviceBudget, error) {
	if err := validLimit(limitMiB, contextMiB); err != nil {
		return nil, err
	}
	return &DeviceBudget{limit: limitMiB, context: contextMiB, limits: map[string]uint64{}, used: map[string]uint64{}, ids: map[string]string{}, names: map[string]string{}}, nil
}

func validLimit(limitMiB, contextMiB uint64) error {
	if contextMiB == 0 || contextMiB >= limitMiB || limitMiB > MaxDeviceMiB {
		return fmt.Errorf("device budget requires 0 < context MiB < limit MiB <= 2^40")
	}
	return nil
}

// SetDeviceLimit overrides the limit of one device, addressed by its stable
// ID or its engine name. An ID override wins over a name override.
func (b *DeviceBudget) SetDeviceLimit(device string, limitMiB uint64) error {
	if device == "" {
		return fmt.Errorf("device limit needs a device ID or name")
	}
	if err := validLimit(limitMiB, b.context); err != nil {
		return fmt.Errorf("device %s: %w", device, err)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.limits[device] = limitMiB
	return nil
}

// DeviceLimits returns the per-device overrides, keyed as they were set.
func (b *DeviceBudget) DeviceLimits() map[string]uint64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	return maps.Clone(b.limits)
}

// DeviceRef names one device: its stable ID and engine name. Either may be
// empty, not both.
type DeviceRef struct {
	ID   string
	Name string
}

// key resolves the ledger key and remembers the name/ID pairing. Callers
// hold b.mu.
func (b *DeviceBudget) key(d DeviceRef) string {
	if d.ID != "" {
		if d.Name != "" {
			b.ids[d.Name] = d.ID
			b.names[d.ID] = d.Name
		}
		return d.ID
	}
	if id, ok := b.ids[d.Name]; ok {
		return id
	}
	return d.Name
}

// limitOf returns the limit of a ledger key. Callers hold b.mu.
func (b *DeviceBudget) limitOf(key string) uint64 {
	if l, ok := b.limits[key]; ok {
		return l
	}
	if l, ok := b.limits[b.names[key]]; ok {
		return l
	}
	return b.limit
}

// DeviceBudgetStatus is one instance's view of the ledger.
type DeviceBudgetStatus struct {
	// Devices lists the devices this instance charges, in placement order.
	Devices []DeviceLedger `json:"devices,omitempty"`
	// Limit is the default per-device limit; a device may override it.
	Limit uint64 `json:"limit_mib"`
	// Reserved sums every reservation on this instance's devices, including
	// other instances sharing the ledger.
	Reserved uint64 `json:"reserved_mib"`
	Context  uint64 `json:"context_mib"`
}

// DeviceLedger is the ledger state of one device.
type DeviceLedger struct {
	ID   string `json:"id"`
	Name string `json:"name,omitempty"`
	// Limit is the effective limit of this device.
	Limit uint64 `json:"limit_mib"`
	// Reserved is held by every instance sharing the ledger.
	Reserved uint64 `json:"reserved_mib"`
	// Instance is held by this instance (weights and leased contexts).
	Instance uint64 `json:"instance_mib"`
}

// Snapshot returns every device the ledger has seen, sorted by ID, with the
// instance column left zero.
func (b *DeviceBudget) Snapshot() []DeviceLedger {
	if b == nil {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	keys := slices.Sorted(maps.Keys(b.used))
	out := make([]DeviceLedger, 0, len(keys))
	for _, k := range keys {
		out = append(out, DeviceLedger{ID: k, Name: b.names[k], Limit: b.limitOf(k), Reserved: b.used[k]})
	}
	return out
}

// DeviceCharge is one device's share of an atomic reservation.
type DeviceCharge struct {
	// ID is the stable device ID; empty uses an ID learned for Name.
	ID string
	// Name is the engine device name, for example CUDA0.
	Name      string
	FreeBytes func() uint64
	WeightMiB uint64
}

type accountDevice struct {
	key, name string
	free      func() uint64
}

// Account is one instance's handle on the ledger: its devices and the
// reclaimer that frees idle contexts.
type Account struct {
	budget  *DeviceBudget
	devices []accountDevice
	mu      sync.Mutex
	held    []uint64 // this instance's MiB per device
	reclaim func() bool
}

// Pressure identifies the device that blocked an atomic reservation.
type Pressure struct {
	Device              string
	Required, Available uint64
}

func (e *Pressure) Error() string {
	return fmt.Sprintf("%s: %s device memory requires %d MiB, %d MiB available", scheduler.ErrBusy, e.Device, e.Required, e.Available)
}
func (e *Pressure) Unwrap() error { return scheduler.ErrBusy }

// Status reports the ledger for this instance's devices.
func (a *Account) Status() *DeviceBudgetStatus {
	if a == nil {
		return nil
	}
	b := a.budget
	b.mu.Lock()
	defer b.mu.Unlock()
	a.mu.Lock()
	defer a.mu.Unlock()
	s := &DeviceBudgetStatus{Limit: b.limit, Context: b.context}
	for i, d := range a.devices {
		s.Devices = append(s.Devices, DeviceLedger{ID: d.key, Name: cmp.Or(d.name, b.names[d.key]), Limit: b.limitOf(d.key), Reserved: b.used[d.key], Instance: a.held[i]})
		s.Reserved += b.used[d.key]
	}
	return s
}

// Reservation is one atomic charge, released as a unit.
type Reservation struct {
	account *Account
	amounts []uint64
}

// Check all devices before charging any of them, under one ledger lock.
func (a *Account) reserve(amounts []uint64, headroom uint64) (*Reservation, error) {
	b := a.budget
	b.mu.Lock()
	defer b.mu.Unlock()
	for i, d := range a.devices {
		limit := b.limitOf(d.key)
		available := min(limit-min(b.used[d.key], limit), d.free()>>20)
		if amounts[i] > available || headroom > available-amounts[i] {
			return nil, &Pressure{cmp.Or(d.name, d.key), amounts[i] + headroom, available}
		}
	}
	a.mu.Lock()
	for i, d := range a.devices {
		b.used[d.key] += amounts[i]
		a.held[i] += amounts[i]
	}
	a.mu.Unlock()
	return &Reservation{a, amounts}, nil
}

// Reserve charges amount MiB to every device of the account, keeping
// headroom MiB free on each.
func (a *Account) Reserve(amount, headroom uint64) (*Reservation, error) {
	amounts := make([]uint64, len(a.devices))
	for i := range amounts {
		amounts[i] = amount
	}
	return a.reserve(amounts, headroom)
}

// Contexts leases n sequence contexts on every device, reclaiming idle
// prefixes when the ledger is full.
func (a *Account) Contexts(n int) (*Reservation, error) {
	if a == nil {
		return nil, nil
	}
	// Reserve releases the ledger lock before cache disposal releases a lease.
	for tries := 0; ; tries++ {
		r, err := a.Reserve(uint64(n)*a.budget.context, 0)
		if err == nil || a.reclaim == nil || tries >= 8 || !a.reclaim() {
			return r, err
		}
	}
}

// Release returns the reservation to the ledger. It is idempotent.
func (r *Reservation) Release() {
	if r == nil {
		return
	}
	a := r.account
	b := a.budget
	b.mu.Lock()
	defer b.mu.Unlock()
	a.mu.Lock()
	defer a.mu.Unlock()
	for i, n := range r.amounts {
		key := a.devices[i].key
		b.used[key] -= n
		a.held[i] -= n
	}
	r.amounts = nil
}

// Valid reports whether b is a usable ledger.
func Valid(b *DeviceBudget) bool { return b != nil && b.limit != 0 }

// ReserveModel requires headroom for one context before loading weights.
func ReserveModel(b *DeviceBudget, d DeviceRef, freeBytes func() uint64, sizeBytes uint64) (*Reservation, error) {
	return ReserveDevices(b, []DeviceCharge{{ID: d.ID, Name: d.Name, FreeBytes: freeBytes, WeightMiB: (sizeBytes + (1 << 20) - 1) >> 20}})
}

// ReserveDevices charges each device its weight share plus one context of
// headroom, atomically: either every device is charged or none is. Two
// charges that resolve to the same device ID are rejected, since one card
// cannot hold two shares of one instance.
func ReserveDevices(b *DeviceBudget, devices []DeviceCharge) (*Reservation, error) {
	if !Valid(b) || len(devices) == 0 {
		return nil, fmt.Errorf("missing device budget or devices")
	}
	a := &Account{budget: b, devices: make([]accountDevice, len(devices)), held: make([]uint64, len(devices))}
	amounts := make([]uint64, len(devices))
	b.mu.Lock()
	seen := map[string]bool{}
	for i, d := range devices {
		if d.ID == "" && d.Name == "" || d.FreeBytes == nil {
			b.mu.Unlock()
			return nil, fmt.Errorf("invalid device charge %q", cmp.Or(d.ID, d.Name))
		}
		key := b.key(DeviceRef{d.ID, d.Name})
		if seen[key] {
			b.mu.Unlock()
			return nil, fmt.Errorf("device %s charged twice (same stable ID %s)", cmp.Or(d.Name, key), key)
		}
		seen[key] = true
		a.devices[i] = accountDevice{key: key, name: d.Name, free: d.FreeBytes}
		amounts[i] = d.WeightMiB
	}
	b.mu.Unlock()
	return a.reserve(amounts, b.context)
}

// Account returns the instance account a reservation was charged to.
func (r *Reservation) Account() *Account {
	if r == nil {
		return nil
	}
	return r.account
}

// Budget returns the ledger the account charges.
func (a *Account) Budget() *DeviceBudget {
	if a == nil {
		return nil
	}
	return a.budget
}

// SetReclaimer attaches this model's idle prefix pool before publication.
func (a *Account) SetReclaimer(f func() bool) { a.reclaim = f }

// Learn records that engine name refers to the device with stable ID id, so
// later name-only charges and lookups use the ID. Empty values are ignored.
func (b *DeviceBudget) Learn(d DeviceRef) {
	if d.ID == "" || d.Name == "" {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.key(d)
}

// Remaining returns the unreserved budget of one device in MiB.
func (b *DeviceBudget) Remaining(d DeviceRef) uint64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	k := b.key(d)
	limit := b.limitOf(k)
	return limit - min(b.used[k], limit)
}

// Limit returns the default per-device reservation limit in MiB.
func (b *DeviceBudget) Limit() uint64 { return b.limit }

// DeviceLimit returns the effective limit of one device in MiB.
func (b *DeviceBudget) DeviceLimit(d DeviceRef) uint64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.limitOf(b.key(d))
}

// ContextMiB returns the estimated MiB charged per sequence context.
func (b *DeviceBudget) ContextMiB() uint64 { return b.context }
