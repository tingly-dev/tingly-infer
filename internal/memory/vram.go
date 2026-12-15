package memory

import (
	"fmt"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// VRAMBudget is a shared admission ledger, in MiB per device. Pass the same
// pointer to independent runtimes to account for their combined reservations.
type VRAMBudget struct {
	mu             sync.Mutex
	limit, context uint64
	used           map[string]uint64
}

func NewVRAMBudget(limitMiB, contextMiB uint64) (*VRAMBudget, error) {
	if contextMiB == 0 || contextMiB >= limitMiB || limitMiB > 1<<40 {
		return nil, fmt.Errorf("VRAM budget requires 0 < context MiB < limit MiB <= 2^40")
	}
	return &VRAMBudget{limit: limitMiB, context: contextMiB, used: make(map[string]uint64)}, nil
}

type VRAMStatus struct {
	Devices  map[string]uint64 `json:"reserved_by_device_mib,omitempty"`
	Limit    uint64            `json:"limit_mib"`
	Reserved uint64            `json:"reserved_mib"`
	Context  uint64            `json:"context_mib"`
}

type DeviceCharge struct {
	Name      string
	FreeBytes func() uint64
	WeightMiB uint64
}

type Account struct {
	budget  *VRAMBudget
	devices []DeviceCharge
	reclaim func() bool
}

// Pressure identifies the device that blocked an atomic reservation.
type Pressure struct {
	Device              string
	Required, Available uint64
}

func (e *Pressure) Error() string {
	return fmt.Sprintf("%s: %s VRAM requires %d MiB, %d MiB available", scheduler.ErrBusy, e.Device, e.Required, e.Available)
}
func (e *Pressure) Unwrap() error { return scheduler.ErrBusy }

func (a *Account) Status() *VRAMStatus {
	if a == nil {
		return nil
	}
	b := a.budget
	b.mu.Lock()
	defer b.mu.Unlock()
	s := &VRAMStatus{Limit: b.limit, Context: b.context, Devices: make(map[string]uint64)}
	for _, d := range a.devices {
		s.Devices[d.Name] = b.used[d.Name]
		s.Reserved += b.used[d.Name]
	}
	return s
}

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
		available := min(b.limit-b.used[d.Name], d.FreeBytes()>>20)
		if amounts[i] > available || headroom > available-amounts[i] {
			return nil, &Pressure{d.Name, amounts[i] + headroom, available}
		}
	}
	for i, d := range a.devices {
		b.used[d.Name] += amounts[i]
	}
	return &Reservation{a, amounts}, nil
}

func (a *Account) Reserve(amount, headroom uint64) (*Reservation, error) {
	amounts := make([]uint64, len(a.devices))
	for i := range amounts {
		amounts[i] = amount
	}
	return a.reserve(amounts, headroom)
}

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

func (r *Reservation) Release() {
	if r == nil {
		return
	}
	b := r.account.budget
	b.mu.Lock()
	defer b.mu.Unlock()
	for i, n := range r.amounts {
		b.used[r.account.devices[i].Name] -= n
	}
	r.amounts = nil
}

func Valid(b *VRAMBudget) bool { return b != nil && b.limit != 0 }

// ReserveModel requires headroom for one context before loading weights.
func ReserveModel(b *VRAMBudget, name string, freeBytes func() uint64, sizeBytes uint64) (*Reservation, error) {
	return ReserveDevices(b, []DeviceCharge{{name, freeBytes, (sizeBytes + (1 << 20) - 1) >> 20}})
}

func ReserveDevices(b *VRAMBudget, devices []DeviceCharge) (*Reservation, error) {
	if !Valid(b) || len(devices) == 0 {
		return nil, fmt.Errorf("missing VRAM budget or devices")
	}
	seen := map[string]bool{}
	amounts := make([]uint64, len(devices))
	for i, d := range devices {
		if d.Name == "" || seen[d.Name] || d.FreeBytes == nil {
			return nil, fmt.Errorf("invalid VRAM device %q", d.Name)
		}
		seen[d.Name] = true
		amounts[i] = d.WeightMiB
	}
	a := &Account{budget: b, devices: append([]DeviceCharge(nil), devices...)}
	return a.reserve(amounts, b.context)
}

func (r *Reservation) Account() *Account {
	if r == nil {
		return nil
	}
	return r.account
}

// SetReclaimer attaches this model's idle prefix pool before publication.
func (a *Account) SetReclaimer(f func() bool) { a.reclaim = f }

// Remaining returns the unreserved budget for one device in MiB.
func (b *VRAMBudget) Remaining(name string) uint64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.limit - min(b.used[name], b.limit)
}

// Limit returns the per-device reservation limit in MiB.
func (b *VRAMBudget) Limit() uint64 { return b.limit }

// ContextMiB returns the estimated MiB charged per sequence context.
func (b *VRAMBudget) ContextMiB() uint64 { return b.context }
