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
	Limit    uint64 `json:"limit_mib"`
	Reserved uint64 `json:"reserved_mib"`
	Context  uint64 `json:"context_mib"`
}

type Account struct {
	budget    *VRAMBudget
	name      string
	freeBytes func() uint64
	reclaim   func() bool
}

func (a *Account) Status() *VRAMStatus {
	if a == nil {
		return nil
	}
	b := a.budget
	b.mu.Lock()
	defer b.mu.Unlock()
	return &VRAMStatus{Limit: b.limit, Reserved: b.used[a.name], Context: b.context}
}

type Reservation struct {
	account *Account
	amount  uint64
}

// Minimum headroom is checked but not charged until actually leased.
func (a *Account) Reserve(amount, headroom uint64) (*Reservation, error) {
	b := a.budget
	b.mu.Lock()
	defer b.mu.Unlock()
	available := min(b.limit-b.used[a.name], a.freeBytes()>>20)
	if amount > available || headroom > available-amount {
		return nil, fmt.Errorf("%w: %s VRAM requires %d MiB plus %d MiB headroom, %d MiB available", scheduler.ErrBusy, a.name, amount, headroom, available)
	}
	b.used[a.name] += amount
	return &Reservation{a, amount}, nil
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
	b.used[r.account.name] -= r.amount
	r.amount = 0
}

func Valid(b *VRAMBudget) bool { return b != nil && b.limit != 0 }

// ReserveModel requires headroom for one context before loading weights.
func ReserveModel(b *VRAMBudget, name string, freeBytes func() uint64, sizeBytes uint64) (*Reservation, error) {
	a := &Account{budget: b, name: name, freeBytes: freeBytes}
	return a.Reserve((sizeBytes+(1<<20)-1)>>20, b.context)
}

func (r *Reservation) Account() *Account {
	if r == nil {
		return nil
	}
	return r.account
}

// SetReclaimer attaches this model's idle prefix pool before publication.
func (a *Account) SetReclaimer(f func() bool) { a.reclaim = f }
