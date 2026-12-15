package memory

import "sync"

// HostBudget is a process-level ledger of host RAM held by offloaded KV, in
// bytes. Pass the same pointer to every model so their tiers share one cap.
// A zero limit only counts, which still reports the process total.
type HostBudget struct {
	mu          sync.Mutex
	limit, used int64
}

type HostStatus struct {
	Limit int64 `json:"limit_bytes,omitempty"`
	Used  int64 `json:"used_bytes"`
}

func NewHostBudget(limitMiB uint64) *HostBudget {
	return &HostBudget{limit: int64(min(limitMiB, 1<<40)) << 20}
}

// LimitBytes reports the configured cap in bytes. Zero means unlimited.
func (b *HostBudget) LimitBytes() int64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.limit
}

// TryReserve charges n bytes unless that would exceed the limit.
func (b *HostBudget) TryReserve(n int64) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.limit > 0 && b.used+n > b.limit {
		return false
	}
	b.used += n
	return true
}

func (b *HostBudget) Release(n int64) {
	b.mu.Lock()
	b.used -= n
	b.mu.Unlock()
}

func (b *HostBudget) Status() HostStatus {
	b.mu.Lock()
	defer b.mu.Unlock()
	return HostStatus{Limit: b.limit, Used: b.used}
}
