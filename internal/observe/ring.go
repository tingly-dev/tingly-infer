package observe

import (
	"sync"
	"sync/atomic"
)

// Ring keeps the most recent request records in a bounded in-memory buffer.
// It is off unless a process enables it, and it stores only Sample values,
// which never contain prompt text, outputs, identity values or credentials.
//
// Add and Recent are safe for concurrent use. When the buffer is full, the
// oldest record is overwritten and counted in dropped, so the ring always
// keeps the newest Capacity records.
type Ring struct {
	mu       sync.Mutex
	samples  []Sample
	next     int
	capacity int
	dropped  uint64
}

// NewRing creates a ring of capacity records. A non-positive capacity makes
// a disabled ring that stores nothing.
func NewRing(capacity int) *Ring {
	if capacity < 0 {
		capacity = 0
	}
	return &Ring{capacity: capacity}
}

// Add records one finished request.
func (r *Ring) Add(s Sample) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.capacity == 0 {
		return
	}
	if len(r.samples) < r.capacity {
		r.samples = append(r.samples, s)
		r.next = len(r.samples) % r.capacity
		return
	}
	r.dropped++
	r.samples[r.next] = s
	r.next = (r.next + 1) % r.capacity
}

// Recent returns the retained records oldest first. The caller owns the
// returned slice.
func (r *Ring) Recent() []Sample {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.samples) == 0 {
		return nil
	}
	if len(r.samples) < r.capacity || r.next == 0 {
		return append([]Sample(nil), r.samples...)
	}
	out := make([]Sample, 0, len(r.samples))
	out = append(out, r.samples[r.next:]...)
	out = append(out, r.samples[:r.next]...)
	return out
}

// Stats reports the configured capacity, the number of stored records and
// how many older records were overwritten.
func (r *Ring) Stats() (capacity, stored int, dropped uint64) {
	if r == nil {
		return 0, 0, 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.capacity, len(r.samples), r.dropped
}

// defaultRing is the process-wide ring the recorder feeds and /debug/requests
// reads. It is nil until a service enables it.
var defaultRing atomic.Pointer[Ring]

// SetRing installs the process-wide request ring. A nil ring disables
// collection. Counters in Recorder are always kept, regardless.
func SetRing(r *Ring) { defaultRing.Store(r) }

// EnableRing enables the process-wide ring with capacity records. A
// non-positive capacity disables it.
func EnableRing(capacity int) {
	if capacity <= 0 {
		defaultRing.Store(nil)
		return
	}
	defaultRing.Store(NewRing(capacity))
}

// CurrentRing returns the process-wide ring, or nil when disabled.
func CurrentRing() *Ring { return defaultRing.Load() }

// Requests returns the debug view of the process-wide ring.
func Requests() (enabled bool, capacity, stored int, dropped uint64, recent []Sample) {
	r := CurrentRing()
	if r == nil {
		return false, 0, 0, 0, nil
	}
	capacity, stored, dropped = r.Stats()
	return true, capacity, stored, dropped, r.Recent()
}
