package observe

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"time"
)

// RequestIDHeader carries a caller-supplied request id. A worker honours it
// only from a trusted, authenticated caller; otherwise it generates one.
const RequestIDHeader = "X-Request-Id"

// maxRequestIDLen bounds what a request id may cost in memory, logs and the
// debug ring.
const maxRequestIDLen = 128

type requestIDKey struct{}

// WithRequestID attaches a correlation id to ctx. Native callers and the
// trusted HTTP layer use it before a request trace starts. An unsafe id is
// ignored, so the trace generates its own instead of storing content.
func WithRequestID(ctx context.Context, id string) context.Context {
	if id = CleanRequestID(id); id == "" {
		return ctx
	}
	return context.WithValue(ctx, requestIDKey{}, id)
}

// RequestID returns the correlation id carried by ctx, or "".
func RequestID(ctx context.Context) string {
	id, _ := ctx.Value(requestIDKey{}).(string)
	return id
}

// NewRequestID returns an opaque random request id. It carries no request
// content, identity or model information.
func NewRequestID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "req-" + hex.EncodeToString(b[:])
}

// ValidRequestID reports whether id is safe to echo in a header, store in the
// ring and write to logs: 1..128 visible ASCII characters with no spaces or
// control bytes. Content-bearing or multi-line values are rejected.
func ValidRequestID(id string) bool {
	if id == "" || len(id) > maxRequestIDLen {
		return false
	}
	for i := 0; i < len(id); i++ {
		if c := id[i]; c < 0x21 || c > 0x7e {
			return false
		}
	}
	return true
}

// CleanRequestID returns id when it is safe to use, otherwise "".
func CleanRequestID(id string) string {
	if ValidRequestID(id) {
		return id
	}
	return ""
}

type pendingKey struct{}

// Begin starts a request trace as early as possible, at the HTTP handler or
// the native entry point. Layers between that entry and the backend (the
// replica manager, the load wait) call Begin again with the same context and
// receive the same trace. Begin does not start the generation phases; Start
// adopts the trace and anchors them.
func Begin(ctx context.Context, id string) (context.Context, *Trace) {
	if t, _ := ctx.Value(pendingKey{}).(*Trace); t != nil {
		if id != "" {
			t.id = id
		}
		return ctx, t
	}
	if id == "" {
		id = RequestID(ctx)
	}
	if id == "" {
		id = NewRequestID()
	}
	t := &Trace{id: id, entry: time.Now()}
	return context.WithValue(ctx, pendingKey{}, t), t
}

// Pending returns the request trace begun for ctx before the backend call,
// or nil. It is the trace a routing or loading stage records on.
func Pending(ctx context.Context) *Trace {
	t, _ := ctx.Value(pendingKey{}).(*Trace)
	return t
}

// Detach shadows a pending request trace so a request started in the same
// context subtree begins its own record. Batch items use it to avoid
// inheriting the batch request's trace.
func Detach(ctx context.Context) context.Context {
	return context.WithValue(ctx, pendingKey{}, (*Trace)(nil))
}

type routeSeed struct {
	route   string
	load    time.Duration
	replica int
	ok      bool
}

type seedKey struct{}

// WithRouteSeed carries a routing decision made once for a group of requests,
// such as a batch that leases one replica for its whole run, into the trace
// each item starts later.
func WithRouteSeed(ctx context.Context, replica int, route string, load time.Duration) context.Context {
	return context.WithValue(ctx, seedKey{}, routeSeed{replica: replica, route: route, load: load, ok: true})
}

func seedFrom(ctx context.Context) (routeSeed, bool) {
	s, ok := ctx.Value(seedKey{}).(routeSeed)
	return s, ok && s.ok
}

// RouteInfo returns the replica chosen for the request and the routing reason.
func (t *Trace) RouteInfo() (int, string) {
	if t == nil {
		return 0, ""
	}
	return t.replica, t.route
}

// LoadWaitTime returns the accumulated cold-load wait.
func (t *Trace) LoadWaitTime() time.Duration {
	if t == nil {
		return 0
	}
	return t.loadWait
}

// Active returns the trace the current stage should record on: the endpoint
// trace once Start bound it, otherwise the pending request trace. It is nil
// when the request is not traced, and every Trace method tolerates nil.
func Active(ctx context.Context) *Trace {
	if t := From(ctx); t != nil {
		return t
	}
	return Pending(ctx)
}
