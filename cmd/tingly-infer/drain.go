package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// retryAfter is the coarse delay advertised while draining. A supervisor or
// load balancer is expected to stop sending requests altogether; the header
// only keeps a client from retrying immediately.
const retryAfter = "1"

// errForcedExit is returned by serveUntilSignal when the drain grace expired
// and the injected exit did not terminate the process (tests).
var errForcedExit = errors.New("drain grace exceeded")

// drainState stops admitting new work, tracks requests that must finish, and
// cancels them when the operator or the shutdown deadline requires it. It is
// the process-level lifecycle for the standalone service; native library
// users keep calling Close themselves.
type drainState struct {
	mu       sync.Mutex
	base     func(io.Writer) error
	grace    time.Duration
	draining bool
	started  time.Time
	inflight int
	next     uint64
	begins   uint64
	admitted uint64
	canceled uint64
	aborts   uint64
	killed   uint64
	cancels  map[uint64]*requestSlot
	done     chan struct{} // closed once draining and inflight is zero
}

// requestSlot is one admitted request. canceled makes repeated aborts count
// each request at most once.
type requestSlot struct {
	cancel   context.CancelFunc
	canceled bool
}

func newDrain(grace time.Duration, base func(io.Writer) error) *drainState {
	return &drainState{grace: grace, base: base, cancels: make(map[uint64]*requestSlot), done: make(chan struct{})}
}

// drainSnapshot is safe to copy and serialize.
type drainSnapshot struct {
	Status   string    `json:"status"`
	Ready    bool      `json:"ready"`
	Draining bool      `json:"draining"`
	Inflight int       `json:"inflight"`
	Admitted uint64    `json:"admitted"`
	Canceled uint64    `json:"canceled"`
	Aborts   uint64    `json:"aborts"`
	Killed   uint64    `json:"killed_workers"`
	Begins   uint64    `json:"-"`
	Started  time.Time `json:"started,omitempty"`
}

func (d *drainState) snapshot() drainSnapshot {
	d.mu.Lock()
	defer d.mu.Unlock()
	s := drainSnapshot{Ready: !d.draining, Draining: d.draining, Inflight: d.inflight, Admitted: d.admitted,
		Canceled: d.canceled, Aborts: d.aborts, Killed: d.killed, Begins: d.begins, Started: d.started}
	if d.draining {
		s.Status = "draining"
		if d.inflight == 0 {
			s.Status = "drained"
		}
	} else {
		s.Status = "ready"
	}
	return s
}

// Begin stops admission. It reports whether this call started the drain.
func (d *drainState) Begin() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.draining {
		return false
	}
	d.draining, d.started = true, time.Now()
	d.begins++
	d.closeIfEmptyLocked()
	return true
}

// closeIfEmptyLocked closes done once the drain has no work left.
func (d *drainState) closeIfEmptyLocked() {
	if !d.draining || d.inflight != 0 {
		return
	}
	select {
	case <-d.done:
	default:
		close(d.done)
	}
}

// enter reserves in-flight accounting for one request. It refuses admission
// after Begin, so a request cannot slip in between the drain decision and the
// first rejection.
func (d *drainState) enter(cancel context.CancelFunc) (uint64, bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.draining {
		return 0, false
	}
	d.next++
	d.admitted++
	d.inflight++
	d.cancels[d.next] = &requestSlot{cancel: cancel}
	return d.next, true
}

func (d *drainState) leave(id uint64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if _, ok := d.cancels[id]; !ok {
		return
	}
	delete(d.cancels, id)
	d.inflight--
	d.closeIfEmptyLocked()
}

// Abort cancels every in-flight request and returns how many were canceled.
// It also begins the drain when called first.
func (d *drainState) Abort() int {
	d.mu.Lock()
	if !d.draining {
		d.draining, d.started = true, time.Now()
		d.begins++
	}
	d.aborts++
	waiters := make([]context.CancelFunc, 0, len(d.cancels))
	for _, slot := range d.cancels {
		if slot.canceled {
			continue
		}
		slot.canceled = true
		waiters = append(waiters, slot.cancel)
	}
	n := len(waiters)
	d.canceled += uint64(n)
	d.closeIfEmptyLocked()
	d.mu.Unlock()
	for _, cancel := range waiters {
		cancel()
	}
	return n
}

// recordKilled counts worker processes force-terminated after the grace.
func (d *drainState) recordKilled(n int) {
	if n <= 0 {
		return
	}
	d.mu.Lock()
	d.killed += uint64(n)
	d.mu.Unlock()
}

// Wait blocks until the drain is empty or ctx is done. It reports drained.
func (d *drainState) Wait(ctx context.Context) bool {
	select {
	case <-d.done:
		return true
	case <-ctx.Done():
		return false
	}
}

// serveReady answers the process-level readiness probe. /healthz keeps
// reporting per-model state and is owned by the model handler.
func (d *drainState) serveReady(w http.ResponseWriter, r *http.Request) {
	s := d.snapshot()
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if s.Draining {
		w.Header().Set("Retry-After", retryAfter)
		w.WriteHeader(http.StatusServiceUnavailable)
	} else {
		w.WriteHeader(http.StatusOK)
	}
	json.NewEncoder(w).Encode(map[string]any{"status": s.Status, "ready": s.Ready, "inflight": s.Inflight})
}

// serveDrain handles POST /admin/drain. An optional ?grace= duration bounds
// how long the call waits; ?abort=1 cancels outstanding work instead.
func (d *drainState) serveDrain(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	grace := d.grace
	if raw := q.Get("grace"); raw != "" {
		v, err := time.ParseDuration(raw)
		if err != nil || v < 0 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": map[string]string{"message": "invalid grace: " + raw, "type": "invalid_request_error"}})
			return
		}
		grace = v
	}
	if grace > time.Hour {
		grace = time.Hour
	}
	// The drain response is written after waiting, which can exceed the
	// server's absolute WriteTimeout. Extend this response's deadline.
	_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(grace + 10*time.Second))
	if abort := q.Get("abort"); abort == "1" || strings.EqualFold(abort, "true") {
		n := d.Abort()
		if grace > 0 {
			ctx, cancel := context.WithTimeout(r.Context(), grace)
			d.Wait(ctx)
			cancel()
		}
		s := d.snapshot()
		writeJSON(w, http.StatusOK, drainAnswer(s, "aborted", n))
		return
	}
	first := d.Begin()
	drained := false
	if grace > 0 {
		ctx, cancel := context.WithTimeout(r.Context(), grace)
		drained = d.Wait(ctx)
		cancel()
	} else {
		s := d.snapshot()
		drained = s.Inflight == 0
	}
	s := d.snapshot()
	status := "draining"
	if drained {
		status = "drained"
	}
	answer := drainAnswer(s, status, 0)
	answer["first"] = first
	answer["grace"] = grace.String()
	writeJSON(w, http.StatusOK, answer)
}

func drainAnswer(s drainSnapshot, status string, canceled int) map[string]any {
	answer := map[string]any{
		"status": status, "drained": s.Inflight == 0, "draining": s.Draining,
		"inflight": s.Inflight, "admitted": s.Admitted, "canceled": s.Canceled,
		"aborts": s.Aborts, "killed_workers": s.Killed,
	}
	if canceled > 0 {
		answer["canceled_now"] = canceled
	}
	if !s.Started.IsZero() {
		answer["started"] = s.Started.UTC().Format(time.RFC3339Nano)
	}
	return answer
}

// serveMetrics appends process lifecycle counters to the model exposition so
// a scraper sees drain and worker-kill events next to the per-model metrics.
func (d *drainState) serveMetrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", observe.ContentType)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if d.base != nil {
		if err := d.base(w); err != nil {
			return
		}
	}
	d.writeMetrics(w)
}

func (d *drainState) writeMetrics(w io.Writer) {
	s := d.snapshot()
	gauge := func(name, help string, v float64) {
		fmt.Fprintf(w, "# HELP tingly_infer_%s %s\n# TYPE tingly_infer_%s gauge\ntingly_infer_%s %g\n", name, help, name, name, v)
	}
	counter := func(name, help string, v float64) {
		fmt.Fprintf(w, "# HELP tingly_infer_%s_total %s\n# TYPE tingly_infer_%s_total counter\ntingly_infer_%s_total %g\n", name, help, name, name, v)
	}
	on := 0.0
	if s.Draining {
		on = 1
	}
	gauge("draining", "1 while the process is draining and rejects new work.", on)
	gauge("drain_inflight_requests", "Requests admitted before the drain that are still running.", float64(s.Inflight))
	counter("drain_starts", "Drains started by an operator or a termination signal.", float64(s.Begins))
	counter("drain_admitted_requests", "Requests admitted since process start.", float64(s.Admitted))
	counter("drain_canceled_requests", "In-flight requests canceled by an abort.", float64(s.Canceled))
	counter("drain_aborts", "Drain abort calls, including repeated calls.", float64(s.Aborts))
	counter("drain_workers_killed", "Isolated worker processes force-terminated after the drain grace.", float64(s.Killed))
}

func writeJSON(w http.ResponseWriter, status int, body map[string]any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(body)
}

// probeRequest reports routes that stay available during a drain: health,
// readiness, metrics and model discovery do not execute inference.
func probeRequest(r *http.Request) bool {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		return false
	}
	switch {
	case r.URL.Path == "/readyz", r.URL.Path == "/healthz", r.URL.Path == "/metrics":
		return true
	case r.URL.Path == "/v1/models", strings.HasPrefix(r.URL.Path, "/v1/models/"):
		return true
	}
	return false
}

// gate admits and accounts for one request. Requests that arrive after Begin
// receive 503 with Retry-After; their context is canceled by Abort.
func (d *drainState) gate(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if probeRequest(r) {
			next.ServeHTTP(w, r)
			return
		}
		ctx, cancel := context.WithCancel(r.Context())
		defer cancel()
		id, ok := d.enter(cancel)
		if !ok {
			cancel()
			w.Header().Set("Retry-After", retryAfter)
			writeJSON(w, http.StatusServiceUnavailable, map[string]any{
				"error": map[string]any{"message": "server is draining", "type": "server_error"},
			})
			return
		}
		defer d.leave(id)
		next.ServeHTTP(w, r.WithContext(ctx))
	})
}

// withDrain mounts readiness and, behind the same bearer check as
// /admin/reload, the drain endpoint in front of the model handler.
func withDrain(next http.Handler, d *drainState, admin bool) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /readyz", d.serveReady)
	if admin {
		mux.HandleFunc("POST /admin/drain", d.serveDrain)
	}
	if d.base != nil {
		mux.HandleFunc("GET /metrics", d.serveMetrics)
	}
	mux.Handle("/", d.gate(next))
	return mux
}

// serveUntilSignal serves ln until it fails or a termination signal arrives,
// then drains. The injected exit lets tests observe the forced-exit path.
func serveUntilSignal(server *http.Server, ln net.Listener, signals <-chan os.Signal, d *drainState, grace time.Duration, closeRuntime func() error, terminate func() int, exit func(int)) error {
	errc := make(chan error, 1)
	go func() { errc <- server.Serve(ln) }()
	select {
	case err := <-errc:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case sig := <-signals:
		applog.Info(context.Background(), "draining", "signal", sig.String(), "grace", grace.String())
		// A second signal escalates: cancel the remaining work and close the
		// connections so the drain cannot wait out a long grace.
		done := make(chan struct{})
		defer close(done)
		go func() {
			select {
			case again := <-signals:
				applog.Warn(context.Background(), "drain_escalated", "signal", again.String())
				d.Abort()
				if terminate != nil {
					terminate()
				}
				server.Close()
			case <-done:
			}
		}()
		return drainAndShutdown(server, d, grace, closeRuntime, terminate, exit)
	}
}

// drainAndShutdown stops admission, waits for in-flight requests and streams,
// then closes the runtime. If the grace expires (or is zero) it cancels the
// remaining requests, force-terminates isolated workers and exits non-zero.
// It never waits on a stuck native call past the grace.
func drainAndShutdown(server *http.Server, d *drainState, grace time.Duration, closeRuntime func() error, terminate func() int, exit func(int)) error {
	if closeRuntime == nil {
		closeRuntime = func() error { return nil }
	}
	started := time.Now()
	d.Begin()
	if grace > 0 {
		ctx, cancel := context.WithTimeout(context.Background(), grace)
		defer cancel()
		if err := server.Shutdown(ctx); err == nil {
			// Shutdown waited for the HTTP handlers. Close the runtime
			// (which drains shared loads and stops isolated children)
			// before exiting.
			closed := make(chan error, 1)
			go func() { closed <- closeRuntime() }()
			select {
			case err := <-closed:
				if err != nil {
					applog.Warn(context.Background(), "drain_close_failed", "error", err)
				}
				applog.Info(context.Background(), "drained", "duration_ms", time.Since(started).Milliseconds())
				return nil
			case <-ctx.Done():
			}
		}
	}
	n := d.Abort()
	killed := 0
	if terminate != nil {
		killed = terminate()
	}
	d.recordKilled(killed)
	applog.Error(context.Background(), "drain_grace_exceeded", "grace", grace.String(), "canceled", n, "killed", killed)
	server.Close()
	applog.Error(context.Background(), "forced_exit")
	exit(1)
	return errForcedExit
}
