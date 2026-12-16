package runtime

import (
	"context"
	"errors"
	"math"
	"sync/atomic"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// workerProcess is set in the isolated worker child. The host logs the one
// authoritative request line with its replica and route, so the child skips
// completion records to avoid emitting the same request twice.
var workerProcess atomic.Bool

// withRequestLog ensures ctx carries the shared request fields. Callers use
// it at the HTTP boundary or at a native/worker entry so admission, routing,
// loading and completion lines all name the same request. An existing scope
// from the HTTP layer keeps its id.
func withRequestLog(ctx context.Context, id string) context.Context {
	if applog.RequestFrom(ctx) != nil {
		return ctx
	}
	if id == "" {
		if t := observe.Active(ctx); t != nil {
			id = t.ID()
		}
	}
	return applog.WithRequest(ctx, applog.NewRequest(id))
}

// setRequestFields publishes the finished sample's placement fields on the
// request scope, so later lines in the same context stay consistent.
func setRequestFields(ctx context.Context, sample observe.Sample) {
	r := applog.RequestFrom(ctx)
	if r == nil {
		return
	}
	if sample.RequestID != "" {
		r.SetID(sample.RequestID)
	}
	r.SetModel(sample.Model)
	r.SetReplica(sample.Replica)
	r.SetRoute(sample.Route)
}

// logRequest writes the one structured line every finished request produces.
// It carries the correlation id, model and replica from the request scope,
// the end-to-end duration, bounded counters and only an error class/code.
// Prompt text, output text, identity values and session handles never enter
// the line.
func logRequest(ctx context.Context, kind string, sample observe.Sample, err error) {
	if workerProcess.Load() {
		return
	}
	ctx = withRequestLog(ctx, sample.RequestID)
	setRequestFields(ctx, sample)

	level := applog.LevelInfo
	switch sample.Outcome {
	case "ok":
	case "busy", "canceled":
		level = applog.LevelWarn
	default:
		level = applog.LevelError
	}

	// At is the entry time set at the HTTP handler or native entry, so the
	// duration covers routing and cold-load waits as well as generation.
	duration := sample.Total
	if !sample.At.IsZero() {
		duration = float64(time.Since(sample.At)) / float64(time.Millisecond)
	}

	args := []any{
		"kind", kind,
		"outcome", sample.Outcome,
		"duration_ms", roundMS(duration),
	}
	if sample.HTTP > 0 {
		args = append(args, "http_ms", roundMS(sample.HTTP))
	}
	if sample.Queue > 0 {
		args = append(args, "queue_ms", roundMS(sample.Queue))
	}
	if sample.Load > 0 {
		args = append(args, "load_ms", roundMS(sample.Load))
	}
	if sample.TTFT > 0 {
		args = append(args, "ttft_ms", roundMS(sample.TTFT))
	}
	args = append(args, "prompt_tokens", sample.Prompt)
	if !sample.Embedding {
		args = append(args, "output_tokens", sample.Output)
	}
	if sample.Cached > 0 {
		args = append(args, "cached_tokens", sample.Cached)
	}
	if sample.Outcome != "ok" {
		if class, code := errorClass(err); class != "" {
			args = append(args, "error_class", class, "error_code", code)
		}
	}
	applog.Log(ctx, level, "request", args...)
}

// errorClass maps a request failure to a bounded class and code for logs.
// The full error text stays out of request lines because it can carry
// caller-supplied values.
func errorClass(err error) (class, code string) {
	switch {
	case err == nil:
		return "", ""
	case errors.Is(err, context.DeadlineExceeded):
		return "canceled", "deadline_exceeded"
	case errors.Is(err, context.Canceled):
		return "canceled", "canceled"
	// ErrWorker wraps ErrBusy, so it must be classified first.
	case errors.Is(err, ErrWorker):
		return "backend", "worker"
	case errors.Is(err, scheduler.ErrBusy):
		return "resource", "busy"
	case errors.Is(err, ErrClosed):
		return "resource", "closed"
	case errors.Is(err, cache.ErrStale):
		return "rejected", "stale"
	case errors.Is(err, ErrPolicy):
		return "rejected", "policy"
	case errors.Is(err, ErrUnsupported):
		return "rejected", "unsupported"
	case errors.Is(err, contracts.ErrBackend):
		return "backend", "backend"
	default:
		return "invalid", "invalid"
	}
}

func roundMS(v float64) float64 {
	return math.Round(v*1000) / 1000
}

// logUnreached finishes a request that failed before an endpoint took it
// (for example a busy manager or a probe policy rejection). The endpoint path
// logs its own line, so callers must only use this for those early returns.
func logUnreached(ctx context.Context, kind, model string, err error) {
	if workerProcess.Load() {
		return
	}
	var sample observe.Sample
	if t := observe.Active(ctx); t != nil {
		sample = t.Finish(outcomeOf(err), 0, 0)
	}
	sample.Model = model
	logRequest(ctx, kind, sample, err)
}

// outcomeOf classifies a failed request for a completion record.
func outcomeOf(err error) string {
	switch {
	case err == nil:
		return "ok"
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		return "canceled"
	case errors.Is(err, ErrWorker):
		return "error"
	case errors.Is(err, scheduler.ErrBusy):
		return "busy"
	default:
		return "error"
	}
}
