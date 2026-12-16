package server

import (
	"context"
	"net/http"
	"time"

	applog "github.com/tingly-dev/tingly-infer/internal/log"
)

// statusWriter records the status code of a buffered JSON route so its
// envelope can be logged once. It is not used on streaming routes, which
// would need the Flusher interface.
type statusWriter struct {
	http.ResponseWriter
	status int
}

func (w *statusWriter) WriteHeader(code int) {
	if w.status == 0 {
		w.status = code
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusWriter) Write(b []byte) (int, error) {
	if w.status == 0 {
		w.status = 200
	}
	return w.ResponseWriter.Write(b)
}

// logEnvelope writes one request line for a route that does not run through
// endpoint.run, such as rerank. Its internal embedding calls log their own
// lines under distinct ids. Fields match the inference request line.
func logEnvelope(ctx context.Context, kind, model string, started time.Time, status int) {
	if r := applog.RequestFrom(ctx); r != nil && model != "" {
		r.SetModel(model)
	}
	level, outcome := applog.LevelInfo, "ok"
	class, code := "", ""
	switch {
	case status == 0:
		level, outcome, class, code = applog.LevelWarn, "canceled", "canceled", "canceled"
	case status == http.StatusTooManyRequests:
		level, outcome, class, code = applog.LevelWarn, "busy", "resource", "busy"
	case status == http.StatusRequestTimeout || status == http.StatusGatewayTimeout:
		level, outcome, class, code = applog.LevelWarn, "canceled", "canceled", "deadline_exceeded"
	case status >= 500:
		level, outcome, class, code = applog.LevelError, "error", "backend", "backend"
	case status >= 400:
		level, outcome, class, code = applog.LevelWarn, "error", "invalid", "invalid"
	}
	args := []any{"kind", kind, "outcome", outcome, "duration_ms", float64(time.Since(started)) / float64(time.Millisecond)}
	if class != "" {
		args = append(args, "error_class", class, "error_code", code)
	}
	applog.Log(ctx, level, "request", args...)
}
