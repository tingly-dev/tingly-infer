// Package log writes structured operational logs for tingly-infer.
//
// It wraps log/slog so the worker has no external logging dependency. A line
// carries the request correlation id and the model/replica fields when the
// context holds a Request, without every call site passing them again.
//
// Records never contain prompt text, generated output, identity values,
// credentials or session handles. Call sites choose the bounded fields; the
// Request type only exposes the correlation and placement fields.
package log

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Level is a log severity. The values match log/slog.
type Level = slog.Level

const (
	LevelDebug = slog.LevelDebug
	LevelInfo  = slog.LevelInfo
	LevelWarn  = slog.LevelWarn
	LevelError = slog.LevelError
)

// timeLayout is RFC3339 with exactly three fractional digits (milliseconds).
const timeLayout = "2006-01-02T15:04:05.000Z07:00"

// ParseLevel maps the operator flag value to a slog level. An empty value
// means info; matching is case-insensitive.
func ParseLevel(s string) (Level, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "info":
		return LevelInfo, nil
	case "debug":
		return LevelDebug, nil
	case "warn", "warning":
		return LevelWarn, nil
	case "error":
		return LevelError, nil
	}
	return LevelInfo, fmt.Errorf("log level must be debug, info, warn or error, got %q", s)
}

// replaceAttr formats the built-in time as RFC3339 milliseconds and the
// level as lowercase, so text and JSON output agree.
func replaceAttr(groups []string, a slog.Attr) slog.Attr {
	if len(groups) != 0 {
		return a
	}
	switch a.Key {
	case slog.TimeKey:
		if t, ok := a.Value.Any().(time.Time); ok {
			return slog.String(slog.TimeKey, t.Format(timeLayout))
		}
	case slog.LevelKey:
		if level, ok := a.Value.Any().(slog.Level); ok {
			return slog.String(slog.LevelKey, strings.ToLower(level.String()))
		}
	}
	return a
}

// Environment variables carry the operator's log settings to an isolated
// worker, which re-executes the binary before flag parsing.
const (
	EnvFormat = "TINGLY_INFER_LOG_FORMAT"
	EnvLevel  = "TINGLY_INFER_LOG_LEVEL"
)

// Logger writes structured records. It is safe for concurrent use. A nil
// Logger discards everything, so callers may keep an optional logger.
type Logger struct {
	handler slog.Handler
	limiter *Limiter
	format  string
	level   Level
}

// New builds a logger for the given format (text or json) and minimum level.
func New(w io.Writer, format, level string) (*Logger, error) {
	lvl, err := ParseLevel(level)
	if err != nil {
		return nil, err
	}
	if w == nil {
		w = os.Stderr
	}
	name := strings.ToLower(strings.TrimSpace(format))
	opts := &slog.HandlerOptions{Level: lvl, ReplaceAttr: replaceAttr}
	var h slog.Handler
	switch name {
	case "":
		name = "text"
		h = slog.NewTextHandler(w, opts)
	case "text":
		h = slog.NewTextHandler(w, opts)
	case "json":
		h = slog.NewJSONHandler(w, opts)
	default:
		return nil, fmt.Errorf("log format must be text or json, got %q", format)
	}
	return &Logger{handler: h, limiter: NewLimiter(time.Minute), format: name, level: lvl}, nil
}

// Enabled reports whether the logger would write at level.
func (l *Logger) Enabled(ctx context.Context, level Level) bool {
	return l != nil && l.handler.Enabled(nonNil(ctx), level)
}

// SetLimiter replaces the rate limiter used by WarnLimited. A nil limiter
// disables suppression.
func (l *Logger) SetLimiter(limiter *Limiter) {
	if l != nil {
		l.limiter = limiter
	}
}

// Log writes one record. args are key/value pairs, slog.Attr values, or a mix.
// Request fields from ctx are prepended.
func (l *Logger) Log(ctx context.Context, level Level, msg string, args ...any) {
	if l == nil {
		return
	}
	ctx = nonNil(ctx)
	if !l.handler.Enabled(ctx, level) {
		return
	}
	attrs := make([]slog.Attr, 0, 2*len(args)+4)
	if r := RequestFrom(ctx); r != nil {
		attrs = r.appendAttrs(attrs)
	}
	attrs = appendArgs(attrs, args)
	rec := slog.NewRecord(time.Now(), level, msg, 0)
	rec.AddAttrs(attrs...)
	_ = l.handler.Handle(ctx, rec)
}

// Debug, Info, Warn and Error write at the corresponding level.
func (l *Logger) Debug(ctx context.Context, msg string, args ...any) {
	l.Log(ctx, LevelDebug, msg, args...)
}
func (l *Logger) Info(ctx context.Context, msg string, args ...any) {
	l.Log(ctx, LevelInfo, msg, args...)
}
func (l *Logger) Warn(ctx context.Context, msg string, args ...any) {
	l.Log(ctx, LevelWarn, msg, args...)
}
func (l *Logger) Error(ctx context.Context, msg string, args ...any) {
	l.Log(ctx, LevelError, msg, args...)
}

// WarnLimited writes a warning at most once per key in each limiter window.
// The next allowed line reports how many repeats were suppressed. Callers key
// on the stable cause (for example a model and its grammar error) so one
// noisy model cannot flood the log.
func (l *Logger) WarnLimited(ctx context.Context, key, msg string, args ...any) {
	if l == nil {
		return
	}
	ctx = nonNil(ctx)
	if !l.handler.Enabled(ctx, LevelWarn) {
		return
	}
	allowed, suppressed := l.limiter.Allow(key)
	if !allowed {
		return
	}
	if suppressed > 0 {
		args = append(append([]any(nil), args...), "suppressed", suppressed)
	}
	l.Log(ctx, LevelWarn, msg, args...)
}

// appendArgs converts slog-style arguments to attributes. Malformed pairs
// become !BADKEY rather than panicking, matching slog itself.
func appendArgs(dst []slog.Attr, args []any) []slog.Attr {
	for i := 0; i < len(args); {
		switch a := args[i].(type) {
		case slog.Attr:
			dst = append(dst, a)
			i++
		case string:
			if i+1 >= len(args) {
				dst = append(dst, slog.String("!BADKEY", a))
				i++
				continue
			}
			if next, ok := args[i+1].(slog.Attr); ok {
				dst = append(dst, slog.Attr{Key: a, Value: next.Value})
			} else {
				dst = append(dst, slog.Any(a, args[i+1]))
			}
			i += 2
		default:
			dst = append(dst, slog.Any("!BADKEY", a))
			i++
		}
	}
	return dst
}

func nonNil(ctx context.Context) context.Context {
	if ctx == nil {
		return context.Background()
	}
	return ctx
}

// --- process default ---

var defaultLogger atomic.Pointer[Logger]

// Default returns the process logger, creating a text/info logger on stderr
// when Setup has not run.
func Default() *Logger {
	if l := defaultLogger.Load(); l != nil {
		return l
	}
	l, err := New(os.Stderr, "text", "info")
	if err != nil {
		return nil
	}
	if defaultLogger.CompareAndSwap(nil, l) {
		return l
	}
	return defaultLogger.Load()
}

// SetDefault installs the process logger. A nil logger makes Default rebuild
// the text/info fallback.
func SetDefault(l *Logger) { defaultLogger.Store(l) }

// Setup builds and installs the process logger from the operator flags.
func Setup(w io.Writer, format, level string) error {
	l, err := New(w, format, level)
	if err != nil {
		return err
	}
	SetDefault(l)
	return nil
}

// Format returns the configured output format of this logger.
func (l *Logger) Format() string {
	if l == nil {
		return "text"
	}
	return l.format
}

// Level returns the configured minimum level of this logger.
func (l *Logger) Level() Level {
	if l == nil {
		return LevelInfo
	}
	return l.level
}

// WorkerEnv returns the environment that makes an isolated worker use the
// host's log settings. The worker re-executes the binary before flag parsing,
// so it cannot receive -log-format/-log-level as arguments.
func WorkerEnv() []string {
	l := Default()
	return []string{EnvFormat + "=" + l.Format(), EnvLevel + "=" + l.Level().String()}
}

// SetupFromEnv installs the process logger from WorkerEnv, falling back to
// text/info when the variables are unset.
func SetupFromEnv(w io.Writer) error {
	format := os.Getenv(EnvFormat)
	level := os.Getenv(EnvLevel)
	if format == "" {
		format = "text"
	}
	if level == "" {
		level = "info"
	}
	return Setup(w, format, level)
}

// --- context-carried logger ---

type loggerKey struct{}

// WithLogger carries a logger in ctx. Logging helpers prefer it over the
// process default, so tests and embedding callers can isolate their output.
func WithLogger(ctx context.Context, l *Logger) context.Context {
	return context.WithValue(nonNil(ctx), loggerKey{}, l)
}

// FromContext returns the logger carried by ctx, or the process default.
func FromContext(ctx context.Context) *Logger {
	if ctx != nil {
		if l, ok := ctx.Value(loggerKey{}).(*Logger); ok && l != nil {
			return l
		}
	}
	return Default()
}

// Debug, Info, Warn, Error, WarnLimited and Log write through the logger
// carried by ctx (or the process default).
func Debug(ctx context.Context, msg string, args ...any) { FromContext(ctx).Debug(ctx, msg, args...) }
func Info(ctx context.Context, msg string, args ...any)  { FromContext(ctx).Info(ctx, msg, args...) }
func Warn(ctx context.Context, msg string, args ...any)  { FromContext(ctx).Warn(ctx, msg, args...) }
func Error(ctx context.Context, msg string, args ...any) { FromContext(ctx).Error(ctx, msg, args...) }
func Log(ctx context.Context, level Level, msg string, args ...any) {
	FromContext(ctx).Log(ctx, level, msg, args...)
}
func WarnLimited(ctx context.Context, key, msg string, args ...any) {
	FromContext(ctx).WarnLimited(ctx, key, msg, args...)
}

// --- request fields ---

// Request carries the fields every line of one request shares: the
// correlation id and, once known, the model, replica and route. It never
// accepts prompt text, identity values, credentials or session handles.
type Request struct {
	mu         sync.Mutex
	id         string
	model      string
	route      string
	replica    int
	hasReplica bool
}

type requestKey struct{}

// NewRequest creates a request scope for id. An empty id yields an empty
// scope, which contributes no request_id field.
func NewRequest(id string) *Request { return &Request{id: id} }

// ID returns the correlation id.
func (r *Request) ID() string {
	if r == nil {
		return ""
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.id
}

// SetID replaces the correlation id. The completion path calls it with the
// trace's final id so the log line always matches the id returned to the
// client.
func (r *Request) SetID(id string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.id = id
	r.mu.Unlock()
}

// SetModel records the model ID serving the request.
func (r *Request) SetModel(model string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.model = model
	r.mu.Unlock()
}

// SetReplica records the replica index serving the request.
func (r *Request) SetReplica(index int) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.replica, r.hasReplica = index, true
	r.mu.Unlock()
}

// SetRoute records the routing reason. It is a fixed enumeration.
func (r *Request) SetRoute(reason string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.route = reason
	r.mu.Unlock()
}

func (r *Request) appendAttrs(dst []slog.Attr) []slog.Attr {
	if r == nil {
		return dst
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.id != "" {
		dst = append(dst, slog.String("request_id", r.id))
	}
	if r.model != "" {
		dst = append(dst, slog.String("model", r.model))
	}
	if r.hasReplica {
		dst = append(dst, slog.Int("replica", r.replica))
	}
	if r.route != "" {
		dst = append(dst, slog.String("route", r.route))
	}
	return dst
}

// WithRequest carries a request scope in ctx.
func WithRequest(ctx context.Context, r *Request) context.Context {
	return context.WithValue(nonNil(ctx), requestKey{}, r)
}

// RequestFrom returns the request scope carried by ctx, or nil.
func RequestFrom(ctx context.Context) *Request {
	if ctx == nil {
		return nil
	}
	r, _ := ctx.Value(requestKey{}).(*Request)
	return r
}

// Detach shadows a request scope so a request started in the same context
// subtree begins its own record. Batch items use it like observe.Detach.
func Detach(ctx context.Context) context.Context {
	return context.WithValue(nonNil(ctx), requestKey{}, (*Request)(nil))
}

// --- rate limiting ---

type limitEntry struct {
	next       time.Time
	suppressed int
}

// Limiter suppresses repeated warnings for one key within a window. Once the
// window elapses the next call is allowed and carries the suppressed count.
// The number of tracked keys is bounded, so a pathological stream of distinct
// causes cannot grow memory without limit.
type Limiter struct {
	mu      sync.Mutex
	entries map[string]*limitEntry
	now     func() time.Time
	window  time.Duration
	maxKeys int
}

// NewLimiter creates a limiter with the given window. A non-positive window
// defaults to one minute. A nil Limiter allows every call.
func NewLimiter(window time.Duration) *Limiter {
	if window <= 0 {
		window = time.Minute
	}
	return &Limiter{
		entries: make(map[string]*limitEntry),
		now:     time.Now,
		window:  window,
		maxKeys: 256,
	}
}

// Allow reports whether a warning for key may be written and, when it may,
// how many repeats were suppressed since the previous allowed line.
func (l *Limiter) Allow(key string) (bool, int) {
	if l == nil {
		return true, 0
	}
	if key == "" {
		key = "default"
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	if e := l.entries[key]; e != nil {
		if now.Before(e.next) {
			e.suppressed++
			return false, 0
		}
		n := e.suppressed
		e.suppressed = 0
		e.next = now.Add(l.window)
		return true, n
	}
	if len(l.entries) >= l.maxKeys {
		// Drop expired keys first; only then evict the entry whose window
		// ends soonest. A new cause must get its first line even after a
		// long uptime has filled the map.
		for k, e := range l.entries {
			if !now.Before(e.next) {
				delete(l.entries, k)
			}
		}
		if len(l.entries) >= l.maxKeys {
			var oldest string
			var at time.Time
			for k, e := range l.entries {
				if oldest == "" || e.next.Before(at) {
					oldest, at = k, e.next
				}
			}
			delete(l.entries, oldest)
		}
	}
	l.entries[key] = &limitEntry{next: now.Add(l.window)}
	return true, 0
}
