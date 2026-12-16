package log

import (
	"bytes"
	"context"
	"encoding/json"
	"sort"
	"strings"
	"testing"
	"time"
)

func decodeLines(t *testing.T, b *bytes.Buffer) []map[string]any {
	t.Helper()
	var out []map[string]any
	dec := json.NewDecoder(bytes.NewReader(b.Bytes()))
	for dec.More() {
		var m map[string]any
		if err := dec.Decode(&m); err != nil {
			t.Fatalf("decode %q: %v", b.String(), err)
		}
		out = append(out, m)
	}
	return out
}

func TestJSONRecordFields(t *testing.T) {
	var buf bytes.Buffer
	lg, err := New(&buf, "json", "debug")
	if err != nil {
		t.Fatal(err)
	}
	ctx := WithRequest(context.Background(), NewRequest("req-abc"))
	r := RequestFrom(ctx)
	r.SetModel("qwen2.5-0.5b-instruct")
	r.SetReplica(2)
	r.SetRoute("cache_hit")
	lg.Info(ctx, "request", "duration_ms", 12.5, "error_class", "rejected", "error_code", "policy")

	lines := decodeLines(t, &buf)
	if len(lines) != 1 {
		t.Fatalf("lines = %d", len(lines))
	}
	m := lines[0]
	for key, want := range map[string]any{
		"request_id":  "req-abc",
		"model":       "qwen2.5-0.5b-instruct",
		"replica":     float64(2),
		"route":       "cache_hit",
		"msg":         "request",
		"level":       "info",
		"duration_ms": 12.5,
		"error_class": "rejected",
		"error_code":  "policy",
	} {
		if got := m[key]; got != want {
			t.Fatalf("%s = %#v, want %#v (line %v)", key, got, want, m)
		}
	}
	ts, ok := m["time"].(string)
	if !ok {
		t.Fatalf("time missing: %v", m)
	}
	if _, err := time.Parse(timeLayout, ts); err != nil {
		t.Fatalf("time %q is not RFC3339 milliseconds: %v", ts, err)
	}
	if !strings.Contains(ts, ".") {
		t.Fatalf("time %q lacks millisecond fraction", ts)
	}
}

func TestLevelFiltering(t *testing.T) {
	var buf bytes.Buffer
	lg, err := New(&buf, "json", "warn")
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	lg.Debug(ctx, "debug-line")
	lg.Info(ctx, "info-line")
	lg.Warn(ctx, "warn-line")
	lg.Error(ctx, "error-line")

	lines := decodeLines(t, &buf)
	if len(lines) != 2 {
		t.Fatalf("lines = %d, want 2: %v", len(lines), lines)
	}
	if lines[0]["msg"] != "warn-line" || lines[0]["level"] != "warn" {
		t.Fatalf("first = %v", lines[0])
	}
	if lines[1]["msg"] != "error-line" || lines[1]["level"] != "error" {
		t.Fatalf("second = %v", lines[1])
	}
}

func TestWarnLimitedDeduplicatesRepeats(t *testing.T) {
	var buf bytes.Buffer
	lg, err := New(&buf, "json", "debug")
	if err != nil {
		t.Fatal(err)
	}
	lim := NewLimiter(time.Hour)
	base := time.Now()
	lim.now = func() time.Time { return base }
	lg.SetLimiter(lim)

	for i := 0; i < 3; i++ {
		lg.WarnLimited(context.Background(), "grammar:a", "tool grammar unavailable", "model", "a")
	}
	lines := decodeLines(t, &buf)
	if len(lines) != 1 {
		t.Fatalf("repeats wrote %d lines, want 1", len(lines))
	}
	if _, ok := lines[0]["suppressed"]; ok {
		t.Fatalf("first line carried a suppressed count: %v", lines[0])
	}

	lim.now = func() time.Time { return base.Add(2 * time.Hour) }
	lg.WarnLimited(context.Background(), "grammar:a", "tool grammar unavailable", "model", "a")
	lines = decodeLines(t, &buf)
	if len(lines) != 2 {
		t.Fatalf("window expiry wrote %d lines, want 2", len(lines))
	}
	if got := lines[1]["suppressed"]; got != float64(2) {
		t.Fatalf("suppressed = %#v, want 2", got)
	}

	// A different key is independent.
	lg.WarnLimited(context.Background(), "grammar:b", "tool grammar unavailable", "model", "b")
	if lines = decodeLines(t, &buf); len(lines) != 3 {
		t.Fatalf("distinct key wrote %d lines, want 3", len(lines))
	}
}

// The request scope contributes correlation and placement only. Nothing a
// caller could set as prompt text, identity or a session handle is attached.
func TestRequestScopeCarriesOnlyBoundedFields(t *testing.T) {
	var buf bytes.Buffer
	lg, err := New(&buf, "json", "debug")
	if err != nil {
		t.Fatal(err)
	}
	ctx := WithRequest(context.Background(), NewRequest("req-1"))
	r := RequestFrom(ctx)
	r.SetModel("m")
	r.SetReplica(0)
	r.SetRoute("least_loaded")
	lg.Info(ctx, "request")

	lines := decodeLines(t, &buf)
	if len(lines) != 1 {
		t.Fatalf("lines = %d", len(lines))
	}
	keys := make([]string, 0, len(lines[0]))
	for k := range lines[0] {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	want := []string{"level", "model", "msg", "replica", "request_id", "route", "time"}
	if strings.Join(keys, ",") != strings.Join(want, ",") {
		t.Fatalf("keys = %v, want %v", keys, want)
	}
}

func TestDetachShadowsRequestScope(t *testing.T) {
	var buf bytes.Buffer
	lg, err := New(&buf, "json", "debug")
	if err != nil {
		t.Fatal(err)
	}
	ctx := WithRequest(context.Background(), NewRequest("outer"))
	lg.Info(Detach(ctx), "item")
	lines := decodeLines(t, &buf)
	if len(lines) != 1 {
		t.Fatalf("lines = %d", len(lines))
	}
	if _, ok := lines[0]["request_id"]; ok {
		t.Fatalf("detected inherited request_id: %v", lines[0])
	}
}

func TestLimiterEvictsExpiredKeys(t *testing.T) {
	lim := NewLimiter(time.Minute)
	base := time.Now()
	lim.now = func() time.Time { return base }
	lim.maxKeys = 2
	for _, key := range []string{"a", "b"} {
		if ok, _ := lim.Allow(key); !ok {
			t.Fatalf("%s was suppressed", key)
		}
	}
	// The map is full and nothing has expired: a new cause still gets its
	// first line by evicting the entry whose window ends soonest.
	if ok, _ := lim.Allow("c"); !ok {
		t.Fatal("new key was suppressed on a full map")
	}
	lim.now = func() time.Time { return base.Add(2 * time.Minute) }
	if ok, _ := lim.Allow("d"); !ok {
		t.Fatal("expired entries were not evicted")
	}
}

func TestWorkerEnvRoundTrip(t *testing.T) {
	prev := Default()
	t.Cleanup(func() { SetDefault(prev) })
	lg, err := New(&bytes.Buffer{}, "json", "warn")
	if err != nil {
		t.Fatal(err)
	}
	SetDefault(lg)
	env := WorkerEnv()
	if len(env) != 2 || env[0] != EnvFormat+"=json" || env[1] != EnvLevel+"=WARN" {
		t.Fatalf("WorkerEnv = %v", env)
	}
	t.Setenv(EnvFormat, "json")
	t.Setenv(EnvLevel, "warn")
	var buf bytes.Buffer
	if err := SetupFromEnv(&buf); err != nil {
		t.Fatal(err)
	}
	Info(context.Background(), "filtered")
	Error(context.Background(), "kept")
	lines := decodeLines(t, &buf)
	if len(lines) != 1 || lines[0]["msg"] != "kept" || lines[0]["level"] != "error" {
		t.Fatalf("lines = %v", lines)
	}
}

func TestParseConfig(t *testing.T) {
	for _, level := range []string{"", "debug", "INFO", "warn", "warning", "error"} {
		if _, err := New(&bytes.Buffer{}, "text", level); err != nil {
			t.Fatalf("level %q: %v", level, err)
		}
	}
	if _, err := New(&bytes.Buffer{}, "yaml", "info"); err == nil {
		t.Fatal("accepted an unknown format")
	}
	if _, err := New(&bytes.Buffer{}, "text", "verbose"); err == nil {
		t.Fatal("accepted an unknown level")
	}
}

func TestTextFormat(t *testing.T) {
	var buf bytes.Buffer
	lg, err := New(&buf, "text", "info")
	if err != nil {
		t.Fatal(err)
	}
	ctx := WithRequest(context.Background(), NewRequest("req-text"))
	lg.Info(ctx, "request", "duration_ms", 1)
	line := buf.String()
	for _, want := range []string{"level=info", "msg=request", "request_id=req-text", "duration_ms=1"} {
		if !strings.Contains(line, want) {
			t.Fatalf("line %q missing %q", line, want)
		}
	}
}
