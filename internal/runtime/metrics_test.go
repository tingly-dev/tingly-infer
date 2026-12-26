package runtime

import (
	"context"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// allowedLabels are the only label names /metrics may emit. Every one has a
// bounded value set controlled by the operator or by code.
var allowedLabels = []string{"model", "replica", "state", "device", "device_id", "outcome", "reason", "type", "le", "level", "kind", "split_mode"}

func parseMetrics(t *testing.T, text string) []observe.Parsed {
	t.Helper()
	samples, _, err := observe.ParseText(strings.NewReader(text))
	if err != nil {
		t.Fatalf("%v\n%s", err, text)
	}
	for _, s := range samples {
		for name := range s.Labels {
			if !slices.Contains(allowedLabels, name) {
				t.Fatalf("unexpected label %q on %s", name, s.Name)
			}
		}
	}
	return samples
}

func metricValue(t *testing.T, samples []observe.Parsed, name string, labels ...string) float64 {
	t.Helper()
next:
	for _, s := range samples {
		if s.Name != name {
			continue
		}
		for i := 0; i+1 < len(labels); i += 2 {
			if s.Labels[labels[i]] != labels[i+1] {
				continue next
			}
		}
		return s.Value
	}
	t.Fatalf("missing %s %v", name, labels)
	return 0
}

func hasMetric(samples []observe.Parsed, name string) bool {
	return slices.ContainsFunc(samples, func(s observe.Parsed) bool { return s.Name == name })
}

// TestMetricsNoIdentityLeak drives native and HTTP requests that carry
// credentials, tenant/user/session identities, prefix scopes and session
// handles, then checks that none of those values appear anywhere in the
// exposition, and that only bounded label names are used.
func TestMetricsNoIdentityLeak(t *testing.T) {
	r := identityRuntime(t)
	r.ep.observations = new(observe.Recorder)
	r.ep.tier, _ = cache.NewTier(cache.OffloadConfig{})
	secrets := []string{"tenant-zq1", "user-zq2", "conv-zq3", "scope-zq4", "owner-zq5", "gw-cred-zq6", "body-zq7"}
	prompt := []contracts.Message{{Role: "user", Content: "a long enough prompt body-zq7"}}
	id := cache.Identity{Tenant: secrets[0], User: secrets[1], Session: secrets[2]}
	for range 2 {
		if _, err := r.Chat(t.Context(), prompt, contracts.ChatOptions{MaxTokens: 4, Prefix: cache.PrefixKey{Scope: secrets[3]}, Identity: id}, nil); err != nil {
			t.Fatal(err)
		}
	}
	_, key, err := r.ChatSession(t.Context(), secrets[4], "", prompt, contracts.ChatOptions{MaxTokens: 4, Identity: id}, nil)
	if err != nil || key == "" {
		t.Fatal(key, err)
	}
	secrets = append(secrets, key)

	h := server.TrustIdentity(r.Handler(), secrets[5])
	send := func(method, path, body string, headers map[string]string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+secrets[5])
		for k, v := range headers {
			req.Header.Set(k, v)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		return w
	}
	w := send("POST", "/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":"a long enough prompt body-zq7"}]}`,
		map[string]string{server.TenantHeader: secrets[0], server.UserHeader: secrets[1], server.UserSessionHeader: secrets[2], server.SessionHeader: "new"})
	if w.Code != 200 || w.Header().Get(server.SessionHeader) == "" {
		t.Fatal(w.Code, w.Body.String())
	}
	secrets = append(secrets, w.Header().Get(server.SessionHeader))

	// /metrics is behind the same middleware as every other route.
	unauth := httptest.NewRecorder()
	h.ServeHTTP(unauth, httptest.NewRequest("GET", "/metrics", nil))
	if unauth.Code != 401 {
		t.Fatal("metrics served without credential", unauth.Code)
	}
	w = send("GET", "/metrics", "", nil)
	if w.Code != 200 || w.Header().Get("Content-Type") != observe.ContentType {
		t.Fatal(w.Code, w.Header())
	}
	out := w.Body.String()
	for _, s := range secrets {
		if strings.Contains(out, s) {
			t.Fatalf("metrics leak %q:\n%s", s, out)
		}
	}
	samples := parseMetrics(t, out)
	if v := metricValue(t, samples, "tingly_infer_requests_total", "model", "m", "replica", "0", "outcome", "ok"); v != 4 {
		t.Fatalf("ok requests = %v", v)
	}
	if metricValue(t, samples, "tingly_infer_prefix_cache_hits_total") != 1 || metricValue(t, samples, "tingly_infer_sessions") != 2 {
		t.Fatal("prefix hits or sessions")
	}
	if metricValue(t, samples, "tingly_infer_request_prompt_tokens_count") != 4 || metricValue(t, samples, "tingly_infer_request_queue_wait_seconds_bucket", "le", "+Inf") != 4 {
		t.Fatal("histograms")
	}
	var direct strings.Builder
	if err := r.WriteMetrics(&direct); err != nil || len(parseMetrics(t, direct.String())) != len(samples) {
		t.Fatal("WriteMetrics differs from /metrics", err)
	}
}

// TestManagerMetrics checks lifecycle, admission and placement series per
// replica, and that request histograms survive an idle unload.
func TestManagerMetrics(t *testing.T) {
	m := &Manager{models: map[string]*service{}}
	svc := addService(m, "chat", 2)
	addService(m, "idle", 1)
	for _, e := range m.all {
		e.obs = new(observe.Recorder)
	}
	for i, e := range svc.replicas {
		e.prepare = func() (loader, error) {
			return func([]string, bool) (*endpoint, error) {
				return &endpoint{caps: Capabilities{Streaming: true}, admission: scheduler.NewAdmission(1, 3, time.Minute),
					tier: mustTier(t), placement: &PlacementStatus{Level: "multi-device", SplitMode: "tensor", HostMiB: 3, Devices: []DevicePlacement{{Name: "CUDA" + string(rune('0'+i)), EstimatedMiB: 100, MeasuredMiB: 90, TotalMiB: 1000}}},
					generate: func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
						return contracts.Result{PromptTokens: 7, Text: "x"}, nil
					}, close: func() error { return nil }}, nil
			}, nil
		}
	}
	m.handler = server.Handler(map[string]server.Run{"chat": m.route("chat"), "idle": m.route("idle")}, m.Status, m.WriteMetrics)
	t.Cleanup(func() { m.Close() })
	if _, err := m.Chat(t.Context(), "chat", []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 1}, nil); err != nil {
		t.Fatal(err)
	}
	scrape := func() []observe.Parsed {
		w := httptest.NewRecorder()
		m.ServeHTTP(w, httptest.NewRequest("GET", "/metrics", nil))
		if w.Code != 200 {
			t.Fatal(w.Code)
		}
		return parseMetrics(t, w.Body.String())
	}
	s := scrape()
	served := ""
	for _, r := range []string{"0", "1"} {
		if metricValue(t, s, "tingly_infer_model_loads_total", "model", "chat", "replica", r) == 1 {
			served = r
		}
	}
	if served == "" {
		t.Fatal("no replica loaded")
	}
	if metricValue(t, s, "tingly_infer_model_state", "model", "chat", "replica", served, "state", "idle") != 1 ||
		metricValue(t, s, "tingly_infer_model_state", "model", "chat", "replica", served, "state", "running") != 0 ||
		metricValue(t, s, "tingly_infer_model_state", "model", "idle", "replica", "0", "state", "registered") != 1 {
		t.Fatal("state gauges")
	}
	if metricValue(t, s, "tingly_infer_model_loaded", "model", "idle") != 0 || metricValue(t, s, "tingly_infer_model_loaded", "model", "chat", "replica", served) != 1 {
		t.Fatal("loaded gauge")
	}
	if metricValue(t, s, "tingly_infer_admission_queue_capacity", "replica", served) != 3 {
		t.Fatal("admission")
	}
	if metricValue(t, s, "tingly_infer_route_decisions_total", "model", "chat", "replica", served, "reason", "least_loaded") != 1 ||
		metricValue(t, s, "tingly_infer_route_saved_tokens_total", "model", "chat", "replica", served) != 0 {
		t.Fatal("route decisions")
	}
	if metricValue(t, s, "tingly_infer_placement_measured_bytes", "replica", served) != 90<<20 || metricValue(t, s, "tingly_infer_placement_estimated_bytes", "replica", served) != 100<<20 {
		t.Fatal("placement")
	}
	if metricValue(t, s, "tingly_infer_placement_info", "replica", served, "level", "multi-device", "split_mode", "tensor") != 1 {
		t.Fatal("placement info")
	}
	if metricValue(t, s, "tingly_infer_placement_host_bytes", "replica", served) != 3<<20 {
		t.Fatal("placement host bytes")
	}
	if !hasMetric(s, "tingly_infer_kv_offload_ram_bytes") || hasMetric(s, "tingly_infer_batch_calls_total") {
		t.Fatal("optional families")
	}

	// Unload the replica: lifecycle counters move, histograms are kept.
	m.gate.Lock()
	m.mu.Lock()
	for _, e := range svc.replicas {
		if e.ep != nil {
			m.retire(e) // unlocks mu
			m.mu.Lock()
		}
	}
	m.mu.Unlock()
	m.gate.Unlock()
	s = scrape()
	if metricValue(t, s, "tingly_infer_model_unloads_total", "model", "chat", "replica", served) != 1 ||
		metricValue(t, s, "tingly_infer_model_loaded", "model", "chat", "replica", served) != 0 ||
		metricValue(t, s, "tingly_infer_request_prompt_tokens_count", "model", "chat", "replica", served) != 1 ||
		metricValue(t, s, "tingly_infer_placement_measured_bytes", "replica", served) != 90<<20 {
		t.Fatal("after unload")
	}
}

func mustTier(t *testing.T) *cache.Tier {
	tier, err := cache.NewTier(cache.OffloadConfig{HostBytes: 1 << 20, Fingerprint: "f"})
	if err != nil {
		t.Fatal(err)
	}
	return tier
}

// The configured KV cache type, its bytes and slot count are exposed with the
// bounded type label.
func TestKVMetrics(t *testing.T) {
	st := Status{KV: &KVStats{Type: "q8_0", BytesPerToken: 6528, BytesPerSlot: 3342336, Slots: 2, Bytes: 6684672}}
	var b strings.Builder
	if err := writeMetrics(&b, []metricSource{{model: "m", replica: "0", status: &st}}, nil); err != nil {
		t.Fatal(err)
	}
	s := parseMetrics(t, b.String())
	if metricValue(t, s, "tingly_infer_kv_cache_bytes", "model", "m") != 6684672 ||
		metricValue(t, s, "tingly_infer_kv_cache_slots", "model", "m") != 2 ||
		metricValue(t, s, "tingly_infer_kv_cache_type", "model", "m", "type", "q8_0") != 1 {
		t.Fatal("kv metrics")
	}
}

// Tool-call counters reach /metrics with their fixed names.
func TestToolGrammarMetrics(t *testing.T) {
	st := Status{ToolStats: &generation.ToolStats{GrammarFailures: 2, ParseFailures: 3, Repaired: 4}}
	var b strings.Builder
	if err := writeMetrics(&b, []metricSource{{model: "m", replica: "0", status: &st}}, nil); err != nil {
		t.Fatal(err)
	}
	samples := parseMetrics(t, b.String())
	for name, want := range map[string]float64{
		"tingly_infer_tool_grammar_failures_total": 2,
		"tingly_infer_tool_parse_failures_total":   3,
		"tingly_infer_tool_repaired_total":         4,
	} {
		if got := metricValue(t, samples, name, "model", "m", "replica", "0"); got != want {
			t.Fatalf("%s = %v, want %v", name, got, want)
		}
	}
}

// Persistent digest counters reach /metrics once, without model labels, and
// status reports whether the persistent cache is enabled.
func TestDigestCacheMetrics(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "digests.json")
	path := filepath.Join(dir, "weights.bin")
	if err := os.WriteFile(path, []byte("weights"), 0600); err != nil {
		t.Fatal(err)
	}
	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	sum := strings.Repeat("a", 64)
	first := model.NewModelDigestCache()
	if err := first.EnablePersistent(file); err != nil {
		t.Fatal(err)
	}
	if _, ok := first.Lookup(path, st); ok {
		t.Fatal("empty persistent cache hit")
	}
	first.Store(path, st, sum)

	// A second cache models the next process: it reads the persistent file.
	second := model.NewModelDigestCache()
	if err := second.EnablePersistent(file); err != nil {
		t.Fatal(err)
	}
	if hit, ok := second.Lookup(path, st); !ok || hit != sum {
		t.Fatalf("persistent hit = %q %v", hit, ok)
	}

	var b strings.Builder
	// The same cache on two replicas must still produce one series.
	sources := []metricSource{
		{model: "a", replica: "0", digests: second},
		{model: "b", replica: "0", digests: second},
	}
	if err := writeMetrics(&b, sources, nil); err != nil {
		t.Fatal(err)
	}
	samples := parseMetrics(t, b.String())
	for name, want := range map[string]float64{
		"tingly_infer_digest_cache_enabled":                 1,
		"tingly_infer_digest_cache_persistent":              1,
		"tingly_infer_digest_cache_persistent_hits_total":   1,
		"tingly_infer_digest_cache_persistent_misses_total": 0,
		"tingly_infer_digest_cache_entries":                 1,
		"tingly_infer_digest_cache_persistent_entries":      1,
	} {
		if got := metricValue(t, samples, name); got != want {
			t.Fatalf("%s = %v, want %v", name, got, want)
		}
	}
	count := 0
	for _, s := range samples {
		if s.Name == "tingly_infer_digest_cache_persistent_hits_total" {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("digest hits series emitted %d times", count)
	}

	ep := &endpoint{caps: Capabilities{Streaming: true}, admission: scheduler.NewAdmission(1, 0, 0), observations: new(observe.Recorder), digests: second}
	got := ep.status()
	if got.DigestCache == nil || !got.DigestCache.Persistent || !got.DigestCache.Enabled {
		t.Fatalf("endpoint status: %+v", got.DigestCache)
	}
	var opts CPUOptions
	opts.SetDigestCache(second)
	if !effectiveOptions(opts).PersistentDigestCache {
		t.Fatal("effective options hide the persistent digest cache")
	}
}

// TestDeviceBudgetMetrics emits the shared ledger once per device ID and the
// replica's own share per device.
func TestDeviceBudgetMetrics(t *testing.T) {
	b, err := memory.NewDeviceBudget(1000, 10)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.SetDeviceLimit("CUDA1", 500); err != nil {
		t.Fatal(err)
	}
	free := func() uint64 { return 1 << 40 }
	r, err := memory.ReserveDevices(b, []memory.DeviceCharge{
		{ID: "local/ggml/0000:01:00.0", Name: "CUDA0", FreeBytes: free, WeightMiB: 100},
		{ID: "local/ggml/0000:02:00.0", Name: "CUDA1", FreeBytes: free, WeightMiB: 50},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Release()
	st := &Status{DeviceBudget: r.Account().Status()}
	src := []metricSource{{model: "a", replica: "0", status: st, budget: b}, {model: "b", replica: "0", budget: b}}
	var w strings.Builder
	if err := writeMetrics(&w, src, nil); err != nil {
		t.Fatal(err)
	}
	s := parseMetrics(t, w.String())
	if metricValue(t, s, "tingly_infer_device_budget_limit_bytes", "device_id", "local/ggml/0000:02:00.0", "device", "CUDA1") != 500<<20 ||
		metricValue(t, s, "tingly_infer_device_budget_reserved_bytes", "device_id", "local/ggml/0000:01:00.0") != 100<<20 ||
		metricValue(t, s, "tingly_infer_device_budget_instance_bytes", "model", "a", "device_id", "local/ggml/0000:02:00.0") != 50<<20 {
		t.Fatal(w.String())
	}
	n := 0
	for _, p := range s {
		if p.Name == "tingly_infer_device_budget_limit_bytes" {
			n++
		}
	}
	if n != 2 {
		t.Fatalf("ledger emitted %d limit series, want 2 (once per device)", n)
	}
}
