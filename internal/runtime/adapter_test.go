package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/device/metal"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func adapterEndpoint(t *testing.T, infos []backend.AdapterInfo, generate chatFunc) *endpoint {
	t.Helper()
	return &endpoint{
		backend: "llama", window: 512, caps: Capabilities{Streaming: true, SessionCache: true, LoRA: len(infos) > 0},
		adapters: adapterStates(infos), admission: scheduler.NewAdmission(1, 0, 0), generate: generate, observations: new(observe.Recorder),
	}
}

func TestNormalizeAdapters(t *testing.T) {
	digest := strings.Repeat("a", 64)
	got, err := normalizeAdapters([]backend.LoRA{{Name: "tone", Path: "/x.gguf", SHA256: strings.ToUpper(digest)}})
	if err != nil || got[0].SHA256 != digest || got[0].Name != "tone" {
		t.Fatal(got, err)
	}
	for name, list := range map[string][]backend.LoRA{
		"duplicate": {{Name: "a", Path: "/x", SHA256: digest}, {Name: "a", Path: "/y", SHA256: digest}},
		"name":      {{Name: "bad name", Path: "/x", SHA256: digest}},
		"empty":     {{Name: "", Path: "/x", SHA256: digest}},
		"path":      {{Name: "a", Path: "", SHA256: digest}},
		"digest":    {{Name: "a", Path: "/x", SHA256: "abc"}},
	} {
		if _, err := normalizeAdapters(list); err == nil {
			t.Fatalf("%s accepted", name)
		}
	}
	if got, err := normalizeAdapters(nil); err != nil || got != nil {
		t.Fatal(got, err)
	}
}

func TestAdapterOptionLimits(t *testing.T) {
	digest := strings.Repeat("a", 64)
	lora := []backend.LoRA{{Name: "tone", Path: "/a.gguf", SHA256: digest}}
	if _, err := (CPUOptions{Backend: "llama", GPULayers: metal.Auto, Parallel: 4, Batch: true, Sessions: 8, PrefixSlots: 5, Context: 128, Adapters: lora}).normalized(); err == nil || !strings.Contains(err.Error(), "at most 20 sequences") {
		t.Fatalf("metal sequence cap: %v", err)
	}
	if _, err := imageOptions(CPUOptions{Adapters: lora}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("image adapters: %v", err)
	}
}

func TestAdapterNamespace(t *testing.T) {
	if base := adapterNamespace("", 0); base != "" {
		t.Fatal(base)
	}
	if zero := adapterNamespace("tone", 0); zero != "" {
		t.Fatal("scale zero must share the base partition:", zero)
	}
	a, b, c := adapterNamespace("tone", 1), adapterNamespace("tone", 2), adapterNamespace("other", 1)
	if a == b || a == c || b == c || a == "" {
		t.Fatal(a, b, c)
	}
	if adapterNamespace("tone", 1) != a {
		t.Fatal("unstable")
	}
}

func TestAdapterSelection(t *testing.T) {
	var seen contracts.ChatOptions
	runs := 0
	infos := []backend.AdapterInfo{{Name: "tone", State: "loaded", Bytes: 2 << 20}, {Name: "broken", State: "failed", Error: "digest mismatch"}}
	ep := adapterEndpoint(t, infos, func(_ context.Context, _ []contracts.Message, opt contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		runs++
		seen = opt
		return contracts.Result{Text: "ok"}, nil
	})
	res, err := ep.run(context.Background(), nil, contracts.ChatOptions{MaxTokens: 4, Adapter: "tone", AdapterScale: 0.5}, nil, contracts.SessionRequest{})
	if err != nil || res.Text != "ok" || seen.Adapter != "tone" || seen.AdapterScale != 0.5 || runs != 1 {
		t.Fatal(res, seen, runs, err)
	}
	for _, tc := range []struct {
		name string
		opt  contracts.ChatOptions
		want string
		err  error
	}{
		{"unknown", contracts.ChatOptions{MaxTokens: 4, Adapter: "nope", AdapterScale: 1}, "unknown LoRA adapter", ErrUnsupported},
		{"failed", contracts.ChatOptions{MaxTokens: 4, Adapter: "broken", AdapterScale: 1}, "digest mismatch", ErrUnsupported},
		{"scale", contracts.ChatOptions{MaxTokens: 4, Adapter: "tone", AdapterScale: -1}, "adapter scale", nil},
		{"orphan scale", contracts.ChatOptions{MaxTokens: 4, AdapterScale: 1}, "requires an adapter", nil},
	} {
		_, err := ep.run(context.Background(), nil, tc.opt, nil, contracts.SessionRequest{})
		if err == nil || !strings.Contains(err.Error(), tc.want) || tc.err != nil && !errors.Is(err, tc.err) {
			t.Fatalf("%s: %v", tc.name, err)
		}
	}
	st := ep.status()
	if len(st.Adapters) != 2 || st.Adapters[0].Name != "broken" || st.Adapters[1].Name != "tone" ||
		st.Adapters[1].Requests != 2 || st.Adapters[1].Failures != 1 || st.Adapters[0].Requests != 1 || st.Adapters[0].Failures != 1 {
		t.Fatalf("%+v", st.Adapters)
	}
	raw, err := json.Marshal(st.Adapters[1])
	if err != nil || !strings.Contains(string(raw), `"name":"tone"`) || !strings.Contains(string(raw), `"bytes":2097152`) || !strings.Contains(string(raw), `"load_failed":false`) {
		t.Fatalf("%s %v", raw, err)
	}
}

type prefixState struct {
	tokens []int
	gone   bool
}

func (s *prefixState) Dispose()      { s.gone = true }
func (s *prefixState) Retained() int { return len(s.tokens) }
func (s *prefixState) Match(ids []int) int {
	return cache.ReusablePrefix(s.tokens, ids)
}

// TestAdapterPrefixIsolation proves that an automatic prefix entry created by
// a base request cannot be leased by an adapter request with the same scope.
// The KV residual stream depends on the adapter, so this is a correctness
// boundary, not an optimisation.
func TestAdapterPrefixIsolation(t *testing.T) {
	ids := []int{1, 2, 3, 4, 5, 6, 7, 8}
	ep := adapterEndpoint(t, []backend.AdapterInfo{{Name: "tone", State: "loaded"}}, func(_ context.Context, _ []contracts.Message, opt contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		state := contracts.Session(opt, ids, nil)
		if state == nil {
			t.Fatal("prefix cache disabled")
		}
		cached := state.Match(ids)
		if s, ok := state.(*prefixState); ok {
			s.tokens = append(s.tokens, ids[cached:]...)
		}
		return contracts.Result{CachedTokens: cached}, nil
	})
	ep.prefixes = cache.New(2, 0, 0, func() cache.State { return &prefixState{} })
	run := func(name string, scale float32) contracts.Result {
		t.Helper()
		res, err := ep.run(context.Background(), nil, contracts.ChatOptions{MaxTokens: 4, Adapter: name, AdapterScale: scale, Prefix: cache.PrefixKey{Scope: "docs"}}, nil, contracts.SessionRequest{})
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	if res := run("", 0); res.CachedTokens != 0 {
		t.Fatalf("first base request reused %d tokens", res.CachedTokens)
	}
	if res := run("", 0); res.CachedTokens != len(ids)-1 {
		t.Fatalf("base repeat reused %d", res.CachedTokens)
	}
	if res := run("tone", 0); res.CachedTokens != len(ids)-1 {
		t.Fatalf("scale zero did not share the base KV: %d", res.CachedTokens)
	}
	if res := run("tone", 1); res.CachedTokens != 0 {
		t.Fatalf("adapter reused base KV: %d", res.CachedTokens)
	}
	if res := run("tone", 1); res.CachedTokens != len(ids)-1 {
		t.Fatalf("adapter repeat reused %d", res.CachedTokens)
	}
	if res := run("tone", 2); res.CachedTokens != 0 {
		t.Fatalf("adapter scale change reused KV: %d", res.CachedTokens)
	}
	ep.prefixes.ForgetPrefixes("docs")
	if _, entries, _ := ep.prefixes.Stats(); entries != 0 {
		t.Fatalf("ForgetPrefixes left %d adapter entries", entries)
	}
}

// TestManagerResidentAdapterProbe rejects a failed adapter on a resident
// model before taking a lease or evicting another instance.
func TestManagerResidentAdapterProbe(t *testing.T) {
	svc := &service{config: ModelConfig{ID: "m", Options: CPUOptions{Adapters: []backend.LoRA{{Name: "bad"}}}}}
	svc.replicas = []*managed{{svc: svc, ep: &endpoint{adapters: adapterStates([]backend.AdapterInfo{
		{Name: "bad", State: "failed", Error: "digest does not match pinned"},
	}), caps: Capabilities{LoRA: true}}}}
	m := &Manager{models: map[string]*service{"m": svc}}
	_, err := m.route("m")(context.Background(), nil, contracts.ChatOptions{MaxTokens: 4, Adapter: "bad", AdapterScale: 1}, nil, contracts.SessionRequest{})
	if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "digest does not match pinned") {
		t.Fatal(err)
	}
}

// TestAdapterSessionIsolation shows a session handle issued for one adapter is
// stale for another, rather than silently continuing with the wrong KV.
func TestAdapterSessionIsolation(t *testing.T) {
	ep := adapterEndpoint(t, []backend.AdapterInfo{{Name: "tone", State: "loaded"}}, func(_ context.Context, _ []contracts.Message, opt contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		if state := contracts.Session(opt, nil, nil); state != nil {
			if s, ok := state.(*prefixState); ok {
				s.tokens = append(s.tokens, 1)
			}
		}
		return contracts.Result{}, nil
	})
	ep.sessions = cache.New(1, 0, 0, func() cache.State { return &prefixState{} })
	r := &Runtime{id: "m", ep: ep}
	ctx := context.Background()
	if _, key, err := r.ChatSession(ctx, "alice", "", nil, contracts.ChatOptions{MaxTokens: 4, Adapter: "tone", AdapterScale: 1}, nil); err != nil || key == "" {
		t.Fatal(key, err)
	} else if _, _, err := r.ChatSession(ctx, "alice", key, nil, contracts.ChatOptions{MaxTokens: 4}, nil); !errors.Is(err, cache.ErrStale) {
		t.Fatalf("base reused adapter session: %v", err)
	} else if _, next, err := r.ChatSession(ctx, "alice", key, nil, contracts.ChatOptions{MaxTokens: 4, Adapter: "tone", AdapterScale: 1}, nil); err != nil || next != key {
		t.Fatal(next, err)
	}
}
