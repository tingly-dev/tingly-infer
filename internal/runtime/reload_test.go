package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// fakeFiles stands in for GGUF files and the backend. Each opened instance
// answers "<path>#<serial>", so tests can tell old and new instances apart.
type fakeFiles struct {
	mu      sync.Mutex
	digests map[string]string
	fail    map[string]error
	hold    map[string]chan struct{} // generation blocks until closed
	serial  int
	live    map[string]int // open instances per path
	opens   map[string]int
}

func newFakeFiles(paths ...string) *fakeFiles {
	f := &fakeFiles{digests: map[string]string{}, fail: map[string]error{}, hold: map[string]chan struct{}{}, live: map[string]int{}, opens: map[string]int{}}
	for _, p := range paths {
		f.digests[p] = "sha-" + p
	}
	return f
}

func (f *fakeFiles) resolve(cfg ModelConfig) (model.Spec, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	digest, ok := f.digests[cfg.Path]
	if !ok {
		return model.Spec{}, fmt.Errorf("open %s: no such file", cfg.Path)
	}
	return model.Spec{Info: model.Info{ID: cfg.Path, SHA256: digest, Sequences: true, Vision: cfg.Options.MMProj != "", Audio: cfg.Options.MMProj != ""}}, nil
}

func (f *fakeFiles) open(path string, spec model.Spec, o CPUOptions) (*endpoint, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.fail[path]; err != nil {
		return nil, err
	}
	f.serial++
	f.opens[path]++
	f.live[path]++
	name := fmt.Sprintf("%s#%d", path, f.serial)
	hold := f.hold[path]
	ep := &endpoint{
		spec:      spec,
		admission: scheduler.NewAdmission(max(1, o.Parallel), 0, 0),
		caps:      Capabilities{Streaming: true, SessionCache: o.Sessions > 0, Vision: o.MMProj != "", Audio: o.MMProj != ""},
		sessions:  cache.New(o.Sessions, 0, time.Minute, func() cache.State { return nil }),
		generate: func(ctx context.Context, _ []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			if hold != nil {
				select {
				case <-hold:
				case <-ctx.Done():
					return contracts.Result{}, ctx.Err()
				}
			}
			return contracts.Result{Text: name}, nil
		},
		close: func() error {
			f.mu.Lock()
			defer f.mu.Unlock()
			f.live[path]--
			return nil
		},
	}
	return ep, nil
}

func (f *fakeFiles) count(path string) (live, opens int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.live[path], f.opens[path]
}

func (f *fakeFiles) manager(t *testing.T, configs []ModelConfig, maxLoaded int) *Manager {
	t.Helper()
	m, err := newManager(configs, maxLoaded, &Manager{resolve: f.resolve, open: f.open})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

func ask(t *testing.T, m *Manager, id string) string {
	t.Helper()
	res, err := m.Chat(t.Context(), id, nil, contracts.ChatOptions{}, nil)
	if err != nil {
		t.Fatal(id, err)
	}
	return res.Text
}

func entry(id string, change func(*ModelConfig)) ModelConfig {
	c := ModelConfig{ID: id, Path: id}
	if change != nil {
		change(&c)
	}
	return c
}

func preload(c *ModelConfig) { c.Preload = true }

func TestReloadDiff(t *testing.T) {
	f := newFakeFiles("same", "keep", "gone", "cold", "file", "added")
	m := f.manager(t, []ModelConfig{entry("same", preload), entry("keep", nil), entry("gone", nil), entry("cold", nil), entry("file", nil)}, 0)
	same, keep := ask(t, m, "same"), ask(t, m, "keep")
	ask(t, m, "gone")
	ask(t, m, "file")
	f.mu.Lock()
	f.digests["file"] = "sha-file-v2" // weights replaced by atomic rename
	f.mu.Unlock()
	if _, err := m.Chat(t.Context(), "file", nil, contracts.ChatOptions{}, nil); err != nil {
		t.Fatal("loaded instance should keep serving", err)
	}

	res, err := m.Reload(t.Context(), []ModelConfig{
		entry("same", preload),
		entry("keep", func(c *ModelConfig) { c.KeepAlive = time.Minute }),
		entry("cold", func(c *ModelConfig) { c.Options.Parallel = 2 }),
		entry("file", nil),
		entry("added", preload),
	}, 0)
	if err != nil {
		t.Fatal(err)
	}
	want := ReloadResult{Generation: 2, Added: []string{"added"}, Removed: []string{"gone"}, Replaced: []string{"cold", "file", "keep"}, Unchanged: []string{"same"}}
	if fmt.Sprint(res) != fmt.Sprint(want) || m.Generation() != 2 {
		t.Fatal(res)
	}
	if !slices.Equal(m.IDs(), []string{"added", "cold", "file", "keep", "same"}) {
		t.Fatal(m.IDs())
	}
	// Unchanged: the same instance answers, nothing was reopened.
	if got := ask(t, m, "same"); got != same {
		t.Fatal(got, same)
	}
	// Changed and previously loaded: the replacement was warmed before the
	// swap and the old instance unloaded.
	for _, id := range []string{"keep", "file"} {
		if live, opens := f.count(id); live != 1 || opens != 2 {
			t.Fatal(id, live, opens)
		}
	}
	if got := ask(t, m, "keep"); got == keep || !strings.HasPrefix(got, "keep#") {
		t.Fatal("expected the new instance", got, keep)
	}
	if m.models["keep"].config.KeepAlive != time.Minute {
		t.Fatal("new keep-alive not applied")
	}
	// Changed but never loaded: stays cold.
	if live, opens := f.count("cold"); live != 0 || opens != 0 {
		t.Fatal(live, opens)
	}
	// Removed: no new requests, instance unloaded.
	if live, _ := f.count("gone"); live != 0 {
		t.Fatal("removed model still loaded")
	}
	if _, err := m.Chat(t.Context(), "gone", nil, contracts.ChatOptions{}, nil); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatal(err)
	}
	// Added with preload: loaded during the reload.
	if live, _ := f.count("added"); live != 1 {
		t.Fatal("added model not warmed")
	}
	if s := m.Status(); len(s) != 5 || s["added"].State != "idle" || s["cold"].State != "registered" {
		t.Fatal(s)
	}
	m.mu.Lock()
	all := len(m.all)
	m.mu.Unlock()
	if all != 5 {
		t.Fatal("retired replicas were not forgotten", all)
	}
	// An identical reload changes nothing but the generation.
	res, err = m.Reload(t.Context(), []ModelConfig{
		entry("same", preload),
		entry("keep", func(c *ModelConfig) { c.KeepAlive = time.Minute }),
		entry("cold", func(c *ModelConfig) { c.Options.Parallel = 2 }),
		entry("file", nil),
		entry("added", preload),
	}, 0)
	if err != nil || len(res.Unchanged) != 5 || res.Generation != 3 {
		t.Fatal(res, err)
	}
}

func TestReloadRejectsAtomically(t *testing.T) {
	f := newFakeFiles("a", "b", "c", "broken")
	m := f.manager(t, []ModelConfig{entry("a", preload), entry("b", nil)}, 0)
	a := ask(t, m, "a")
	ask(t, m, "b")
	f.fail["broken"] = errors.New("device lost")
	for name, configs := range map[string][]ModelConfig{
		"empty":         nil,
		"duplicate":     {entry("a", nil), entry("a", nil)},
		"missing file":  {entry("a", nil), entry("nope", nil)},
		"bad keepAlive": {entry("a", func(c *ModelConfig) { c.KeepAlive = -time.Second })},
		"over limit":    {entry("a", preload), entry("b", preload), entry("x", func(c *ModelConfig) { c.Path, c.Preload = "b", true })},
		// Warm-up of the replacement fails after "b" was already staged.
		"warm failure": {entry("a", preload), entry("b", func(c *ModelConfig) { c.KeepAlive = time.Hour }), entry("broken", preload)},
	} {
		limit := 0 // no count pressure, so the old instances are never evicted
		if name == "over limit" {
			limit = 2
		}
		if _, err := m.Reload(t.Context(), configs, limit); err == nil {
			t.Fatal(name, "accepted")
		}
		if m.Generation() != 1 || !slices.Equal(m.IDs(), []string{"a", "b"}) {
			t.Fatal(name, m.IDs())
		}
		if got := ask(t, m, "a"); got != a {
			t.Fatal(name, "lost the running instance", got)
		}
		m.mu.Lock()
		n, draining := len(m.all), m.draining()
		m.mu.Unlock()
		if n != 2 || draining != 0 {
			t.Fatal(name, "staged replicas leaked", n, draining)
		}
	}
	if _, err := m.Reload(t.Context(), []ModelConfig{entry("a", nil)}, -1); err == nil {
		t.Fatal("negative limit accepted")
	}
	// The staged replacement for "b" was warmed and must be closed again.
	if live, opens := f.count("b"); live != 1 || opens != 2 {
		t.Fatal(live, opens)
	}
	if live, _ := f.count("broken"); live != 0 {
		t.Fatal(live)
	}
	// A canceled reload is rejected the same way.
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := m.Reload(ctx, []ModelConfig{entry("a", nil), entry("c", preload)}, 0); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	m.Close()
	if _, err := m.Reload(t.Context(), []ModelConfig{entry("a", nil)}, 0); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
}

func TestReloadDrainsInFlight(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := newFakeFiles("gone", "swap")
		gone, swap := make(chan struct{}), make(chan struct{})
		f.hold["gone"], f.hold["swap"] = gone, swap
		m := f.manager(t, []ModelConfig{entry("gone", nil), entry("swap", nil)}, 0)
		type answer struct {
			text string
			err  error
		}
		inflight := make(chan answer, 2)
		for _, id := range []string{"gone", "swap"} {
			go func() {
				res, err := m.Chat(context.Background(), id, nil, contracts.ChatOptions{}, nil)
				inflight <- answer{res.Text, err}
			}()
		}
		synctest.Wait()
		// The replacement does not block: only the first instance holds.
		f.mu.Lock()
		delete(f.hold, "swap")
		f.mu.Unlock()
		res, err := m.Reload(context.Background(), []ModelConfig{entry("swap", func(c *ModelConfig) { c.Options.Queue = 1 })}, 0)
		if err != nil || len(res.Removed) != 1 || len(res.Replaced) != 1 {
			t.Fatal(res, err)
		}
		m.mu.Lock()
		draining := m.draining()
		m.mu.Unlock()
		if draining != 2 {
			t.Fatal("expected two draining replicas", draining)
		}
		// New requests: rejected for the removed ID, served by the new instance
		// for the replaced ID while the old one still runs.
		if _, err := m.Chat(context.Background(), "gone", nil, contracts.ChatOptions{}, nil); err == nil {
			t.Fatal("removed model accepted a request")
		}
		if got := ask(t, m, "swap"); got != "swap#3" {
			t.Fatal(got)
		}
		if live, _ := f.count("gone"); live != 1 {
			t.Fatal("in-flight instance closed early")
		}
		close(gone)
		close(swap)
		for range 2 {
			if a := <-inflight; a.err != nil || !strings.HasSuffix(a.text, "#1") && !strings.HasSuffix(a.text, "#2") {
				t.Fatal(a)
			}
		}
		synctest.Wait()
		if live, _ := f.count("gone"); live != 0 {
			t.Fatal("drained instance not unloaded")
		}
		if live, _ := f.count("swap"); live != 1 {
			t.Fatal("old replaced instance not unloaded")
		}
		m.mu.Lock()
		n, draining := len(m.all), m.draining()
		m.mu.Unlock()
		if n != 1 || draining != 0 {
			t.Fatal(n, draining)
		}
	})
}

func TestReloadKeepsSessions(t *testing.T) {
	f := newFakeFiles("chat", "other", "pair")
	sessions := func(c *ModelConfig) { c.Options.Sessions = 1 }
	pair := func(c *ModelConfig) { c.Options.Sessions = 1; c.Replicas = make([]Replica, 2) }
	m := f.manager(t, []ModelConfig{entry("chat", sessions), entry("other", sessions), entry("pair", pair)}, 0)
	start := func(id, key string) (string, string, error) {
		var next string
		res, err := m.route(id)(t.Context(), nil, contracts.ChatOptions{}, nil, contracts.SessionRequest{Key: key, Owner: "http:alice", Publish: func(k string) { next = k }})
		return res.Text, next, err
	}
	served, key, err := start("chat", "new")
	if err != nil || key == "" {
		t.Fatal(err)
	}
	_, otherKey, _ := start("other", "new")
	pairServed, pairKey, err := start("pair", "new")
	if err != nil || !strings.HasPrefix(pairKey, "r0.") {
		t.Fatal(pairKey, err)
	}
	// Replace "other", keep "chat" and the two-replica "pair".
	if _, err := m.Reload(t.Context(), []ModelConfig{entry("chat", sessions), entry("other", func(c *ModelConfig) { sessions(c); c.KeepAlive = time.Hour }), entry("pair", pair)}, 0); err != nil {
		t.Fatal(err)
	}
	if got, next, err := start("chat", key); err != nil || got != served || next != key {
		t.Fatal("session on unchanged model lost", got, next, err)
	}
	if got, next, err := start("pair", pairKey); err != nil || got != pairServed || next != pairKey {
		t.Fatal("replica session on unchanged model lost", got, next, err)
	}
	if _, _, err := start("other", otherKey); !errors.Is(err, cache.ErrStale) {
		t.Fatal("session of a replaced instance must be stale", err)
	}
}

func TestReloadHealth(t *testing.T) {
	f := newFakeFiles("a", "b")
	m := f.manager(t, []ModelConfig{entry("a", nil)}, 0)
	health := func() (body struct {
		Generation uint64                   `json:"generation"`
		Draining   int                      `json:"draining"`
		Models     map[string]ManagedStatus `json:"models"`
	}) {
		w := httptest.NewRecorder()
		m.ServeHTTP(w, httptest.NewRequest("GET", "/healthz", nil))
		if err := json.NewDecoder(w.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		return
	}
	if h := health(); h.Generation != 1 || len(h.Models) != 1 {
		t.Fatal(h)
	}
	if _, err := m.Reload(t.Context(), []ModelConfig{entry("a", nil), entry("b", nil)}, 0); err != nil {
		t.Fatal(err)
	}
	if h := health(); h.Generation != 2 || len(h.Models) != 2 || h.Draining != 0 {
		t.Fatal(h)
	}
	w := httptest.NewRecorder()
	m.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	if !strings.Contains(w.Body.String(), `"b"`) {
		t.Fatal("model list not updated", w.Body.String())
	}
}

type answer struct {
	text string
	err  error
}

// send starts a request and returns its eventual answer.
func send(m *Manager, id string) <-chan answer {
	out := make(chan answer, 1)
	go func() {
		res, err := m.Chat(context.Background(), id, nil, contracts.ChatOptions{}, nil)
		out <- answer{res.Text, err}
	}()
	return out
}

func pending[T any](c <-chan T) bool {
	select {
	case a := <-c:
		panic(fmt.Sprint("request finished early: ", a))
	default:
		return true
	}
}

// reloadAsync runs Reload in the background.
func reloadAsync(ctx context.Context, m *Manager, configs []ModelConfig, maxLoaded int) <-chan error {
	out := make(chan error, 1)
	go func() {
		_, err := m.Reload(ctx, configs, maxLoaded)
		out <- err
	}()
	return out
}

func TestReloadWaitsForIdleModel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := newFakeFiles("a", "b")
		holdA, holdB := make(chan struct{}), make(chan struct{})
		f.hold["a"], f.hold["b"] = holdA, holdB
		m := f.manager(t, []ModelConfig{entry("a", nil), entry("b", nil)}, 2)
		m.SetReloadPolicy(ReloadPolicy{Wait: time.Minute}) // waiting only, no swap
		inA := send(m, "a")
		synctest.Wait()
		inB := send(m, "b")
		synctest.Wait()
		// Both slots are busy: the replacement for "a" waits instead of failing.
		done := reloadAsync(context.Background(), m, []ModelConfig{entry("a", func(c *ModelConfig) { c.KeepAlive = time.Hour }), entry("b", nil)}, 2)
		synctest.Wait()
		if m.Generation() != 1 || !pending(done) {
			t.Fatal("reload did not wait")
		}
		// "b" goes idle: the reload sets it aside before a new request takes it.
		close(holdB)
		if a := <-inB; a.err != nil {
			t.Fatal(a)
		}
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		if m.Generation() != 2 {
			t.Fatal(m.Generation())
		}
		if live, _ := f.count("b"); live != 0 {
			t.Fatal("idle model not evicted for the replacement")
		}
		// The in-flight request on the old instance survives the swap.
		close(holdA)
		if a := <-inA; a.err != nil || a.text != "a#1" {
			t.Fatal(a)
		}
		synctest.Wait()
		if live, opens := f.count("a"); live != 1 || opens != 2 {
			t.Fatal(live, opens)
		}
		if got := ask(t, m, "a"); got != "a#3" {
			t.Fatal(got)
		}
	})
}

func TestReloadSwapsInPlace(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := newFakeFiles("a", "other")
		hold := make(chan struct{})
		f.hold["a"] = hold
		m := f.manager(t, []ModelConfig{entry("a", nil), entry("other", func(c *ModelConfig) { c.Persistent = true })}, 2)
		ask(t, m, "other") // persistent: never a victim
		inflight := send(m, "a")
		synctest.Wait()
		done := reloadAsync(context.Background(), m, []ModelConfig{entry("a", func(c *ModelConfig) { c.Options.Parallel = 2 }), entry("other", func(c *ModelConfig) { c.Persistent = true })}, 2)
		synctest.Wait()
		// The old instance drains: new requests queue instead of failing.
		queued := send(m, "a")
		synctest.Wait()
		if !pending(done) || !pending(queued) || m.Status()["a"].Leases != 1 {
			t.Fatal("expected a drain with a queued request", m.Status()["a"])
		}
		close(hold)
		if a := <-inflight; a.err != nil || a.text != "a#2" {
			t.Fatal("in-flight request lost", a)
		}
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		// The queued request is served by the new instance after the swap.
		if a := <-queued; a.err != nil || a.text != "a#3" {
			t.Fatal(a)
		}
		synctest.Wait()
		if live, opens := f.count("a"); live != 1 || opens != 2 {
			t.Fatal(live, opens)
		}
		if live, _ := f.count("other"); live != 1 {
			t.Fatal("persistent model evicted")
		}
		if m.models["a"].config.Options.Parallel != 2 {
			t.Fatal("new configuration not applied")
		}
	})
}

func TestReloadSwapFailureRestoresOld(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := newFakeFiles("a", "a2")
		hold := make(chan struct{})
		f.hold["a"] = hold
		f.fail["a2"] = errors.New("device lost")
		m := f.manager(t, []ModelConfig{entry("a", nil)}, 1)
		inflight := send(m, "a")
		synctest.Wait()
		done := reloadAsync(context.Background(), m, []ModelConfig{entry("a", func(c *ModelConfig) { c.Path = "a2" })}, 1)
		synctest.Wait()
		close(hold)
		if a := <-inflight; a.err != nil || a.text != "a#1" {
			t.Fatal(a)
		}
		if err := <-done; err == nil || !strings.Contains(err.Error(), "device lost") {
			t.Fatal("failed swap accepted", err)
		}
		// The old configuration is loaded again before the reload returns,
		// without a request asking for it.
		if live, opens := f.count("a"); live != 1 || opens != 2 {
			t.Fatal("old instance not restored", live, opens)
		}
		if got := ask(t, m, "a"); got != "a#2" {
			t.Fatal(got)
		}
		if m.Generation() != 1 || m.models["a"].config.Path != "a" {
			t.Fatal("rejected reload changed the catalog")
		}
		if live, opens := f.count("a"); live != 1 || opens != 2 {
			t.Fatal(live, opens)
		}
		if s := m.Status()["a"]; s.State != "idle" || s.Failures != 0 {
			t.Fatal(s)
		}
		m.mu.Lock()
		held, all := len(m.held), len(m.all)
		m.mu.Unlock()
		if held != 0 || all != 1 {
			t.Fatal("reload state leaked", held, all)
		}
	})
}

func TestReloadWaitDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := newFakeFiles("a", "c")
		hold := make(chan struct{})
		f.hold["a"] = hold
		// Two slots, so the queued request can join the in-flight one.
		two := func(c *ModelConfig) { c.Options.Parallel = 2 }
		m := f.manager(t, []ModelConfig{entry("a", two)}, 1)
		inflight := send(m, "a")
		synctest.Wait()
		added := []ModelConfig{entry("a", two), entry("c", preload)}

		// Policy bound: nothing goes idle within Wait.
		m.SetReloadPolicy(ReloadPolicy{Wait: 5 * time.Second})
		start := time.Now()
		if _, err := m.Reload(t.Context(), added, 1); !errors.Is(err, ErrBusy) || time.Since(start) != 5*time.Second {
			t.Fatal(err, time.Since(start))
		}
		// Zero wait rejects at once, as before waiting existed.
		m.SetReloadPolicy(ReloadPolicy{InPlace: true})
		start = time.Now()
		if _, err := m.Reload(t.Context(), added, 1); !errors.Is(err, ErrBusy) || time.Since(start) != 0 {
			t.Fatal(err, time.Since(start))
		}
		if err := m.SetReloadPolicy(ReloadPolicy{Wait: -1}); err == nil {
			t.Fatal("negative wait accepted")
		}
		// A per-reload policy is kept only when the reload is applied.
		if _, err := m.ReloadWithPolicy(t.Context(), added, 1, ReloadPolicy{Wait: time.Second}); !errors.Is(err, ErrBusy) || m.ReloadPolicy() != (ReloadPolicy{InPlace: true}) {
			t.Fatal(err, m.ReloadPolicy())
		}
		if _, err := m.ReloadWithPolicy(t.Context(), []ModelConfig{entry("a", two)}, 1, ReloadPolicy{Wait: time.Second}); err != nil || m.ReloadPolicy() != (ReloadPolicy{Wait: time.Second}) {
			t.Fatal(err, m.ReloadPolicy())
		}

		// The context deadline wins over a longer Wait, also mid-drain of a
		// swap-in-place: the old instance keeps serving and the queue drains
		// into it.
		m.SetReloadPolicy(DefaultReloadPolicy)
		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		start = time.Now()
		done := reloadAsync(ctx, m, []ModelConfig{entry("a", func(c *ModelConfig) { two(c); c.KeepAlive = time.Hour })}, 1)
		synctest.Wait()
		queued := send(m, "a")
		synctest.Wait()
		if !pending(queued) {
			t.Fatal("queued request not held")
		}
		if err := <-done; !errors.Is(err, context.DeadlineExceeded) || errors.Is(err, ErrBusy) || time.Since(start) != 2*time.Second {
			t.Fatal(err, time.Since(start))
		}
		if m.Generation() != 2 { // only the policy reload above applied
			t.Fatal(m.Generation())
		}
		close(hold)
		for _, c := range []<-chan answer{inflight, queued} {
			if a := <-c; a.err != nil || a.text != "a#1" {
				t.Fatal("old instance should keep serving", a)
			}
		}
		if live, opens := f.count("a"); live != 1 || opens != 1 {
			t.Fatal(live, opens)
		}
		if live, _ := f.count("c"); live != 0 {
			t.Fatal(live)
		}
	})
}
