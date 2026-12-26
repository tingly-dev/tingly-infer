package runtime

// Cross-feature chaos suite. It runs only with TINGLY_STRESS set, for example
//
//	TINGLY_STRESS=1 go test -run TestStressChaos ./internal/runtime
//	TINGLY_STRESS=20s CGO_ENABLED=1 go test -race -count=10 -run TestStressChaos ./internal/runtime
//
// A Manager with replicas, automatic GPU placement, a shared device ledger,
// tiered KV offload (RAM and disk) and a shared host budget serves fake
// llama endpoints with injected latency and failures. Native and HTTP clients
// mix priorities, identities, sessions, prefixes, cancellations and
// deadlines while the catalog is hot-reloaded, models are force-unloaded,
// identities are revoked and /metrics is scraped. The fake KV records who
// wrote it, so any cross-identity hit, leaked partial state or wrong session
// state is reported by the backend itself.

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	goruntime "runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

const (
	chaosSystem = "You are the archive assistant. Read the shipping ledger carefully, " +
		"answer only from it, cite the season and the port, and keep every answer short. "
	chaosKey    = "gw"
	poison      = -1 // marks KV of a generation that has not finished
	budgetLimit = 6200
)

var chaosDevices = []string{"CUDA0", "CUDA1", "CUDA2"}

func stressDuration(t *testing.T) time.Duration {
	v := os.Getenv("TINGLY_STRESS")
	switch v {
	case "":
		t.Skip("set TINGLY_STRESS=1, a number of seconds or a duration such as 20s to run the chaos suite")
	case "1", "true":
		return 3 * time.Second
	}
	if n, err := strconv.Atoi(v); err == nil && n > 0 {
		return time.Duration(n) * time.Second
	}
	d, err := time.ParseDuration(v)
	if err != nil || d <= 0 {
		t.Fatalf("TINGLY_STRESS=%q: want 1, seconds or a positive duration", v)
	}
	return d
}

// chaosWorld is the fake hardware, files and backend shared by all models.
type chaosWorld struct {
	dir, kvDir string
	host       *memory.HostBudget
	budget     *memory.DeviceBudget

	mu         sync.Mutex
	digests    map[string]string
	total      map[string]uint64 // fake device MiB
	used       map[string]uint64
	violations []string

	liveKV, liveEP                         atomic.Int64
	offloads, spills, restores, restoreErr atomic.Uint64
	prefixHits, sessionHits                atomic.Uint64

	// Injected failure rates, per mille.
	loadFail, decodeFail, restoreFail int
}

func (w *chaosWorld) violate(format string, args ...any) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if len(w.violations) < 64 {
		w.violations = append(w.violations, fmt.Sprintf(format, args...))
	}
}

func (w *chaosWorld) resolve(cfg ModelConfig) (model.Spec, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	digest, ok := w.digests[cfg.Path]
	if !ok {
		return model.Spec{}, fmt.Errorf("open %s: no such file", cfg.Path)
	}
	id := strings.TrimSuffix(filepath.Base(cfg.Path), ".gguf")
	return model.Spec{Info: model.Info{ID: id, SHA256: digest, Sequences: true}, KV: model.KVGeometry{Blocks: 32, KVHeads: 8, KeyLength: 16, ValueLength: 16}}, nil
}

// replace simulates an atomic rename of new weights over a model file.
func (w *chaosWorld) replace(id string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	p := filepath.Join(w.dir, id+".gguf")
	w.digests[p] += "+"
}

func (w *chaosWorld) devices(string) ([]llamacpp.Device, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	var out []llamacpp.Device
	for _, name := range chaosDevices {
		out = append(out, llamacpp.Device{Name: name, Backend: "CUDA", FreeBytes: (w.total[name] - w.used[name]) << 20, TotalBytes: w.total[name] << 20})
	}
	return out, nil
}

func (w *chaosWorld) free(name string) func() uint64 {
	return func() uint64 {
		w.mu.Lock()
		defer w.mu.Unlock()
		return (w.total[name] - w.used[name]) << 20
	}
}

func jitter(lo, hi time.Duration) time.Duration { return lo + rand.N(hi-lo+1) }

// open builds an endpoint the way newEndpoint does, around a fake engine
// that charges fake device memory and the shared device ledger.
func (w *chaosWorld) open(path string, spec model.Spec, o CPUOptions) (*endpoint, error) {
	time.Sleep(jitter(0, 2*time.Millisecond))
	if rand.IntN(1000) < w.loadFail {
		return nil, errors.New("injected load failure")
	}
	var devices []string
	var shares []uint64
	var res *memory.Reservation
	if o.Devices != "" {
		st, err := os.Stat(path)
		if err != nil {
			return nil, err
		}
		d := estimateDemand(uint64(st.Size()), spec, o)
		ratios, err := llamacpp.LayerRatios(o.Devices, o.Split, o.OffloadLayers)
		if err != nil {
			return nil, err
		}
		var sum float32
		for _, r := range ratios {
			sum += r
		}
		var charges []memory.DeviceCharge
		for i, name := range strings.Split(o.Devices, ",") {
			share := deviceShares(d, ratios, len(ratios))[min(i, max(len(ratios), 1)-1)]
			devices, shares = append(devices, name), append(shares, share)
			charges = append(charges, memory.DeviceCharge{Name: name, FreeBytes: w.free(name), WeightMiB: share})
		}
		if res, err = memory.ReserveDevices(o.DeviceBudget, charges); err != nil {
			return nil, err
		}
		w.mu.Lock()
		for i, name := range devices {
			w.used[name] += shares[i]
		}
		w.mu.Unlock()
	}
	release := func() {
		res.Release()
		w.mu.Lock()
		for i, name := range devices {
			w.used[name] -= shares[i]
		}
		w.mu.Unlock()
	}
	tier, err := cache.NewTier(cache.OffloadConfig{HostBytes: int64(o.OffloadMiB) << 20, DiskBytes: int64(o.OffloadDiskMiB) << 20,
		Dir: o.OffloadDir, Fingerprint: spec.SHA256 + "|" + o.Devices + "|" + strconv.Itoa(o.Context), Host: o.OffloadHost})
	if err != nil {
		release()
		return nil, err
	}
	newKV := func() cache.State { w.liveKV.Add(1); return &chaosKV{w: w} }
	ep := &endpoint{spec: spec, policy: o.Policy, backend: "llama", window: o.Context, batch: o.Batch,
		caps:      Capabilities{Streaming: true, SessionCache: o.Sessions > 0, PrefixCache: o.PrefixSlots > 0, DynamicBatch: o.Batch},
		admission: scheduler.NewAdmission(o.Parallel, o.Queue, o.QueueTimeout), deviceNames: o.Devices, splitWeights: o.Split, offloadLayers: o.OffloadLayers,
		account: res.Account(), observations: new(observe.Recorder), tier: tier,
		sessions: cache.New(o.Sessions, 0, o.SessionTTL, newKV), prefixes: cache.New(o.PrefixSlots, o.MinPrefixTokens, o.SessionTTL, newKV)}
	ep.sessions.SetTier(tier)
	ep.prefixes.SetTier(tier)
	if ep.account != nil && ep.prefixes != nil {
		ep.account.SetReclaimer(ep.prefixes.ReclaimIdlePrefix)
	}
	ep.generate = w.generate(spec.ID, ep, o.MinPrefixTokens)
	w.liveEP.Add(1)
	ep.close = func() error {
		ep.sessions.Close()
		ep.prefixes.Close()
		if s := tier.Stats(); s != nil {
			w.offloads.Add(s.Offloads)
			w.spills.Add(s.Spills)
			w.restores.Add(s.Restores)
			w.restoreErr.Add(s.RestoreFailures)
		}
		tier.Close()
		release()
		w.liveEP.Add(-1)
		return nil
	}
	return ep, nil
}

func chaosTokens(msgs []contracts.Message) []int {
	var ids []int
	for _, m := range msgs {
		ids = append(ids, int(m.Role[0]))
		for _, b := range []byte(m.Content) {
			ids = append(ids, int(b))
		}
		ids = append(ids, 0)
	}
	return ids
}

// chaosAnswer is the only correct output: it depends on the model and the
// request, never on caches, replicas or other requests.
func chaosAnswer(id string, msgs []contracts.Message, limit int) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%d|", id, limit)
	json.NewEncoder(h).Encode(msgs)
	return hex.EncodeToString(h.Sum(nil))[:24]
}

func isSession(msgs []contracts.Message) bool {
	return len(msgs) > 0 && strings.HasPrefix(msgs[0].Content, "session ")
}

// generate checks the leased KV before using it. A session state must belong
// to the same conversation and identity and be a prefix of the history; a
// prefix state must belong to the same scope and identity and match at least
// the minimum. Poison marks KV of an unfinished generation.
func (w *chaosWorld) generate(id string, ep *endpoint, minPrefix int) chatFunc {
	return func(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
		ids := chaosTokens(msgs)
		r, err := ep.account.Contexts(1)
		if err != nil {
			return contracts.Result{}, err
		}
		defer r.Release()
		session := isSession(msgs)
		tag := fmt.Sprintf("p|%s|%v", opt.Prefix.Scope, opt.Identity)
		if session {
			tag = fmt.Sprintf("s|%v|%s", opt.Identity, msgs[0].Content)
		}
		cached := 0
		kv, _ := contracts.Session(opt, ids, nil).(*chaosKV)
		if kv != nil {
			if kv.disposed.Load() {
				w.violate("%s: leased a disposed KV state", id)
			}
			if len(kv.tokens) > 0 {
				switch {
				case kv.tag != tag:
					w.violate("%s: cross-owner KV hit: state of %q leased by %q", id, kv.tag, tag)
				case slices.Contains(kv.tokens, poison):
					w.violate("%s: KV of an unfinished generation was reused by %q", id, tag)
				case session && !slices.Equal(kv.tokens, ids[:min(len(ids), len(kv.tokens))]):
					w.violate("%s: session state is not a prefix of its history (%q)", id, tag)
				case !session && kv.Match(ids) < minPrefix:
					w.violate("%s: prefix state below the minimum match (%q)", id, tag)
				}
			}
			cached = kv.Match(ids)
			if cached > 0 {
				if session {
					w.sessionHits.Add(1)
				} else {
					w.prefixHits.Add(1)
				}
			}
			kv.tag = tag
			kv.tokens = append(slices.Clone(ids[:cached]), poison) // prefill in progress
		}
		text := chaosAnswer(id, msgs, opt.MaxTokens)
		steps := max(1, min(opt.MaxTokens, 6))
		piece := (len(text) + steps - 1) / steps
		timer := time.NewTimer(0)
		defer timer.Stop()
		<-timer.C
		for i := range steps {
			timer.Reset(jitter(100*time.Microsecond, 800*time.Microsecond))
			select {
			case <-ctx.Done():
				return contracts.Result{}, ctx.Err()
			case <-timer.C:
			}
			if rand.IntN(1000) < w.decodeFail {
				return contracts.Result{}, errors.New("injected decode failure")
			}
			if emit != nil {
				if err := emit(text[min(len(text), i*piece):min(len(text), (i+1)*piece)]); err != nil {
					return contracts.Result{}, err
				}
			}
		}
		if kv != nil {
			kv.tokens = slices.Clone(ids)
		}
		return contracts.Result{Text: text, PromptTokens: len(ids), CompletionTokens: steps, CachedTokens: cached, FinishReason: "stop"}, nil
	}
}

// chaosKV serializes its tag and tokens so offloaded KV keeps its owner.
type chaosKV struct {
	w        *chaosWorld
	tag      string
	tokens   []int
	disposed atomic.Bool
}

func (k *chaosKV) Match(ids []int) int { return cache.ReusablePrefix(k.tokens, ids) }
func (k *chaosKV) Retained() int       { return len(k.tokens) }

func (k *chaosKV) Dispose() {
	if k.disposed.Swap(true) {
		k.w.violate("KV state disposed twice")
		return
	}
	k.w.liveKV.Add(-1)
}

func (k *chaosKV) Offload(id string) ([]int, []byte, error) {
	if k.disposed.Load() {
		k.w.violate("offloaded a disposed KV state")
	}
	if slices.Contains(k.tokens, poison) {
		k.w.violate("offloaded KV of an unfinished generation (%q)", k.tag)
	}
	if len(k.tokens) == 0 {
		return nil, nil, errors.New("empty")
	}
	data := []byte(id + "\x00" + k.tag + "\x00")
	for _, t := range k.tokens {
		data = binary.LittleEndian.AppendUint32(data, uint32(int32(t)))
	}
	// About 1 KiB per position, so the 1 MiB host tiers spill to disk.
	data = append(data, make([]byte, len(k.tokens)<<10)...)
	return slices.Clone(k.tokens), data, nil
}

func (k *chaosKV) Restore(id string, tokens []int, data []byte, _ func()) error {
	if rand.IntN(1000) < k.w.restoreFail {
		return errors.New("injected restore failure")
	}
	if len(k.tokens) > 0 || k.disposed.Load() {
		k.w.violate("restore into a used or disposed state")
		return errors.New("used state")
	}
	rest, ok := bytes.CutPrefix(data, []byte(id+"\x00"))
	if !ok {
		k.w.violate("restored a payload of another model or context")
		return errors.New("foreign payload")
	}
	tag, body, _ := bytes.Cut(rest, []byte{0})
	if len(body) < 4*len(tokens) {
		k.w.violate("short offload payload")
		return errors.New("short payload")
	}
	for i, t := range tokens {
		if int(int32(binary.LittleEndian.Uint32(body[4*i:]))) != t {
			k.w.violate("restored tokens differ from the payload")
			return errors.New("token mismatch")
		}
	}
	k.tag, k.tokens = string(tag), slices.Clone(tokens)
	return nil
}

// chaosKnobs selects one catalog variant for a reload.
type chaosKnobs struct {
	beta, delta     bool
	alphaReplicas   int
	alphaKeep       bool
	gammaParallel   int
	gammaPrefix     int
	deltaPersistent bool
}

func (w *chaosWorld) catalog(k chaosKnobs) []ModelConfig {
	base := CPUOptions{Backend: "llama", Library: "lib", OffloadLayers: -1, Context: 512, Parallel: 2, Batch: true,
		Sessions: 3, PrefixSlots: 2, MinPrefixTokens: 16, Queue: 8, QueueTimeout: 300 * time.Millisecond, SessionTTL: 2 * time.Second,
		DeviceBudget: w.budget, OffloadMiB: 1, OffloadDiskMiB: 2, OffloadDir: w.kvDir, OffloadHost: w.host}
	path := func(id string) string { return filepath.Join(w.dir, id+".gguf") }
	alpha := ModelConfig{ID: "alpha", Path: path("alpha"), Options: base, Replicas: make([]Replica, k.alphaReplicas)}
	if k.alphaKeep {
		alpha.KeepAlive = 40 * time.Millisecond
	}
	out := []ModelConfig{alpha}
	if k.beta {
		o := base
		o.OffloadDiskMiB, o.OffloadDir = 0, "" // RAM tier only
		out = append(out, ModelConfig{ID: "beta", Path: path("beta"), Options: o, KeepAlive: 25 * time.Millisecond})
	}
	zero := 0
	g := base
	g.Parallel, g.PrefixSlots = k.gammaParallel, k.gammaPrefix
	out = append(out, ModelConfig{ID: "gamma", Path: path("gamma"), Options: g, Replicas: []Replica{{OffloadLayers: &zero}, {}}})
	if k.delta {
		out = append(out, ModelConfig{ID: "delta", Path: path("delta"), Options: base, Persistent: k.deltaPersistent})
	}
	return out
}

func randomKnobs() chaosKnobs {
	return chaosKnobs{beta: rand.IntN(4) != 0, delta: rand.IntN(2) == 0, alphaReplicas: 1 + rand.IntN(3), alphaKeep: rand.IntN(2) == 0,
		gammaParallel: 2 + rand.IntN(2), gammaPrefix: 1 + rand.IntN(2), deltaPersistent: rand.IntN(3) == 0}
}

var chaosModels = []string{"alpha", "beta", "gamma", "delta"}

var chaosIdentities = func() []cache.Identity {
	out := []cache.Identity{{}}
	for _, tenant := range []string{"acme", "globex"} {
		for u := range 3 {
			user := fmt.Sprintf("u%d", u)
			out = append(out, cache.Identity{Tenant: tenant, User: user}, cache.Identity{Tenant: tenant, User: user, Session: "chat1"})
		}
	}
	return out
}()

// chaosCounts tallies outcomes per kind for the final log.
type chaosCounts struct {
	mu sync.Mutex
	m  map[string]int
}

func (c *chaosCounts) add(k string) {
	c.mu.Lock()
	c.m[k]++
	c.mu.Unlock()
}

func (c *chaosCounts) get(k string) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.m[k]
}

// classify maps an error to an expected outcome, or "" if unexpected.
func classify(err error) string {
	msg := err.Error()
	switch {
	case errors.Is(err, context.Canceled):
		return "canceled"
	case errors.Is(err, context.DeadlineExceeded):
		return "deadline"
	case errors.Is(err, ErrClosed):
		return "closed"
	case errors.Is(err, scheduler.ErrBusy):
		return "busy"
	case strings.Contains(msg, "injected"):
		return "injected"
	case strings.Contains(msg, "unknown model"):
		return "removed"
	case strings.Contains(msg, "registered model or template changed"):
		return "replaced" // weights changed before the reload, caller gone
	case errors.Is(err, contracts.ErrBackend):
		return "backend"
	}
	return ""
}

func chaosLedgerCheck(w *chaosWorld, m *Manager) {
	if h := w.host.Status(); h.Used < 0 || h.Used > h.Limit {
		w.violate("host ledger out of range: %+v", h)
	}
	w.mu.Lock()
	for _, d := range chaosDevices {
		if w.used[d] > w.total[d] {
			w.violate("device %s over capacity or negative: used %d of %d MiB", d, w.used[d], w.total[d])
		}
	}
	w.mu.Unlock()
	for id, s := range m.Status() {
		all := s.Replicas
		if len(all) == 0 {
			all = []ManagedStatus{s}
		}
		for _, r := range all {
			if r.Leases < 0 {
				w.violate("%s: negative leases %d", id, r.Leases)
			}
			// Each cache-hit route estimated reusing positions the replica
			// kept, which cannot exceed one context window per hit.
			if rt := r.Route; rt != nil && r.Runtime != nil && r.Runtime.Context > 0 &&
				rt.EstimatedSavedTokens > rt.CacheHits*uint64(r.Runtime.Context) {
				w.violate("%s: saved tokens %d exceed %d cache hits of %d positions", id, rt.EstimatedSavedTokens, rt.CacheHits, r.Runtime.Context)
			}
			if r.Runtime == nil {
				continue
			}
			if v := r.Runtime.DeviceBudget; v != nil {
				for _, dev := range v.Devices {
					if dev.Reserved > dev.Limit || dev.Instance > dev.Reserved {
						w.violate("%s: device ledger of %s over budget or negative: %d (instance %d) of %d MiB", id, dev.ID, dev.Reserved, dev.Instance, dev.Limit)
					}
				}
			}
			if o := r.Runtime.KVOffload; o != nil {
				if o.HostBytes < 0 || o.DiskBytes < 0 || o.WritingBytes < 0 || o.PendingWrites < 0 ||
					o.HostBytes-o.WritingBytes > o.HostBudget || o.DiskBytes > o.DiskBudget && o.DiskBudget > 0 || o.ProcessHostBytes > o.ProcessHostLimit {
					w.violate("%s: offload ledger out of range: %+v", id, *o)
				}
			}
		}
	}
}

func chaosScrape(w *chaosWorld, h http.Handler) {
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("GET", "/metrics", nil)
	req.Header.Set("Authorization", "Bearer "+chaosKey)
	h.ServeHTTP(rec, req)
	switch rec.Code {
	case 200:
		if _, _, err := observe.ParseText(rec.Body); err != nil {
			w.violate("/metrics unparseable: %v", err)
		}
	case 503: // closed
	default:
		w.violate("/metrics status %d", rec.Code)
	}
	rec = httptest.NewRecorder()
	req = httptest.NewRequest("GET", "/healthz", nil)
	req.Header.Set("Authorization", "Bearer "+chaosKey)
	h.ServeHTTP(rec, req)
	if rec.Code == 200 && !json.Valid(rec.Body.Bytes()) {
		w.violate("/healthz is not JSON")
	}
}

// nativeClient issues prefix-cached requests with priorities, identities,
// cancellations and deadlines, and checks every successful output.
func nativeClient(w *chaosWorld, m *Manager, counts *chaosCounts, stop <-chan struct{}) {
	scopes := []string{"", "provider", "tenant-b"}
	for {
		select {
		case <-stop:
			return
		default:
		}
		id := chaosModels[rand.IntN(len(chaosModels))]
		question := fmt.Sprintf("Which ships left port %d?", rand.IntN(4))
		if rand.IntN(4) == 0 {
			question = strings.Repeat("Also list every cargo and its weight. ", 1+rand.IntN(6)) + question
		}
		msgs := []contracts.Message{{Role: "system", Content: chaosSystem}, {Role: "user", Content: question}}
		opt := contracts.ChatOptions{MaxTokens: 1 + rand.IntN(12), Priority: rand.IntN(4) - 1,
			Identity: chaosIdentities[rand.IntN(len(chaosIdentities))], Prefix: cache.PrefixKey{Scope: scopes[rand.IntN(len(scopes))]}}
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		switch rand.IntN(10) {
		case 0, 1:
			time.AfterFunc(jitter(0, 3*time.Millisecond), cancel)
		case 2:
			inner, stop := context.WithTimeout(ctx, jitter(500*time.Microsecond, 4*time.Millisecond))
			outer := cancel
			ctx, cancel = inner, func() { stop(); outer() }
		}
		var streamed strings.Builder
		var emit func(string) error
		if rand.IntN(2) == 0 {
			emit = func(s string) error { streamed.WriteString(s); return nil }
		}
		res, err := m.Chat(ctx, id, msgs, opt, emit)
		cancel()
		if err != nil {
			kind := classify(err)
			if kind == "" {
				w.violate("native %s: unexpected error %v", id, err)
			}
			counts.add("native:" + kind)
			if kind == "busy" || kind == "closed" {
				time.Sleep(jitter(0, time.Millisecond))
			}
			continue
		}
		want := chaosAnswer(id, msgs, opt.MaxTokens)
		if res.Text != want || emit != nil && streamed.String() != want {
			w.violate("native %s: wrong output %q (streamed %q), want %q", id, res.Text, streamed.String(), want)
		}
		counts.add("native:ok")
	}
}

// sessionKeys lets thieves try handles published to other identities.
type sessionKeys struct {
	mu   sync.Mutex
	keys []stolen
}

type stolen struct {
	model, key string
	id         cache.Identity
}

func (s *sessionKeys) add(k stolen) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.keys) >= 64 {
		s.keys = s.keys[1:]
	}
	s.keys = append(s.keys, k)
}

func (s *sessionKeys) pick() (stolen, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.keys) == 0 {
		return stolen{}, false
	}
	return s.keys[rand.IntN(len(s.keys))], true
}

type chaosReply struct {
	code     int
	text     string
	key      string
	failed   bool // stream interrupted after 200
	canceled bool
}

func chaosPost(client *http.Client, url string, model string, msgs []contracts.Message, limit int, stream bool, id cache.Identity, key string, cancelAfter time.Duration) chaosReply {
	body, _ := json.Marshal(map[string]any{"model": model, "messages": msgs, "max_tokens": limit, "stream": stream})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if cancelAfter > 0 {
		t := time.AfterFunc(cancelAfter, cancel)
		defer t.Stop()
	}
	req, _ := http.NewRequestWithContext(ctx, "POST", url+"/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+chaosKey)
	req.Header.Set("Content-Type", "application/json")
	for h, v := range map[string]string{server.TenantHeader: id.Tenant, server.UserHeader: id.User, server.UserSessionHeader: id.Session} {
		if v != "" {
			req.Header.Set(h, v)
		}
	}
	if key != "" {
		req.Header.Set(server.SessionHeader, key)
	}
	resp, err := client.Do(req)
	if err != nil {
		return chaosReply{canceled: true}
	}
	defer resp.Body.Close()
	out := chaosReply{code: resp.StatusCode, key: resp.Header.Get(server.SessionHeader)}
	if resp.StatusCode != 200 {
		io.Copy(io.Discard, resp.Body)
		return out
	}
	if !stream {
		var r struct {
			Choices []struct {
				Message struct{ Content string } `json:"message"`
			} `json:"choices"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&r); err != nil || len(r.Choices) != 1 {
			out.canceled = true
			return out
		}
		out.text = r.Choices[0].Message.Content
		return out
	}
	sc := bufio.NewScanner(resp.Body)
	var text strings.Builder
	done := false
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			done = true
			break
		}
		var ev struct {
			Error   json.RawMessage `json:"error"`
			Choices []struct {
				Delta struct{ Content string } `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(data), &ev) != nil {
			out.canceled = true
			return out
		}
		if ev.Error != nil {
			out.failed = true
			return out
		}
		for _, c := range ev.Choices {
			text.WriteString(c.Delta.Content)
		}
	}
	if !done {
		out.canceled = true
	}
	out.text = text.String()
	return out
}

// sessionClient holds multi-turn HTTP sessions and occasionally tries a
// handle that belongs to another identity, which must never succeed.
func sessionClient(w *chaosWorld, url string, client *http.Client, n int, keys *sessionKeys, counts *chaosCounts, stop <-chan struct{}) {
	var msgs []contracts.Message
	var model, key string
	var id cache.Identity
	conv := 0
	for {
		select {
		case <-stop:
			return
		default:
		}
		if rand.IntN(20) == 0 {
			if s, ok := keys.pick(); ok && s.id != id && !s.id.IsZero() {
				msgs := []contracts.Message{{Role: "system", Content: "session thief"}, {Role: "user", Content: "hello"}}
				r := chaosPost(client, url, s.model, msgs, 4, false, id, s.key, 0)
				switch {
				case r.code == 200:
					w.violate("identity %v used the session handle of %v", id, s.id)
				case r.code == 409:
					counts.add("thief:409")
				default:
					counts.add("thief:" + strconv.Itoa(r.code))
				}
				continue
			}
		}
		if msgs == nil {
			conv++
			model = chaosModels[rand.IntN(len(chaosModels))]
			id = chaosIdentities[rand.IntN(len(chaosIdentities))]
			key = "new"
			msgs = []contracts.Message{{Role: "system", Content: fmt.Sprintf("session c%d-%d %s", n, conv, chaosSystem)}}
		}
		msgs = append(msgs, contracts.Message{Role: "user", Content: fmt.Sprintf("Turn %d: which port?", len(msgs))})
		limit := 1 + rand.IntN(8)
		var cancelAfter time.Duration
		if rand.IntN(10) == 0 {
			cancelAfter = jitter(0, 3*time.Millisecond)
		}
		r := chaosPost(client, url, model, msgs, limit, rand.IntN(2) == 0, id, key, cancelAfter)
		switch {
		case r.canceled:
			counts.add("http:canceled")
			msgs = nil
		case r.code == 200 && r.failed:
			counts.add("http:interrupted")
			msgs = nil
		case r.code == 200:
			if want := chaosAnswer(model, msgs, limit); r.text != want {
				w.violate("http %s: wrong output %q, want %q", model, r.text, want)
			}
			if r.key == "" || key != "new" && r.key != key {
				w.violate("http %s: session handle %q returned for %q", model, r.key, key)
			}
			if key == "new" && !id.IsZero() {
				keys.add(stolen{model: model, key: r.key, id: id})
			}
			key = r.key
			counts.add("http:200")
			msgs = append(msgs, contracts.Message{Role: "assistant", Content: r.text})
			if len(msgs) > 10 {
				msgs = nil
			}
		case r.code == 409:
			if key == "new" {
				w.violate("http %s: new session reported stale", model)
			}
			counts.add("http:409")
			msgs = nil
		case r.code == 429:
			counts.add("http:429")
			msgs = msgs[:len(msgs)-1] // nothing ran, retry the turn
			time.Sleep(jitter(0, time.Millisecond))
		case slices.Contains([]int{400, 404, 500, 503, 504}, r.code):
			counts.add("http:" + strconv.Itoa(r.code))
			msgs = nil
			if r.code == 503 {
				time.Sleep(jitter(0, time.Millisecond))
			}
		default:
			w.violate("http %s: unexpected status %d", model, r.code)
			msgs = nil
		}
	}
}

func TestStressChaos(t *testing.T) {
	duration := stressDuration(t)
	baseline := goruntime.NumGoroutine()
	budget, err := memory.NewDeviceBudget(budgetLimit, 32)
	if err != nil {
		t.Fatal(err)
	}
	w := &chaosWorld{dir: t.TempDir(), kvDir: filepath.Join(t.TempDir(), "kv"), host: memory.NewHostBudget(2), budget: budget,
		digests: map[string]string{}, total: map[string]uint64{}, used: map[string]uint64{},
		loadFail: 30, decodeFail: 8, restoreFail: 50}
	for _, d := range chaosDevices {
		w.total[d] = 7 << 10
	}
	for i, id := range chaosModels {
		p := filepath.Join(w.dir, id+".gguf")
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := f.Truncate(int64(512+256*i) << 20); err != nil {
			t.Fatal(err)
		}
		f.Close()
		w.digests[p] = "sha-" + id
	}
	const maxLoaded = 4
	m, err := newManager(w.catalog(chaosKnobs{beta: true, delta: true, alphaReplicas: 2, gammaParallel: 2, gammaPrefix: 2}), maxLoaded,
		&Manager{resolve: w.resolve, open: w.open, devices: w.devices})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(server.TrustIdentity(m, chaosKey))
	transport := &http.Transport{MaxIdleConnsPerHost: 64}
	client := &http.Client{Transport: transport}
	counts := &chaosCounts{m: map[string]int{}}

	stopClients, stopChaos := make(chan struct{}), make(chan struct{})
	var clients, chaos sync.WaitGroup
	for range 24 {
		clients.Go(func() { nativeClient(w, m, counts, stopClients) })
	}
	keys := &sessionKeys{}
	for n := range 12 {
		clients.Go(func() { sessionClient(w, srv.URL, client, n, keys, counts, stopClients) })
	}
	every := func(lo, hi time.Duration, stop <-chan struct{}, f func()) {
		for {
			select {
			case <-stop:
				return
			case <-time.After(jitter(lo, hi)):
				f()
			}
		}
	}
	var applied, rejected atomic.Int64
	chaos.Go(func() {
		every(5*time.Millisecond, 30*time.Millisecond, stopChaos, func() {
			if rand.IntN(5) == 0 {
				w.replace(chaosModels[rand.IntN(len(chaosModels))])
			}
			// Alternate between a count limit and none, so reloads also
			// change max-loaded and can warm replacements under full load.
			limit := []int{0, maxLoaded, maxLoaded + 2}[rand.IntN(3)]
			if _, err := m.Reload(context.Background(), w.catalog(randomKnobs()), limit); err != nil {
				reason := classify(err)
				if reason == "" {
					reason = "other"
				}
				counts.add("reload:" + reason)
				if rejected.Add(1) <= 5 {
					t.Log("reload:", err)
				}
			} else {
				applied.Add(1)
			}
		})
	})
	chaos.Go(func() {
		every(time.Millisecond, 8*time.Millisecond, stopChaos, func() {
			if rand.IntN(3) == 0 {
				if id := chaosIdentities[1+rand.IntN(len(chaosIdentities)-1)]; m.ForgetIdentity(id) != nil {
					w.violate("ForgetIdentity failed")
				}
				return
			}
			if err := m.Unload(chaosModels[rand.IntN(len(chaosModels))]); err == nil {
				counts.add("unload:ok")
			}
		})
	})
	// Scraping and ledger checks continue through Close.
	var watch sync.WaitGroup
	stopWatch := make(chan struct{})
	watch.Go(func() { every(time.Millisecond, 3*time.Millisecond, stopWatch, func() { chaosScrape(w, m) }) })
	watch.Go(func() { every(200*time.Microsecond, time.Millisecond, stopWatch, func() { chaosLedgerCheck(w, m) }) })

	time.Sleep(duration)
	close(stopChaos)
	chaos.Wait()
	// Close drains in-flight requests while clients keep sending new ones.
	if err := m.Close(); err != nil {
		t.Error("close:", err)
	}
	close(stopClients)
	clients.Wait()
	close(stopWatch)
	watch.Wait()
	srv.Close()
	transport.CloseIdleConnections()

	for id, s := range m.Status() {
		if s.State != "closed" || s.Leases != 0 {
			t.Errorf("%s after Close: %+v", id, s)
		}
	}
	// Reloads replace replicas and their route counters, so only the final
	// generation is visible here; the cache-hit estimate is logged for the run.
	var decisions, cacheHits uint64
	for _, s := range m.Status() {
		all := s.Replicas
		if len(all) == 0 {
			all = []ManagedStatus{s}
		}
		for _, r := range all {
			if r.Route != nil {
				decisions += r.Route.CacheHits + r.Route.LeastLoaded + r.Route.Affinity
				cacheHits += r.Route.CacheHits
			}
		}
	}
	if n := w.liveEP.Load(); n != 0 {
		t.Errorf("%d endpoints still open after Close", n)
	}
	if n := w.liveKV.Load(); n != 0 {
		t.Errorf("%d KV states not disposed after Close", n)
	}
	if h := w.host.Status(); h.Used != 0 {
		t.Errorf("host ledger holds %d bytes after Close", h.Used)
	}
	for _, d := range chaosDevices {
		w.mu.Lock()
		used := w.used[d]
		w.mu.Unlock()
		if r := budget.Remaining(memory.DeviceRef{Name: d}); r != budgetLimit || used != 0 {
			t.Errorf("device %s after Close: ledger remaining %d of %d MiB, fake used %d MiB", d, r, budgetLimit, used)
		}
	}
	if left, err := os.ReadDir(w.kvDir); err != nil || len(left) != 0 {
		t.Errorf("KV offload directory not cleaned: %v %v", left, err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for goruntime.NumGoroutine() > baseline && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if n := goruntime.NumGoroutine(); n > baseline {
		buf := make([]byte, 1<<20)
		t.Errorf("goroutines: %d after Close, %d before\n%s", n, baseline, buf[:goruntime.Stack(buf, true)])
	}
	w.mu.Lock()
	for _, v := range w.violations {
		t.Error(v)
	}
	w.mu.Unlock()

	t.Logf("reloads applied=%d rejected=%d generation=%d route_decisions=%d cache_hit_routes=%d", applied.Load(), rejected.Load(), m.Generation(), decisions, cacheHits)
	t.Logf("offloads=%d spills=%d restores=%d restore_failures=%d prefix_hits=%d session_hits=%d",
		w.offloads.Load(), w.spills.Load(), w.restores.Load(), w.restoreErr.Load(), w.prefixHits.Load(), w.sessionHits.Load())
	counts.mu.Lock()
	t.Logf("outcomes %v", counts.m)
	counts.mu.Unlock()
	// The run must actually have exercised every feature it claims to test.
	// Very short runs may miss rare events, so they only log the gaps.
	report := t.Errorf
	if duration < 3*time.Second {
		report = t.Logf
	}
	for name, n := range map[string]uint64{
		"applied reloads": uint64(applied.Load()), "offloads": w.offloads.Load(), "disk spills": w.spills.Load(),
		"restores": w.restores.Load(), "prefix hits": w.prefixHits.Load(), "session hits": w.sessionHits.Load(),
		"native successes": uint64(counts.get("native:ok")), "http successes": uint64(counts.get("http:200")),
		"cancellations":    uint64(counts.get("native:canceled") + counts.get("http:canceled")),
		"rejected thieves": uint64(counts.get("thief:409")),
	} {
		if n == 0 {
			report("chaos run exercised no %s", name)
		}
	}
}
