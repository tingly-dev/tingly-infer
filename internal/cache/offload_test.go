package cache

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/memory"
)

// offKV mimics a backend: Offload serializes tokens tagged with the id,
// Restore refuses other ids.
type offKV struct {
	fakeKV
	pad      int
	restored bool
	refuse   bool
}

func (k *offKV) Offload(id string) ([]int, []byte, error) {
	if len(k.tokens) == 0 {
		return nil, nil, errors.New("empty")
	}
	data := append([]byte(id+"|"), make([]byte, k.pad)...)
	for _, t := range k.tokens {
		data = append(data, byte(t))
	}
	return slices.Clone(k.tokens), data, nil
}

func (k *offKV) Restore(id string, tokens []int, data []byte, _ func()) error {
	if k.refuse || len(k.tokens) > 0 || !bytes.HasPrefix(data, []byte(id+"|")) {
		return errors.New("refused")
	}
	k.tokens, k.restored = slices.Clone(tokens), true
	return nil
}

func newTier(t *testing.T, cfg OffloadConfig) *Tier {
	t.Helper()
	if cfg.Fingerprint == "" {
		cfg.Fingerprint = "model-a"
	}
	tier, err := NewTier(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(tier.Close)
	return tier
}

// fill leases a prefix entry for ids and retains them.
func fill(t *testing.T, p *Pool, scope string, ids []int) (*offKV, int) {
	t.Helper()
	return fillAs(t, p, scope, Identity{}, ids)
}

func fillAs(t *testing.T, p *Pool, scope string, id Identity, ids []int) (*offKV, int) {
	t.Helper()
	k, s := p.TakePrefix(PrefixKey{Scope: scope}, id, ids, nil)
	if s == nil {
		t.Fatal("no lease")
	}
	kv := s.(*offKV)
	n := kv.Match(ids)
	kv.tokens = slices.Clone(ids)
	p.Finish(k, true, len(ids), n)
	return kv, n
}

// offer evicts e into the tier as the pool would.
func offer(tier *Tier, e *cacheEntry, handle string) {
	tier.put(tier.reserve(e, handle, time.Now().Add(time.Minute)), e.session)
}

func seq(from, n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = from + i
	}
	return out
}

func TestOffloadRestoresEvictedPrefix(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(1, 2, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	a, b := seq(1, 8), seq(50, 8)
	fill(t, p, "alice", a)
	fill(t, p, "alice", b) // evicts a into the tier
	if s := tier.Stats(); s.Offloads != 1 || s.Entries != 1 || s.HostBytes == 0 {
		t.Fatal(s)
	}
	if _, n := fill(t, p, "bob", a); n != 0 {
		t.Fatal("other scope restored alice's KV")
	}
	// bob's entry evicted b; a must still be in the tier for alice.
	kv, n := fill(t, p, "alice", append(a, 99))
	if n != len(a) || !kv.restored {
		t.Fatal("not restored", n)
	}
	s := tier.Stats()
	if s.Restores != 1 || s.RestoreFailures != 0 {
		t.Fatal(s)
	}
	// Restored entries leave the tier; the evicted bob entry replaced them.
	if s.Entries != 2 {
		t.Fatal(s)
	}
	p.ForgetPrefixes("alice")
	if s := tier.Stats(); s.Entries != 1 {
		t.Fatal("forget kept offloaded KV", s)
	}
}

func TestOffloadPrefersLiveAndLonger(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(2, 2, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	long := seq(1, 12)
	fill(t, p, "s", long[:6])
	fill(t, p, "s", seq(100, 6))
	fill(t, p, "s", seq(200, 6)) // offloads long[:6]
	// Equal-length live match wins; the tier entry is not restored.
	if kv, n := fill(t, p, "s", append(seq(200, 6), 7)); n != 6 || kv.restored {
		t.Fatal("restored when live was as good", n)
	}
	if kv, n := fill(t, p, "s", long); n != 6 || !kv.restored {
		t.Fatal("longer tier entry ignored", n)
	}
}

func TestOffloadDropsDominatedPrefix(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	owner := [32]byte{1}
	put := func(o [32]byte, ids []int) {
		offer(tier, &cacheEntry{owner: o, session: &offKV{fakeKV: fakeKV{tokens: ids}}}, "")
	}
	put(owner, seq(1, 4))
	put([32]byte{2}, seq(1, 4))
	put(owner, seq(1, 8)) // extends the first entry of the same owner
	put(owner, seq(5, 4))
	if s := tier.Stats(); s.Entries != 3 || s.Offloads != 4 {
		t.Fatal(s)
	}
}

func TestOffloadBudgetAndRejects(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 200})
	p := New(1, 2, time.Minute, func() State { return &offKV{pad: 90} })
	p.SetTier(tier)
	defer p.Close()
	for i := range 4 {
		fill(t, p, "s", seq(10*i, 5))
	}
	s := tier.Stats()
	if s.Offloads != 3 || s.Entries != 1 || s.HostBytes > 200 || s.Evictions != 2 {
		t.Fatal(s)
	}
	// Above the host budget, and a state without Offloader.
	big := New(1, 2, time.Minute, func() State { return &offKV{pad: 500} })
	big.SetTier(tier)
	fill(t, big, "s", seq(1, 5))
	fill(t, big, "s", seq(9, 5))
	plain := New(1, 0, time.Minute, func() State { return &fakeKV{} })
	plain.SetTier(tier)
	k, _, _ := plain.Take("new", "o", Identity{})
	plain.Finish(k, true, 0, 0)
	plain.Take("new", "o", Identity{})
	if s := tier.Stats(); s.Rejected != 2 {
		t.Fatal(s)
	}
	big.Close()
	plain.Close()
}

func TestOffloadDiskTier(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 250, DiskBytes: 1 << 20, Dir: root})
	p := New(1, 2, time.Minute, func() State { return &offKV{pad: 90} })
	p.SetTier(tier)
	defer p.Close()
	a, b, c := seq(1, 5), seq(20, 5), seq(40, 5)
	fill(t, p, "s", a)
	fill(t, p, "s", b)
	fill(t, p, "s", c) // a spills to disk, b stays in RAM
	tier.drain()
	s := tier.Stats()
	if s.Spills != 1 || s.DiskBytes == 0 || s.HostBytes > 250 {
		t.Fatal(s)
	}
	files, _ := filepath.Glob(filepath.Join(root, "kv-*", "*.kv"))
	if len(files) != 1 {
		t.Fatal(files)
	}
	for _, f := range []string{files[0], filepath.Dir(files[0]), root} {
		st, err := os.Stat(f)
		if err != nil || st.Mode().Perm()&0o077 != 0 {
			t.Fatal(f, st.Mode(), err)
		}
	}
	if kv, n := fill(t, p, "s", append(a, 1)); n != len(a) || !kv.restored {
		t.Fatal("disk restore", n)
	}
	tier.drain()
	if _, err := os.Stat(files[0]); !os.IsNotExist(err) {
		t.Fatal("restored file kept")
	}
	// Corrupt a spilled file: restore fails and the request runs cold.
	var target []int
	var path string
	for el := tier.lru.Front(); el != nil; el = el.Next() {
		if r := el.Value.(*offloaded); r.data == nil {
			target, path = slices.Clone(r.tokens), r.path
		}
	}
	if target == nil {
		t.Fatal("no spilled entry")
	}
	raw, _ := os.ReadFile(path)
	raw[len(raw)-1] ^= 1
	os.WriteFile(path, raw, 0o600)
	if kv, n := fill(t, p, "s", append(target, 1)); n != 0 || kv.restored {
		t.Fatal("corrupt file restored")
	}
	if s := tier.Stats(); s.RestoreFailures != 1 {
		t.Fatal(s)
	}
	tier.Close()
	if _, err := os.Stat(filepath.Dir(path)); !os.IsNotExist(err) {
		t.Fatal("private directory kept after close")
	}
}

func TestOffloadDirectoryPolicy(t *testing.T) {
	open := t.TempDir()
	os.Chmod(open, 0o755)
	for _, cfg := range []OffloadConfig{
		{HostBytes: 1, Fingerprint: "f", DiskBytes: 1, Dir: "relative"},
		{HostBytes: 1, Fingerprint: "f", DiskBytes: 1, Dir: open},
		{HostBytes: 1, Fingerprint: "f", Dir: "/x"},
		{HostBytes: 1},
		{HostBytes: -1, Fingerprint: "f"},
	} {
		if _, err := NewTier(cfg); err == nil {
			t.Fatal(cfg)
		}
	}
	if tier, err := NewTier(OffloadConfig{}); tier != nil || err != nil {
		t.Fatal("zero budget enabled the tier")
	}
}

func TestOffloadFingerprint(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20, Fingerprint: "model-a"})
	other := newTier(t, OffloadConfig{HostBytes: 1 << 20, Fingerprint: "model-b"})
	p := New(1, 2, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	a := seq(1, 6)
	fill(t, p, "s", a)
	fill(t, p, "s", seq(30, 6))
	// Move the record into a tier with another fingerprint: refused.
	var r *offloaded
	for el := tier.lru.Front(); el != nil; el = el.Next() {
		r = el.Value.(*offloaded)
	}
	kv := &offKV{}
	if err := other.load(tier.claim(r), kv); err == nil || kv.restored || other.Stats().RestoreFailures != 1 {
		t.Fatal("restored across models", err)
	}
}

func TestOffloadExplicitSession(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(1, 0, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	turn := func(key, owner string) (string, *offKV, error) {
		k, s, err := p.Take(key, owner, Identity{})
		if err != nil {
			return "", nil, err
		}
		kv := s.(*offKV)
		kv.tokens = append(kv.tokens, 1, 2, 3)
		p.Finish(k, true, 3, 0)
		return k, kv, nil
	}
	alice, _, _ := turn("new", "alice")
	bob, _, _ := turn("new", "bob") // evicts alice's idle session
	if _, _, err := p.Take(alice, "bob", Identity{}); !errors.Is(err, ErrStale) {
		t.Fatal("other owner restored the handle", err)
	}
	k, kv, err := turn(alice, "alice")
	if err != nil || k != alice || !kv.restored || len(kv.tokens) != 6 {
		t.Fatal("session not restored under its handle", err)
	}
	// bob is offloaded now; forgetting it removes the offloaded copy.
	if err := p.Forget("bob", bob, Identity{}); err != nil {
		t.Fatal(err)
	}
	if _, _, err := p.Take(bob, "bob", Identity{}); !errors.Is(err, ErrStale) {
		t.Fatal(err)
	}
	// Offloaded sessions keep their original idle deadline.
	short := New(1, 0, 20*time.Millisecond, func() State { return &offKV{} })
	short.SetTier(tier)
	defer short.Close()
	k1, s, _ := short.Take("new", "carol", Identity{})
	s.(*offKV).tokens = []int{1}
	short.Finish(k1, true, 1, 0)
	k2, _, _ := short.Take("new", "dave", Identity{})
	short.Finish(k2, true, 0, 0)
	time.Sleep(30 * time.Millisecond)
	if _, _, err := short.Take(k1, "carol", Identity{}); !errors.Is(err, ErrStale) {
		t.Fatal("expired session restored", err)
	}
}

func TestPressureReclaimOffloads(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(2, 2, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	a := seq(1, 6)
	fill(t, p, "s", a)
	if !p.ReclaimIdlePrefix() || tier.Stats().Offloads != 1 {
		t.Fatal(tier.Stats())
	}
	if kv, n := fill(t, p, "s", append(a, 1)); n != len(a) || !kv.restored {
		t.Fatal("pressure eviction lost the prefix")
	}
}

func TestDropHostKeepsDiskAndDropsSessions(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "offload")
	tier := newTier(t, OffloadConfig{HostBytes: 30, DiskBytes: 1 << 20, Dir: dir})
	p := New(1, 2, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	// Three 12-byte payloads through a one-slot pool: two enter the tier and
	// the older one spills to disk: a 30-byte host budget keeps room for a
	// third payload only with one entry in RAM.
	fill(t, p, "alice", seq(1, 4))
	fill(t, p, "bob", seq(10, 4))
	fill(t, p, "carol", seq(20, 4))
	tier.drain()
	before := tier.Stats()
	if before.HostBytes == 0 || before.DiskBytes == 0 || before.Entries != 2 {
		t.Fatalf("expected one host and one disk entry: %+v", before)
	}
	n, bytes := tier.DropHost()
	if n != 1 || bytes != before.HostBytes {
		t.Fatalf("DropHost = %d, %d; want 1, %d", n, bytes, before.HostBytes)
	}
	after := tier.Stats()
	if after.HostBytes != 0 || after.DiskBytes != before.DiskBytes || after.Entries != 1 {
		t.Fatalf("DropHost lost disk entry: %+v", after)
	}

	// Explicit session offloads are host RAM too and are released by DropHost.
	host := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	sessions := New(1, 0, time.Minute, func() State { return &offKV{} })
	sessions.SetTier(host)
	defer sessions.Close()
	for _, owner := range []string{"alice", "bob"} {
		k, s, err := sessions.Take("new", owner, Identity{})
		if err != nil {
			t.Fatal(err)
		}
		s.(*offKV).tokens = []int{1, 2}
		sessions.Finish(k, true, 2, 0)
	}
	stats := host.Stats()
	if stats.HostBytes == 0 || stats.Entries != 1 {
		t.Fatalf("session was not offloaded: %+v", stats)
	}
	if n, bytes := host.DropHost(); n != 1 || bytes != stats.HostBytes {
		t.Fatalf("DropHost sessions = %d, %d; want 1, %d", n, bytes, stats.HostBytes)
	}
	if s := host.Stats(); s.HostBytes != 0 || s.Entries != 0 {
		t.Fatalf("session host entry survived: %+v", s)
	}
	var nilTier *Tier
	if n, bytes := nilTier.DropHost(); n != 0 || bytes != 0 {
		t.Fatal("nil tier")
	}
}

// An in-flight disk write keeps its payload in host RAM until the write
// returns. DropHost drops the entries that can be freed now, leaves the
// in-flight entry to finish as a disk copy, and keeps the process ledger
// charged for its bytes so other reservations cannot overrun the budget.
func TestDropHostDoesNotReleaseInFlightWrite(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	ledger := memory.NewHostBudget(1)
	tier := newTier(t, OffloadConfig{HostBytes: 3 * 78, DiskBytes: 1 << 20, Dir: root, Host: ledger})
	writing, release := make(chan struct{}, 8), make(chan struct{})
	var once sync.Once
	open := func() { once.Do(func() { close(release) }) }
	t.Cleanup(open) // runs before tier.Close, so a failed test cannot hang
	tier.beforeWrite = func() { writing <- struct{}{}; <-release }
	p := New(1, 2, time.Minute, func() State { return &offKV{pad: 64} })
	p.SetTier(tier)
	defer p.Close()
	// Four payloads through a one-slot pool. The host budget holds three,
	// including the one being written, so the oldest entry is queued to the
	// writer and two stay in RAM, leaving headroom for the next payload.
	for i := range 4 {
		fill(t, p, "s", seq(10*i, 6))
	}
	<-writing
	before := tier.Stats()
	if before.WritingBytes == 0 || before.HostBytes != 3*before.WritingBytes || before.Entries != 3 || before.ProcessHostBytes != before.HostBytes {
		t.Fatalf("setup: %+v", before)
	}
	// Fill the shared ledger to its limit so an early release is observable.
	if rest := ledger.LimitBytes() - ledger.Status().Used; rest > 0 && !ledger.TryReserve(rest) {
		t.Fatal("could not fill ledger")
	}
	filled := ledger.Status().Used
	n, bytes := tier.DropHost()
	if want := before.HostBytes - before.WritingBytes; n != 2 || bytes != want {
		t.Fatalf("DropHost = %d, %d; want 2, %d", n, bytes, want)
	}
	mid := tier.Stats()
	if mid.Entries != 1 || mid.PendingWrites != 1 || mid.WritingBytes != before.WritingBytes ||
		mid.DiskBytes != before.WritingBytes || mid.HostBytes != before.WritingBytes || mid.ProcessHostBytes != filled-bytes {
		t.Fatalf("in-flight write released early: %+v", mid)
	}
	if ledger.Status().Used != filled-bytes {
		t.Fatalf("process ledger released in-flight write: %+v", ledger.Status())
	}
	if ledger.TryReserve(bytes + 1) {
		t.Fatalf("ledger admitted a reservation over the in-flight write: %+v", ledger.Status())
	}
	open()
	tier.drain()
	after := tier.Stats()
	if after.Entries != 1 || after.Spills != 1 || after.DiskBytes != before.WritingBytes ||
		after.HostBytes != 0 || after.WritingBytes != 0 || after.PendingWrites != 0 || after.ProcessHostBytes != filled-before.HostBytes {
		t.Fatalf("after write: %+v", after)
	}
	if ledger.Status().Used != filled-before.HostBytes {
		t.Fatalf("ledger after write: %+v", ledger.Status())
	}
	if len(files(t, root)) != 1 {
		t.Fatalf("in-flight write did not complete to disk: %v", files(t, root))
	}
}

func TestOffloadFailedRestoreKeepsLiveMatch(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(2, 2, time.Minute, func() State { return &offKV{refuse: true} })
	p.SetTier(tier)
	defer p.Close()
	a := seq(1, 10)
	fill(t, p, "s", a[:5])
	offer(tier, &cacheEntry{owner: bind("prefix", "s", Identity{}), session: &offKV{fakeKV: fakeKV{tokens: a[:8]}}}, "")
	if kv, n := fill(t, p, "s", a); n != 5 || kv.restored {
		t.Fatal("failed restore discarded the live prefix", n)
	}
	if s := tier.Stats(); s.RestoreFailures != 1 || s.Restores != 0 || s.Entries != 0 {
		t.Fatal(s)
	}
	if p.PrefixStats().Entries != 1 {
		t.Fatal("orphaned entry after failed restore")
	}
}

// Offloaded KV keeps the end-user boundary and is revoked with it.
func TestOffloadIdentity(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(1, 2, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	alice := Identity{Tenant: "acme", User: "alice"}
	bob := Identity{Tenant: "acme", User: "bob"}
	a := seq(1, 8)
	fillAs(t, p, "key", alice, a)
	fillAs(t, p, "key", bob, seq(40, 8)) // offloads alice
	if kv, n := fillAs(t, p, "key", bob, append(a, 1)); n != 0 || kv.restored {
		t.Fatal("bob restored alice's KV")
	}
	if kv, n := fillAs(t, p, "key", alice, append(a, 1)); n != len(a) || !kv.restored {
		t.Fatal("alice lost her offloaded prefix")
	}
	fillAs(t, p, "key", bob, seq(80, 8)) // offloads alice again
	if err := p.ForgetIdentity(Identity{Tenant: "acme", User: "alice"}); err != nil {
		t.Fatal(err)
	}
	if kv, n := fillAs(t, p, "key", alice, append(a, 1)); n != 0 || kv.restored {
		t.Fatal("ForgetIdentity kept offloaded KV")
	}
	// ForgetPrefixes reaches identity-bound offloaded entries of the scope.
	fillAs(t, p, "other", bob, seq(90, 8))
	p.ForgetPrefixes("key")
	for el := tier.lru.Front(); el != nil; el = el.Next() {
		if r := el.Value.(*offloaded); r.scope == sha256.Sum256([]byte("key")) {
			t.Fatal("ForgetPrefixes kept offloaded KV")
		}
	}

	// Explicit sessions restore only under the identity that created them.
	sp := New(1, 0, time.Minute, func() State { return &offKV{} })
	sp.SetTier(tier)
	defer sp.Close()
	k, st, _ := sp.Take("new", "provider", alice)
	st.(*offKV).tokens = []int{1, 2}
	sp.Finish(k, true, 2, 0)
	k2, _, _ := sp.Take("new", "provider", bob) // offloads alice's session
	sp.Finish(k2, true, 0, 0)
	if _, _, err := sp.Take(k, "provider", bob); !errors.Is(err, ErrStale) {
		t.Fatal("other identity restored the handle", err)
	}
	if _, s, err := sp.Take(k, "provider", alice); err != nil || !s.(*offKV).restored {
		t.Fatal("session not restored", err)
	}
}

// slowKV blocks in Offload until gate closes, like a large device copy.
type slowKV struct {
	offKV
	started, gate chan struct{}
}

func (k *slowKV) Offload(id string) ([]int, []byte, error) {
	if k.gate != nil {
		close(k.started)
		<-k.gate
	}
	return k.offKV.Offload(id)
}

func (k *slowKV) Restore(id string, tokens []int, data []byte, failed func()) error {
	return k.offKV.Restore(id, tokens, data, failed)
}

// within fails the test if f does not return in time.
func within(t *testing.T, what string, f func()) {
	t.Helper()
	done := make(chan struct{})
	go func() { defer close(done); f() }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal(what, "blocked")
	}
}

func files(t *testing.T, root string) []string {
	t.Helper()
	out, _ := filepath.Glob(filepath.Join(root, "kv-*", "*.kv"))
	return out
}

// A slow disk write runs on the writer: other requests on the model take
// and finish leases meanwhile, and a restore of the entry being written is
// served from RAM, never from the partial file.
func TestOffloadSlowDiskDoesNotBlock(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 100, DiskBytes: 1 << 20, Dir: root})
	writing, release := make(chan struct{}, 8), make(chan struct{})
	var once sync.Once
	open := func() { once.Do(func() { close(release) }) }
	t.Cleanup(open) // runs before tier.Close, so a failed test cannot hang
	tier.beforeWrite = func() { writing <- struct{}{}; <-release }
	p := New(1, 2, time.Minute, func() State { return &offKV{pad: 64} })
	p.SetTier(tier)
	defer p.Close()
	a := seq(1, 6)
	fill(t, p, "a", a)
	within(t, "evicting into a slow disk", func() { fill(t, p, "b", seq(20, 6)) })
	<-writing // a is now being written
	within(t, "other request", func() {
		// Evicts b. a's in-flight write holds the whole host budget and
		// cannot release it at once, so b is refused rather than waiting.
		fill(t, p, "c", seq(40, 6))
		p.PrefixStats()
		tier.Stats()
	})
	if s := tier.Stats(); s.PendingWrites != 1 || s.Rejected != 1 || s.Evictions != 0 || s.Entries != 1 || s.Spills != 0 || s.WritingBytes == 0 || s.HostBytes != s.WritingBytes {
		t.Fatal(s)
	}
	// Restore during the write: served from RAM. The in-flight write still
	// holds its payload, so its bytes stay charged after the claim.
	within(t, "restore during write", func() {
		if kv, n := fill(t, p, "a", append(a, 1)); n != len(a) || !kv.restored {
			t.Fatal("restore during write", n)
		}
	})
	if s := tier.Stats(); s.Entries != 0 || s.HostBytes == 0 || s.HostBytes != s.WritingBytes ||
		s.ProcessHostBytes != s.HostBytes || s.PendingWrites != 1 || s.DiskBytes != s.WritingBytes || s.Restores != 1 {
		t.Fatalf("restore released in-flight write early: %+v", s)
	}
	open()
	tier.drain()
	s := tier.Stats()
	// a's file was deleted when the writer saw it restored. Its payload
	// stayed charged while the write was in flight, so c could not fit
	// beside it under the host budget and was refused.
	if s.Spills != 0 || s.PendingWrites != 0 || s.WritingBytes != 0 || s.Restores != 1 || s.RestoreFailures != 0 || len(files(t, root)) != 0 || s.Entries != 0 {
		t.Fatal(s, files(t, root))
	}
	if s.HostBytes != 0 || s.ProcessHostBytes != 0 || s.DiskBytes != 0 {
		t.Fatal(s)
	}
}

// An entry evicted or deduplicated while its disk write is in flight also
// keeps its charge until the writer returns.
func TestOffloadEvictInFlightWriteKeepsCharge(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	// 100 bytes hold the 76-byte first payload with no headroom for another,
	// so it goes straight to the writer, and still fit a 16-byte payload
	// beside it.
	tier := newTier(t, OffloadConfig{HostBytes: 100, DiskBytes: 1 << 20, Dir: root})
	writing, release := make(chan struct{}, 8), make(chan struct{})
	var once sync.Once
	open := func() { once.Do(func() { close(release) }) }
	t.Cleanup(open) // runs before tier.Close, so a failed test cannot hang
	tier.beforeWrite = func() { writing <- struct{}{}; <-release }
	owner := [32]byte{1}
	put := func(ids []int, pad int) {
		offer(tier, &cacheEntry{owner: owner, session: &offKV{pad: pad, fakeKV: fakeKV{tokens: ids}}}, "")
	}
	put(seq(1, 4), 64) // 76 bytes, queued to the writer
	<-writing
	held := tier.Stats()
	if held.WritingBytes != 76 || held.HostBytes != held.WritingBytes || held.Entries != 1 || held.ProcessHostBytes != held.HostBytes {
		t.Fatalf("setup: %+v", held)
	}
	// Longer prefix of the same owner (16 bytes): dedup removes the in-flight
	// entry, whose payload stays charged beside the new entry.
	put(seq(1, 8), 0)
	mid := tier.Stats()
	if mid.Entries != 1 || mid.PendingWrites != held.PendingWrites || mid.WritingBytes != held.WritingBytes ||
		mid.DiskBytes != held.DiskBytes || mid.HostBytes != held.WritingBytes+16 || mid.ProcessHostBytes != mid.HostBytes || mid.HostBytes > mid.HostBudget {
		t.Fatalf("dedup released in-flight write early: %+v", mid)
	}
	// A third payload does not fit beside the in-flight bytes: the resident
	// entry is evicted, the in-flight one keeps its charge.
	put(seq(50, 4), 0)
	if s := tier.Stats(); s.Evictions != 1 || s.Entries != 1 || s.HostBytes != held.WritingBytes+12 || s.WritingBytes != held.WritingBytes {
		t.Fatalf("eviction released in-flight write early: %+v", s)
	}
	open()
	tier.drain()
	after := tier.Stats()
	if after.Entries != 1 || after.HostBytes != 12 || after.WritingBytes != 0 || after.ProcessHostBytes != 12 ||
		after.Spills != 0 || after.DiskBytes != 0 || len(files(t, root)) != 0 {
		t.Fatalf("after write: %+v", after)
	}
}

// A failed write whose entry was removed mid-flight is counted and still
// releases every charge when the writer returns.
func TestOffloadWriteFailureAfterRemove(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 20, DiskBytes: 1 << 20, Dir: root})
	writing, release := make(chan struct{}, 8), make(chan struct{})
	var once sync.Once
	open := func() { once.Do(func() { close(release) }) }
	t.Cleanup(open) // runs before tier.Close, so a failed test cannot hang
	tier.beforeWrite = func() { writing <- struct{}{}; <-release }
	p := New(1, 0, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	k, s, _ := p.Take("new", "o", Identity{})
	s.(*offKV).tokens = seq(1, 5)
	p.Finish(k, true, 5, 0)
	k2, _, _ := p.Take("new", "o", Identity{}) // evicts k to the writer
	p.Finish(k2, true, 0, 0)
	<-writing
	held := tier.Stats()
	if held.PendingWrites != 1 || held.HostBytes == 0 || held.DiskBytes == 0 {
		t.Fatalf("setup: %+v", held)
	}
	if err := p.Forget("o", k, Identity{}); err != nil {
		t.Fatal(err)
	}
	// beforeWrite blocks before the temp file is created; removing the
	// private directory makes the write fail.
	if err := os.RemoveAll(tier.dir); err != nil {
		t.Fatal(err)
	}
	open()
	tier.drain()
	if st := tier.Stats(); st.WriteFailures != 1 || st.Spills != 0 || st.Entries != 0 ||
		st.PendingWrites != 0 || st.HostBytes != 0 || st.WritingBytes != 0 || st.DiskBytes != 0 || st.ProcessHostBytes != 0 {
		t.Fatal(st)
	}
}

// Forgetting a session while its file is written deletes the file once the
// write completes and leaves nothing to restore.
func TestOffloadForgetDuringWrite(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 20, DiskBytes: 1 << 20, Dir: root})
	writing, release := make(chan struct{}, 8), make(chan struct{})
	var once sync.Once
	open := func() { once.Do(func() { close(release) }) }
	t.Cleanup(open) // runs before tier.Close, so a failed test cannot hang
	tier.beforeWrite = func() { writing <- struct{}{}; <-release }
	p := New(1, 0, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	k, s, _ := p.Take("new", "o", Identity{})
	s.(*offKV).tokens = seq(1, 5)
	p.Finish(k, true, 5, 0)
	k2, _, _ := p.Take("new", "o", Identity{}) // evicts k to the writer
	p.Finish(k2, true, 0, 0)
	<-writing
	held := tier.Stats()
	if held.HostBytes == 0 || held.WritingBytes != held.HostBytes || held.ProcessHostBytes != held.HostBytes {
		t.Fatalf("in-flight write not charged: %+v", held)
	}
	if err := p.Forget("o", k, Identity{}); err != nil {
		t.Fatal(err)
	}
	// The entry is gone from the tier, but its bytes stay in RAM and in the
	// host ledger until the writer finishes.
	if st := tier.Stats(); st.Entries != 0 || st.HostBytes != held.HostBytes || st.WritingBytes != held.WritingBytes ||
		st.ProcessHostBytes != held.HostBytes || st.DiskBytes != held.DiskBytes || st.PendingWrites != held.PendingWrites {
		t.Fatalf("forget released in-flight bytes early: %+v (held %+v)", st, held)
	}
	open()
	tier.drain()
	if st := tier.Stats(); st.Spills != 0 || st.HostBytes != 0 || st.WritingBytes != 0 || st.ProcessHostBytes != 0 || len(files(t, root)) != 0 {
		t.Fatal(st, files(t, root))
	}
	if _, _, err := p.Take(k, "o", Identity{}); err != ErrStale {
		t.Fatal("forgotten session restored", err)
	}
	if st := tier.Stats(); st.Spills != 0 || len(files(t, root)) != 0 {
		t.Fatal(st, files(t, root))
	}
}

// Removing an onDisk entry unlinks its file after releasing Tier.mu, so a
// slow filesystem cannot block claims or accounting on the tier.
func TestOffloadRemoveUnlinksOutsideLock(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 250, DiskBytes: 1 << 20, Dir: root})
	owner := [32]byte{1}
	put := func(ids []int) {
		offer(tier, &cacheEntry{owner: owner, session: &offKV{pad: 90, fakeKV: fakeKV{tokens: ids}}}, "")
	}
	put(seq(1, 4))
	put(seq(20, 4))
	tier.drain()
	var disk, host *offloaded
	for el := tier.lru.Front(); el != nil; el = el.Next() {
		r := el.Value.(*offloaded)
		switch r.at {
		case onDisk:
			disk = r
		case inHost:
			host = r
		}
	}
	if disk == nil || host == nil || disk.path == "" {
		t.Fatalf("expected one disk and one host entry: %+v", tier.Stats())
	}
	diskPath := disk.path
	unlinking, release := make(chan string, 1), make(chan struct{})
	var once sync.Once
	open := func() { once.Do(func() { close(release) }) }
	t.Cleanup(open)
	tier.beforeUnlink = func(path string) {
		unlinking <- path
		<-release
	}
	removed := make(chan int, 1)
	go func() {
		removed <- tier.forgetCountIf(func(r *offloaded) bool { return r == disk })
	}()
	select {
	case path := <-unlinking:
		if path != diskPath {
			t.Fatalf("unlinked %q; want %q", path, diskPath)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("unlink did not start")
	}
	// The file deletion is in progress; the tier lock must be free and the
	// entry's disk bytes already released from the budget.
	var during OffloadStats
	var c *claimed
	within(t, "tier lock during unlink", func() {
		during = *tier.Stats()
		c = tier.claim(host)
	})
	if during.Entries != 1 || during.DiskBytes != 0 || during.HostBytes == 0 {
		t.Fatalf("stats during unlink: %+v", during)
	}
	if c == nil || !slices.Equal(c.tokens, seq(20, 4)) {
		t.Fatalf("claim during unlink: %+v", c)
	}
	if _, err := os.Stat(diskPath); err != nil {
		t.Fatalf("file unlinked before the hook returned: %v", err)
	}
	open()
	tier.drain()
	select {
	case n := <-removed:
		if n != 1 {
			t.Fatalf("removed %d entries; want 1", n)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("removal did not finish")
	}
	if _, err := os.Stat(diskPath); !os.IsNotExist(err) {
		t.Fatalf("disk file kept after removal: %v", err)
	}
	if st := tier.Stats(); st.Entries != 0 || st.DiskBytes != 0 || st.HostBytes != 0 {
		t.Fatalf("after removal: %+v", st)
	}
}

// The writer unlinks the temp file of an entry removed during its write
// after releasing Tier.mu, so other tier operations proceed meanwhile.
func TestOffloadWriterUnlinksOutsideLock(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 100, DiskBytes: 1 << 20, Dir: root})
	writing, releaseWrite := make(chan struct{}, 8), make(chan struct{})
	var onceWrite sync.Once
	openWrite := func() { onceWrite.Do(func() { close(releaseWrite) }) }
	t.Cleanup(openWrite)
	tier.beforeWrite = func() { writing <- struct{}{}; <-releaseWrite }
	p := New(1, 0, time.Minute, func() State { return &offKV{pad: 64} })
	p.SetTier(tier)
	defer p.Close()
	k, s, _ := p.Take("new", "o", Identity{})
	s.(*offKV).tokens = seq(1, 5)
	p.Finish(k, true, 5, 0)
	k2, _, _ := p.Take("new", "o", Identity{}) // evicts k to the writer
	p.Finish(k2, true, 0, 0)
	<-writing
	if err := p.Forget("o", k, Identity{}); err != nil {
		t.Fatal(err)
	}
	unlinking, releaseUnlink := make(chan string, 1), make(chan struct{})
	var onceUnlink sync.Once
	openUnlink := func() { onceUnlink.Do(func() { close(releaseUnlink) }) }
	t.Cleanup(openUnlink)
	tier.beforeUnlink = func(path string) {
		unlinking <- path
		<-releaseUnlink
	}
	openWrite()
	select {
	case <-unlinking:
	case <-time.After(5 * time.Second):
		t.Fatal("writer unlink did not start")
	}
	var during OffloadStats
	within(t, "tier lock during writer unlink", func() { during = *tier.Stats() })
	if during.Entries != 0 || during.HostBytes != 0 || during.WritingBytes != 0 ||
		during.DiskBytes != 0 || during.PendingWrites != 0 || during.ProcessHostBytes != 0 {
		t.Fatalf("stats during writer unlink: %+v", during)
	}
	openUnlink()
	tier.drain()
	if st := tier.Stats(); st.WriteFailures != 0 || st.Spills != 0 || len(files(t, root)) != 0 {
		t.Fatalf("after writer unlink: %+v, files %v", st, files(t, root))
	}
}

// Close waits for a pending unlink before removing the private directory.
func TestOffloadCloseWaitsForPendingUnlink(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 250, DiskBytes: 1 << 20, Dir: root})
	owner := [32]byte{1}
	put := func(ids []int) {
		offer(tier, &cacheEntry{owner: owner, session: &offKV{pad: 90, fakeKV: fakeKV{tokens: ids}}}, "")
	}
	put(seq(1, 4))
	put(seq(20, 4))
	tier.drain()
	unlinking, releaseUnlink := make(chan string, 1), make(chan struct{})
	var onceUnlink sync.Once
	openUnlink := func() { onceUnlink.Do(func() { close(releaseUnlink) }) }
	t.Cleanup(openUnlink)
	tier.beforeUnlink = func(path string) {
		unlinking <- path
		<-releaseUnlink
	}
	if n := tier.forgetCountIf(func(r *offloaded) bool { return r.at == onDisk }); n != 1 {
		t.Fatalf("removed %d entries; want 1", n)
	}
	select {
	case <-unlinking:
	case <-time.After(5 * time.Second):
		t.Fatal("unlink did not start")
	}
	closed := make(chan struct{})
	go func() {
		tier.Close()
		close(closed)
	}()
	select {
	case <-closed:
		t.Fatal("Close returned while an unlink was pending")
	case <-time.After(20 * time.Millisecond):
	}
	openUnlink()
	within(t, "Close after unlink", func() { <-closed })
	dirs, _ := filepath.Glob(filepath.Join(root, "kv-*"))
	if len(dirs) != 0 {
		t.Fatalf("private directory kept after close: %v", dirs)
	}
}

// A file waiting in the unlink queue no longer counts against the disk
// budget: a slow unlink must not evict live disk-cached entries.
func TestOffloadPendingUnlinkDoesNotEvictDiskEntry(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	const fp = "model-a"
	_, sample, err := (&offKV{pad: 64, fakeKV: fakeKV{tokens: seq(1, 4)}}).Offload(fp)
	if err != nil {
		t.Fatal(err)
	}
	size := int64(len(sample))
	tier := newTier(t, OffloadConfig{HostBytes: size, DiskBytes: 2 * size, Dir: root, Fingerprint: fp})
	owner := [32]byte{1}
	put := func(ids []int) {
		offer(tier, &cacheEntry{owner: owner, session: &offKV{pad: 64, fakeKV: fakeKV{tokens: ids}}}, "")
	}
	put(seq(1, 4))
	tier.drain()
	put(seq(20, 4))
	tier.drain()
	if s := tier.Stats(); s.Entries != 2 || s.DiskBytes != 2*size || s.Evictions != 0 {
		t.Fatalf("setup: %+v", s)
	}
	victim := tier.lru.Back().Value.(*offloaded)
	unlinking, releaseUnlink := make(chan string, 1), make(chan struct{})
	var onceHook, onceUnlink sync.Once
	openUnlink := func() { onceUnlink.Do(func() { close(releaseUnlink) }) }
	t.Cleanup(openUnlink)
	tier.beforeUnlink = func(path string) {
		onceHook.Do(func() { unlinking <- path })
		<-releaseUnlink
	}
	if n := tier.forgetCountIf(func(r *offloaded) bool { return r == victim }); n != 1 {
		t.Fatalf("removed %d entries; want 1", n)
	}
	select {
	case <-unlinking:
	case <-time.After(5 * time.Second):
		t.Fatal("unlink did not start")
	}
	// One live entry and room for the new spill: the new spill must be
	// queued without evicting the live onDisk entry, and disk_bytes must
	// stay within the disk budget while the victim's file awaits deletion.
	put(seq(40, 4))
	mid := tier.Stats()
	if mid.Entries != 2 || mid.Evictions != 0 || mid.DiskBytes != 2*size || mid.DiskBytes > mid.DiskBudget || mid.PendingWrites != 1 {
		t.Fatalf("pending unlink caused extra eviction: %+v", mid)
	}
	openUnlink()
	tier.drain()
	after := tier.Stats()
	if after.Entries != 2 || after.Evictions != 0 || after.Spills != 3 ||
		after.DiskBytes != 2*size || after.PendingWrites != 0 || len(files(t, root)) != 2 {
		t.Fatalf("after write: %+v, files %v", after, files(t, root))
	}
}

// Bytes of an entry removed while its write is in flight stay charged to
// disk_bytes until the write returns, but must not make disk pressure evict
// a live disk-cached entry: the new spill waits in RAM instead.
func TestOffloadInFlightRemovalPreservesDiskEntry(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	const fp = "model-a"
	_, sample, err := (&offKV{pad: 64, fakeKV: fakeKV{tokens: seq(1, 4)}}).Offload(fp)
	if err != nil {
		t.Fatal(err)
	}
	size := int64(len(sample))
	// Three payloads fit in RAM; the disk holds two.
	tier := newTier(t, OffloadConfig{HostBytes: 3 * size, DiskBytes: 2 * size, Dir: root, Fingerprint: fp})
	owner := [32]byte{1}
	put := func(ids []int, pad int) {
		offer(tier, &cacheEntry{owner: owner, session: &offKV{pad: pad, fakeKV: fakeKV{tokens: ids}}}, "")
	}
	find := func(ids []int) *offloaded {
		for el := tier.lru.Front(); el != nil; el = el.Next() {
			if r := el.Value.(*offloaded); slices.Equal(r.tokens, ids) {
				return r
			}
		}
		return nil
	}
	a, b, c, d, e := seq(1, 4), seq(10, 4), seq(20, 4), seq(30, 4), seq(40, 4)
	put(a, 64)
	put(b, 64)
	put(c, 64) // keeps headroom for one more: a spills
	tier.drain()
	if s := tier.Stats(); s.DiskBytes != size || find(a) == nil || find(a).at != onDisk {
		t.Fatalf("setup: %+v", s)
	}
	writing, releaseWrite := make(chan struct{}, 8), make(chan struct{})
	var onceWrite sync.Once
	openWrite := func() { onceWrite.Do(func() { close(releaseWrite) }) }
	t.Cleanup(openWrite)
	tier.beforeWrite = func() { writing <- struct{}{}; <-releaseWrite }
	put(d, 64) // queues b to the writer
	<-writing
	if n := tier.forgetCountIf(func(r *offloaded) bool { return slices.Equal(r.tokens, b) }); n != 1 {
		t.Fatalf("removed %d entries; want 1", n)
	}
	held := tier.Stats()
	if held.DiskBytes != 2*size || held.WritingBytes != size || held.PendingWrites != 1 {
		t.Fatalf("in-flight removal not charged: %+v", held)
	}
	// e is larger than the in-flight bytes, so it evicts c and d from RAM and
	// then wants to spill. The disk budget is taken by a and b's in-flight
	// write, so e stays in RAM rather than displacing a.
	const pad = 125 // 137 bytes: above 1.5 and at most 2 payloads
	put(e, pad)
	mid := tier.Stats()
	if r := find(a); r == nil || r.at != onDisk {
		t.Fatal("disk pressure evicted the cached entry")
	}
	if r := find(e); r == nil || r.at != inHost {
		t.Fatal("new spill did not wait in RAM")
	}
	if mid.Evictions != 2 || mid.DiskBytes != 2*size || mid.HostBytes > mid.HostBudget || mid.PendingWrites != 1 {
		t.Fatalf("after spill: %+v", mid)
	}
	openWrite()
	tier.drain()
	after := tier.Stats()
	if find(a) == nil || after.DiskBytes != size || after.PendingWrites != 0 || after.WritingBytes != 0 || len(files(t, root)) != 1 {
		t.Fatalf("after write: %+v, files %v", after, files(t, root))
	}
}

// A transient unlink error is retried by the writer and the file is removed.
func TestOffloadUnlinkRetriesTransientFailure(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 100, DiskBytes: 1 << 20, Dir: root})
	offer(tier, &cacheEntry{owner: [32]byte{1}, session: &offKV{pad: 64, fakeKV: fakeKV{tokens: seq(1, 4)}}}, "")
	tier.drain()
	victim := tier.lru.Back().Value.(*offloaded)
	diskPath := victim.path
	var mu sync.Mutex
	attempts := 0
	tier.removeFile = func(path string) error {
		mu.Lock()
		attempts++
		n := attempts
		mu.Unlock()
		if n < maxUnlinkAttempts {
			return errors.New("transient unlink failure")
		}
		return os.Remove(path)
	}
	if n := tier.forgetCountIf(func(r *offloaded) bool { return r == victim }); n != 1 {
		t.Fatalf("removed %d entries; want 1", n)
	}
	tier.drain()
	mu.Lock()
	got := attempts
	mu.Unlock()
	if got != maxUnlinkAttempts {
		t.Fatalf("unlink attempts = %d; want %d", got, maxUnlinkAttempts)
	}
	if st := tier.Stats(); st.UnlinkFailures != 0 {
		t.Fatalf("transient failure counted: %+v", st)
	}
	if _, err := os.Stat(diskPath); !os.IsNotExist(err) {
		t.Fatalf("file kept after retry succeeded: %v", err)
	}
}

// A persistent unlink error is reported and the file is left for Close or
// the operator to remove.
func TestOffloadUnlinkFailureReported(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 100, DiskBytes: 1 << 20, Dir: root})
	offer(tier, &cacheEntry{owner: [32]byte{1}, session: &offKV{pad: 64, fakeKV: fakeKV{tokens: seq(1, 4)}}}, "")
	tier.drain()
	victim := tier.lru.Back().Value.(*offloaded)
	diskPath := victim.path
	attempts := 0
	tier.removeFile = func(path string) error {
		attempts++
		return errors.New("permanent unlink failure")
	}
	if n := tier.forgetCountIf(func(r *offloaded) bool { return r == victim }); n != 1 {
		t.Fatalf("removed %d entries; want 1", n)
	}
	tier.drain()
	if attempts != maxUnlinkAttempts {
		t.Fatalf("unlink attempts = %d; want %d", attempts, maxUnlinkAttempts)
	}
	if st := tier.Stats(); st.UnlinkFailures != 1 || st.DiskBytes != 0 || st.Entries != 0 {
		t.Fatalf("failure not reported: %+v", st)
	}
	if _, err := os.Stat(diskPath); err != nil {
		t.Fatalf("failed unlink lost track of file: %v", err)
	}
	tier.Close()
	if _, err := os.Stat(filepath.Dir(diskPath)); !os.IsNotExist(err) {
		t.Fatalf("Close did not remove the private directory: %v", err)
	}
}

// A failed deletion after restoring a claimed file is also retried by the
// writer instead of leaking the file until Close.
func TestOffloadRestoreUnlinkRetries(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	tier := newTier(t, OffloadConfig{HostBytes: 100, DiskBytes: 1 << 20, Dir: root})
	offer(tier, &cacheEntry{owner: [32]byte{1}, session: &offKV{pad: 64, fakeKV: fakeKV{tokens: seq(1, 4)}}}, "")
	tier.drain()
	c := tier.claim(tier.lru.Back().Value.(*offloaded))
	if c == nil || c.path == "" {
		t.Fatal("entry did not spill")
	}
	diskPath := c.path
	var mu sync.Mutex
	attempts := 0
	tier.removeFile = func(path string) error {
		mu.Lock()
		attempts++
		n := attempts
		mu.Unlock()
		if n == 1 {
			return errors.New("busy")
		}
		return os.Remove(path)
	}
	if err := tier.load(c, &offKV{}); err != nil {
		t.Fatal(err)
	}
	tier.drain()
	mu.Lock()
	got := attempts
	mu.Unlock()
	if got != 2 {
		t.Fatalf("unlink attempts = %d; want 2", got)
	}
	if st := tier.Stats(); st.UnlinkFailures != 0 || st.Restores != 1 {
		t.Fatalf("restore unlink retry: %+v", st)
	}
	if _, err := os.Stat(diskPath); !os.IsNotExist(err) {
		t.Fatalf("claimed file kept after retry: %v", err)
	}
}

// The state copy runs outside the pool lock. A request for the session
// being copied waits for it, and forgetting it meanwhile discards the copy.
func TestOffloadSnapshotOutsidePoolLock(t *testing.T) {
	for _, forget := range []bool{false, true} {
		tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
		var first *slowKV
		p := New(2, 0, time.Minute, func() State {
			kv := &slowKV{}
			if first == nil {
				first = kv
				kv.started, kv.gate = make(chan struct{}), make(chan struct{})
			}
			return kv
		})
		p.SetTier(tier)
		k1, s1, _ := p.Take("new", "o", Identity{})
		s1.(*slowKV).tokens = seq(1, 5)
		p.Finish(k1, true, 5, 0)
		time.Sleep(time.Millisecond)
		k2, s2, _ := p.Take("new", "o", Identity{})
		s2.(*slowKV).tokens = seq(9, 5)
		p.Finish(k2, true, 5, 0)

		evicted := make(chan string)
		go func() { // evicts k1 and blocks copying it
			k3, _, err := p.Take("new", "o", Identity{})
			if err != nil {
				t.Error(err)
			}
			evicted <- k3
		}()
		<-first.started
		within(t, "pool during copy", func() { p.Stats() })
		taken := make(chan State, 1)
		if forget {
			if err := p.Forget("o", k1, Identity{}); err != nil {
				t.Fatal(err)
			}
		} else {
			go func() {
				_, s, err := p.Take(k1, "o", Identity{})
				if err != nil {
					t.Error(err)
				}
				taken <- s
			}()
			time.Sleep(20 * time.Millisecond)
			select {
			case <-taken:
				t.Fatal("restore did not wait for the copy")
			default:
			}
		}
		close(first.gate)
		k3 := <-evicted
		if forget {
			if st := tier.Stats(); st.Entries != 0 || st.Offloads != 0 {
				t.Fatal(st)
			}
			if _, _, err := p.Take(k1, "o", Identity{}); err != ErrStale {
				t.Fatal("forgotten during copy", err)
			}
		} else {
			p.Finish(k3, true, 0, 0)
			var s State
			within(t, "restore after copy", func() { s = <-taken })
			if kv := s.(*slowKV); !kv.restored || !slices.Equal(kv.tokens, seq(1, 5)) {
				t.Fatal("not restored", kv.tokens)
			}
		}
		p.Close()
	}
}

// Offloaded RAM is charged to a process-level ledger shared by models.
func TestOffloadProcessHostBudget(t *testing.T) {
	ledger := memory.NewHostBudget(1) // 1 MiB
	ledger.TryReserve(1<<20 - 300)
	ta := newTier(t, OffloadConfig{HostBytes: 1 << 20, Host: ledger, Fingerprint: "a"})
	tb := newTier(t, OffloadConfig{HostBytes: 1 << 20, Host: ledger, Fingerprint: "b"})
	mk := func(tokens []int) *cacheEntry {
		return &cacheEntry{session: &offKV{pad: 100, fakeKV: fakeKV{tokens: tokens}}}
	}
	offer(ta, mk(seq(1, 4)), "x")
	offer(ta, mk(seq(10, 4)), "y")
	if s := ta.Stats(); s.Entries != 2 || s.ProcessHostBytes != 1<<20-300+s.HostBytes || s.ProcessHostLimit != 1<<20 {
		t.Fatal(s)
	}
	// Model b finds the shared ledger full and holds nothing to evict.
	offer(tb, mk(seq(20, 4)), "z")
	if s := tb.Stats(); s.Entries != 0 || s.Rejected != 1 {
		t.Fatal(s)
	}
	// Model a evicts its own oldest entry to make room.
	offer(ta, mk(seq(30, 4)), "w")
	if s := ta.Stats(); s.Entries != 2 || s.Evictions != 1 || s.Offloads != 3 {
		t.Fatal(s)
	}
	ta.Close()
	if ledger.Status().Used != 1<<20-300 {
		t.Fatal(ledger.Status())
	}
}

// Pool.Close waits for an evicted state still being copied, so the backend
// is never closed under a running Offload or Dispose.
func TestPoolCloseWaitsForCopy(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	slow := &slowKV{started: make(chan struct{}), gate: make(chan struct{})}
	made := 0
	p := New(1, 0, time.Minute, func() State {
		made++
		if made == 1 {
			return slow
		}
		return &slowKV{}
	})
	p.SetTier(tier)
	k, _, _ := p.Take("new", "o", Identity{})
	slow.tokens = seq(1, 5)
	p.Finish(k, true, 5, 0)
	go p.Take("new", "o", Identity{})
	<-slow.started
	closed := make(chan struct{})
	go func() { p.Close(); close(closed) }()
	select {
	case <-closed:
		t.Fatal("Close returned during the copy")
	case <-time.After(20 * time.Millisecond):
	}
	close(slow.gate)
	within(t, "Close after copy", func() { <-closed })
}

// TakePrefixRestore reports a tier restore as a restore and a live entry as
// a recompute, which is what a request trace records.
func TestTakePrefixRestoreReportsRestore(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(1, 2, time.Minute, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	a, b := seq(1, 8), seq(50, 8)
	fill(t, p, "alice", a)
	fill(t, p, "alice", b) // evicts a into the tier
	ids := append(a, 99)
	k, s, restored := p.TakePrefixRestore(PrefixKey{Scope: "alice"}, Identity{}, ids, nil)
	if s == nil || !restored || s.Match(ids) != len(a) {
		t.Fatalf("restore: %v %v", restored, s)
	}
	p.Finish(k, true, len(ids), len(a))
	if _, _, restored := p.TakePrefixRestore(PrefixKey{Scope: "alice"}, Identity{}, ids, nil); restored {
		t.Fatal("live entry reported a restore")
	}
}

// host_bytes counts payloads queued for, or being written to, disk. The host
// budget must bound all of it: an offload that would exceed it first evicts
// the oldest entries whose RAM is released at once, and is refused when only
// in-flight writes hold the RAM. Before this fix RAM held by writes was
// excluded from the budget, so a tier fitting two payloads held three
// (script/limit memory at 2 MiB peaked at 2.75 MiB).
func TestOffloadHostBudgetIncludesWrites(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	const fp = "model-a"
	_, sample, err := (&offKV{pad: 90, fakeKV: fakeKV{tokens: seq(1, 5)}}).Offload(fp)
	if err != nil {
		t.Fatal(err)
	}
	size := int64(len(sample))
	budget := 2*size + size/2 // two payloads fit, three do not
	ledger := memory.NewHostBudget(0)
	tier := newTier(t, OffloadConfig{HostBytes: budget, DiskBytes: 1 << 20, Dir: root, Fingerprint: fp, Host: ledger})
	writing, release := make(chan struct{}, 8), make(chan struct{})
	var once sync.Once
	open := func() { once.Do(func() { close(release) }) }
	t.Cleanup(open)
	tier.beforeWrite = func() { writing <- struct{}{}; <-release }
	owner := [32]byte{1}
	put := func(ids []int) {
		offer(tier, &cacheEntry{owner: owner, session: &offKV{pad: 90, fakeKV: fakeKV{tokens: ids}}}, "")
	}
	check := func(what string) *OffloadStats {
		t.Helper()
		s := tier.Stats()
		if s.HostBytes > s.HostBudget || s.ProcessHostBytes != s.HostBytes {
			t.Fatalf("%s: host bytes %d over budget %d: %+v", what, s.HostBytes, s.HostBudget, s)
		}
		return s
	}
	a, b, c, d := seq(1, 5), seq(20, 5), seq(40, 5), seq(60, 5)
	put(a)
	if s := check("a"); s.PendingWrites != 0 || s.Entries != 1 {
		t.Fatalf("a: %+v", s)
	}
	put(b) // no headroom left for a third payload: a is queued to the writer
	select {
	case <-writing:
	case <-time.After(5 * time.Second):
		t.Fatalf("a was not queued for disk before the budget filled: %+v", tier.Stats())
	}
	if s := check("b"); s.PendingWrites != 1 || s.WritingBytes != size || s.Entries != 2 {
		t.Fatalf("b: %+v", s)
	}
	put(c) // a's write is in flight: b is evicted to make room for c
	if s := check("c"); s.Evictions != 1 || s.Entries != 2 || s.Rejected != 0 || s.HostBytes != 2*size {
		t.Fatalf("c: %+v", s)
	}
	// Forget c: a's in-flight write and d are then the only RAM holders.
	tier.forgetCountIf(func(r *offloaded) bool { return slices.Equal(r.tokens, c) })
	put(d)
	if s := check("d"); s.Entries != 2 || s.Rejected != 0 {
		t.Fatalf("d: %+v", s)
	}
	// e does not fit next to them; the in-flight write cannot release its
	// RAM, so d, the oldest releasable entry, is evicted.
	put(seq(80, 5))
	if s := check("e"); s.Rejected != 0 || s.Evictions != 2 {
		t.Fatalf("e: %+v", s)
	}
	open()
	tier.drain()
	s := check("drained")
	if s.Spills == 0 || s.PendingWrites != 0 || s.WritingBytes != 0 {
		t.Fatalf("drained: %+v", s)
	}
}

// The script/limit memory reproduction: llama.cpp b13368 CPU with Qwen2.5
// 0.5B Q8_0 offloads 1.375 MiB session payloads into a 2 MiB host tier.
// The old accounting left the first payload resident (it fits), then queued
// it for disk when the second arrived and kept both in RAM: 2.75 MiB.
func TestOffloadHostBudgetStalledWriter(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	const payload = 11 << 17 // 1.375 MiB
	pad := payload - len("model-a|") - 5
	tier := newTier(t, OffloadConfig{HostBytes: 2 << 20, DiskBytes: 16 << 20, Dir: root})
	release := make(chan struct{})
	var once sync.Once
	open := func() { once.Do(func() { close(release) }) }
	t.Cleanup(open)
	tier.beforeWrite = func() { <-release }
	for i := range 6 {
		offer(tier, &cacheEntry{owner: [32]byte{1}, session: &offKV{pad: pad, fakeKV: fakeKV{tokens: seq(20*i, 5)}}}, "")
		if s := tier.Stats(); s.HostBytes > s.HostBudget || s.ProcessHostBytes > s.HostBudget {
			t.Fatalf("offload %d: host bytes %.4f MiB over budget %.0f MiB: %+v", i, float64(s.HostBytes)/(1<<20), float64(s.HostBudget)/(1<<20), s)
		}
	}
	open()
	tier.drain()
	if s := tier.Stats(); s.Spills == 0 || s.HostBytes > s.HostBudget {
		t.Fatalf("drained: %+v", s)
	}
}

// A payload that cannot fit behind RAM held by in-flight writes is refused,
// and a payload above the host budget is refused even with a disk tier: it
// would have to sit in RAM while its file is written.
func TestOffloadRefusesWhenOnlyInFlightWritesHoldRAM(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	const fp = "model-a"
	_, sample, err := (&offKV{pad: 90, fakeKV: fakeKV{tokens: seq(1, 5)}}).Offload(fp)
	if err != nil {
		t.Fatal(err)
	}
	size := int64(len(sample))
	tier := newTier(t, OffloadConfig{HostBytes: size, DiskBytes: 1 << 20, Dir: root, Fingerprint: fp})
	writing, release := make(chan struct{}, 8), make(chan struct{})
	var once sync.Once
	open := func() { once.Do(func() { close(release) }) }
	t.Cleanup(open)
	tier.beforeWrite = func() { writing <- struct{}{}; <-release }
	owner := [32]byte{1}
	put := func(ids []int, pad int) {
		offer(tier, &cacheEntry{owner: owner, session: &offKV{pad: pad, fakeKV: fakeKV{tokens: ids}}}, "")
	}
	put(seq(1, 5), 90) // fills the budget and goes straight to the writer
	select {
	case <-writing:
	case <-time.After(5 * time.Second):
		t.Fatalf("payload filling the budget was not queued for disk: %+v", tier.Stats())
	}
	put(seq(20, 5), 90)
	if s := tier.Stats(); s.Rejected != 1 || s.Evictions != 0 || s.HostBytes != size || s.Entries != 1 {
		t.Fatalf("second payload: %+v", s)
	}
	open()
	tier.drain()
	put(seq(40, 5), 91) // one byte above the host budget
	tier.drain()
	if s := tier.Stats(); s.Rejected != 2 || s.Spills != 1 || s.Entries != 1 || s.HostBytes != 0 {
		t.Fatalf("oversized payload: %+v", s)
	}
}

// Concurrent offloads of mixed sizes against a slow disk never push RAM held
// by the tier, or by the shared process ledger, past the host budget.
func TestOffloadHostBudgetConcurrent(t *testing.T) {
	root := filepath.Join(t.TempDir(), "kv")
	const budget = 1000
	ledger := memory.NewHostBudget(0)
	tier := newTier(t, OffloadConfig{HostBytes: budget, DiskBytes: 4000, Dir: root, Host: ledger})
	tier.beforeWrite = func() { time.Sleep(200 * time.Microsecond) }
	stop := make(chan struct{})
	var over sync.Once
	var bad *OffloadStats
	sampled := make(chan struct{})
	go func() {
		defer close(sampled)
		for {
			select {
			case <-stop:
				return
			default:
			}
			if s := tier.Stats(); s.HostBytes > budget || s.ProcessHostBytes > budget {
				over.Do(func() { bad = s })
			}
		}
	}()
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range 60 {
				ids := seq(1000*g+10*i, 4)
				offer(tier, &cacheEntry{owner: [32]byte{byte(g)}, session: &offKV{pad: 50 + 37*((g+i)%9), fakeKV: fakeKV{tokens: ids}}}, "")
			}
		}()
	}
	wg.Wait()
	tier.drain()
	close(stop)
	<-sampled
	if bad != nil {
		t.Fatalf("host budget exceeded: %+v", bad)
	}
	s := tier.Stats()
	if s.HostBytes > budget || s.DiskBytes > s.DiskBudget || s.Spills == 0 || s.Offloads == 0 {
		t.Fatalf("final: %+v", s)
	}
}

// A payload that extends a resident prefix replaces it: the redundant entry's
// bytes make room before any unrelated entry is evicted.
func TestOffloadDedupMakesRoomBeforeEviction(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 2 * 102})
	owner := [32]byte{1}
	put := func(ids []int, pad int) {
		offer(tier, &cacheEntry{owner: owner, session: &offKV{pad: pad, fakeKV: fakeKV{tokens: ids}}}, "")
	}
	other, prefix := seq(50, 4), seq(1, 4)
	put(other, 90)                      // 102 bytes, oldest
	put(prefix, 90)                     // 102 bytes: the budget is full
	put(append(prefix, 5, 6, 7, 8), 86) // 102 bytes, extends prefix
	s := tier.Stats()
	if s.Evictions != 0 || s.Rejected != 0 || s.Entries != 2 || s.HostBytes != 204 {
		t.Fatalf("dedup did not make room: %+v", s)
	}
	if tier.lru.Back().Value.(*offloaded).tokens[0] != other[0] {
		t.Fatal("unrelated entry evicted")
	}
}
