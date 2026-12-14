package cache

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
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
	k, s := p.TakePrefix(PrefixKey{Scope: scope}, id, ids)
	if s == nil {
		t.Fatal("no lease")
	}
	kv := s.(*offKV)
	n := kv.Match(ids)
	kv.tokens = slices.Clone(ids)
	p.Finish(k, true, len(ids), n)
	return kv, n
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
		tier.put(&cacheEntry{owner: o, session: &offKV{fakeKV: fakeKV{tokens: ids}}}, "", time.Now().Add(time.Minute))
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
	tier := newTier(t, OffloadConfig{HostBytes: 150, DiskBytes: 1 << 20, Dir: root})
	p := New(1, 2, time.Minute, func() State { return &offKV{pad: 90} })
	p.SetTier(tier)
	defer p.Close()
	a, b, c := seq(1, 5), seq(20, 5), seq(40, 5)
	fill(t, p, "s", a)
	fill(t, p, "s", b)
	fill(t, p, "s", c) // a spills to disk, b stays in RAM
	s := tier.Stats()
	if s.Spills != 1 || s.DiskBytes == 0 || s.HostBytes > 150 {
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
	tier.mu.Lock()
	tier.lru.Remove(r.elem)
	tier.stats.HostBytes -= r.size
	r.elem = other.lru.PushFront(r)
	tier.mu.Unlock()
	kv := &offKV{}
	if err := other.restore(r, kv); err == nil || kv.restored || other.Stats().RestoreFailures != 1 {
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

func TestOffloadFailedRestoreKeepsLiveMatch(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(2, 2, time.Minute, func() State { return &offKV{refuse: true} })
	p.SetTier(tier)
	defer p.Close()
	a := seq(1, 10)
	fill(t, p, "s", a[:5])
	tier.put(&cacheEntry{owner: bind("prefix", "s", Identity{}), session: &offKV{fakeKV: fakeKV{tokens: a[:8]}}}, "", time.Now().Add(time.Minute))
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
