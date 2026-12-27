package runtime

import (
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

// A per-model offload budget is clamped by the process-wide host ledger so a
// model never advertises more than the process can hold.
func TestOffloadBudgetClampedByProcess(t *testing.T) {
	spec := model.Spec{Info: model.Info{ID: "chat", Sequences: true}}
	host := memory.NewHostBudget(64)
	o, err := (CPUOptions{Backend: "llama", Context: 512, Sessions: 2, OffloadMiB: 512, OffloadHost: host}).resolve(spec)
	if err != nil {
		t.Fatal(err)
	}
	if o.OffloadMiB != 64 {
		t.Fatalf("offload not clamped: %d", o.OffloadMiB)
	}
	// A smaller per-model budget is left alone.
	o, err = (CPUOptions{Backend: "llama", Context: 512, Sessions: 1, OffloadMiB: 32, OffloadHost: host}).resolve(spec)
	if err != nil || o.OffloadMiB != 32 {
		t.Fatal("small budget changed", o.OffloadMiB, err)
	}
	// An unlimited ledger (zero) only reports and does not clamp.
	o, err = (CPUOptions{Backend: "llama", Context: 512, Sessions: 1, OffloadMiB: 512}).resolve(spec)
	if err != nil || o.OffloadMiB != 512 {
		t.Fatal("unlimited ledger clamped", o.OffloadMiB, err)
	}
	// A configured value outside the accepted range is still a typo even
	// though a process limit would have hidden it.
	if _, err := (CPUOptions{Backend: "llama", Context: 512, Sessions: 1, OffloadMiB: 1<<20 + 1, OffloadHost: host}).resolve(spec); err == nil {
		t.Fatal("out-of-range offload accepted under a process limit")
	}
}

// Offload pairing is validated on the effective values, so a model override
// may supply only the disk tier and inherit the host budget.
func TestOffloadOverrideUsesInheritedHost(t *testing.T) {
	spec := model.Spec{Info: model.Info{ID: "chat", Sequences: true}}
	o, err := (CPUOptions{Backend: "llama", Context: 512, Sessions: 1, OffloadMiB: 64,
		OffloadDiskMiB: 128, OffloadDir: "/var/tmp/kv"}).resolve(spec)
	if err != nil || o.OffloadMiB != 64 || o.OffloadDiskMiB != 128 {
		t.Fatal("layered offload rejected", o.OffloadMiB, o.OffloadDiskMiB, err)
	}
	nohost := CPUOptions{Backend: "llama", Context: 512, Sessions: 1, OffloadDiskMiB: 64, OffloadDir: "/var/tmp/kv"}
	if _, err := nohost.resolve(spec); err == nil {
		t.Fatal("disk offload accepted without a host budget")
	}
	nodisk := CPUOptions{Backend: "llama", Context: 512, Sessions: 1, OffloadMiB: 64, OffloadDir: "/var/tmp/kv"}
	if _, err := nodisk.resolve(spec); err == nil {
		t.Fatal("offload directory accepted without a disk budget")
	}
}

// Embedding-only checkpoints have no chat KV state. This is checked when the
// catalog is resolved, so an incompatible override fails validate/startup
// instead of the model's first cold start.
func TestEmbeddingRuntimeRejectsChatOptions(t *testing.T) {
	spec := model.Spec{Info: model.Info{ID: "bge", Embedding: true, EmbeddingOnly: true}}
	for _, tc := range []struct {
		name string
		o    CPUOptions
	}{
		{"sessions", CPUOptions{Backend: "llama", Context: 512, Sessions: 1}},
		{"prefix-slots", CPUOptions{Backend: "llama", Context: 512, PrefixSlots: 1}},
		{"batch", CPUOptions{Backend: "llama", Context: 512, Parallel: 2, Batch: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := tc.o.resolve(spec); !errors.Is(err, ErrUnsupported) {
				t.Fatalf("expected ErrUnsupported, got %v", err)
			}
		})
	}
	if _, err := (CPUOptions{Backend: "llama", Context: 512}).resolve(spec); err != nil {
		t.Fatalf("embedding defaults rejected: %v", err)
	}
}

// /healthz reports the effective per-model options even before the first
// load, so a mixed catalog can be inspected after startup.
func TestHealthRuntimeOptions(t *testing.T) {
	m := fakeManager(t, 0, "chat", "emb")
	m.one("chat").options = CPUOptions{Context: 512, Parallel: 1, Sessions: 2, PrefixSlots: 1,
		SessionTTL: 30 * time.Second, KVType: model.KVTypeQ8_0, BatchTokens: 256, OffloadMiB: 64}
	m.one("emb").options = CPUOptions{Context: 512, Parallel: 1, BatchTokens: 256}

	// Status is the data /healthz exposes.
	chat := m.Status()["chat"].Options
	if chat == nil || chat.Sessions != 2 || chat.PrefixSlots != 1 || chat.KVType != "q8_0" ||
		chat.BatchTokens != 256 || chat.OffloadMiB != 64 || chat.SessionTTL != "30s" {
		t.Fatalf("chat options: %+v", chat)
	}
	emb := m.Status()["emb"].Options
	if emb == nil || emb.Sessions != 0 || emb.PrefixSlots != 0 || emb.KVType != "f16" || emb.OffloadMiB != 0 {
		t.Fatalf("embedding options: %+v", emb)
	}
}

// Reload keeps the unchanged model's options, sessions and KV; only the
// model whose override changed is replaced.
func TestReloadPerModelRuntimeOptions(t *testing.T) {
	f := newFakeFiles("chat", "emb")
	chat := func(c *ModelConfig) { c.Options = CPUOptions{Context: 512, Parallel: 1, Sessions: 1} }
	emb := func(c *ModelConfig) { c.Options = CPUOptions{Context: 512, Parallel: 1} }
	m := f.manager(t, []ModelConfig{entry("chat", chat), entry("emb", emb)}, 0)

	var key string
	if _, err := m.route("chat")(t.Context(), nil, contracts.ChatOptions{}, nil,
		contracts.SessionRequest{Key: "new", Owner: "http:alice", Publish: func(k string) { key = k }}); err != nil || key == "" {
		t.Fatal(key, err)
	}
	// Change only the embedding model's override.
	res, err := m.Reload(t.Context(), []ModelConfig{
		entry("chat", chat),
		entry("emb", func(c *ModelConfig) { c.Options = CPUOptions{Context: 512, Parallel: 2} }),
	}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(res.Unchanged, []string{"chat"}) || !slices.Equal(res.Replaced, []string{"emb"}) {
		t.Fatalf("unexpected diff: %+v", res)
	}
	if _, err := m.route("chat")(t.Context(), nil, contracts.ChatOptions{}, nil,
		contracts.SessionRequest{Key: key, Owner: "http:alice", Publish: func(string) {}}); err != nil {
		t.Fatalf("unchanged model lost its session: %v", err)
	}
}
