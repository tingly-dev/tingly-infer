package runtime

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

func TestPrefixPolicy(t *testing.T) {
	for _, o := range []CPUOptions{
		{PrefixSlots: -1}, {PrefixSlots: 9}, {MinPrefixTokens: 1},
		{PrefixSlots: 1, MinPrefixTokens: 128, Context: 128},
		{PrefixSlots: 2, Sessions: 2, Context: 2048},
		{Backend: "mlx", PrefixSlots: 1},
	} {
		if _, err := o.resolve(testSpec(model.QwenID)); err == nil {
			t.Fatal(o)
		}
	}
	for _, id := range []string{model.InklingID, model.Qwen35ID} {
		if _, err := (CPUOptions{PrefixSlots: 1}).resolve(testSpec(id)); !errors.Is(err, ErrUnsupported) {
			t.Fatal(err)
		}
	}
	o, err := (CPUOptions{PrefixSlots: 1, SessionTTL: time.Minute}).resolve(testSpec(model.QwenID))
	if err != nil || o.MinPrefixTokens != 16 {
		t.Fatal(o, err)
	}
}

func TestPrefixCheckpoint(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN")
	}
	for _, backend := range []string{"llama"} {
		t.Run(backend, func(t *testing.T) {
			o := CPUOptions{Backend: backend, PrefixSlots: 2, Sessions: 1, Context: 512}
			if backend == "llama" {
				o.Library = testassets.Getenv("YZMA_LIB")
				if o.Library == "" {
					testassets.Skip(t, "set YZMA_LIB")
				}
			}
			r, err := Open(path, o)
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			opt := contracts.ChatOptions{MaxTokens: 5}
			ask := func(scope, id, text string) contracts.Result {
				opt.Prefix = cache.PrefixKey{Scope: scope, SessionID: id}
				res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: text}}, opt, nil)
				if err != nil {
					t.Fatal(err)
				}
				return res
			}
			prompt := "Please give a short response to this question about geography: what is the capital of France?"
			cold := ask("alice", "agent", prompt)
			warm := ask("alice", "", prompt)
			other := ask("bob", "agent", prompt)
			if cold.CachedTokens != 0 || other.CachedTokens != 0 || warm.CachedTokens <= 0 || warm.Text != cold.Text {
				t.Fatal(cold, warm, other)
			}
			edit := prompt + " Answer in French."
			changed := ask("alice", "different", edit)
			ref := ask("", "agent", edit)
			if changed.CachedTokens <= 0 || ref.CachedTokens != 0 || changed.Text != ref.Text {
				t.Fatal(changed, ref)
			}
			for _, res := range []contracts.Result{cold, warm, other, changed} {
				if res.CachedTokens+res.CacheWriteTokens != res.PromptTokens {
					t.Fatal("cache accounting", res)
				}
			}
			if ref.CacheWriteTokens != 0 {
				t.Fatal("unscoped write", ref)
			}
			stats := r.Status().PrefixCache
			t.Logf("cold=%d warm=%d edited=%d other=%d", cold.CachedTokens, warm.CachedTokens, changed.CachedTokens, other.CachedTokens)
			if stats.WrittenTokens != uint64(cold.CacheWriteTokens+warm.CacheWriteTokens+other.CacheWriteTokens+changed.CacheWriteTokens) || stats.Hits != 2 || stats.ReusedTokens != uint64(warm.CachedTokens+changed.CachedTokens) {
				t.Fatal(stats)
			}
			opt.Prefix = cache.PrefixKey{Scope: "alice", SessionID: "agent"}
			msgs := []contracts.Message{{Role: "user", Content: edit}}
			explicit, key, err := r.ChatSession(t.Context(), "alice", "", msgs, opt, nil)
			if err != nil || explicit.CachedTokens != 0 {
				t.Fatal(explicit, err)
			}
			contracts.BindStart(&opt, func() error { return context.Canceled })
			if _, err := r.Chat(t.Context(), msgs, opt, nil); !errors.Is(err, context.Canceled) {
				t.Fatal(err)
			}
			contracts.BindStart(&opt, nil)
			if got := ask("alice", "agent", edit); got.CachedTokens != 0 {
				t.Fatal("canceled lease retained")
			}
			if err := r.ForgetPrefixes("alice"); err != nil {
				t.Fatal(err)
			}
			if got := ask("bob", "", prompt); got.CachedTokens == 0 {
				t.Fatal("unrelated scope evicted")
			}
			if err := r.ForgetSession("alice", key); err != nil {
				t.Fatal(err)
			}
		})
	}
}
