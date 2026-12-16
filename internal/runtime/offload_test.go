package runtime

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

func TestOffloadPolicy(t *testing.T) {
	for _, o := range []CPUOptions{
		{OffloadMiB: -1, PrefixSlots: 1},
		{OffloadMiB: 64},
		{OffloadDir: "/x", OffloadDiskMiB: 1, PrefixSlots: 1},
		{OffloadMiB: 64, OffloadDir: "/x", PrefixSlots: 1},
		{OffloadMiB: 64, OffloadDiskMiB: 64, PrefixSlots: 1},
		{OffloadMiB: 64, OffloadDiskMiB: 64, OffloadDir: "rel", PrefixSlots: 1},
	} {
		if _, err := o.resolve(testSpec(model.QwenID)); err == nil {
			t.Fatal(o)
		}
	}
	if _, err := (CPUOptions{OffloadMiB: 64, OffloadDiskMiB: 64, OffloadDir: "/x", Sessions: 1}).resolve(testSpec(model.QwenID)); err != nil {
		t.Fatal(err)
	}
}

// TestOffloadRestore evicts a long prefix from a single slot, restores it
// from host RAM or disk and compares output and latency with the cold run.
func TestOffloadRestore(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN")
	if path == "" {
		t.Skip("set TINGLY_QWEN")
	}
	prompt := "Read these notes, then answer the question at the end.\n" +
		strings.Repeat("The archive lists ships, ports, cargo weights and departure dates for each season. ", 40) +
		"Question: what does the archive list? Answer in one sentence."
	other := "Name three primary colors."
	for _, tc := range []struct {
		name, backend, binding string
		disk                   bool
	}{
		{"llama-host", "llama", "", false},
		{"llama-disk", "llama", "", true},
		{"llama-own-host", "llama", "own", false},
		{"llama-own-disk", "llama", "own", true},
		{"cpu-host", "cpu", "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			o := CPUOptions{Backend: tc.backend, LlamaBinding: tc.binding, PrefixSlots: 1, Context: 2048, OffloadMiB: 256}
			if tc.backend == "llama" {
				o.Library = os.Getenv("YZMA_LIB")
				if o.Library == "" {
					t.Skip("set YZMA_LIB")
				}
			}
			if tc.disk {
				// Force every offload through the disk tier.
				o.OffloadMiB, o.OffloadDiskMiB = 1, 512
				o.OffloadDir = filepath.Join(t.TempDir(), "kv")
			}
			r, err := Open(path, o)
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			ask := func(scope, text string) (contracts.Result, time.Duration) {
				opt := contracts.ChatOptions{MaxTokens: 16, Prefix: cache.PrefixKey{Scope: scope}}
				start := time.Now()
				res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: text}}, opt, nil)
				if err != nil {
					t.Fatal(err)
				}
				return res, time.Since(start)
			}
			cold, coldTime := ask("alice", prompt)
			ask("bob", other) // takes the only slot and evicts alice into the tier
			warm, warmTime := ask("alice", prompt)
			ask("bob", other)
			again, _ := ask("alice", prompt)
			s := r.Status().KVOffload
			t.Logf("%s prompt=%d cold=%v restored=%v cached=%d stats=%+v", tc.name, cold.PromptTokens, coldTime, warmTime, warm.CachedTokens, *s)
			if cold.CachedTokens != 0 || warm.CachedTokens != cold.PromptTokens-1 || warm.Text != cold.Text || again.Text != cold.Text {
				t.Fatalf("cold=%+v warm=%+v again=%+v", cold, warm, again)
			}
			if s.Restores < 2 || s.RestoreFailures != 0 || (tc.disk && s.Spills == 0) {
				t.Fatal(*s)
			}
			if warmTime >= coldTime {
				t.Fatalf("restore %v not faster than recompute %v", warmTime, coldTime)
			}
		})
	}
}
