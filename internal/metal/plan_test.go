package metal

import (
	"errors"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"testing"
)

func TestMetalBudget(t *testing.T) {
	if !Matches("MTL") || !Matches("Metal") || Matches("RPC") {
		t.Fatal("registry")
	}
	r := Request{PhysicalBytes: 8 << 30, TotalBytes: 6 << 30, FreeBytes: 6 << 30, FileBytes: 3 << 30, Blocks: 32, KVBytesPerToken: 128 << 10, Window: 2048, Sequences: 3}
	var l Ledger
	p, release, err := l.Reserve(r)
	if err != nil || p.Layers != -1 || p.KV != 256 || p.Context != 512 || p.Host != 4608 || p.GPU != 4608 {
		t.Fatal(p, err)
	}
	if _, _, err := l.Reserve(r); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatal("overcommitted", err)
	}
	release()
	release()
	r.FreeBytes = 3 << 30
	partial, release, err := l.Reserve(r)
	if err != nil || partial.Layers < 1 || partial.Layers >= 32 || partial.Host != p.Host || partial.GPU > 2764 {
		t.Fatal(partial, err)
	}
	release()
	r.Sequences = 7
	if _, _, err := l.Reserve(r); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatal(err)
	}
	r.Sequences = 1
	r.FreeBytes = 0
	if _, _, err := l.Reserve(r); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatal(err)
	}
	r.Blocks = 0
	if _, _, err := l.Reserve(r); err == nil {
		t.Fatal("missing geometry")
	}
}

// A quantized KV cache shrinks the per-sequence context admission. The same
// physical envelope that rejects f16 must accept q8_0, which is what lets the
// planner keep more layers on the device.
func TestMetalBudgetKVQuant(t *testing.T) {
	physical := uint64(6140) << 20 // unified limit 4605 MiB
	f16 := Request{PhysicalBytes: physical, TotalBytes: 6 << 30, FreeBytes: 6 << 30, FileBytes: 3 << 30,
		Blocks: 32, KVBytesPerToken: 128 << 10, Window: 2048, Sequences: 3}
	var ledger Ledger
	if _, _, err := ledger.Reserve(f16); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatalf("f16 KV should not fit: %v", err)
	}
	q8 := f16
	// q8_0 stores 34 bytes per 32 elements: 53.125% of f16 for the same row.
	q8.KVBytesPerToken = 68 << 10
	p, release, err := ledger.Reserve(q8)
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	if p.KV != 136 || p.Context != 392 || p.Host != 4248 || p.Layers != -1 {
		t.Fatal(p)
	}
	if p.Host >= 4608 {
		t.Fatalf("quantized reservation did not shrink: %+v", p)
	}
}
