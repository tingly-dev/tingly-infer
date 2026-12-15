package observe

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestRequestID(t *testing.T) {
	if NewRequestID() == NewRequestID() {
		t.Fatal("generated ids repeat")
	}
	if id := NewRequestID(); !ValidRequestID(id) || !strings.HasPrefix(id, "req-") {
		t.Fatal(id)
	}
	for _, id := range []string{"", "a b", "line\nbreak", strings.Repeat("x", 129), "tab\t"} {
		if ValidRequestID(id) {
			t.Fatalf("accepted %q", id)
		}
	}
	for _, id := range []string{"abc", "trace-123_4.5", "0123456789abcdef0123456789abcdef"} {
		if !ValidRequestID(id) || CleanRequestID(id) != id {
			t.Fatalf("rejected %q", id)
		}
	}
	ctx := WithRequestID(t.Context(), "caller-id")
	if RequestID(ctx) != "caller-id" {
		t.Fatal(RequestID(ctx))
	}
	if RequestID(WithRequestID(t.Context(), "")) != "" {
		t.Fatal("empty id attached")
	}
	// An unsafe native id is dropped so the trace generates its own.
	if RequestID(WithRequestID(t.Context(), "bad id\nwith break")) != "" {
		t.Fatal("unsafe id attached")
	}
}

// A worker sample supplies decisions the host cannot see, but host values
// win when both sides have one.
func TestRemoteFieldsAdopted(t *testing.T) {
	_, tr := Start(t.Context())
	tr.Remote(Sample{Restored: true, Finish: "length"}, time.Now())
	if s := tr.Finish("ok", 0, 0); !s.Restored || s.Finish != "length" {
		t.Fatalf("%+v", s)
	}
	_, tr = Start(t.Context())
	tr.FinishReason("stop")
	tr.Remote(Sample{Finish: "length"}, time.Now())
	if s := tr.Finish("ok", 0, 0); s.Finish != "stop" {
		t.Fatalf("%+v", s)
	}
}

func TestBeginStartAdopt(t *testing.T) {
	ctx, began := Begin(t.Context(), "caller-id")
	if began.ID() != "caller-id" || began.EntryTime().IsZero() {
		t.Fatal(began.ID(), began.EntryTime())
	}
	if Pending(ctx) != began || Active(ctx) != began {
		t.Fatal("pending trace lost")
	}
	// A second Begin in the same chain returns the same record.
	if again, second := Begin(ctx, ""); Pending(again) != began || second != began {
		t.Fatal("Begin replaced the pending trace")
	}
	genCtx, tr := Start(ctx)
	if tr != began || traceID(genCtx) != "caller-id" {
		t.Fatal("Start did not adopt the pending trace")
	}
	if Pending(genCtx) != nil || Active(genCtx) != tr {
		t.Fatal("Start left the pending trace adoptable")
	}
	// A nested Start in the same context is a distinct request.
	if _, nested := Start(genCtx); nested == tr || nested.ID() == "" {
		t.Fatal("nested Start reused the trace")
	}

	tr.Decoded()
	tr.LoadWait(3 * time.Millisecond)
	tr.Route(2, "cache_hit")
	tr.Priority(4)
	tr.Restored(true)
	tr.FinishReason("stop")
	tr.Prompt(42, "abcdef12")
	tr.IdentitySeen()
	s := tr.Finish("ok", 30, 2)
	if s.RequestID != "caller-id" || s.HTTP < 0 || s.Load != 3 || s.Replica != 2 || s.Route != "cache_hit" ||
		s.Priority != 4 || !s.Restored || s.Finish != "stop" || s.PromptBytes != 42 || s.PromptHash != "abcdef12" || !s.Identity {
		t.Fatalf("%+v", s)
	}
	if s.At.IsZero() {
		t.Fatal("missing entry time")
	}
	// A worker sample must not overwrite the host's id and decisions.
	tr.Remote(Sample{RequestID: "worker", Total: 9, Prompt: 1}, time.Now())
	if s := tr.Finish("ok", 0, 0); s.RequestID != "caller-id" || s.Replica != 2 {
		t.Fatalf("remote overwrote host trace: %+v", s)
	}
}

func traceID(ctx context.Context) string {
	if t := From(ctx); t != nil {
		return t.ID()
	}
	return ""
}

func TestRingWrap(t *testing.T) {
	r := NewRing(3)
	for i := 0; i < 5; i++ {
		r.Add(Sample{RequestID: NewRequestID(), Prompt: i})
	}
	got := r.Recent()
	if len(got) != 3 || got[0].Prompt != 2 || got[1].Prompt != 3 || got[2].Prompt != 4 {
		t.Fatalf("%+v", got)
	}
	if _, stored, dropped := r.Stats(); stored != 3 || dropped != 2 {
		t.Fatal(stored, dropped)
	}
	// A zero-capacity ring stores nothing and evicts nothing.
	off := NewRing(0)
	off.Add(Sample{})
	if off.Recent() != nil {
		t.Fatal(off.Recent())
	}
}

func TestRingConcurrent(t *testing.T) {
	r := NewRing(16)
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				r.Add(Sample{Prompt: i})
				_ = r.Recent()
				_, _, _ = r.Stats()
			}
		}()
	}
	wg.Wait()
	got := r.Recent()
	if len(got) != 16 {
		t.Fatalf("stored %d", len(got))
	}
	if _, stored, dropped := r.Stats(); stored != 16 || dropped != 800-16 {
		t.Fatal(stored, dropped)
	}
}

func TestRequestsView(t *testing.T) {
	SetRing(nil)
	if enabled, _, _, _, recent := Requests(); enabled || recent != nil {
		t.Fatal("ring enabled by default")
	}
	SetRing(NewRing(2))
	defer SetRing(nil)
	CurrentRing().Add(Sample{RequestID: "a"})
	CurrentRing().Add(Sample{RequestID: "b"})
	enabled, capacity, stored, dropped, recent := Requests()
	if !enabled || capacity != 2 || stored != 2 || dropped != 0 || len(recent) != 2 || recent[1].RequestID != "b" {
		t.Fatal(enabled, capacity, stored, dropped, recent)
	}
	// The recorder feeds the same process-wide ring.
	var rec Recorder
	rec.Record(t.Context(), Sample{RequestID: "c"})
	if _, _, _, dropped, recent = Requests(); dropped != 1 || len(recent) != 2 || recent[1].RequestID != "c" {
		t.Fatal(dropped, recent)
	}
	// Disabling stops collection but not the counters.
	EnableRing(0)
	rec.Record(t.Context(), Sample{RequestID: "d"})
	if rec.Snapshot().Requests != 2 {
		t.Fatal(rec.Snapshot())
	}
}
