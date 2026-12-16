package observe

import (
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

func TestBoundaries(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, tr := Start(t.Context())
		if From(ctx) != tr {
			t.Fatal("missing trace")
		}
		tr.Queue()
		time.Sleep(2 * time.Millisecond)
		tr.Admit()
		time.Sleep(time.Millisecond)
		tr.Begin(12)
		time.Sleep(3 * time.Millisecond)
		tr.StartPrefill(2)
		time.Sleep(4 * time.Millisecond)
		tr.FirstLogits()
		time.Sleep(time.Millisecond)
		tr.Token()
		if s := tr.Finish("ok", 10, 2); s.DecodeRate != 0 || s.Visible != 0 {
			t.Fatal(s)
		}
		time.Sleep(5 * time.Millisecond)
		tr.Text()
		time.Sleep(5 * time.Millisecond)
		tr.Token()
		time.Sleep(time.Millisecond)
		s := tr.Finish("ok", 10, 2)
		if s.Total != 22 || s.TTFT != 11 || s.Prepare != 1 || s.ToFirst != 8 || s.Queue != 2 || s.Setup != 3 || s.Prefill != 4 || s.PrefillRate != 500 || s.Visible != 16 || s.Decode != 10 || s.DecodeRate != 100 || s.Output != 2 {
			t.Fatal(s)
		}
	})
}

func TestRendererRecorded(t *testing.T) {
	ctx, tr := Start(t.Context())
	tr.Renderer("llama")
	if s := tr.Finish("ok", 0, 0); s.Renderer != "llama" {
		t.Fatal(s)
	}
	// An isolated worker reports the renderer it actually used; the host
	// adopts it with the other worker timings.
	worker := &Trace{id: "w"}
	worker.Renderer("jinja")
	_, hostTrace := Start(ctx)
	hostTrace.Remote(worker.Finish("ok", 0, 0), time.Now())
	if s := hostTrace.Finish("ok", 0, 0); s.Renderer != "jinja" {
		t.Fatal(s)
	}
}

func TestConcurrentTotals(t *testing.T) {
	var r Recorder
	var wg sync.WaitGroup
	for range 100 {
		wg.Go(func() { r.Record(t.Context(), Sample{Outcome: "ok", Prompt: 12, Cached: 10, Written: 2, Output: 3}) })
	}
	wg.Wait()
	var observed Sample
	ctx := WithObserver(t.Context(), func(s Sample) { observed = s; _ = r.Snapshot() })
	r.Record(ctx, Sample{Outcome: "busy", Output: 2})
	r.Record(t.Context(), Sample{Outcome: "canceled"})
	m := r.Snapshot()
	if observed.Outcome != "busy" || m.Requests != 102 || m.Failed != 2 || m.Busy != 1 || m.Canceled != 1 || m.Prompt != 1200 || m.Cached != 1000 || m.Written != 200 || m.Output != 300 {
		t.Fatal(m, observed)
	}
}
