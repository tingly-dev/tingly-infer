package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// newTestServer starts an httptest server whose handler also returns when the
// test finishes, so a handler blocked waiting for a cancelled request never
// stalls Server.Close.
func newTestServer(t *testing.T, handler func(http.ResponseWriter, *http.Request, <-chan struct{})) *httptest.Server {
	t.Helper()
	stop := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		handler(w, r, stop)
	}))
	t.Cleanup(func() {
		close(stop)
		srv.Close()
	})
	return srv
}

func TestStreamDistinguishesDeadlineFromClientCancel(t *testing.T) {
	t.Run("deadline mid-stream is an error, not a cancel", func(t *testing.T) {
		srv := newTestServer(t, func(w http.ResponseWriter, r *http.Request, stop <-chan struct{}) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n")
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			select {
			case <-r.Context().Done():
			case <-stop:
			}
		})
		w := &worker{baseURL: srv.URL, client: srv.Client()}
		ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
		defer cancel()
		res := w.streamChat(ctx, "hi", 8, "deadline-stream", false)
		if res.Canceled {
			t.Fatalf("deadline was reported as client cancel: %+v", res)
		}
		if !errors.Is(res.Err, context.DeadlineExceeded) {
			t.Fatalf("err = %v, want context.DeadlineExceeded", res.Err)
		}
		if res.Done {
			t.Fatalf("stream should not be done: %+v", res)
		}
	})

	t.Run("deadline before response headers is an error", func(t *testing.T) {
		srv := newTestServer(t, func(w http.ResponseWriter, r *http.Request, stop <-chan struct{}) {
			select {
			case <-r.Context().Done():
			case <-stop:
			}
		})
		w := &worker{baseURL: srv.URL, client: srv.Client()}
		ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
		defer cancel()
		res := w.streamChat(ctx, "hi", 8, "deadline-headers", false)
		if res.Canceled {
			t.Fatalf("deadline before headers was reported as cancel: %+v", res)
		}
		if !errors.Is(res.Err, context.DeadlineExceeded) {
			t.Fatalf("err = %v, want context.DeadlineExceeded", res.Err)
		}
	})

	t.Run("client cancellation on first delta stays a cancel", func(t *testing.T) {
		srv := newTestServer(t, func(w http.ResponseWriter, r *http.Request, stop <-chan struct{}) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher, _ := w.(http.Flusher)
			for {
				if _, err := fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n"); err != nil {
					return
				}
				if flusher != nil {
					flusher.Flush()
				}
				select {
				case <-r.Context().Done():
					return
				case <-stop:
					return
				case <-time.After(10 * time.Millisecond):
				}
			}
		})
		w := &worker{baseURL: srv.URL, client: srv.Client()}
		res := w.streamChat(context.Background(), "hi", 8, "client-cancel", true)
		if !res.Canceled {
			t.Fatalf("client cancel was not reported as canceled: %+v", res)
		}
		if !errors.Is(res.Err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", res.Err)
		}
	})
}

func hungMetadataServer(t *testing.T) *httptest.Server {
	t.Helper()
	return newTestServer(t, func(w http.ResponseWriter, r *http.Request, stop <-chan struct{}) {
		select {
		case <-r.Context().Done():
		case <-stop:
		}
	})
}

func TestMetadataRequestsCannotHang(t *testing.T) {
	t.Run("getBefore honors the run deadline", func(t *testing.T) {
		srv := hungMetadataServer(t)
		w := &worker{baseURL: srv.URL, client: srv.Client(), metaTimeout: 5 * time.Second}
		start := time.Now()
		_, _, err := w.getBefore("/healthz", time.Now().Add(80*time.Millisecond))
		elapsed := time.Since(start)
		if err == nil {
			t.Fatal("expected metadata request timeout")
		}
		if elapsed > 2*time.Second {
			t.Fatalf("getBefore blocked for %s, want ~80ms", elapsed)
		}
	})

	t.Run("scrape bounded by metadata timeout", func(t *testing.T) {
		srv := hungMetadataServer(t)
		w := &worker{baseURL: srv.URL, client: srv.Client(), metaTimeout: 80 * time.Millisecond}
		start := time.Now()
		if _, err := w.scrape(); err == nil {
			t.Fatal("expected scrape timeout error")
		}
		if elapsed := time.Since(start); elapsed > 2*time.Second {
			t.Fatalf("scrape blocked for %s", elapsed)
		}
	})

	t.Run("scrapeBefore honors the run deadline", func(t *testing.T) {
		srv := hungMetadataServer(t)
		w := &worker{baseURL: srv.URL, client: srv.Client(), metaTimeout: 5 * time.Second}
		start := time.Now()
		if _, err := w.scrapeBefore(time.Now().Add(80 * time.Millisecond)); err == nil {
			t.Fatal("expected scrape timeout error")
		}
		if elapsed := time.Since(start); elapsed > 2*time.Second {
			t.Fatalf("scrapeBefore blocked for %s, want ~80ms", elapsed)
		}
	})

	t.Run("waitReady fails at its deadline instead of hanging", func(t *testing.T) {
		srv := hungMetadataServer(t)
		w := &worker{baseURL: srv.URL, client: srv.Client(), readyTimeout: 250 * time.Millisecond, metaTimeout: 60 * time.Millisecond}
		start := time.Now()
		err := w.waitReady()
		elapsed := time.Since(start)
		if err == nil || !strings.Contains(err.Error(), "not ready") {
			t.Fatalf("waitReady err = %v, want not ready", err)
		}
		if elapsed > 2*time.Second {
			t.Fatalf("waitReady blocked for %s", elapsed)
		}
	})

	t.Run("sampler stops while a scrape is hanging", func(t *testing.T) {
		srv := hungMetadataServer(t)
		w := &worker{baseURL: srv.URL, client: srv.Client(), metaTimeout: 60 * time.Millisecond}
		s := startSampler(w)
		time.Sleep(350 * time.Millisecond)
		type result struct {
			peaks samplerPeaks
			errs  int
		}
		done := make(chan result, 1)
		go func() {
			peaks, errs := s.stopAndPeaks()
			done <- result{peaks: peaks, errs: errs}
		}()
		select {
		case res := <-done:
			if res.errs == 0 {
				t.Fatalf("expected sampler scrape errors for a hung worker: %+v", res)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("sampler did not stop within 2s; scrape hung")
		}
	})
}

func TestMemoryOffloadEvidenceRequiresSpillWitness(t *testing.T) {
	cfg := WorkerConfig{OffloadMiB: 8, OffloadDiskMiB: 16, OffloadHostLimitMiB: 16}
	ok, detail := memoryOffloadEvidence(Metrics{KVOffloads: 3, KVOffloadRestores: 1}, cfg)
	if ok {
		t.Fatalf("memory scenario passed without a spill: %s", detail)
	}
	if !strings.Contains(detail, "no disk spill witness") {
		t.Fatalf("failure reason should name the missing spill witness: %q", detail)
	}
	ok, detail = memoryOffloadEvidence(Metrics{KVOffloads: 3, KVOffloadRestores: 1, KVOffloadSpills: 1}, cfg)
	if !ok {
		t.Fatalf("spill witness should pass: %s", detail)
	}
	ok, detail = memoryOffloadEvidence(Metrics{KVOffloadSpills: 1}, cfg)
	if ok || !strings.Contains(detail, "offload") {
		t.Fatalf("missing offload/restore should fail: ok=%v detail=%q", ok, detail)
	}
}

func TestMemoryOffloadEvidenceAllowsHostOnlyOffload(t *testing.T) {
	cfg := WorkerConfig{OffloadMiB: 8, OffloadDiskMiB: 0, OffloadHostLimitMiB: 16}
	ok, detail := memoryOffloadEvidence(Metrics{KVOffloads: 3, KVOffloadRestores: 1}, cfg)
	if !ok {
		t.Fatalf("host-only offload should pass without a disk spill: %s", detail)
	}
	ok, detail = memoryOffloadEvidence(Metrics{}, cfg)
	if ok || !strings.Contains(detail, "offload") {
		t.Fatalf("missing offload/restore should still fail for host-only config: ok=%v detail=%q", ok, detail)
	}
}

func TestWorkerExitCheckSkippedWithoutGracefulStop(t *testing.T) {
	var rep ScenarioReport
	addWorkerExitCheck(&rep, -1, false)
	if len(rep.Checks) != 1 {
		t.Fatalf("checks = %+v", rep.Checks)
	}
	c := rep.Checks[0]
	if c.Name != "worker_exit" || c.Status != "info" || !strings.Contains(c.Detail, "skipped") {
		t.Fatalf("non-graceful platform check = %+v, want skipped info", c)
	}
	rep.finish()
	if rep.Status != "PASS" || len(rep.Failures) != 0 {
		t.Fatalf("skipped clean-exit check must not fail the scenario: %+v", rep)
	}

	rep = ScenarioReport{}
	addWorkerExitCheck(&rep, 0, true)
	if rep.Checks[0].Status != "pass" {
		t.Fatalf("clean exit = %+v", rep.Checks[0])
	}
	rep = ScenarioReport{}
	addWorkerExitCheck(&rep, 2, true)
	if rep.Checks[0].Status != "fail" {
		t.Fatalf("non-zero exit = %+v", rep.Checks[0])
	}
}
