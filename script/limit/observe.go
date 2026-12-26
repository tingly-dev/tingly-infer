package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// snapshot is one scrape of the worker's /metrics, /healthz and /debug/requests.
type snapshot struct {
	At                time.Time         `json:"at"`
	Goroutines        float64           `json:"goroutines"`
	RSSBytes          float64           `json:"rss_bytes"`
	OpenFDs           float64           `json:"open_fds"`
	HeapAllocBytes    float64           `json:"heap_alloc_bytes"`
	Parallel          float64           `json:"parallel"`
	WorkerCrashes     float64           `json:"worker_crashes,omitempty"`
	StaleUnloads      uint64            `json:"stale_unloads,omitempty"`
	WorkerRestarts    float64           `json:"worker_restarts,omitempty"`
	Active            float64           `json:"active"`
	QueueCapacity     float64           `json:"queue_capacity"`
	Queued            float64           `json:"queued"`
	Rejected          uint64            `json:"admission_rejected"`
	Displaced         uint64            `json:"admission_displaced"`
	TimedOut          uint64            `json:"admission_timed_out"`
	Outcomes          map[string]uint64 `json:"outcomes"`
	PromptTokens      uint64            `json:"prompt_tokens"`
	CompletionTokens  uint64            `json:"completion_tokens"`
	CachedTokens      uint64            `json:"cached_prompt_tokens"`
	KVOffloads        uint64            `json:"kv_offloads"`
	KVSpills          uint64            `json:"kv_offload_spills"`
	KVRestores        uint64            `json:"kv_offload_restores"`
	KVRestoreFailures uint64            `json:"kv_offload_restore_failures"`
	KVRejected        uint64            `json:"kv_offload_rejected"`
	KVEvictions       uint64            `json:"kv_offload_evictions"`
	KVEntries         float64           `json:"kv_offload_entries"`
	KVRAMBytes        float64           `json:"kv_offload_ram_bytes"`
	KVDiskBytes       float64           `json:"kv_offload_disk_bytes"`
	KVRAMBudget       float64           `json:"kv_offload_ram_budget_bytes"`
	KVDiskBudget      float64           `json:"kv_offload_disk_budget_bytes"`
	PendingWrites     float64           `json:"kv_offload_pending_writes"`
	Sessions          float64           `json:"sessions"`
	SessionLimit      float64           `json:"session_limit"`
	PrefixEntries     float64           `json:"prefix_cache_entries"`
	QueueWaitSum      float64           `json:"queue_wait_seconds_sum"`
	QueueWaitCount    uint64            `json:"queue_wait_seconds_count"`
	State             string            `json:"state,omitempty"`
	Replicas          int               `json:"replicas,omitempty"`
	RingEnabled       bool              `json:"ring_enabled"`
	RingCapacity      float64           `json:"ring_capacity"`
	RingStored        float64           `json:"ring_stored"`
	RingDropped       float64           `json:"ring_dropped"`
	HasProcessMetrics bool              `json:"has_process_metrics"`
}

func newSnapshot() snapshot {
	return snapshot{At: time.Now(), Outcomes: map[string]uint64{}}
}

// parseMetrics reads the strict Prometheus exposition and accumulates replica
// series for every managed model. A malformed exposition fails the scrape.
func parseMetrics(text string, smp *snapshot) error {
	samples, _, err := observe.ParseText(strings.NewReader(text))
	if err != nil {
		return fmt.Errorf("parse /metrics: %w", err)
	}
	if smp.Outcomes == nil {
		smp.Outcomes = map[string]uint64{}
	}
	for _, p := range samples {
		switch p.Name {
		case "tingly_infer_process_goroutines":
			smp.Goroutines = p.Value
			smp.HasProcessMetrics = true
			continue
		case "tingly_infer_process_rss_bytes":
			smp.RSSBytes = p.Value
			continue
		case "tingly_infer_process_open_fds":
			smp.OpenFDs = p.Value
			continue
		case "tingly_infer_process_heap_alloc_bytes":
			smp.HeapAllocBytes = p.Value
			continue
		}
		if !strings.HasPrefix(p.Name, "tingly_infer_") || p.Labels["model"] == "" {
			continue
		}
		switch p.Name {
		case "tingly_infer_worker_crashes_total":
			smp.WorkerCrashes += p.Value
		case "tingly_infer_worker_restarts_total":
			smp.WorkerRestarts += p.Value
		case "tingly_infer_admission_parallel":
			smp.Parallel += p.Value
		case "tingly_infer_admission_active":
			smp.Active += p.Value
		case "tingly_infer_admission_queue_capacity":
			smp.QueueCapacity += p.Value
		case "tingly_infer_admission_queued":
			smp.Queued += p.Value
		case "tingly_infer_admission_rejected_total":
			smp.Rejected += uint64(p.Value)
		case "tingly_infer_admission_displaced_total":
			smp.Displaced += uint64(p.Value)
		case "tingly_infer_admission_timed_out_total":
			smp.TimedOut += uint64(p.Value)
		case "tingly_infer_requests_total":
			smp.Outcomes[p.Labels["outcome"]] += uint64(p.Value)
		case "tingly_infer_prompt_tokens_total":
			smp.PromptTokens += uint64(p.Value)
		case "tingly_infer_completion_tokens_total":
			smp.CompletionTokens += uint64(p.Value)
		case "tingly_infer_cached_prompt_tokens_total":
			smp.CachedTokens += uint64(p.Value)
		case "tingly_infer_kv_offloads_total":
			smp.KVOffloads += uint64(p.Value)
		case "tingly_infer_kv_offload_disk_spills_total":
			smp.KVSpills += uint64(p.Value)
		case "tingly_infer_kv_offload_restores_total":
			smp.KVRestores += uint64(p.Value)
		case "tingly_infer_kv_offload_restore_failures_total":
			smp.KVRestoreFailures += uint64(p.Value)
		case "tingly_infer_kv_offload_rejected_total":
			smp.KVRejected += uint64(p.Value)
		case "tingly_infer_kv_offload_evictions_total":
			smp.KVEvictions += uint64(p.Value)
		case "tingly_infer_kv_offload_entries":
			smp.KVEntries += p.Value
		case "tingly_infer_kv_offload_ram_bytes":
			smp.KVRAMBytes += p.Value
		case "tingly_infer_kv_offload_disk_bytes":
			smp.KVDiskBytes += p.Value
		case "tingly_infer_kv_offload_ram_budget_bytes":
			smp.KVRAMBudget += p.Value
		case "tingly_infer_kv_offload_disk_budget_bytes":
			smp.KVDiskBudget += p.Value
		case "tingly_infer_kv_offload_pending_writes":
			smp.PendingWrites += p.Value
		case "tingly_infer_sessions":
			smp.Sessions += p.Value
		case "tingly_infer_session_limit":
			smp.SessionLimit += p.Value
		case "tingly_infer_prefix_cache_entries":
			smp.PrefixEntries += p.Value
		case "tingly_infer_request_queue_wait_seconds_sum":
			smp.QueueWaitSum += p.Value
		case "tingly_infer_request_queue_wait_seconds_count":
			smp.QueueWaitCount += uint64(p.Value)
		}
	}
	return nil
}

type healthBody struct {
	Status     string               `json:"status"`
	Generation int                  `json:"generation"`
	Models     map[string]healthAny `json:"models"`
}

type healthAny struct {
	State        string      `json:"state"`
	Leases       int         `json:"leases"`
	StaleUnloads uint64      `json:"stale_unloads"`
	Replicas     []healthAny `json:"replicas"`
}

// applyHealth takes the model lifecycle state from /healthz.
func applyHealth(smp *snapshot, h healthBody) {
	for _, m := range h.Models {
		smp.State = m.State
		smp.Replicas = 1 + len(m.Replicas)
		smp.StaleUnloads = m.StaleUnloads
		return
	}
}

type traceRec struct {
	RequestID      string  `json:"request_id"`
	At             string  `json:"at"`
	Outcome        string  `json:"outcome"`
	TotalMS        float64 `json:"total_ms"`
	QueueMS        float64 `json:"queue_ms"`
	PrefillMS      float64 `json:"prefill_ms"`
	PrefillRate    float64 `json:"prefill_tokens_per_second"`
	TTFTMS         float64 `json:"ttft_ms"`
	DecodeMS       float64 `json:"decode_ms"`
	DecodeRate     float64 `json:"decode_tokens_per_second"`
	PromptTokens   int     `json:"prompt_tokens"`
	OutputTokens   int     `json:"output_tokens"`
	CachedTokens   int     `json:"cached_tokens"`
	Finish         string  `json:"finish_reason"`
	Restored       bool    `json:"prefix_restored"`
	PromptBytes    int     `json:"prompt_bytes"`
	BackendSetupMS float64 `json:"backend_setup_ms"`
}

type ringBody struct {
	Enabled  bool       `json:"enabled"`
	Capacity int        `json:"capacity"`
	Stored   int        `json:"stored"`
	Dropped  int        `json:"dropped"`
	Requests []traceRec `json:"requests"`
}

func (w *worker) scrape() (snapshot, error) {
	return w.scrapeBefore(time.Now().Add(w.metadataTimeout()))
}

// scrapeBefore scrapes /metrics, /healthz and the optional request ring within
// one run deadline so a hung worker cannot block the sampler or a drain loop.
func (w *worker) scrapeBefore(deadline time.Time) (snapshot, error) {
	smp := newSnapshot()
	body, code, err := w.getBefore("/metrics", deadline)
	if err != nil {
		return smp, err
	}
	if code != http.StatusOK {
		return smp, fmt.Errorf("/metrics returned %d", code)
	}
	if err := parseMetrics(string(body), &smp); err != nil {
		return smp, err
	}
	hbody, hcode, err := w.getBefore("/healthz", deadline)
	if err != nil {
		return smp, err
	}
	if hcode != http.StatusOK {
		return smp, fmt.Errorf("/healthz returned %d", hcode)
	}
	var h healthBody
	if err := json.Unmarshal(hbody, &h); err != nil {
		return smp, fmt.Errorf("decode /healthz: %w", err)
	}
	applyHealth(&smp, h)
	// The ring is optional data, but a missing /debug/requests still leaves a
	// usable snapshot; record that it was absent instead of failing the sample.
	if ring, err := w.ringBefore(deadline); err == nil {
		smp.RingEnabled = ring.Enabled
		smp.RingCapacity = float64(ring.Capacity)
		smp.RingStored = float64(ring.Stored)
		smp.RingDropped = float64(ring.Dropped)
	}
	return smp, nil
}

func (w *worker) ring() (ringBody, error) {
	return w.ringBefore(time.Now().Add(w.metadataTimeout()))
}

func (w *worker) ringBefore(deadline time.Time) (ringBody, error) {
	body, code, err := w.getBefore("/debug/requests", deadline)
	if err != nil {
		return ringBody{}, err
	}
	if code != http.StatusOK {
		return ringBody{}, fmt.Errorf("/debug/requests returned %d", code)
	}
	var r ringBody
	if err := json.Unmarshal(body, &r); err != nil {
		return ringBody{}, fmt.Errorf("decode /debug/requests: %w", err)
	}
	return r, nil
}

// getBefore requests a metadata endpoint with a per-request timeout derived
// from the shorter of metadataTimeout and the caller's run deadline. Callers
// with a run deadline (startup wait, scenario drain) pass it here so a hung
// worker cannot outlive the deadline.
func (w *worker) getBefore(path string, deadline time.Time) ([]byte, int, error) {
	timeout := w.metadataTimeout()
	if !deadline.IsZero() {
		if remaining := time.Until(deadline); remaining < timeout {
			timeout = remaining
		}
	}
	if timeout <= 0 {
		return nil, 0, fmt.Errorf("GET %s: %w", path, context.DeadlineExceeded)
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.baseURL+path, nil)
	if err != nil {
		return nil, 0, err
	}
	resp, err := w.client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return nil, resp.StatusCode, err
	}
	return body, resp.StatusCode, nil
}

// sampler polls the worker while a scenario drives load so the report can
// show peak RSS, goroutine count, admission occupancy and offload footprint.
type sampler struct {
	w      *worker
	stop   chan struct{}
	done   chan struct{}
	mu     sync.Mutex
	peaks  samplerPeaks
	errs   int
	closed bool
}

type samplerPeaks struct {
	RSSBytes    float64
	HeapBytes   float64
	Goroutines  float64
	Active      float64
	Queued      float64
	Sessions    float64
	OffloadRAM  float64
	OffloadDisk float64
	RingStored  float64
	RingDropped float64
	Samples     int
}

func startSampler(w *worker) *sampler {
	s := &sampler{w: w, stop: make(chan struct{}), done: make(chan struct{})}
	go s.loop()
	return s
}

func (s *sampler) loop() {
	defer close(s.done)
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-s.stop:
			return
		case <-ticker.C:
			smp, err := s.w.scrape()
			s.mu.Lock()
			if err != nil {
				s.errs++
			} else {
				p := &s.peaks
				p.Samples++
				p.RSSBytes = max(p.RSSBytes, smp.RSSBytes)
				p.HeapBytes = max(p.HeapBytes, smp.HeapAllocBytes)
				p.Goroutines = max(p.Goroutines, smp.Goroutines)
				p.Active = max(p.Active, smp.Active)
				p.Queued = max(p.Queued, smp.Queued)
				p.Sessions = max(p.Sessions, smp.Sessions)
				p.OffloadRAM = max(p.OffloadRAM, smp.KVRAMBytes)
				p.OffloadDisk = max(p.OffloadDisk, smp.KVDiskBytes)
				p.RingStored = max(p.RingStored, smp.RingStored)
				p.RingDropped = max(p.RingDropped, smp.RingDropped)
			}
			s.mu.Unlock()
		}
	}
}

func (s *sampler) stopAndPeaks() (samplerPeaks, int) {
	if !s.closed {
		s.closed = true
		close(s.stop)
		<-s.done
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.peaks, s.errs
}

// traceFilters excludes calibration and warmup traces from workload stats.
func isHelperTrace(id string) bool {
	return id == "" || strings.HasPrefix(id, "limit-warmup-") || strings.HasPrefix(id, "limit-cal-")
}

type traceStats struct {
	TTFT    []float64
	Total   []float64
	Queue   []float64
	Decode  []float64
	Records []traceRec
}

func collectTraces(records []traceRec) traceStats {
	var ts traceStats
	for _, r := range records {
		if isHelperTrace(r.RequestID) {
			continue
		}
		ts.Records = append(ts.Records, r)
		if r.Outcome == "ok" || r.Outcome == "canceled" {
			if r.TTFTMS > 0 {
				ts.TTFT = append(ts.TTFT, r.TTFTMS)
			}
			if r.TotalMS > 0 {
				ts.Total = append(ts.Total, r.TotalMS)
			}
		}
		if r.QueueMS >= 0 {
			ts.Queue = append(ts.Queue, r.QueueMS)
		}
		if r.DecodeRate > 0 {
			ts.Decode = append(ts.Decode, r.DecodeRate)
		}
	}
	return ts
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	sorted := append([]float64(nil), v...)
	for i := 1; i < len(sorted); i++ {
		for j := i; j > 0 && sorted[j] < sorted[j-1]; j-- {
			sorted[j], sorted[j-1] = sorted[j-1], sorted[j]
		}
	}
	return sorted[len(sorted)/2]
}

// deltaUint returns cur-base, saturating at zero if a counter reset.
func deltaUint(cur, base uint64) uint64 {
	if cur < base {
		return 0
	}
	return cur - base
}

// fillCommonMetrics copies peaks and counter deltas into the report metrics.
func fillCommonMetrics(m *Metrics, base, final snapshot, peaks samplerPeaks) {
	m.PeakRSSMiB = round(mib(peaks.RSSBytes), 1)
	m.BaselineRSSMiB = round(mib(base.RSSBytes), 1)
	m.FinalRSSMiB = round(mib(final.RSSBytes), 1)
	m.PeakHeapMiB = round(mib(peaks.HeapBytes), 1)
	m.BaselineGoroutines = base.Goroutines
	m.PeakGoroutines = peaks.Goroutines
	m.FinalGoroutines = final.Goroutines
	m.BaselineFDs = base.OpenFDs
	m.FinalFDs = final.OpenFDs
	m.PeakActive = peaks.Active
	m.PeakQueued = peaks.Queued
	m.PeakSessions = peaks.Sessions
	m.AdmissionRejected = deltaUint(final.Rejected, base.Rejected)
	m.AdmissionTimedOut = deltaUint(final.TimedOut, base.TimedOut)
	m.PeakOffloadRAMMiB = round(mib(peaks.OffloadRAM), 2)
	m.PeakOffloadDiskMiB = round(mib(peaks.OffloadDisk), 2)
	m.KVOffloads = deltaUint(final.KVOffloads, base.KVOffloads)
	m.KVOffloadRestores = deltaUint(final.KVRestores, base.KVRestores)
	m.KVOffloadSpills = deltaUint(final.KVSpills, base.KVSpills)
	m.KVOffloadEvictions = deltaUint(final.KVEvictions, base.KVEvictions)
	m.KVOffloadRejected = deltaUint(final.KVRejected, base.KVRejected)
	outcomes := map[string]int64{}
	for _, key := range []string{"ok", "error", "busy", "canceled"} {
		outcomes[key] = int64(deltaUint(final.Outcomes[key], base.Outcomes[key]))
	}
	m.ServerOutcomes = outcomes
}
