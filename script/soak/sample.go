package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// sample is one periodic observation of the worker and the driver.
type sample struct {
	TS             time.Time              `json:"ts"`
	Elapsed        float64                `json:"elapsed_s"`
	Goroutines     float64                `json:"goroutines"`
	RSSBytes       float64                `json:"rss_bytes"`
	OpenFDs        float64                `json:"open_fds"`
	HeapAllocBytes float64                `json:"heap_alloc_bytes"`
	Models         map[string]modelSample `json:"models"`
	Ring           ringSample             `json:"ring"`
	Driver         driverStats            `json:"driver"`
	Server         map[string]float64     `json:"server_outcomes"`
}

type modelSample struct {
	State            string  `json:"state,omitempty"`
	Sessions         float64 `json:"sessions"`
	PrefixEntries    float64 `json:"prefix_cache_entries"`
	PrefixSlots      float64 `json:"prefix_cache_slots"`
	PrefixPresent    bool    `json:"-"`
	OffloadEntries   float64 `json:"kv_offload_entries"`
	OffloadRAMBytes  float64 `json:"kv_offload_ram_bytes"`
	OffloadDiskBytes float64 `json:"kv_offload_disk_bytes"`
	Offloads         float64 `json:"kv_offloads"`
	Active           float64 `json:"admission_active"`
	Queued           float64 `json:"admission_queued"`
	LedgerReserved   float64 `json:"ledger_reserved_mib"`
	LedgerLimit      float64 `json:"ledger_limit_mib"`
	LedgerFree       float64 `json:"ledger_free_mib"`
}

type ringSample struct {
	Enabled  bool    `json:"enabled"`
	Capacity float64 `json:"capacity"`
	Stored   float64 `json:"stored"`
	Dropped  float64 `json:"dropped"`
}

type driverStats struct {
	Sent      int64 `json:"sent"`
	OK        int64 `json:"ok"`
	Canceled  int64 `json:"canceled"`
	Busy      int64 `json:"busy"`
	Stale     int64 `json:"stale"`
	Failed    int64 `json:"failed"`
	Inflight  int64 `json:"inflight"`
	Batches   int64 `json:"batches"`
	BatchItem int64 `json:"batch_items"`
	Embeds    int64 `json:"embeddings"`
}

func (s sample) totalActive() float64 {
	var n float64
	for _, m := range s.Models {
		n += m.Active
	}
	return n
}

func (s sample) totalSessions() float64 {
	var n float64
	for _, m := range s.Models {
		n += m.Sessions
	}
	return n
}

func (s sample) ledgerPresent() bool {
	for _, m := range s.Models {
		if m.LedgerLimit > 0 || m.LedgerReserved > 0 {
			return true
		}
	}
	return false
}

func (s sample) ledgerReserved() float64 {
	var n float64
	for _, m := range s.Models {
		n += m.LedgerReserved
	}
	return n
}

func (s sample) totalPrefixEntries() float64 {
	var n float64
	for _, m := range s.Models {
		n += m.PrefixEntries
	}
	return n
}

func (s sample) totalOffloadEntries() float64 {
	var n float64
	for _, m := range s.Models {
		n += m.OffloadEntries
	}
	return n
}

func (s sample) maxOffloadBytes() float64 {
	var n float64
	for _, m := range s.Models {
		n += m.OffloadRAMBytes + m.OffloadDiskBytes
	}
	return n
}

func (s sample) prefixPresent() bool {
	for _, m := range s.Models {
		if m.PrefixPresent {
			return true
		}
	}
	return false
}

func (s sample) offloadExercised() bool {
	for _, m := range s.Models {
		if m.Offloads > 0 || m.OffloadEntries > 0 {
			return true
		}
	}
	return false
}

func (s *soak) get(path string) ([]byte, int, error) {
	resp, err := s.client.Get(s.baseURL + path)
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

func (s *soak) health() (healthBody, error) {
	body, code, err := s.get("/healthz")
	if err != nil {
		return healthBody{}, err
	}
	if code != http.StatusOK {
		return healthBody{}, fmt.Errorf("healthz returned %d", code)
	}
	var h healthBody
	if err := json.Unmarshal(body, &h); err != nil {
		return healthBody{}, err
	}
	return h, nil
}

type healthBody struct {
	Status     string                 `json:"status"`
	Generation int                    `json:"generation"`
	Models     map[string]healthModel `json:"models"`
}

type healthModel struct {
	State    string        `json:"state"`
	Leases   int           `json:"leases"`
	Runtime  *healthRT     `json:"runtime"`
	Replicas []healthModel `json:"replicas"`
}

type healthRT struct {
	Sessions int `json:"sessions"`
	VRAM     *struct {
		LimitMiB    uint64            `json:"limit_mib"`
		ReservedMiB uint64            `json:"reserved_mib"`
		Devices     map[string]uint64 `json:"reserved_by_device_mib"`
	} `json:"vram"`
}

func (s *soak) scrape(elapsed time.Duration) (sample, error) {
	smp := sample{TS: time.Now(), Elapsed: elapsed.Seconds(), Models: map[string]modelSample{}, Server: map[string]float64{}}
	body, code, err := s.get("/metrics")
	if err != nil {
		return smp, err
	}
	if code != http.StatusOK {
		return smp, fmt.Errorf("metrics returned %d", code)
	}
	if err := parseMetrics(string(body), &smp); err != nil {
		return smp, err
	}
	h, err := s.health()
	if err != nil {
		return smp, err
	}
	applyHealth(&smp, h)
	ring, err := s.requestRing()
	if err != nil {
		return smp, err
	}
	smp.Ring = ring
	if s.traffic != nil {
		smp.Driver = s.traffic.snapshot()
	}
	return smp, nil
}

func (s *soak) requestRing() (ringSample, error) {
	body, code, err := s.get("/debug/requests")
	if err != nil {
		return ringSample{}, err
	}
	if code != http.StatusOK {
		return ringSample{}, fmt.Errorf("debug/requests returned %d", code)
	}
	var out struct {
		Enabled  bool `json:"enabled"`
		Capacity int  `json:"capacity"`
		Stored   int  `json:"stored"`
		Dropped  int  `json:"dropped"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return ringSample{}, err
	}
	return ringSample{Enabled: out.Enabled, Capacity: float64(out.Capacity), Stored: float64(out.Stored), Dropped: float64(out.Dropped)}, nil
}

// parseMetrics aggregates replica series per model and extracts the
// process-wide gauges. It uses the same strict parser as the runtime tests, so
// a malformed exposition fails the scrape instead of being half-read.
func parseMetrics(text string, smp *sample) error {
	if smp.Models == nil {
		smp.Models = map[string]modelSample{}
	}
	if smp.Server == nil {
		smp.Server = map[string]float64{}
	}
	samples, _, err := observe.ParseText(strings.NewReader(text))
	if err != nil {
		return fmt.Errorf("parse metrics: %w", err)
	}
	type modelAcc struct {
		modelSample
		states map[string]float64
	}
	models := map[string]*modelAcc{}
	model := func(id string) *modelAcc {
		if models[id] == nil {
			models[id] = &modelAcc{states: map[string]float64{}}
		}
		return models[id]
	}
	for _, p := range samples {
		switch {
		case p.Name == "tingly_infer_process_goroutines":
			smp.Goroutines = p.Value
		case p.Name == "tingly_infer_process_rss_bytes":
			smp.RSSBytes = p.Value
		case p.Name == "tingly_infer_process_open_fds":
			smp.OpenFDs = p.Value
		case p.Name == "tingly_infer_process_heap_alloc_bytes":
			smp.HeapAllocBytes = p.Value
		case strings.HasPrefix(p.Name, "tingly_infer_"):
			id := p.Labels["model"]
			if id == "" {
				continue
			}
			m := model(id)
			switch p.Name {
			case "tingly_infer_sessions":
				m.Sessions += p.Value
			case "tingly_infer_prefix_cache_entries":
				m.PrefixEntries += p.Value
				m.PrefixPresent = true
			case "tingly_infer_prefix_cache_slots":
				m.PrefixSlots += p.Value
			case "tingly_infer_kv_offload_entries":
				m.OffloadEntries += p.Value
			case "tingly_infer_kv_offload_ram_bytes":
				m.OffloadRAMBytes += p.Value
			case "tingly_infer_kv_offload_disk_bytes":
				m.OffloadDiskBytes += p.Value
			case "tingly_infer_kv_offloads_total":
				m.Offloads += p.Value
			case "tingly_infer_admission_active":
				m.Active += p.Value
			case "tingly_infer_admission_queued":
				m.Queued += p.Value
			case "tingly_infer_requests_total":
				smp.Server[p.Labels["outcome"]] += p.Value
			case "tingly_infer_model_state":
				m.states[p.Labels["state"]] += p.Value
			}
		}
	}
	for id, acc := range models {
		// A model reports one state gauge set to 1. Pick it deterministically.
		states := make([]string, 0, len(acc.states))
		for state, v := range acc.states {
			if v > 0 {
				states = append(states, state)
			}
		}
		sort.Strings(states)
		if len(states) > 0 {
			acc.State = states[0]
		}
		smp.Models[id] = acc.modelSample
	}
	return nil
}

// applyHealth adds the fields metrics cannot see: the ledger reserved and
// limit per device account, aggregated over replicas.
func applyHealth(smp *sample, h healthBody) {
	for id, hm := range h.Models {
		m := smp.Models[id]
		if hm.State != "" {
			m.State = hm.State
		}
		var limit, reserved float64
		add := func(rt *healthRT) {
			if rt == nil || rt.VRAM == nil {
				return
			}
			reserved += float64(rt.VRAM.ReservedMiB)
			if l := float64(rt.VRAM.LimitMiB); l > limit {
				limit = l
			}
		}
		add(hm.Runtime)
		for i := range hm.Replicas {
			add(hm.Replicas[i].Runtime)
		}
		m.LedgerReserved, m.LedgerLimit = reserved, limit
		if limit > reserved {
			m.LedgerFree = limit - reserved
		}
		smp.Models[id] = m
	}
}
