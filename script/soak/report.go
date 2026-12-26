package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type check struct {
	Name   string `json:"name"`
	Status string `json:"status"` // PASS, FAIL, INFO, SKIP
	Detail string `json:"detail"`
	Hard   bool   `json:"hard"`
}

type summary struct {
	Started      time.Time   `json:"started"`
	Duration     string      `json:"duration"`
	Model        string      `json:"model"`
	SecondModel  string      `json:"second_model,omitempty"`
	EmbedModel   string      `json:"embed_model,omitempty"`
	Library      string      `json:"library,omitempty"`
	Replicas     int         `json:"replicas"`
	Clients      int         `json:"clients"`
	Requests     driverStats `json:"requests"`
	FailuresSeen []string    `json:"failure_samples,omitempty"`
	Baseline     sample      `json:"baseline"`
	PostReload   *sample     `json:"post_reload,omitempty"`
	Final        sample      `json:"final"`
	PeakRSS      float64     `json:"peak_rss_bytes"`
	RSSGrowth    float64     `json:"rss_growth_bytes"`
	PeakGorout   float64     `json:"peak_goroutines"`
	Reload       struct {
		Enabled bool   `json:"enabled"`
		Gen     int    `json:"generation"`
		Latency string `json:"latency,omitempty"`
		Error   string `json:"error,omitempty"`
	} `json:"reload"`
	ExitCode int     `json:"worker_exit_code"`
	Checks   []check `json:"checks"`
	Failures int     `json:"failures"`
}

// evaluate turns the baseline and final samples into explicit checks. Only
// checks marked Hard decide the exit code.
func (s *soak) evaluate() {
	add := func(name string, hard bool, pass bool, detail string) {
		status := "PASS"
		if !pass {
			status = "FAIL"
		}
		s.checks = append(s.checks, check{Name: name, Status: status, Hard: hard, Detail: detail})
	}
	info := func(name, detail string) {
		s.checks = append(s.checks, check{Name: name, Status: "INFO", Detail: detail})
	}
	skip := func(name, detail string) {
		s.checks = append(s.checks, check{Name: name, Status: "SKIP", Detail: detail})
	}

	d := s.traffic.snapshot()
	requests := d.Sent
	minOK := int64(s.o.clients * 5)
	if minOK < 10 {
		minOK = 10
	}
	add("traffic_volume", true, d.OK >= minOK,
		fmt.Sprintf("%d sent, %d ok, %d canceled, %d busy, %d stale, %d failed", d.Sent, d.OK, d.Canceled, d.Busy, d.Stale, d.Failed))

	if s.baseline.Goroutines <= 0 {
		add("goroutines", true, false, "process metrics missing from /metrics; rebuild the worker")
	} else {
		delta := s.final.Goroutines - s.baseline.Goroutines
		add("goroutines", true, delta <= float64(s.o.goroutineΔ),
			fmt.Sprintf("baseline %.0f, final %.0f, peak %.0f, delta %+.0f (allowed +%d)", s.baseline.Goroutines, s.final.Goroutines, s.peakGoroutines(), delta, s.o.goroutineΔ))
	}

	if s.baseline.OpenFDs <= 0 || s.final.OpenFDs <= 0 {
		skip("open_fds", "procfs fds unavailable on this platform")
	} else {
		delta := s.final.OpenFDs - s.baseline.OpenFDs
		add("open_fds", true, delta <= float64(s.o.fdΔ),
			fmt.Sprintf("baseline %.0f, final %.0f, delta %+.0f (allowed +%d)", s.baseline.OpenFDs, s.final.OpenFDs, delta, s.o.fdΔ))
	}

	growth := s.final.RSSBytes - s.baseline.RSSBytes
	peak := s.peakRSS() - s.baseline.RSSBytes
	drift, driftFrom := growth, "baseline"
	if s.hasReloaded {
		drift, driftFrom = s.final.RSSBytes-s.postReload.RSSBytes, "post-reload"
	}
	detail := fmt.Sprintf("%s drift %+.1f MiB, whole-run growth %+.1f MiB (model loads included), peak growth %+.1f MiB",
		driftFrom, mib(drift), mib(growth), mib(peak))
	if s.o.maxRSSMiB > 0 {
		add("rss", true, mib(drift) <= s.o.maxRSSMiB, detail+fmt.Sprintf(" (limit %.0f MiB)", s.o.maxRSSMiB))
	} else {
		info("rss", detail+" (allocator noise is not failed)")
	}
	heapDetail := fmt.Sprintf("baseline %.1f MiB, final %.1f MiB, peak %.1f MiB", mib(s.baseline.HeapAllocBytes), mib(s.final.HeapAllocBytes), mib(s.peakHeap()))
	if s.hasReloaded {
		heapDetail += fmt.Sprintf(", post-reload drift %+.1f MiB", mib(s.final.HeapAllocBytes-s.postReload.HeapAllocBytes))
	}
	info("go_heap", heapDetail+" (Go heap follows model loads more closely than RSS; it is the cleaner leak signal)")

	if s.o.sessions == 0 {
		skip("sessions_drained", "sessions disabled")
	} else {
		n := s.final.totalSessions()
		add("sessions_drained", true, n == 0, fmt.Sprintf("final sessions %.0f after %.0fs idle", n, s.o.settle.Seconds()))
	}

	if !s.final.prefixPresent() {
		skip("prefix_cache", "HTTP requests carry no prefix Scope; sessions exercise KV reuse instead")
	} else {
		worst := 0.0
		for _, smp := range s.samples {
			for _, m := range smp.Models {
				if m.PrefixSlots > 0 && m.PrefixEntries > m.PrefixSlots {
					worst = m.PrefixEntries
				}
			}
		}
		add("prefix_cache", true, worst == 0, fmt.Sprintf("final entries %.0f, never above slots", s.final.totalPrefixEntries()))
	}

	if s.final.offloadExercised() || s.samplesPeakOffload() > 0 {
		info("kv_offload", fmt.Sprintf("peak offload RAM+disk %.1f MiB, final entries %.0f",
			mib(s.samplesPeakOffload()), s.final.totalOffloadEntries()))
	} else {
		info("kv_offload", "no eviction reached the offload tier; lower -sessions or -kv-offload-mib to force it")
	}
	if s.o.offloadMiB > 0 {
		// Every model instance owns a tier capped at the same per-model budget.
		instances := s.o.replicas
		if s.o.secondModel != "" {
			instances++
		}
		if s.o.embedModel != "" {
			instances++
		}
		ramBound := float64(s.o.offloadMiB) * (1 << 20) * float64(instances)
		diskBound := float64(s.o.offloadDisk) * (1 << 20) * float64(instances)
		ram, disk := s.peakOffload()
		add("kv_offload_bounded", true, ram <= ramBound && disk <= diskBound,
			fmt.Sprintf("peak RAM %.1f MiB (bound %.1f), disk %.1f MiB (bound %.1f) over %d instances",
				mib(ram), mib(ramBound), mib(disk), mib(diskBound), instances))
	}

	if !s.final.ledgerPresent() {
		skip("device_ledger", "no device ledger (CPU backend or no device budget)")
	} else {
		add("device_ledger", true, s.final.ledgerReserved() == 0,
			fmt.Sprintf("reserved %.0f MiB after drain", s.final.ledgerReserved()))
	}

	ring := s.checkRing()
	add("request_ring", true, ring == "", func() string {
		if ring != "" {
			return ring
		}
		return fmt.Sprintf("capacity %.0f, final stored %.0f", s.final.Ring.Capacity, s.final.Ring.Stored)
	}())

	if s.o.noReload {
		skip("config_reload", "disabled with -no-reload")
	} else {
		detail := fmt.Sprintf("generation %d in %s", s.reloadGen, s.reloadLatency.Round(time.Millisecond))
		if s.reloadErr != nil {
			add("config_reload", true, false, s.reloadErr.Error())
		} else {
			ok := s.reloadGen > s.initialGeneration
			if s.o.secondModel != "" && s.final.Models[secondID].State == "" {
				ok = false
				detail += ", second model missing from the final sample"
			}
			add("config_reload", true, ok, detail)
		}
	}

	denom := max(int64(1), requests)
	rate := float64(d.Failed) / float64(denom)
	add("error_rate", true, rate <= s.o.maxErrRate,
		fmt.Sprintf("%d failed of %d sent (%.2f%%, limit %.2f%%); busy %d, canceled %d", d.Failed, requests, rate*100, s.o.maxErrRate*100, d.Busy, d.Canceled))
	worst, worstAt := 0.0, 0.0
	prev := driverStats{}
	for _, smp := range s.samples {
		sent, failed := smp.Driver.Sent-prev.Sent, smp.Driver.Failed-prev.Failed
		prev = smp.Driver
		if sent >= 10 && float64(failed)/float64(sent) > worst {
			worst, worstAt = float64(failed)/float64(sent), smp.Elapsed
		}
	}
	add("error_spike", true, worst <= s.o.maxErrRate*2,
		fmt.Sprintf("worst interval %.2f%% at %.0fs (limit %.2f%%)", worst*100, worstAt, s.o.maxErrRate*200))
	// A stale session continuation is a 409: the endpoint recorder counts it
	// as an error, while the driver counts it as Stale. A reload that replaces
	// an endpoint, or the session TTL, can produce them without a leak, so
	// allow up to the number of stale responses the client actually saw.
	serverErrors := s.serverTotal("error")
	add("server_errors", true, serverErrors <= float64(d.Stale),
		fmt.Sprintf("%.0f server-side error outcomes, %d expected stale 409s", serverErrors, d.Stale))

	if s.scrapeErrors > 0 {
		add("scrapes", true, false, fmt.Sprintf("%d scrape failure(s)", s.scrapeErrors))
	} else {
		add("scrapes", true, true, fmt.Sprintf("%d samples", len(s.samples)))
	}

	add("worker_exit", true, s.exitCode == 0, fmt.Sprintf("exit code %d after SIGTERM", s.exitCode))
	if files := s.offloadFiles(); files != nil {
		add("offload_files", true, *files == 0, fmt.Sprintf("%d file(s) left under the private offload directory", *files))
	}
}

// serverTotal accumulates an outcome counter across samples, restarting the
// count when a model replacement resets the per-instance recorder.
func (s *soak) serverTotal(outcome string) float64 {
	prev, total := 0.0, 0.0
	for _, smp := range s.samples {
		v := smp.Server[outcome]
		if v >= prev {
			total += v - prev
		} else {
			total += v
		}
		prev = v
	}
	return total
}

func (s *soak) checkRing() string {
	if len(s.samples) == 0 {
		return "no samples"
	}
	capacity := s.samples[0].Ring.Capacity
	var dropped float64
	for i, smp := range s.samples {
		r := smp.Ring
		if !r.Enabled {
			return "not enabled; pass -request-ring"
		}
		if r.Capacity != capacity {
			return fmt.Sprintf("capacity changed from %.0f to %.0f at sample %d", capacity, r.Capacity, i)
		}
		if r.Stored > r.Capacity {
			return fmt.Sprintf("stored %.0f exceeds capacity %.0f at sample %d", r.Stored, r.Capacity, i)
		}
		if r.Dropped < dropped {
			return fmt.Sprintf("dropped counter went backwards at sample %d", i)
		}
		dropped = r.Dropped
	}
	return ""
}

func (s *soak) peakRSS() float64 {
	peak := s.baseline.RSSBytes
	for _, smp := range s.samples {
		if smp.RSSBytes > peak {
			peak = smp.RSSBytes
		}
	}
	return peak
}

func (s *soak) peakHeap() float64 {
	peak := s.baseline.HeapAllocBytes
	for _, smp := range s.samples {
		if smp.HeapAllocBytes > peak {
			peak = smp.HeapAllocBytes
		}
	}
	return peak
}

func (s *soak) peakGoroutines() float64 {
	peak := s.baseline.Goroutines
	for _, smp := range s.samples {
		if smp.Goroutines > peak {
			peak = smp.Goroutines
		}
	}
	return peak
}

// peakOffload reports the largest aggregate RAM and disk offload seen.
func (s *soak) peakOffload() (ram, disk float64) {
	for _, smp := range s.samples {
		var r, d float64
		for _, m := range smp.Models {
			r += m.OffloadRAMBytes
			d += m.OffloadDiskBytes
		}
		if r > ram {
			ram = r
		}
		if d > disk {
			disk = d
		}
	}
	return ram, disk
}

func (s *soak) samplesPeakOffload() float64 {
	var peak float64
	for _, smp := range s.samples {
		if v := smp.maxOffloadBytes(); v > peak {
			peak = v
		}
	}
	return peak
}

// offloadFiles counts leftover files in the tier's parent directory. The
// worker removes its private subdirectory on a clean close, so a nonzero count
// is a real disk leak. A missing directory means offload was disabled.
func (s *soak) offloadFiles() *int {
	if s.dir == "" {
		return nil
	}
	root := filepath.Join(s.dir, "offload")
	if _, err := os.Stat(root); err != nil {
		return nil
	}
	n := 0
	_ = filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err == nil && path != root && !d.IsDir() {
			n++
		}
		return nil
	})
	return &n
}

func (s *soak) printSummary() int {
	d := s.traffic.snapshot()
	failures := 0
	rows := [][4]string{}
	for _, c := range s.checks {
		if c.Status == "FAIL" && c.Hard {
			failures++
		}
		rows = append(rows, [4]string{c.Name, c.Status, c.Detail, boolMark(c.Hard)})
	}
	var b strings.Builder
	fmt.Fprintf(&b, "SOAK SUMMARY  model=%s replicas=%d clients=%d duration=%s out=%s\n", s.o.model, s.o.replicas, s.o.clients, s.o.duration, s.dir)
	fmt.Fprintf(&b, "requests: %d sent, %d ok, %d canceled, %d busy, %d stale, %d failed; server errors %.0f\n",
		d.Sent, d.OK, d.Canceled, d.Busy, d.Stale, d.Failed, s.serverTotal("error"))
	fmt.Fprintf(&b, "reload: generation %d in %s (err=%v)\n", s.reloadGen, s.reloadLatency.Round(time.Millisecond), s.reloadErr)
	for _, note := range s.traffic.failureNotes() {
		fmt.Fprintf(&b, "failure: %s\n", note)
	}
	fmt.Fprintf(&b, "%-18s %-6s %-7s %s\n", "CHECK", "STATUS", "HARD", "DETAIL")
	for _, r := range rows {
		fmt.Fprintf(&b, "%-18s %-6s %-7s %s\n", r[0], r[1], r[3], r[2])
	}
	if failures > 0 {
		fmt.Fprintf(&b, "VERDICT: FAIL (%d hard check(s))\n", failures)
	} else {
		b.WriteString("VERDICT: PASS\n")
	}
	fmt.Print(b.String())

	out := summary{Started: s.started, Duration: s.o.duration.String(), Model: s.o.model, SecondModel: s.o.secondModel,
		EmbedModel: s.o.embedModel, Library: s.o.lib, Replicas: s.o.replicas, Clients: s.o.clients,
		Requests: d, FailuresSeen: s.traffic.failureNotes(), Baseline: s.baseline, Final: s.final, PeakRSS: s.peakRSS(), PeakGorout: s.peakGoroutines(),
		RSSGrowth: s.final.RSSBytes - s.baseline.RSSBytes, ExitCode: s.exitCode, Checks: s.checks, Failures: failures}
	if s.hasReloaded {
		out.PostReload = &s.postReload
	}
	out.Reload.Enabled = !s.o.noReload
	out.Reload.Gen = s.reloadGen
	out.Reload.Latency = s.reloadLatency.Round(time.Millisecond).String()
	if s.reloadErr != nil {
		out.Reload.Error = s.reloadErr.Error()
	}
	os.WriteFile(filepath.Join(s.dir, "summary.txt"), []byte(b.String()), 0o644)
	if data, err := json.MarshalIndent(out, "", "  "); err == nil {
		os.WriteFile(filepath.Join(s.dir, "summary.json"), append(data, '\n'), 0o644)
	}
	return failures
}

func boolMark(hard bool) string {
	if hard {
		return "yes"
	}
	return "no"
}
