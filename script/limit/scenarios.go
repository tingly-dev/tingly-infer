package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tingly-dev/tingly-infer/vdevice"
	"go.yaml.in/yaml/v3"
)

type scenarioDef struct {
	Name        string
	Description string
	Knobs       string
	// Simulated scenarios inject vdevice faults and run only with --vdevice.
	Simulated bool
}

// scenarioDefs is the ordered registry; the default run executes all of them.
var scenarioDefs = []scenarioDef{
	{"context", "prompt near the 8192-token window with the full remaining output budget, plus an overflow rejection check", "context, prompt target, max_tokens", false},
	{"concurrency", "parallel=4 queue=8 with 16 concurrent streaming clients; verifies admission, 429/Retry-After, tail latency and leaks", "parallel, queue, queueTimeout, clients", false},
	{"long", "streamed 512-token generation plus a mid-stream client cancellation and recovery check", "context, max_tokens, timeout", false},
	{"batch", "32-item /v1/batches with ordering, max-items and 1 MiB max-body boundary checks", "batch items, batch bytes, parallel, queue", false},
	{"memory", "tight KV offload host/disk budgets forcing eviction, spill and restore without OOM", "sessions, kvOffloadMiB, kvOffloadDiskMiB, kvOffloadHostLimitMiB", false},
	{"mixed", "all scenarios simultaneously (near-context, streaming, sessions/offload, batch, bursts, cancellations) for a bounded duration", "context, parallel, queue, sessions, budgets, duration", false},
	{"oom-recovery", "vdevice only: an injected decode-time device OOM fails exactly one request; the instance keeps serving", "faults", true},
	{"worker-crash", "vdevice only: the isolated worker process exits mid-request; the supervisor restarts it and requests recover", "isolation, faults", true},
	{"slow-device", "vdevice only: the device is throttled to a quarter of its speed mid-run; decode rate drops accordingly without errors", "faults", true},
	{"device-lost", "vdevice only: every accelerator disappears mid-request; the Manager unloads the stale placement and serves from what is left", "faults", true},
}

var scenarioIndex = func() map[string]scenarioDef {
	m := map[string]scenarioDef{}
	for _, d := range scenarioDefs {
		m[d.Name] = d
	}
	return m
}()

// defaultScenarioNames lists the default run: every scenario, the
// simulated fault scenarios only on simulated hardware.
func defaultScenarioNames(simulated bool) []string {
	var out []string
	for _, d := range scenarioDefs {
		if !d.Simulated || simulated {
			out = append(out, d.Name)
		}
	}
	return out
}

// parseScenarioList resolves --only (comma and/or space separated) and
// preserves the caller's order. Empty selects the default safe set.
func parseScenarioList(spec string, simulated bool) ([]string, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return defaultScenarioNames(simulated), nil
	}
	parts := strings.FieldsFunc(spec, func(r rune) bool {
		return r == ',' || r == ' ' || r == '\t' || r == '\n'
	})
	var out []string
	seen := map[string]bool{}
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		def, ok := scenarioIndex[p]
		if !ok {
			return nil, fmt.Errorf("unknown scenario %q; available: %s", p, strings.Join(defaultScenarioNames(true), ", "))
		}
		if def.Simulated && !simulated {
			return nil, fmt.Errorf("scenario %q injects simulated faults and needs --vdevice", p)
		}
		if seen[p] {
			continue
		}
		seen[p] = true
		out = append(out, p)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no scenarios selected; available: %s", strings.Join(defaultScenarioNames(simulated), ", "))
	}
	return out, nil
}

// scenarioPlan is one fully resolved scenario configuration.
type scenarioPlan struct {
	Name           string
	Worker         WorkerConfig
	Config         scenarioConfig
	PromptTarget   int
	MaxTokens      int
	Clients        int
	BatchItems     int
	Duration       time.Duration
	RequestTimeout time.Duration
	Notes          []string
	// Faults are added to the --vdevice scenario for this run (simulated
	// scenarios only); Requests is their sequential request count.
	Faults   []vdevice.Fault
	Requests int
}

func normalizeWorker(c WorkerConfig) WorkerConfig {
	c.QueueTimeoutMS = c.QueueTimeout.Milliseconds()
	c.ServerTimeoutMS = c.ServerTimeout.Milliseconds()
	if c.Sessions > 0 && c.SessionTTL > 0 {
		c.SessionTTLMS = c.SessionTTL.Milliseconds()
	}
	return c
}

func makePlan(name string, o *options, c WorkerConfig, mut func(*scenarioPlan)) scenarioPlan {
	c = normalizeWorker(c)
	p := scenarioPlan{Name: name, Worker: c}
	if mut != nil {
		mut(&p)
	}
	p.Config = scenarioConfig{
		WorkerConfig:       c,
		TokenPositions:     (c.Parallel + c.Sessions) * c.Context,
		PromptTargetTokens: p.PromptTarget,
		MaxTokens:          p.MaxTokens,
		Clients:            p.Clients,
		BatchItems:         p.BatchItems,
		DurationMS:         p.Duration.Milliseconds(),
	}
	return p
}

func plansFor(o *options, names []string) ([]scenarioPlan, error) {
	var plans []scenarioPlan
	for _, name := range names {
		var p scenarioPlan
		switch name {
		case "context":
			c := WorkerConfig{Context: 8192, Parallel: 1, Queue: 0, QueueTimeout: 10 * time.Second, RequestRing: 32, ServerTimeout: 5 * time.Minute}
			p = makePlan(name, o, c, func(p *scenarioPlan) { p.PromptTarget = o.contextPrompt })
			if p.PromptTarget < minContext || p.PromptTarget > p.Worker.Context-32 {
				return nil, fmt.Errorf("scenario context: prompt target %d must be in %d..%d (knobs: --context-prompt, context)", p.PromptTarget, minContext, p.Worker.Context-32)
			}
			p.Notes = append(p.Notes, "prompt is calibrated to the target token count with the real tokenizer; max_tokens is omitted so FitContext uses the whole remaining window")
		case "concurrency":
			c := WorkerConfig{Context: 2048, Parallel: 4, Queue: 8, QueueTimeout: 30 * time.Second, RequestRing: 256, ServerTimeout: 3 * time.Minute}
			p = makePlan(name, o, c, func(p *scenarioPlan) { p.Clients = o.concurrencyClients; p.MaxTokens = 48 })
			if p.Clients < 1 || p.Clients > 64 {
				return nil, fmt.Errorf("scenario concurrency: clients %d must be 1..64 (knob: --concurrency-clients)", p.Clients)
			}
			p.Notes = append(p.Notes, "parallel=4 is the llama.cpp CPU maximum here; context 2048 keeps 4*2048 within the 8192 token-position budget")
		case "long":
			c := WorkerConfig{Context: 2048, Parallel: 1, Queue: 1, QueueTimeout: 10 * time.Second, RequestRing: 32, ServerTimeout: 5 * time.Minute}
			p = makePlan(name, o, c, func(p *scenarioPlan) { p.MaxTokens = o.longTokens })
			if p.MaxTokens < 64 || p.MaxTokens > 2048 {
				return nil, fmt.Errorf("scenario long: long tokens %d must be 64..2048 (knob: --long-tokens)", p.MaxTokens)
			}
			p.Notes = append(p.Notes, "one full streamed generation plus one stream cancelled as soon as the first content delta arrives")
		case "batch":
			c := WorkerConfig{Context: 2048, Parallel: 4, Queue: 8, QueueTimeout: 30 * time.Second, RequestRing: 256, ServerTimeout: 3 * time.Minute}
			p = makePlan(name, o, c, func(p *scenarioPlan) { p.BatchItems = o.batchItems })
			if p.BatchItems < 1 || p.BatchItems > maxBatchItems {
				return nil, fmt.Errorf("scenario batch: batch items %d must be 1..%d (knob: --batch-items)", p.BatchItems, maxBatchItems)
			}
			p.Notes = append(p.Notes, "boundary probes verify 1025 items and a body over 1 MiB are rejected with HTTP 400")
		case "memory":
			c := WorkerConfig{Context: 256, Parallel: 2, Queue: 2, Sessions: 2, SessionTTL: 20 * time.Second,
				QueueTimeout: 10 * time.Second, RequestRing: 64, ServerTimeout: 2 * time.Minute,
				// llama.cpp's KV payload is tokens in use x bytes per token:
				// 3 MiB holds about two sessions, so evictions spill to disk
				// as intended (measured on Qwen2.5 0.5B: 8 MiB never spilled).
				OffloadMiB: 3, OffloadDiskMiB: 16, OffloadHostLimitMiB: 16}
			if o.vdevice != "" {
				// The simulated payload is sized the same way but smaller;
				// 2 MiB holds about one session.
				c.OffloadMiB = 2
			}
			p = makePlan(name, o, c, nil)
			p.Notes = append(p.Notes, "small host/disk offload budgets force evicted session KV onto the tier and spill it to disk; reuse restores it")
		case "mixed":
			c := WorkerConfig{Context: 1024, Parallel: 4, Queue: 8, Sessions: 2, SessionTTL: 20 * time.Second,
				QueueTimeout: 15 * time.Second, RequestRing: 1024, ServerTimeout: 3 * time.Minute,
				OffloadMiB: 16, OffloadDiskMiB: 32, OffloadHostLimitMiB: 16}
			p = makePlan(name, o, c, func(p *scenarioPlan) {
				p.Duration = o.duration
				p.MaxTokens = 64
				p.Clients = 12
				p.BatchItems = 8
			})
			if p.Duration < 5*time.Second || p.Duration > 30*time.Minute {
				return nil, fmt.Errorf("scenario mixed: duration %s must be 5s..30m (knob: --duration)", p.Duration)
			}
			p.Notes = append(p.Notes, "mixed uses context 1024 so parallel 4 + sessions 2 fits the 8192-position budget (6*1024=6144); near-context prompts target ~85% of it")
		case "oom-recovery", "worker-crash", "slow-device", "device-lost":
			devs, err := faultDevices(o.vdevice)
			if err != nil {
				return nil, fmt.Errorf("scenario %s: %w", name, err)
			}
			c := WorkerConfig{Context: 1024, Parallel: 1, Queue: 4, QueueTimeout: 30 * time.Second, RequestRing: 64, ServerTimeout: 2 * time.Minute}
			p = makePlan(name, o, c, func(p *scenarioPlan) { p.MaxTokens, p.Requests = 16, 8 })
			// Steps (one prefill plus one per token) count from the worker's
			// start: the warmup takes 2, each request MaxTokens+1.
			perRequest := p.MaxTokens + 1
			switch name {
			case "oom-recovery":
				for _, dev := range devs {
					p.Faults = append(p.Faults, vdevice.Fault{Kind: vdevice.FaultOOM, Device: dev, Phase: vdevice.PhaseDecode, AfterSteps: 2 + 2*perRequest + 5})
				}
				p.Notes = append(p.Notes, "a decode-phase OOM on "+strings.Join(devs, ", ")+" (whichever holds the model) is armed during the third request and fails the next step")
			case "worker-crash":
				p.Worker.Isolated = true
				p.Faults = []vdevice.Fault{{Kind: vdevice.FaultWorkerCrash, AfterSteps: 2 + 2*perRequest + 5}}
				p.Notes = append(p.Notes, "the isolated worker exits (status 3) in the third request; its first restart runs without the fault")
			case "slow-device":
				p.MaxTokens = 64
				perRequest = p.MaxTokens + 1
				for _, dev := range devs {
					p.Faults = append(p.Faults, vdevice.Fault{Kind: vdevice.FaultThrottle, Device: dev, Factor: 0.25, AfterSteps: 2 + 4*perRequest})
				}
				p.Notes = append(p.Notes, strings.Join(devs, ", ")+" run at 25% speed after the fourth request")
			case "device-lost":
				if strings.HasSuffix(devs[0], "/"+vdevice.CPUName) {
					p.Notes = append(p.Notes, "skipped: the scenario has no accelerator to lose")
					break
				}
				for _, dev := range devs {
					p.Faults = append(p.Faults, vdevice.Fault{Kind: vdevice.FaultDeviceLost, Device: dev, AfterSteps: 2 + 2*perRequest + 5})
				}
				p.Notes = append(p.Notes, strings.Join(devs, ", ")+" are lost during the third request; later requests run on the CPU")
			}
			p.Config.MaxTokens = p.MaxTokens
		default:
			return nil, fmt.Errorf("unknown scenario %q", name)
		}
		switch name {
		case "context":
			p.RequestTimeout = 4 * time.Minute
		case "concurrency":
			p.RequestTimeout = 60 * time.Second
		case "long":
			p.RequestTimeout = 3 * time.Minute
		case "batch":
			p.RequestTimeout = 2 * time.Minute
		case "memory":
			p.RequestTimeout = time.Minute
		case "mixed":
			p.RequestTimeout = 90 * time.Second
		default:
			p.RequestTimeout = time.Minute
		}
		if err := p.Worker.validate(); err != nil {
			return nil, fmt.Errorf("scenario %s: %w", name, err)
		}
		plans = append(plans, p)
	}
	return plans, nil
}

// ---- shared scenario helpers ----

func addCheck(rep *ScenarioReport, name string, ok bool, detail, knob, hint string) {
	status := "pass"
	if !ok {
		status = "fail"
	}
	rep.Checks = append(rep.Checks, Check{Name: name, Status: status, Detail: detail, Knob: knob, Hint: hint})
}

func addInfo(rep *ScenarioReport, name, detail string) {
	rep.Checks = append(rep.Checks, Check{Name: name, Status: "info", Detail: detail})
}

type scenarioRun struct {
	r          *runner
	plan       scenarioPlan
	w          *worker
	rep        ScenarioReport
	base       snapshot
	sampler    *sampler
	excludeIDs map[string]bool
}

func (r *runner) openScenario(plan scenarioPlan) (*scenarioRun, error) {
	port, err := choosePort(r.o.port)
	if err != nil {
		return nil, err
	}
	w, err := startWorker(r.o, r.bin, r.outDir, plan.Name, r.model, port, plan.Worker)
	if err != nil {
		return nil, err
	}
	base, err := w.scrape()
	if err != nil {
		w.stop()
		return nil, fmt.Errorf("baseline scrape: %w", err)
	}
	sr := &scenarioRun{
		r: r, plan: plan, w: w, base: base, excludeIDs: map[string]bool{},
		rep: ScenarioReport{Name: plan.Name, Config: plan.Config},
	}
	// The warmup request completed before the baseline snapshot; any trace
	// already in the ring belongs to setup, not the workload.
	if ring, err := w.ring(); err == nil {
		for _, rec := range ring.Requests {
			if rec.RequestID != "" {
				sr.excludeIDs[rec.RequestID] = true
			}
		}
	}
	sr.rep.Notes = append(sr.rep.Notes, plan.Notes...)
	sr.sampler = startSampler(w)
	return sr, nil
}

// shutdown waits for admission to drain, stops sampling, captures final
// metrics, stops the worker with SIGTERM and adds the shared leak/lifecycle
// checks (idle, goroutines, fds, RSS guard, clean exit, offload files).
func (sr *scenarioRun) shutdown(settle time.Duration, allowG, allowFD int) snapshot {
	w := sr.w
	// Wait for in-flight work and queued waiters to drain.
	drainDeadline := time.Now().Add(sr.plan.Worker.QueueTimeout + 20*time.Second)
	if drainDeadline.After(time.Now().Add(90 * time.Second)) {
		drainDeadline = time.Now().Add(90 * time.Second)
	}
	drained := false
	for time.Now().Before(drainDeadline) {
		if w.exited() {
			break
		}
		smp, err := w.scrapeBefore(drainDeadline)
		if err == nil && smp.Active == 0 && smp.Queued == 0 {
			drained = true
			break
		}
		time.Sleep(200 * time.Millisecond)
	}
	peaks, scrapeErrs := sr.sampler.stopAndPeaks()
	// Close driver-side idle keep-alive connections so the worker's accepted
	// connections and serving goroutines can return to baseline before the
	// leak checks.
	w.client.CloseIdleConnections()
	time.Sleep(settle)
	aliveBeforeStop := !w.exited()
	final, scrapeErr := w.scrape()
	if scrapeErr != nil {
		final = sr.base
	}
	fillCommonMetrics(&sr.rep.Metrics, sr.base, final, peaks)

	// Stop the worker and check the clean shutdown contract.
	code := w.exitCode()
	if aliveBeforeStop {
		code = w.stop()
	}
	offloadLeft := -1
	if sr.plan.Worker.OffloadMiB > 0 {
		if files := countFiles(w.offload); files != nil {
			offloadLeft = *files
		}
	}

	addCheck(&sr.rep, "worker_alive", aliveBeforeStop,
		fmt.Sprintf("worker alive after the workload (exit code %d)", code), "context, parallel, sessions, host memory",
		"the worker died during the scenario; check worker.log for OOM or a backend crash and lower context/parallel")
	addWorkerExitCheck(&sr.rep, code, gracefulStopSupported)
	addCheck(&sr.rep, "idle_after", drained,
		fmt.Sprintf("final active=%.0f queued=%.0f (expected 0/0)", final.Active, final.Queued), "parallel, queue, queueTimeout",
		"admission slots did not return to zero: check for a stuck request, cancelled stream or queue wait timeout")
	addCheck(&sr.rep, "scrapes", scrapeErrs == 0 && scrapeErr == nil,
		fmt.Sprintf("sampler errors %d, final scrape error %v", scrapeErrs, scrapeErr), "worker health",
		"the worker stopped answering /metrics; check worker.log for a hang or crash")

	if sr.base.HasProcessMetrics {
		gDelta := final.Goroutines - sr.base.Goroutines
		addCheck(&sr.rep, "goroutines", gDelta <= float64(allowG),
			fmt.Sprintf("baseline %.0f final %.0f delta %+.0f (allowed +%d), peak %.0f", sr.base.Goroutines, final.Goroutines, gDelta, allowG, peaks.Goroutines),
			"client lifecycle", "goroutines did not return to baseline; check for a leaked connection, stream or batch item")
		if sr.base.OpenFDs > 0 && final.OpenFDs > 0 {
			fDelta := final.OpenFDs - sr.base.OpenFDs
			addCheck(&sr.rep, "open_fds", fDelta <= float64(allowFD),
				fmt.Sprintf("baseline %.0f final %.0f delta %+.0f (allowed +%d)", sr.base.OpenFDs, final.OpenFDs, fDelta, allowFD),
				"client lifecycle", "file descriptors grew; close idle HTTP connections or check the worker's offload files")
		} else {
			addInfo(&sr.rep, "open_fds", "procfs fd count unavailable; skipped")
		}
		if sr.r.host.RAMAvailableBytes > 0 {
			limit := uint64(float64(sr.r.host.RAMAvailableBytes) * 0.9)
			addCheck(&sr.rep, "rss_guard", uint64(peaks.RSSBytes) <= limit,
				fmt.Sprintf("peak RSS %.1f MiB (host MemAvailable %.1f MiB)", mib(peaks.RSSBytes), mib(float64(sr.r.host.RAMAvailableBytes))),
				"context, parallel, sessions", "peak RSS approached the host's available memory; lower context or parallel, or free memory")
		} else {
			addInfo(&sr.rep, "rss_guard", fmt.Sprintf("peak RSS %.1f MiB; host MemAvailable unavailable so the OOM guard is reported only", mib(peaks.RSSBytes)))
		}
	} else {
		addInfo(&sr.rep, "goroutines", "process metrics missing from /metrics; skipped")
	}
	if sr.plan.Worker.OffloadMiB > 0 {
		left := offloadLeft
		if left < 0 {
			left = 0
		}
		addCheck(&sr.rep, "offload_files", left == 0,
			fmt.Sprintf("%d file(s) left under the private offload directory after exit", left), "kvOffloadDir, kvOffloadDiskMiB",
			"the worker leaked disk KV files; check shutdown cleanup")
	}
	return final
}

// addWorkerExitCheck records the clean-shutdown assertion only on platforms
// whose signalStop asks the worker to shut down gracefully. Where only Kill is
// available the process cannot exit cleanly, so report the check as skipped
// with the reason instead of failing the scenario.
func addWorkerExitCheck(rep *ScenarioReport, code int, graceful bool) {
	if !graceful {
		addInfo(rep, "worker_exit", fmt.Sprintf(
			"skipped on %s: graceful SIGTERM shutdown is unavailable (signalStop falls back to Kill), exit code %d",
			runtime.GOOS, code))
		return
	}
	addCheck(rep, "worker_exit", code == 0,
		fmt.Sprintf("SIGTERM exit code %d", code), "drain timeout",
		"the worker did not exit cleanly; inspect worker.log and increase server timeout/drain budget")
}

// childContext bounds one HTTP request under parent (nil means background) so
// a hung worker fails the scenario instead of blocking the tool forever.
func (sr *scenarioRun) childContext(parent context.Context) (context.Context, context.CancelFunc) {
	t := sr.plan.RequestTimeout
	if t <= 0 {
		t = 2 * time.Minute
	}
	if parent == nil {
		parent = context.Background()
	}
	return context.WithTimeout(parent, t)
}

func (sr *scenarioRun) exclude(id string) {
	if id != "" {
		sr.excludeIDs[id] = true
	}
}

// workloadTraces filters out setup/calibration traces by server-returned id.
func (sr *scenarioRun) workloadTraces(records []traceRec) []traceRec {
	out := make([]traceRec, 0, len(records))
	for _, r := range records {
		if sr.excludeIDs[r.RequestID] || isHelperTrace(r.RequestID) {
			continue
		}
		out = append(out, r)
	}
	return out
}

func (sr *scenarioRun) applyTraces(records []traceRec) traceStats {
	ts := collectTraces(sr.workloadTraces(records))
	m := &sr.rep.Metrics
	m.TTFTP50Ms, m.TTFTP95Ms, _ = stats(ts.TTFT)
	m.TotalP50Ms, m.TotalP95Ms, _ = stats(ts.Total)
	m.QueueWaitP50Ms, m.QueueWaitP95Ms, m.QueueWaitMaxMs = stats(ts.Queue)
	if len(ts.Decode) > 0 {
		m.DecodeTokensPerS = round(median(ts.Decode), 1)
	}
	return ts
}

func (sr *scenarioRun) fetchRing() []traceRec {
	ring, err := sr.w.ring()
	if err != nil {
		sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("request ring unavailable: %v", err))
		return nil
	}
	return ring.Requests
}

// ---- context scenario ----

func runContext(sr *scenarioRun) {
	w := sr.w
	m := &sr.rep.Metrics
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	calibrate := func(words int, id string) (int, error) {
		res, err := w.chatNonStream(ctx, densePrompt(words), 1, id, "")
		sr.exclude(res.RequestID)
		if err != nil {
			return 0, err
		}
		if res.Status != 200 {
			return 0, fmt.Errorf("calibration probe %s returned %d: %s", id, res.Status, res.ErrorMessage)
		}
		return res.PromptTokens, nil
	}
	const probeA, probeB = 32, 160
	a, errA := calibrate(probeA, "limit-cal-a")
	b, errB := calibrate(probeB, "limit-cal-b")
	var prompt string
	var words int
	var fitErr error
	if errA != nil {
		fitErr = errA
	} else if errB != nil {
		fitErr = errB
	} else {
		words, _, _, fitErr = fitPromptWords(sr.plan.PromptTarget, a, b, probeA, probeB)
	}
	if fitErr == nil {
		prompt = densePrompt(words)
		if len(prompt) > maxTextBytes-1024 {
			fitErr = fmt.Errorf("calibrated prompt is %d bytes, over the %d-byte HTTP text limit safety margin", len(prompt), maxTextBytes)
		}
	}
	if fitErr != nil {
		sr.shutdown(500*time.Millisecond, 8, 8)
		addCheck(&sr.rep, "prompt_calibration", false, fitErr.Error(), "context", "lower --context-prompt so the prompt fits both 8192 tokens and 32 KiB of text")
		return
	}

	start := time.Now()
	res, err := w.chatNonStream(ctx, prompt, 0, "limit-context-main", "")
	elapsed := time.Since(start)
	m.Requests = 1
	if err == nil {
		if res.Status == 200 {
			m.OK = 1
		} else {
			m.Errors = 1
		}
		m.PromptTokens = int64(res.PromptTokens)
		m.CompletionTokens = int64(res.CompletionTokens)
	} else {
		m.Errors = 1
	}

	// Overflow probe: the same near-context prompt with an explicit
	// max_tokens one token over the remaining window must be rejected cleanly
	// with 400 context_length_exceeded rather than starting a doomed prefill.
	overTokens := 512
	if pt := int(m.PromptTokens); pt > 0 && pt < sr.plan.Worker.Context {
		overTokens = sr.plan.Worker.Context - pt + 1
	}
	ovCtx, ovCancel := context.WithTimeout(ctx, 30*time.Second)
	ov, ovErr := w.chatNonStream(ovCtx, prompt, overTokens, "limit-context-overflow", "")
	ovCancel()
	sr.exclude(ov.RequestID)

	time.Sleep(150 * time.Millisecond)
	records := sr.fetchRing()
	for _, rec := range records {
		if rec.RequestID != "" && rec.RequestID == res.RequestID {
			m.PrefillMs = round(rec.PrefillMS, 1)
			m.PrefillTokensPerS = round(rec.PrefillRate, 1)
			if m.PrefillMs == 0 && rec.TTFTMS > 0 {
				// Without a separate prefill stage in the record, TTFT is
				// prompt prefill plus first-token sampling for this request.
				m.PrefillMs = round(rec.TTFTMS, 1)
				if pt := int(m.PromptTokens); pt > 0 {
					m.PrefillTokensPerS = round(float64(pt)/(rec.TTFTMS/1000), 1)
				}
			}
			m.TTFTP50Ms, m.TTFTP95Ms = round(rec.TTFTMS, 1), round(rec.TTFTMS, 1)
			m.TotalP50Ms, m.TotalP95Ms = round(rec.TotalMS, 1), round(rec.TotalMS, 1)
			m.QueueWaitP50Ms, m.QueueWaitP95Ms, m.QueueWaitMaxMs = round(rec.QueueMS, 3), round(rec.QueueMS, 3), round(rec.QueueMS, 3)
			m.DecodeTokensPerS = round(rec.DecodeRate, 1)
			m.PromptTokens = int64(rec.PromptTokens)
			break
		}
	}
	sr.shutdown(500*time.Millisecond, 8, 8)

	promptTokens := int(m.PromptTokens)
	nearTarget := promptTokens >= sr.plan.PromptTarget-150 && promptTokens <= sr.plan.Worker.Context-32
	addCheck(&sr.rep, "prompt_near_context", nearTarget,
		fmt.Sprintf("calibrated prompt is %d tokens (%d bytes, target %d, context %d); %d words, %.1f ms", promptTokens, len(prompt), sr.plan.PromptTarget, sr.plan.Worker.Context, words, ms(elapsed)),
		"context, --context-prompt",
		"the prompt token count missed the target window; check tokenizer calibration or lower the target for a smaller model")
	okRequest := err == nil && res.Status == 200
	addCheck(&sr.rep, "context_request", okRequest,
		fmt.Sprintf("status %d finish_reason=%q prompt_tokens=%d completion_tokens=%d wall=%.1f ms", res.Status, res.FinishReason, res.PromptTokens, res.CompletionTokens, ms(elapsed)),
		"context, defaultMaxTokens, timeout",
		"the near-context request failed; inspect worker.log and check context/defaultMaxTokens/timeout")
	cleanFinish := okRequest && (res.FinishReason == "length" || res.FinishReason == "stop") && res.CompletionTokens > 0 && res.PromptTokens+res.CompletionTokens <= sr.plan.Worker.Context
	addCheck(&sr.rep, "finish_reason", cleanFinish,
		fmt.Sprintf("finish_reason=%q completion_tokens=%d prompt+completion=%d <= context %d", res.FinishReason, res.CompletionTokens, res.PromptTokens+res.CompletionTokens, sr.plan.Worker.Context),
		"context, max_tokens",
		"expected a clean stop or length finish within the window; a 400/500 or truncation indicates a context budget bug")
	overflowOK := ovErr == nil && ov.Status == 400 && ov.ErrorCode == "context_length_exceeded"
	addCheck(&sr.rep, "overflow_rejected", overflowOK,
		fmt.Sprintf("prompt+%d status %d code=%q message=%q", overTokens, ov.Status, ov.ErrorCode, truncate(ov.ErrorMessage, 160)),
		"context, max_tokens, contextOverflow",
		"a request whose prompt+max_tokens exceeds the window must return 400 context_length_exceeded (or set contextOverflow: truncate)")
	if m.PrefillMs > 0 {
		addInfo(&sr.rep, "prefill", fmt.Sprintf("%.1f ms for %d prompt tokens (%.1f tok/s), peak RSS %.1f MiB", m.PrefillMs, promptTokens, m.PrefillTokensPerS, m.PeakRSSMiB))
	}
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

// ---- concurrency scenario ----

func runConcurrency(sr *scenarioRun) {
	w := sr.w
	m := &sr.rep.Metrics
	n := sr.plan.Clients
	parallel := sr.plan.Worker.Parallel
	queue := sr.plan.Worker.Queue

	results := make([]streamResult, n)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start
			rctx, rcancel := sr.childContext(nil)
			defer rcancel()
			results[i] = w.streamChat(rctx, longPrompt, sr.plan.MaxTokens, fmt.Sprintf("limit-concurrency-%02d", i), false)
		}(i)
	}
	wallStart := time.Now()
	close(start)
	wg.Wait()
	wall := time.Since(wallStart)

	time.Sleep(250 * time.Millisecond)
	records := sr.fetchRing()

	missingRetry := 0
	var errNotes []string
	for i, r := range results {
		m.Requests++
		switch {
		case r.Canceled:
			m.Canceled++
		case r.Err != nil:
			m.Errors++
			if len(errNotes) < 4 {
				errNotes = append(errNotes, fmt.Sprintf("client %d: %v", i, r.Err))
			}
		case r.Status == 429:
			m.Busy429++
			if r.RetryAfter == "" {
				missingRetry++
			}
		case r.Status == 200 && r.Done && r.FinishReason != "":
			m.OK++
			m.PromptTokens += int64(r.PromptTokens)
			m.CompletionTokens += int64(r.CompletionTokens)
		default:
			m.Errors++
			if len(errNotes) < 4 {
				errNotes = append(errNotes, fmt.Sprintf("client %d: status %d done=%v finish=%q msg=%q", i, r.Status, r.Done, r.FinishReason, truncate(r.ErrorMessage, 120)))
			}
		}
	}
	sr.applyTraces(records)
	sr.shutdown(1500*time.Millisecond, 16, 16)

	capacity := parallel + queue
	expectedReject := n - capacity
	if expectedReject < 0 {
		expectedReject = 0
	}
	minOK := min(n, parallel+queue)
	addCheck(&sr.rep, "admitted", m.OK >= int64(minOK),
		fmt.Sprintf("%d of %d clients succeeded (parallel=%d queue=%d, wall=%.1f ms)", m.OK, n, parallel, queue, ms(wall)),
		"parallel, queue, clients",
		"not enough clients were admitted; raise parallel (max 4) or queue (max 128), or lower clients/max_tokens")
	addCheck(&sr.rep, "client_errors", m.Errors == 0 && m.Canceled == 0,
		fmt.Sprintf("errors=%d canceled=%d%s", m.Errors, m.Canceled, noteSuffix(errNotes)),
		"parallel, queue, queueTimeout",
		"a streaming client failed for a reason other than an expected 429; check worker.log for backend or timeout errors")
	if expectedReject > 0 {
		addCheck(&sr.rep, "overflow_429", m.Busy429 >= 1,
			fmt.Sprintf("%d clients > parallel+queue=%d: %d clients received 429", n, capacity, m.Busy429),
			"parallel, queue, clients",
			"queue-full arrivals must get 429; none were observed, check admission rejection wiring")
		addCheck(&sr.rep, "retry_after", missingRetry == 0,
			fmt.Sprintf("%d of %d 429 responses carried Retry-After", m.Busy429-int64(missingRetry), m.Busy429),
			"queue, Retry-After",
			"every 429 must include Retry-After so clients can back off")
		got := int64(m.AdmissionRejected) + int64(m.AdmissionTimedOut)
		addCheck(&sr.rep, "admission_counter", got == m.Busy429,
			fmt.Sprintf("server admission rejected+timed_out=%d, client 429=%d (rejected=%d timed_out=%d)", got, m.Busy429, m.AdmissionRejected, m.AdmissionTimedOut),
			"queue, queueTimeout",
			"the server's admission counters must match observed 429s; a mismatch means a rejected request took a slot or a timeout was misclassified")
		addCheck(&sr.rep, "no_queue_timeouts", m.AdmissionTimedOut == 0,
			fmt.Sprintf("admission timed_out=%d (queueTimeout=%s)", m.AdmissionTimedOut, sr.plan.Worker.QueueTimeout),
			"queueTimeout, parallel, queue",
			"queued requests waited longer than queueTimeout; raise queueTimeout or parallel, or lower max_tokens")
	} else {
		addInfo(&sr.rep, "overflow_429", fmt.Sprintf("clients=%d <= parallel+queue=%d; no 429 expected", n, capacity))
	}
	activeOK := m.PeakActive <= float64(parallel)+0.5 && m.PeakQueued <= float64(queue)+0.5
	queueObserved := n <= parallel || m.PeakQueued >= 1
	addCheck(&sr.rep, "admission_bounds", activeOK && queueObserved,
		fmt.Sprintf("peak active=%.0f (max %d), peak queued=%.0f (max %d)", m.PeakActive, parallel, m.PeakQueued, queue),
		"parallel, queue",
		"active/queued exceeded the configured bounds or no queueing was observed; check admission accounting")
	queueWaitOK := m.QueueWaitMaxMs > 0 || n <= parallel
	addCheck(&sr.rep, "queue_wait_recorded", queueWaitOK,
		fmt.Sprintf("queue wait p50=%.1f ms p95=%.1f ms max=%.1f ms", m.QueueWaitP50Ms, m.QueueWaitP95Ms, m.QueueWaitMaxMs),
		"parallel, queue, queueTimeout",
		"queued requests did not report a queue wait; check the request ring and admission queue")
	addInfo(&sr.rep, "latency", fmt.Sprintf("TTFT p50=%.1f ms p95=%.1f ms; total p50=%.1f ms p95=%.1f ms; decode %.1f tok/s", m.TTFTP50Ms, m.TTFTP95Ms, m.TotalP50Ms, m.TotalP95Ms, m.DecodeTokensPerS))
}

func noteSuffix(notes []string) string {
	if len(notes) == 0 {
		return ""
	}
	return "; " + strings.Join(notes, "; ")
}

// ---- long scenario ----

// longPrompt asks for a long monotonically increasing list, which greedy
// decoding continues until the max_tokens budget instead of stopping at EOS.
const longPrompt = "Count upward from 1 to 1000, one number per line, starting at 1. Output only the numbers."

func runLong(sr *scenarioRun) {
	w := sr.w
	m := &sr.rep.Metrics
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	res := w.streamChat(ctx, longPrompt, sr.plan.MaxTokens, "limit-long-stream", false)
	m.Requests = 1
	if res.Canceled {
		m.Canceled = 1
	} else if res.Err != nil || res.Status != 200 {
		m.Errors = 1
	} else if res.Done && res.FinishReason != "" {
		m.OK = 1
	} else {
		m.Errors = 1
	}
	m.PromptTokens = int64(res.PromptTokens)
	m.CompletionTokens = int64(res.CompletionTokens)
	m.TTFTP50Ms, m.TTFTP95Ms = round(res.TTFTMS, 1), round(res.TTFTMS, 1)
	m.TotalP50Ms, m.TotalP95Ms = round(res.TotalMS, 1), round(res.TotalMS, 1)
	m.StreamWallMs = round(res.TotalMS, 1)
	if res.CompletionTokens > 1 && res.TotalMS > res.TTFTMS {
		m.DecodeTokensPerS = round(float64(res.CompletionTokens-1)/((res.TotalMS-res.TTFTMS)/1000), 1)
	}

	// Second stream: cancel as soon as the first content delta arrives.
	cres := w.streamChat(ctx, longPrompt, sr.plan.MaxTokens, "limit-long-cancel", true)
	m.CanceledAfterMs = round(cres.CanceledAfterMS, 1)
	// Wait for the cancelled slot to be released before checking recovery.
	slotReleased := false
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if smp, err := w.scrapeBefore(deadline); err == nil && smp.Active == 0 && smp.Queued == 0 {
			slotReleased = true
			break
		}
		time.Sleep(150 * time.Millisecond)
	}
	recCtx, recCancel := context.WithTimeout(ctx, 30*time.Second)
	rec, recErr := w.chatNonStream(recCtx, "Say hello in one word.", 4, "limit-long-recover", "")
	recCancel()

	time.Sleep(150 * time.Millisecond)
	records := sr.fetchRing()
	for _, recTrace := range records {
		if recTrace.RequestID != "" && recTrace.RequestID == res.RequestID {
			m.PrefillMs = round(recTrace.PrefillMS, 1)
			m.PrefillTokensPerS = round(recTrace.PrefillRate, 1)
			m.QueueWaitP50Ms, m.QueueWaitP95Ms, m.QueueWaitMaxMs = round(recTrace.QueueMS, 3), round(recTrace.QueueMS, 3), round(recTrace.QueueMS, 3)
			if recTrace.DecodeRate > 0 {
				m.DecodeTokensPerS = round(recTrace.DecodeRate, 1)
			}
			break
		}
	}
	sr.shutdown(1000*time.Millisecond, 16, 16)

	okStream := res.Err == nil && res.Status == 200 && res.Done && (res.FinishReason == "length" || res.FinishReason == "stop")
	addCheck(&sr.rep, "stream_complete", okStream,
		fmt.Sprintf("status %d done=%v finish_reason=%q completion_tokens=%d wall=%.1f ms ttft=%.1f ms err=%v", res.Status, res.Done, res.FinishReason, res.CompletionTokens, res.TotalMS, res.TTFTMS, res.Err),
		"max_tokens, context, timeout",
		"the long stream did not end with a finish_reason and [DONE]; check timeout/context budgets and worker.log")
	minTokens := max(64, sr.plan.MaxTokens/2)
	addCheck(&sr.rep, "long_generation", res.CompletionTokens >= minTokens,
		fmt.Sprintf("generated %d of max_tokens=%d tokens (minimum %d), decode %.1f tok/s", res.CompletionTokens, sr.plan.MaxTokens, minTokens, m.DecodeTokensPerS),
		"max_tokens, context, prompt",
		"the model stopped well before the requested budget; use a prompt that continues (e.g. counting) or check max_tokens")
	addCheck(&sr.rep, "cancel_aborted", cres.Canceled && !cres.Done,
		fmt.Sprintf("cancelled after %.1f ms (content chunks=%d, prompt_tokens=%d, done=%v)", cres.CanceledAfterMS, cres.Chunks, cres.PromptTokens, cres.Done),
		"client cancellation, timeout",
		"cancelling the stream did not abort it before completion; check callback/context cancellation")
	addCheck(&sr.rep, "cancel_slot_released", slotReleased,
		fmt.Sprintf("admission returned to active=0 queued=0 after cancel: %v", slotReleased), "parallel, queue",
		"the cancelled stream kept its admission slot; check abort cleanup in the runtime")
	recoverOK := recErr == nil && rec.Status == 200 && rec.FinishReason != ""
	addCheck(&sr.rep, "recover_after_cancel", recoverOK,
		fmt.Sprintf("follow-up request status %d finish_reason=%q (%s)", rec.Status, rec.FinishReason, func() string {
			if recErr != nil {
				return recErr.Error()
			}
			return truncate(rec.ErrorMessage, 120)
		}()), "parallel, queue, worker health",
		"the worker did not serve a follow-up request after an aborted stream")
	addCheck(&sr.rep, "cancel_outcome_metric", m.ServerOutcomes["canceled"] >= 1,
		fmt.Sprintf("server outcome canceled=%d (expected >=1)", m.ServerOutcomes["canceled"]), "cancellation accounting",
		"a client-cancelled stream must be counted as canceled in /metrics outcomes")
}

// ---- batch scenario ----

func runBatch(sr *scenarioRun) {
	w := sr.w
	m := &sr.rep.Metrics
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	n := sr.plan.BatchItems
	items := make([]batchItemReq, n)
	for i := range n {
		items[i] = batchItemReq{
			ID:        fmt.Sprintf("item-%03d", i),
			Messages:  []chatMessage{{Role: "user", Content: shortPrompt(i)}},
			MaxTokens: 8,
		}
	}
	out, err := w.postBatch(ctx, modelID, items, "limit-batch-main")
	m.BatchWallMs = round(out.WallMS, 1)
	var problems []string
	if err != nil {
		problems = append(problems, fmt.Sprintf("transport: %v", err))
	} else if out.Status != 200 {
		problems = append(problems, fmt.Sprintf("status %d: %s", out.Status, truncate(out.ErrorMessage, 160)))
	} else {
		if len(out.Body.Requests) != n {
			problems = append(problems, fmt.Sprintf("result count %d != %d", len(out.Body.Requests), n))
		}
		for i, r := range out.Body.Requests {
			if i >= n {
				break
			}
			if r.ID != items[i].ID {
				problems = append(problems, fmt.Sprintf("position %d id=%q want %q", i, r.ID, items[i].ID))
			}
			if r.Error != "" {
				problems = append(problems, fmt.Sprintf("%s error=%q", r.ID, truncate(r.Error, 80)))
				continue
			}
			if r.FinishReason == "" || r.Usage.PromptTokens <= 0 || r.Usage.CompletionTokens <= 0 {
				problems = append(problems, fmt.Sprintf("%s finish=%q prompt=%d completion=%d", r.ID, r.FinishReason, r.Usage.PromptTokens, r.Usage.CompletionTokens))
				continue
			}
			m.OK++
			m.PromptTokens += int64(r.Usage.PromptTokens)
			m.CompletionTokens += int64(r.Usage.CompletionTokens)
		}
	}
	if out.Status == 429 {
		m.Busy429++
	}
	m.Requests = int64(n)

	// Boundary: max items (1024 + 1) must be rejected before inference.
	tooMany := make([]batchItemReq, maxBatchItems+1)
	for i := range tooMany {
		tooMany[i] = batchItemReq{ID: fmt.Sprintf("x%d", i), Messages: []chatMessage{{Role: "user", Content: "hi"}}, MaxTokens: 1}
	}
	tooManyOut, tooManyErr := w.postBatch(ctx, modelID, tooMany, "limit-batch-too-many")
	// Boundary: a body over 1 MiB must be rejected by the decoder cap.
	big := []batchItemReq{{
		ID:        "big",
		Messages:  []chatMessage{{Role: "user", Content: strings.Repeat("x", maxBatchBytes+2048)}},
		MaxTokens: 1,
	}}
	bigOut, bigErr := w.postBatch(ctx, modelID, big, "limit-batch-too-big")

	time.Sleep(200 * time.Millisecond)
	records := sr.fetchRing()
	sr.applyTraces(records)
	sr.shutdown(1000*time.Millisecond, 16, 16)

	addCheck(&sr.rep, "batch_items_ok", len(problems) == 0 && m.OK == int64(n),
		fmt.Sprintf("%d/%d items ok in %.1f ms; prompt_tokens=%d completion_tokens=%d%s", m.OK, n, out.WallMS, m.PromptTokens, m.CompletionTokens, noteSuffix(problems)),
		"batch items, parallel, queue, timeout",
		"a batch item failed or lost order; inspect worker.log and batch limits (max_tokens/timeout_ms)")
	addCheck(&sr.rep, "max_items_rejected", tooManyErr == nil && tooManyOut.Status == 400 && strings.Contains(tooManyOut.ErrorMessage, "1024"),
		fmt.Sprintf("%d items -> status %d message=%q", maxBatchItems+1, tooManyOut.Status, truncate(tooManyOut.ErrorMessage, 140)),
		"maxBatchItems", "a batch over 1024 items must return HTTP 400 before scheduling work")
	addCheck(&sr.rep, "max_body_rejected", bigErr == nil && bigOut.Status == 400 && (strings.Contains(bigOut.ErrorMessage, "exceeds") || strings.Contains(bigOut.ErrorMessage, "1048576")),
		fmt.Sprintf("body ~%d bytes -> status %d message=%q", maxBatchBytes+2048, bigOut.Status, truncate(bigOut.ErrorMessage, 140)),
		"maxBatchBytes", "a batch body over 1 MiB must return HTTP 400 from the body cap")
	if m.TTFTP50Ms > 0 || m.QueueWaitMaxMs > 0 {
		addInfo(&sr.rep, "traces", fmt.Sprintf("item TTFT p50=%.1f ms p95=%.1f ms; queue wait p95=%.1f ms max=%.1f ms", m.TTFTP50Ms, m.TTFTP95Ms, m.QueueWaitP95Ms, m.QueueWaitMaxMs))
	}
}

// ---- memory scenario ----

func runMemory(sr *scenarioRun) {
	w := sr.w
	m := &sr.rep.Metrics
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	prompt := densePrompt(80) // ~109 tokens in a 256-token window
	maxTokens := 8

	create := func(id string) (string, chatResult, error) {
		res, err := w.chatNonStream(ctx, prompt, maxTokens, id, "new")
		return res.Session, res, err
	}
	reuse := func(id, handle string) (chatResult, error) {
		return w.chatNonStream(ctx, prompt, maxTokens, id, handle)
	}
	record := func(res chatResult, err error) {
		m.Requests++
		switch {
		case err != nil:
			m.Errors++
			sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("request transport error: %v", err))
		case res.Status == 200:
			m.OK++
			m.PromptTokens += int64(res.PromptTokens)
			m.CompletionTokens += int64(res.CompletionTokens)
		case res.Status == 409:
			m.Stale409++
		case res.Status == 429:
			m.Busy429++
		default:
			m.Errors++
			sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("unexpected status %d: %s", res.Status, truncate(res.ErrorMessage, 100)))
		}
	}

	// Create three sessions with a capacity of two: the oldest idle session is
	// evicted into the offload tier. Reusing it restores from the tier and
	// evicts another, which with a 2 MiB host budget spills to disk. More
	// churn exercises LRU eviction and 409 stale handles when the tier is
	// tighter than the working set.
	hA, rA, eA := create("limit-memory-new-a")
	record(rA, eA)
	hB, rB, eB := create("limit-memory-new-b")
	record(rB, eB)
	hC, rC, eC := create("limit-memory-new-c")
	record(rC, eC)
	ra, rea := reuse("limit-memory-reuse-a", hA)
	record(ra, rea)
	hD, rD, eD := create("limit-memory-new-d")
	record(rD, eD)
	rb, reb := reuse("limit-memory-reuse-b", hB)
	record(rb, reb)
	hE, rE, eE := create("limit-memory-new-e")
	record(rE, eE)
	rc, rec := reuse("limit-memory-reuse-c", hC)
	record(rc, rec)
	hF, rF, eF := create("limit-memory-new-f")
	record(rF, eF)
	rd, red := reuse("limit-memory-reuse-d", hD)
	record(rd, red)
	_ = hE
	_ = hF

	// Wait briefly for asynchronous disk writes to settle before the final
	// snapshot, so peak disk bytes and spill counters are visible.
	time.Sleep(500 * time.Millisecond)
	records := sr.fetchRing()
	sr.applyTraces(records)
	sr.shutdown(1000*time.Millisecond, 16, 16)

	addCheck(&sr.rep, "session_requests", m.Errors == 0 && m.OK >= 3,
		fmt.Sprintf("%d requests: ok=%d stale_409=%d busy=%d errors=%d (prompt=%d tokens, completion=%d tokens)",
			m.Requests, m.OK, m.Stale409, m.Busy429, m.Errors, m.PromptTokens, m.CompletionTokens),
		"sessions, parallel, queue",
		"session create/reuse requests failed unexpectedly; 409 is allowed only for evicted handles under tight budgets")
	offloadOK, offloadDetail := memoryOffloadEvidence(*m, sr.plan.Worker)
	offloadHint := "eviction/reclaim did not exercise the offload tier; lower sessions or the host offload budget to force eviction"
	if sr.plan.Worker.OffloadDiskMiB > 0 && m.KVOffloads >= 1 && m.KVOffloadRestores >= 1 {
		offloadHint = "the host offload tier never spilled to disk; lower the host offload budget or raise session pressure so the disk tier is used"
	}
	addCheck(&sr.rep, "offload_counters", offloadOK, offloadDetail,
		"sessions, kvOffloadMiB, kvOffloadDiskMiB", offloadHint)
	ramOK := m.PeakOffloadRAMMiB <= float64(sr.plan.Worker.OffloadMiB)+0.05
	diskOK := m.PeakOffloadDiskMiB <= float64(sr.plan.Worker.OffloadDiskMiB)+0.05
	addCheck(&sr.rep, "offload_bounded", ramOK && diskOK,
		fmt.Sprintf("peak offload RAM %.2f MiB (budget %d), disk %.2f MiB (budget %d)",
			m.PeakOffloadRAMMiB, sr.plan.Worker.OffloadMiB, m.PeakOffloadDiskMiB, sr.plan.Worker.OffloadDiskMiB),
		"kvOffloadMiB, kvOffloadDiskMiB, kvOffloadHostLimitMiB",
		"offloaded KV exceeded its configured host/disk budget")
	addInfo(&sr.rep, "memory", fmt.Sprintf("peak RSS %.1f MiB, baseline %.1f MiB; %d/%d reuse requests hit 409 stale",
		m.PeakRSSMiB, m.BaselineRSSMiB, m.Stale409, m.Requests))
}

// memoryOffloadEvidence checks that the memory scenario actually exercised
// the offload tier and, when a disk tier is configured, its disk spill
// witness. Offloads and restores alone can pass on the host tier while the disk
// budget is never reached, so require at least one spill and explain clearly
// when it is missing. A host-only config (OffloadDiskMiB == 0) has no disk
// tier to spill to, so a spill witness is not required there.
func memoryOffloadEvidence(m Metrics, cfg WorkerConfig) (bool, string) {
	detail := fmt.Sprintf("offloads=%d restores=%d spills=%d evictions=%d rejected=%d",
		m.KVOffloads, m.KVOffloadRestores, m.KVOffloadSpills, m.KVOffloadEvictions, m.KVOffloadRejected)
	if m.KVOffloads < 1 || m.KVOffloadRestores < 1 {
		return false, detail + "; expected at least one offload and restore from the eviction tier"
	}
	if cfg.OffloadDiskMiB > 0 && m.KVOffloadSpills < 1 {
		return false, fmt.Sprintf("%s; no disk spill witness: the %d MiB host offload budget never forced a spill to the %d MiB disk tier",
			detail, cfg.OffloadMiB, cfg.OffloadDiskMiB)
	}
	return true, detail
}

// ---- mixed scenario ----

type mixedCounters struct {
	ok, errors, busy429, canceled, stale409 atomic.Int64
	streamOK, nearOK, sessionOK, batchOK    atomic.Int64
	batchItems, batchCalls                  atomic.Int64
}

func runMixed(sr *scenarioRun) {
	w := sr.w
	m := &sr.rep.Metrics
	plan := sr.plan
	var mu sync.Mutex
	var ct mixedCounters
	var wg sync.WaitGroup

	countStream := func(res streamResult, kind string) {
		mu.Lock()
		defer mu.Unlock()
		m.Requests++
		switch {
		case res.Canceled:
			m.Canceled++
			ct.canceled.Add(1)
		case res.Status == 429:
			m.Busy429++
			ct.busy429.Add(1)
		case res.Err != nil || res.Status != 200 || !res.Done || res.FinishReason == "":
			m.Errors++
			ct.errors.Add(1)
			if len(sr.rep.Notes) < 12 {
				sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("%s stream error: status=%d err=%v finish=%q", kind, res.Status, res.Err, res.FinishReason))
			}
		default:
			m.OK++
			ct.ok.Add(1)
			m.PromptTokens += int64(res.PromptTokens)
			m.CompletionTokens += int64(res.CompletionTokens)
			switch kind {
			case "stream":
				ct.streamOK.Add(1)
			case "near":
				ct.nearOK.Add(1)
			}
		}
	}
	countChat := func(res chatResult, err error, kind string) {
		mu.Lock()
		defer mu.Unlock()
		m.Requests++
		switch {
		case err != nil && errors.Is(err, context.Canceled):
			m.Canceled++
			ct.canceled.Add(1)
		case err != nil:
			m.Errors++
			ct.errors.Add(1)
			if len(sr.rep.Notes) < 12 {
				sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("%s transport error: %v", kind, err))
			}
		case res.Status == 200:
			m.OK++
			ct.ok.Add(1)
			m.PromptTokens += int64(res.PromptTokens)
			m.CompletionTokens += int64(res.CompletionTokens)
			switch kind {
			case "session":
				ct.sessionOK.Add(1)
			case "near":
				ct.nearOK.Add(1)
			}
		case res.Status == 429:
			m.Busy429++
			ct.busy429.Add(1)
		case res.Status == 409:
			m.Stale409++
			ct.stale409.Add(1)
		default:
			m.Errors++
			ct.errors.Add(1)
			if len(sr.rep.Notes) < 12 {
				sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("%s status %d: %s", kind, res.Status, truncate(res.ErrorMessage, 100)))
			}
		}
	}

	// Calibrate a near-context prompt (~85% of the 1024-token window) with
	// the real tokenizer. The two calibration requests are excluded from
	// workload stats through their request ids.
	nearTarget := plan.Worker.Context * 85 / 100
	nearPrompt := densePrompt(8)
	nearCalErr := ""
	{
		calCtx, calCancel := context.WithTimeout(context.Background(), time.Minute)
		pa, ea := w.chatNonStream(calCtx, densePrompt(32), 1, "limit-cal-mix-a", "")
		pb, eb := w.chatNonStream(calCtx, densePrompt(128), 1, "limit-cal-mix-b", "")
		calCancel()
		sr.exclude(pa.RequestID)
		sr.exclude(pb.RequestID)
		switch {
		case ea != nil:
			nearCalErr = fmt.Sprintf("calibration probe a failed: %v", ea)
		case eb != nil:
			nearCalErr = fmt.Sprintf("calibration probe b failed: %v", eb)
		case pa.Status != 200 || pb.Status != 200:
			nearCalErr = fmt.Sprintf("calibration probes returned status %d/%d", pa.Status, pb.Status)
		default:
			words, slope, overhead, err := fitPromptWords(nearTarget, pa.PromptTokens, pb.PromptTokens, 32, 128)
			if err != nil {
				nearCalErr = err.Error()
			} else if p := densePrompt(words); len(p) > maxTextBytes-1024 {
				nearCalErr = fmt.Sprintf("calibrated prompt is %d bytes, over the %d-byte text limit margin", len(p), maxTextBytes-1024)
			} else {
				nearPrompt = p
				if est := overhead + slope*float64(words); est < float64(nearTarget)*0.8 || est > float64(nearTarget)*1.2 {
					nearCalErr = fmt.Sprintf("calibrated estimate %.0f tokens outside 80-120%% of target %d", est, nearTarget)
				}
			}
		}
	}

	var nearBusy atomic.Bool
	reqCtx, reqCancel := context.WithCancel(context.Background())
	defer reqCancel()
	stopCh := make(chan struct{})

	// Batch loop: one batch immediately, then every 10 seconds.
	wg.Add(1)
	go func() {
		defer wg.Done()
		batchOnce := func(idx int) {
			n := plan.BatchItems
			items := make([]batchItemReq, n)
			for j := range items {
				items[j] = batchItemReq{
					ID:        fmt.Sprintf("mix-%d-%d", idx, j),
					Messages:  []chatMessage{{Role: "user", Content: shortPrompt(j)}},
					MaxTokens: 4,
				}
			}
			bctx, bcancel := sr.childContext(reqCtx)
			out, err := w.postBatch(bctx, modelID, items, fmt.Sprintf("limit-mixed-batch-%d", idx))
			bcancel()
			mu.Lock()
			defer mu.Unlock()
			ct.batchCalls.Add(1)
			if err != nil && errors.Is(err, context.Canceled) {
				m.Requests++
				m.Canceled++
				ct.canceled.Add(1)
				return
			}
			if err != nil {
				m.Requests++
				m.Errors++
				ct.errors.Add(1)
				if len(sr.rep.Notes) < 12 {
					sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("batch transport: %v", err))
				}
				return
			}
			if out.Status == 429 {
				m.Requests++
				m.Busy429++
				ct.busy429.Add(1)
				return
			}
			if out.Status != 200 {
				m.Requests++
				m.Errors++
				ct.errors.Add(1)
				if len(sr.rep.Notes) < 12 {
					sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("batch status %d: %s", out.Status, truncate(out.ErrorMessage, 100)))
				}
				return
			}
			for j, r := range out.Body.Requests {
				m.Requests++
				ct.batchItems.Add(1)
				switch {
				case r.Error != "" && strings.Contains(r.Error, "busy"):
					m.Busy429++
					ct.busy429.Add(1)
				case r.Error != "" && (strings.Contains(r.Error, "canceled") || strings.Contains(r.Error, "deadline")):
					m.Canceled++
					ct.canceled.Add(1)
				case r.Error != "":
					m.Errors++
					ct.errors.Add(1)
					if len(sr.rep.Notes) < 12 {
						sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("batch item %s: %s", r.ID, truncate(r.Error, 80)))
					}
				case j >= n || r.ID != items[j].ID || r.FinishReason == "" || r.Usage.PromptTokens <= 0 || r.Usage.CompletionTokens <= 0:
					m.Errors++
					ct.errors.Add(1)
					if len(sr.rep.Notes) < 12 {
						sr.rep.Notes = append(sr.rep.Notes, fmt.Sprintf("batch item %d malformed: id=%q finish=%q", j, r.ID, r.FinishReason))
					}
				default:
					m.OK++
					ct.ok.Add(1)
					ct.batchOK.Add(1)
					m.PromptTokens += int64(r.Usage.PromptTokens)
					m.CompletionTokens += int64(r.Usage.CompletionTokens)
				}
			}
		}
		batchOnce(0)
		ticker := time.NewTicker(10 * time.Second)
		defer ticker.Stop()
		idx := 1
		for {
			select {
			case <-stopCh:
				return
			case <-ticker.C:
				batchOnce(idx)
				idx++
			}
		}
	}()

	// Wait until the first batch chunk is admitted before starting the
	// continuous load, so batch coverage is deterministic; the rest of the
	// batch and every later batch share the worker with the clients.
	batchDeadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(batchDeadline) {
		if smp, err := w.scrapeBefore(batchDeadline); err == nil && smp.Active+smp.Queued > 0 {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}

	// Immediate burst of 16 short streams against parallel=4 queue=8 so
	// queueing and 429s are guaranteed even for a very short duration.
	burst := 16
	{
		start := make(chan struct{})
		for i := range burst {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				<-start
				rctx, rcancel := sr.childContext(reqCtx)
				defer rcancel()
				res := w.streamChat(rctx, shortPrompt(1000+i), 24, fmt.Sprintf("limit-mixed-burst-%02d", i), false)
				countStream(res, "stream")
			}(i)
		}
		close(start)
	}

	// Continuous mixed clients: stream, long stream with cancellation,
	// session create/reuse, near-context request.
	for i := range plan.Clients {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			var session string
			iter := 0
			for {
				select {
				case <-stopCh:
					return
				default:
				}
				switch (i + iter) % 10 {
				case 0:
					if nearBusy.CompareAndSwap(false, true) {
						rctx, rcancel := sr.childContext(reqCtx)
						res, err := w.chatNonStream(rctx, nearPrompt, 16, fmt.Sprintf("limit-mixed-near-%d-%d", i, iter), "")
						rcancel()
						nearBusy.Store(false)
						countChat(res, err, "near")
					} else {
						rctx, rcancel := sr.childContext(reqCtx)
						res := w.streamChat(rctx, shortPrompt(iter), 24, fmt.Sprintf("limit-mixed-short-%d-%d", i, iter), false)
						rcancel()
						countStream(res, "stream")
					}
				case 1:
					handle := session
					if handle == "" {
						handle = "new"
					}
					rctx, rcancel := sr.childContext(reqCtx)
					res, err := w.chatNonStream(rctx, shortPrompt(iter), 16, fmt.Sprintf("limit-mixed-session-%d-%d", i, iter), handle)
					rcancel()
					if err == nil && res.Status == 200 {
						session = res.Session
					} else if err == nil && res.Status == 409 {
						session = ""
					}
					countChat(res, err, "session")
				case 2, 3:
					cancelOnFirst := iter%2 == 0
					rctx, rcancel := sr.childContext(reqCtx)
					res := w.streamChat(rctx, longPrompt, 128, fmt.Sprintf("limit-mixed-long-%d-%d", i, iter), cancelOnFirst)
					rcancel()
					countStream(res, "long")
				default:
					rctx, rcancel := sr.childContext(reqCtx)
					res := w.streamChat(rctx, shortPrompt(iter), 32, fmt.Sprintf("limit-mixed-stream-%d-%d", i, iter), false)
					rcancel()
					countStream(res, "stream")
				}
				iter++
				select {
				case <-stopCh:
					return
				case <-time.After(time.Duration(20+(i*7+iter*13)%80) * time.Millisecond):
				}
			}
		}(i)
	}

	// Let the workload run for the bounded duration, then stop starting new
	// work and wait for in-flight requests to finish (drain).
	time.Sleep(plan.Duration)
	close(stopCh)
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(45 * time.Second):
		reqCancel()
		mu.Lock()
		if len(sr.rep.Notes) < 12 {
			sr.rep.Notes = append(sr.rep.Notes, "drain exceeded 45s; cancelled remaining requests")
		}
		mu.Unlock()
		// Request contexts are bounded, so every loop returns; wait before
		// touching the metrics they update under mu.
		<-done
	}

	time.Sleep(250 * time.Millisecond)
	records := sr.fetchRing()
	ts := sr.applyTraces(records)
	sr.shutdown(1500*time.Millisecond, 32, 32)

	addCheck(&sr.rep, "mixed_errors", m.Errors == 0,
		fmt.Sprintf("errors=%d over %d requests (ok=%d busy_429=%d canceled=%d stale_409=%d)", m.Errors, m.Requests, m.OK, m.Busy429, m.Canceled, m.Stale409),
		"parallel, queue, queueTimeout, budgets",
		"an unexpected error occurred under mixed load; check worker.log and lower context/parallel if it is memory pressure")
	addCheck(&sr.rep, "coverage", ct.streamOK.Load() > 0 && ct.nearOK.Load() > 0 && ct.sessionOK.Load() > 0 && ct.batchOK.Load() > 0 && ct.canceled.Load() > 0 && ct.busy429.Load() > 0,
		fmt.Sprintf("stream=%d near_context=%d session=%d batch_items=%d (calls=%d) canceled=%d 429=%d",
			ct.streamOK.Load(), ct.nearOK.Load(), ct.sessionOK.Load(), ct.batchOK.Load(), ct.batchCalls.Load(), ct.canceled.Load(), ct.busy429.Load()),
		"duration, clients",
		"one of the mixed workloads did not complete; increase --duration or inspect the notes for errors")
	addCheck(&sr.rep, "kv_offloads", m.KVOffloads >= 1,
		fmt.Sprintf("offloads=%d restores=%d spills=%d evictions=%d rejected=%d", m.KVOffloads, m.KVOffloadRestores, m.KVOffloadSpills, m.KVOffloadEvictions, m.KVOffloadRejected),
		"sessions, kvOffloadMiB, kvOffloadDiskMiB",
		"session churn did not reach the offload tier; lower sessions or the offload budgets")
	activeOK := m.PeakActive <= float64(plan.Worker.Parallel)+0.5 && m.PeakQueued <= float64(plan.Worker.Queue)+0.5
	addCheck(&sr.rep, "admission_bounds", activeOK && m.PeakQueued >= 1,
		fmt.Sprintf("peak active=%.0f (max %d), peak queued=%.0f (max %d)", m.PeakActive, plan.Worker.Parallel, m.PeakQueued, plan.Worker.Queue),
		"parallel, queue",
		"active/queued exceeded the configured bounds or no queueing was observed under mixed load")
	addCheck(&sr.rep, "cancel_outcome_metric", m.ServerOutcomes["canceled"] >= 1,
		fmt.Sprintf("server outcome canceled=%d (expected >=1)", m.ServerOutcomes["canceled"]),
		"client cancellation", "cancelled streams must be counted as canceled in /metrics outcomes")
	observedNear := 0
	for _, rec := range ts.Records {
		if rec.PromptTokens > observedNear {
			observedNear = rec.PromptTokens
		}
	}
	nearPromptOK := nearCalErr == "" && observedNear >= nearTarget*8/10 && observedNear <= plan.Worker.Context-16
	nearDetail := fmt.Sprintf("calibrated target %d tokens; largest observed prompt %d tokens", nearTarget, observedNear)
	if nearCalErr != "" {
		nearDetail = "calibration failed: " + nearCalErr + "; " + nearDetail
	}
	addCheck(&sr.rep, "near_context_prompt", nearPromptOK, nearDetail,
		"context, --duration", "mixed near-context requests did not use a prompt close to the configured target; check calibration and the request ring")
	addInfo(&sr.rep, "latency", fmt.Sprintf("TTFT p50=%.1f ms p95=%.1f ms; total p50=%.1f ms p95=%.1f ms; queue wait p95=%.1f ms max=%.1f ms; decode %.1f tok/s",
		m.TTFTP50Ms, m.TTFTP95Ms, m.TotalP50Ms, m.TotalP95Ms, m.QueueWaitP95Ms, m.QueueWaitMaxMs, m.DecodeTokensPerS))
}

// ---- simulated fault scenarios (--vdevice only) ----

// faultDevices lists the devices the fault scenarios target: every
// accelerator of the scenario's first node (placement picks among them), or
// its CPU.
func faultDevices(ref string) ([]string, error) {
	if ref == "" {
		return nil, errors.New("needs --vdevice")
	}
	sc, err := vdevice.LoadFile(ref)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, d := range sc.Nodes[0].Devices {
		out = append(out, sc.NodeID(0)+"/"+d.Name)
	}
	if len(out) == 0 {
		out = []string{sc.NodeID(0) + "/" + vdevice.CPUName}
	}
	return out, nil
}

// writeFaultScenario derives the scenario file of one run: the --vdevice
// scenario plus the plan's faults.
func writeFaultScenario(ref, dir string, p scenarioPlan) (string, error) {
	sc, err := vdevice.LoadFile(ref)
	if err != nil {
		return "", err
	}
	sc.Name = cmp.Or(sc.Name, "custom") + "+" + p.Name
	sc.Extends = ""
	sc.Faults = append(sc.Faults, p.Faults...)
	if err := sc.Validate(); err != nil {
		return "", err
	}
	data, err := yaml.Marshal(sc)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	path := filepath.Join(dir, "vdevice.yaml")
	return path, os.WriteFile(path, data, 0o644)
}

type faultRequest struct {
	res chatResult
	err error
}

func (f faultRequest) ok() bool { return f.err == nil && f.res.Status == 200 }

// runFaults sends the plan's requests one after another (so the step count
// that triggers the fault is deterministic), retrying a failed request after
// a worker crash until the restarted worker answers, then checks the
// scenario's recovery contract.
func runFaults(sr *scenarioRun) {
	w := sr.w
	m := &sr.rep.Metrics
	plan := sr.plan
	if len(plan.Faults) == 0 {
		sr.shutdown(time.Second, 16, 16)
		addInfo(&sr.rep, "skipped", "no fault applies to this simulated machine")
		return
	}
	var reqs []faultRequest
	var ids []string
	firstFail := -1
	for i := range plan.Requests {
		ctx, cancel := context.WithTimeout(context.Background(), plan.RequestTimeout)
		id := fmt.Sprintf("limit-%s-%d", plan.Name, i)
		res, err := w.chatNonStream(ctx, densePrompt(40), plan.MaxTokens, id, "")
		cancel()
		r := faultRequest{res, err}
		reqs, ids = append(reqs, r), append(ids, id)
		m.Requests++
		if r.ok() {
			m.OK++
			m.PromptTokens += int64(res.PromptTokens)
			m.CompletionTokens += int64(res.CompletionTokens)
			continue
		}
		m.Errors++
		if firstFail < 0 {
			firstFail = i
		}
		detail := fmt.Sprintf("request %d: status %d %s", i, res.Status, truncate(res.ErrorMessage, 160))
		if err != nil {
			detail = fmt.Sprintf("request %d: %v", i, err)
		}
		sr.rep.Notes = append(sr.rep.Notes, detail)
		if plan.Worker.Isolated {
			// Give the supervisor time to restart the worker.
			time.Sleep(time.Second)
		}
	}
	failures := m.Errors
	lastOK := len(reqs) > 0 && reqs[len(reqs)-1].ok()
	records := sr.fetchRing()
	sr.applyTraces(records)
	end := sr.shutdown(time.Second, 16, 16)

	switch plan.Name {
	case "oom-recovery", "worker-crash", "device-lost":
		allowed := int64(1)
		if plan.Worker.Isolated {
			allowed = 2 // a request racing the restart may see the worker down
		}
		addCheck(&sr.rep, "fault_contained", failures >= 1 && failures <= allowed && firstFail >= 1,
			fmt.Sprintf("%d of %d requests failed, first at request %d (fault armed during request 2)", failures, len(reqs), firstFail),
			"faults", "the injected fault should fail one request (two for a crash racing the restart) after the clean ones")
		addCheck(&sr.rep, "recovered", lastOK,
			fmt.Sprintf("last request ok=%v", lastOK), "faults, isolation", "requests after the fault should succeed again")
		if plan.Name == "device-lost" {
			addCheck(&sr.rep, "replaced", end.StaleUnloads >= 1,
				fmt.Sprintf("stale placement unloads=%d", end.StaleUnloads),
				"faults", "the Manager should unload the placement that lost its devices and place the model again")
		}
		if plan.Worker.Isolated {
			addCheck(&sr.rep, "worker_restarted", end.WorkerCrashes == 1 && end.WorkerRestarts >= 1,
				fmt.Sprintf("worker crashes=%.0f restarts=%.0f", end.WorkerCrashes, end.WorkerRestarts),
				"isolation", "the crash should be a real worker exit followed by a supervised restart")
		}
	case "slow-device":
		median := func(from, to int) float64 {
			var v []float64
			for _, r := range reqs[from:to] {
				if r.ok() {
					v = append(v, r.res.TotalMS)
				}
			}
			if len(v) == 0 {
				return 0
			}
			slices.Sort(v)
			return v[len(v)/2]
		}
		before, after := median(1, 4), median(5, len(reqs))
		addCheck(&sr.rep, "no_errors", failures == 0, fmt.Sprintf("%d failed", failures), "faults", "throttling must slow requests, not fail them")
		addCheck(&sr.rep, "throttled", before > 0 && after/before >= 2.5,
			fmt.Sprintf("median request %.1f ms before, %.1f ms after (x%.2f; device at 25%%, HTTP overhead not throttled)", before, after, after/max(before, 1e-9)),
			"faults", "a device at a quarter of its speed should make requests at least 2.5 times slower")
	}
}
