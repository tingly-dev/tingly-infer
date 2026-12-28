package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

func TestParseScenarioList(t *testing.T) {
	all, err := parseScenarioList("", false)
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 6 || all[0] != "context" || all[len(all)-1] != "mixed" {
		t.Fatalf("default list = %v", all)
	}
	if sim, _ := parseScenarioList("", true); len(sim) != len(scenarioDefs) || sim[len(sim)-1] != "device-lost" {
		t.Fatalf("simulated default list = %v", sim)
	}
	if _, err := parseScenarioList("worker-crash", false); err == nil || !strings.Contains(err.Error(), "--vdevice") {
		t.Fatal("fault scenario without --vdevice:", err)
	}
	got, err := parseScenarioList(" long, context long ", false)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(got, ",") != "long,context" {
		t.Fatalf("ordered dedup = %v", got)
	}
	if _, err := parseScenarioList("context,nope", false); err == nil || !strings.Contains(err.Error(), "unknown scenario") || !strings.Contains(err.Error(), "concurrency") {
		t.Fatalf("unknown scenario error = %v", err)
	}
	if _, err := parseScenarioList(" , ", false); err == nil {
		t.Fatal("expected empty selection error")
	}
}

func TestValidateCapacityLimits(t *testing.T) {
	cases := []struct {
		context, parallel, sessions int
		ok                          bool
		want                        string
	}{
		{8192, 1, 0, true, ""},
		{2048, 4, 0, true, ""},
		{1024, 4, 2, true, ""},
		{2049, 4, 0, false, "token positions"},
		{8192, 2, 0, false, "token positions"},
		{512, 5, 0, false, "parallel"},
		{127, 1, 0, false, "context"},
		{8192, 1, 1, false, "sessions"},
		{128, 1, 9, false, "sessions"},
	}
	for _, tc := range cases {
		err := validateCapacity(tc.context, tc.parallel, tc.sessions, 0)
		if tc.ok {
			if err != nil {
				t.Errorf("context=%d parallel=%d sessions=%d: unexpected %v", tc.context, tc.parallel, tc.sessions, err)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("context=%d parallel=%d sessions=%d: got %v, want substring %q", tc.context, tc.parallel, tc.sessions, err, tc.want)
		}
	}
}

func TestEstimateFootprintAndHostBudget(t *testing.T) {
	const model = 645 << 20
	fp := estimateFootprint(model, 2048, 4, 0, 0, guardKVBytesToken)
	if fp.Contexts != 4 {
		t.Fatalf("contexts = %d", fp.Contexts)
	}
	wantKV := uint64(2048) * guardKVBytesToken * 4
	if fp.KVBytes != wantKV {
		t.Fatalf("kv = %d want %d", fp.KVBytes, wantKV)
	}
	if fp.WorkspaceBytes != uint64(4)*(workspaceMiB<<20) {
		t.Fatalf("workspace = %d", fp.WorkspaceBytes)
	}
	if fp.TotalBytes != uint64(model)+fp.KVBytes+fp.WorkspaceBytes {
		t.Fatalf("total = %d", fp.TotalBytes)
	}
	// Ample host memory passes; a host below the safe share refuses with knobs.
	if err := checkHostBudget("concurrency", fp, 16<<30, 32<<30); err != nil {
		t.Fatalf("ample host refused: %v", err)
	}
	err := checkHostBudget("concurrency", fp, 600<<20, 1<<30)
	if err == nil {
		t.Fatal("expected refusal on a small host")
	}
	for _, want := range []string{"concurrency", "estimated footprint", "knobs: context, parallel, sessions"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error %q missing %q", err, want)
		}
	}
	if err := checkHostBudget("anything", fp, 0, 0); err != nil {
		t.Fatalf("unknown host memory must skip the guard: %v", err)
	}
}

func TestDensePromptAndFit(t *testing.T) {
	p := densePrompt(100)
	if !strings.HasPrefix(p, "a in of to ") || !strings.HasSuffix(p, ".") {
		t.Fatalf("unexpected dense prompt prefix/suffix: %q", p[:20])
	}
	// 7870 words produced a 7900-token prompt on Qwen2.5 in calibration; the
	// text must also stay comfortably below the 32 KiB HTTP text cap.
	long := densePrompt(7870)
	if len(long) > maxTextBytes-1024 {
		t.Fatalf("dense prompt for ~7900 tokens is %d bytes, over the %d-byte margin", len(long), maxTextBytes-1024)
	}
	words, slope, overhead, err := fitPromptWords(7900, 61, 189, 32, 160)
	if err != nil {
		t.Fatal(err)
	}
	if slope != 1.0 || overhead != 29 || words != 7871 {
		t.Fatalf("fit = words %d slope %.3f overhead %.1f (want 7871, 1.0, 29)", words, slope, overhead)
	}
	if _, _, _, err := fitPromptWords(100, 100, 100, 10, 20); err == nil {
		t.Fatal("expected error for non-increasing probes")
	}
	if _, _, _, err := fitPromptWords(100, 50, 40, 10, 20); err == nil {
		t.Fatal("expected error for negative slope")
	}
}

func TestPlansForDefaultsSatisfyLimits(t *testing.T) {
	o := &options{contextPrompt: 7900, longTokens: 512, concurrencyClients: 16, batchItems: 32, duration: 60 * time.Second}
	plans, err := plansFor(o, defaultScenarioNames(false))
	if err != nil {
		t.Fatal(err)
	}
	if len(plans) != 6 {
		t.Fatalf("plans = %d", len(plans))
	}
	byName := map[string]scenarioPlan{}
	for _, p := range plans {
		byName[p.Name] = p
		if err := p.Worker.validate(); err != nil {
			t.Fatalf("%s invalid: %v", p.Name, err)
		}
		wantPositions := (p.Worker.Parallel + p.Worker.Sessions) * p.Worker.Context
		if p.Config.TokenPositions != wantPositions || wantPositions > maxTokenPositions {
			t.Fatalf("%s token positions = %d (want %d <= %d)", p.Name, p.Config.TokenPositions, wantPositions, maxTokenPositions)
		}
	}
	if byName["context"].Worker.Context != 8192 || byName["context"].PromptTarget != 7900 {
		t.Fatalf("context plan = %+v", byName["context"])
	}
	if byName["concurrency"].Worker.Parallel != 4 || byName["concurrency"].Worker.Queue != 8 || byName["concurrency"].Clients != 16 {
		t.Fatalf("concurrency plan = %+v", byName["concurrency"])
	}
	if byName["mixed"].Worker.Context != 1024 || byName["mixed"].Duration != time.Minute {
		t.Fatalf("mixed plan = %+v", byName["mixed"])
	}
	// Out-of-range flags fail with the knob named.
	bad := *o
	bad.batchItems = 2048
	if _, err := plansFor(&bad, []string{"batch"}); err == nil || !strings.Contains(err.Error(), "batch-items") {
		t.Fatalf("batch items error = %v", err)
	}
	bad = *o
	bad.contextPrompt = 8190
	if _, err := plansFor(&bad, []string{"context"}); err == nil || !strings.Contains(err.Error(), "--context-prompt") {
		t.Fatalf("context prompt error = %v", err)
	}
	bad = *o
	bad.duration = time.Second
	if _, err := plansFor(&bad, []string{"mixed"}); err == nil || !strings.Contains(err.Error(), "--duration") {
		t.Fatalf("duration error = %v", err)
	}
}

func TestWorkerYAMLAndArgs(t *testing.T) {
	c := normalizeWorker(WorkerConfig{Context: 512, Parallel: 2, Queue: 4, QueueTimeout: 5 * time.Second,
		Sessions: 2, SessionTTL: 15 * time.Second, RequestRing: 32, ServerTimeout: 2 * time.Minute,
		OffloadMiB: 8, OffloadDiskMiB: 16, OffloadHostLimitMiB: 16})
	y := workerYAML("memory", modelID, "/models/qwen.gguf", c, 18001)
	for _, want := range []string{`name: "memory"`, "port: 18001", "context: 512", "parallel: 2", "queue: 4",
		"queueTimeout: 5s", "sessions: 2", "sessionTTL: 15s", "requestRing: 32", `/models/qwen.gguf`} {
		if !strings.Contains(y, want) {
			t.Fatalf("yaml missing %q:\n%s", want, y)
		}
	}
	noSessions := normalizeWorker(WorkerConfig{Context: 512, Parallel: 1, Queue: 0, QueueTimeout: 10 * time.Second, RequestRing: 8, ServerTimeout: time.Minute})
	if y := workerYAML("context", modelID, "/m.gguf", noSessions, 1); strings.Contains(y, "sessionTTL") {
		t.Fatalf("sessionTTL must be omitted when sessions are disabled:\n%s", y)
	}
	args := strings.Join(workerArgs("/cfg.yaml", 18001, "", "/tmp/off", c), " ")
	for _, want := range []string{"-host 127.0.0.1", "-lib auto", "-kv-offload-mib 8", "-kv-offload-disk-mib 16", "-kv-offload-dir /tmp/off", "-kv-offload-host-limit-mib 16"} {
		if !strings.Contains(args, want) {
			t.Fatalf("args %q missing %q", args, want)
		}
	}
	if got := strings.Join(workerArgs("/cfg.yaml", 18001, "/opt/llama", "", noSessions), " "); !strings.Contains(got, "-lib /opt/llama") || strings.Contains(got, "-kv-offload") {
		t.Fatalf("llama CPU args = %q", got)
	}
	if err := c.validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
	bad := c
	bad.Sessions = 0
	if err := bad.validate(); err == nil || !strings.Contains(err.Error(), "sessions") {
		t.Fatalf("offload without sessions error = %v", err)
	}
	bad = c
	bad.Queue = 200
	if err := bad.validate(); err == nil || !strings.Contains(err.Error(), "queue") {
		t.Fatalf("queue range error = %v", err)
	}
}

func TestParseMetricsAndDeltas(t *testing.T) {
	const expo = `# HELP tingly_infer_process_goroutines g
# TYPE tingly_infer_process_goroutines gauge
tingly_infer_process_goroutines 12
# HELP tingly_infer_process_rss_bytes g
# TYPE tingly_infer_process_rss_bytes gauge
tingly_infer_process_rss_bytes 104857600
# HELP tingly_infer_process_open_fds g
# TYPE tingly_infer_process_open_fds gauge
tingly_infer_process_open_fds 9
# HELP tingly_infer_process_heap_alloc_bytes g
# TYPE tingly_infer_process_heap_alloc_bytes gauge
tingly_infer_process_heap_alloc_bytes 2048
# HELP tingly_infer_admission_active g
# TYPE tingly_infer_admission_active gauge
tingly_infer_admission_active{model="m",replica="0"} 2
# HELP tingly_infer_admission_queued g
# TYPE tingly_infer_admission_queued gauge
tingly_infer_admission_queued{model="m",replica="0"} 3
# HELP tingly_infer_admission_rejected_total c
# TYPE tingly_infer_admission_rejected_total counter
tingly_infer_admission_rejected_total{model="m",replica="0"} 4
# HELP tingly_infer_admission_timed_out_total c
# TYPE tingly_infer_admission_timed_out_total counter
tingly_infer_admission_timed_out_total{model="m",replica="0"} 1
# HELP tingly_infer_requests_total c
# TYPE tingly_infer_requests_total counter
tingly_infer_requests_total{model="m",replica="0",outcome="ok"} 7
tingly_infer_requests_total{model="m",replica="0",outcome="canceled"} 2
tingly_infer_requests_total{model="m",replica="0",outcome="busy"} 4
# HELP tingly_infer_kv_offloads_total c
# TYPE tingly_infer_kv_offloads_total counter
tingly_infer_kv_offloads_total{model="m",replica="0"} 5
# HELP tingly_infer_kv_offload_restores_total c
# TYPE tingly_infer_kv_offload_restores_total counter
tingly_infer_kv_offload_restores_total{model="m",replica="0"} 2
# HELP tingly_infer_kv_offload_disk_spills_total c
# TYPE tingly_infer_kv_offload_disk_spills_total counter
tingly_infer_kv_offload_disk_spills_total{model="m",replica="0"} 3
# HELP tingly_infer_kv_offload_ram_bytes g
# TYPE tingly_infer_kv_offload_ram_bytes gauge
tingly_infer_kv_offload_ram_bytes{model="m",replica="0"} 4096
# HELP tingly_infer_request_queue_wait_seconds h
# TYPE tingly_infer_request_queue_wait_seconds histogram
tingly_infer_request_queue_wait_seconds_bucket{model="m",replica="0",le="+Inf"} 1
tingly_infer_request_queue_wait_seconds_sum{model="m",replica="0"} 0.25
tingly_infer_request_queue_wait_seconds_count{model="m",replica="0"} 1
`
	var smp snapshot
	if err := parseMetrics(expo, &smp); err != nil {
		t.Fatal(err)
	}
	if !smp.HasProcessMetrics || smp.Goroutines != 12 || smp.Active != 2 || smp.Queued != 3 || smp.Rejected != 4 || smp.TimedOut != 1 {
		t.Fatalf("parsed snapshot = %+v", smp)
	}
	if smp.Outcomes["ok"] != 7 || smp.Outcomes["canceled"] != 2 || smp.Outcomes["busy"] != 4 {
		t.Fatalf("outcomes = %+v", smp.Outcomes)
	}
	if smp.KVOffloads != 5 || smp.KVRestores != 2 || smp.KVSpills != 3 || smp.KVRAMBytes != 4096 {
		t.Fatalf("offload = %+v", smp)
	}
	if smp.QueueWaitSum != 0.25 || smp.QueueWaitCount != 1 {
		t.Fatalf("queue wait histogram = %+v", smp)
	}
	base := newSnapshot()
	base.Rejected = 1
	base.Outcomes = map[string]uint64{"ok": 2, "canceled": 0, "busy": 0}
	peaks := samplerPeaks{RSSBytes: 200 << 20, HeapBytes: 50 << 20, Goroutines: 20, Active: 2, Queued: 3}
	var m Metrics
	fillCommonMetrics(&m, base, smp, peaks)
	if m.AdmissionRejected != 3 || m.AdmissionTimedOut != 1 {
		t.Fatalf("counter deltas = %+v", m)
	}
	if m.ServerOutcomes["ok"] != 5 || m.ServerOutcomes["canceled"] != 2 || m.ServerOutcomes["busy"] != 4 {
		t.Fatalf("outcome deltas = %+v", m.ServerOutcomes)
	}
	if m.PeakRSSMiB != 200 || m.PeakHeapMiB != 50 || m.PeakActive != 2 || m.PeakQueued != 3 {
		t.Fatalf("peak metrics = %+v", m)
	}
	if deltaUint(1, 5) != 0 {
		t.Fatal("counter reset must saturate at zero")
	}
}

func TestPercentilesAndTraceStats(t *testing.T) {
	vals := []float64{10, 20, 30, 40}
	if percentile(vals, 0.5) != 20 || percentile(vals, 0.95) != 40 || percentile(vals, 1) != 40 {
		t.Fatalf("nearest-rank percentiles wrong: %.1f %.1f", percentile(vals, 0.5), percentile(vals, 0.95))
	}
	if p50, p95, maxV := stats(nil); p50 != 0 || p95 != 0 || maxV != 0 {
		t.Fatal("empty stats must be zero")
	}
	recs := []traceRec{
		{RequestID: "a", Outcome: "ok", TTFTMS: 100, TotalMS: 200, QueueMS: 10, DecodeRate: 30},
		{RequestID: "b", Outcome: "ok", TTFTMS: 300, TotalMS: 400, QueueMS: 20, DecodeRate: 40},
		{RequestID: "limit-warmup-0", Outcome: "ok", TTFTMS: 1, TotalMS: 2, QueueMS: 0, DecodeRate: 99},
		{RequestID: "c", Outcome: "busy", QueueMS: 30},
	}
	ts := collectTraces(recs)
	if len(ts.Records) != 3 {
		t.Fatalf("helper trace not filtered: %+v", ts.Records)
	}
	if len(ts.TTFT) != 2 || len(ts.Queue) != 3 || median(ts.Decode) != 40 {
		t.Fatalf("trace stats = %+v", ts)
	}
}

func TestReportJSONShapeAndFormatting(t *testing.T) {
	c := normalizeWorker(WorkerConfig{Context: 8192, Parallel: 1, Queue: 0, QueueTimeout: 10 * time.Second, RequestRing: 32, ServerTimeout: 5 * time.Minute})
	cfg := scenarioConfig{WorkerConfig: c, TokenPositions: 8192, PromptTargetTokens: 7900}
	ok := ScenarioReport{Name: "context", Config: cfg, DurationMS: 1234.5, Metrics: Metrics{Requests: 1, OK: 1, PromptTokens: 7900, CompletionTokens: 6, TTFTP50Ms: 25000, DecodeTokensPerS: 25, PeakRSSMiB: 1000}}
	ok.Checks = []Check{{Name: "context_request", Status: "pass", Detail: "finite"}, {Name: "prefill", Status: "info", Detail: "25000 ms"}}
	bad := ScenarioReport{Name: "memory", Config: cfg, DurationMS: 10, Metrics: Metrics{Requests: 2, OK: 1, Busy429: 1}}
	bad.Checks = []Check{
		{Name: "offload_counters", Status: "fail", Detail: "offloads=0", Knob: "sessions, kvOffloadMiB", Hint: "lower sessions"},
		{Name: "worker_alive", Status: "pass", Detail: "ok"},
	}
	rep := &Report{
		Schema: Schema, StartedAt: time.Now(), FinishedAt: time.Now(), DurationMS: 2000,
		Model: "/models/qwen.gguf", ModelBytes: 645 << 20,
		Host:      HostFingerprint{OS: "linux", Arch: "amd64", CPUs: 80, CPUModel: "test-cpu", RAMTotalBytes: 247 << 30, RAMAvailableBytes: 176 << 30, LoadAvgStart: []float64{1, 2, 3}, GPU: "none detected"},
		Options:   OptionsSummary{Model: "qwen.gguf", Engine: "llama", Profile: "cpu", Scenarios: "context,memory", ContextPrompt: 7900},
		Scenarios: []ScenarioReport{ok, bad},
	}
	rep.finish()
	if rep.Passed || len(rep.Failures) != 1 {
		t.Fatalf("report finish = passed %v failures %+v", rep.Passed, rep.Failures)
	}
	if rep.Scenarios[0].Status != "PASS" || rep.Scenarios[1].Status != "FAIL" {
		t.Fatalf("scenario statuses = %s %s", rep.Scenarios[0].Status, rep.Scenarios[1].Status)
	}
	data, err := json.Marshal(rep)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	if doc["schema"] != Schema || doc["passed"] != false {
		t.Fatalf("top-level shape = %v", doc)
	}
	if _, ok := doc["host"].(map[string]any)["loadavg_start"]; !ok {
		t.Fatal("host fingerprint missing loadavg_start")
	}
	scenarios, _ := doc["scenarios"].([]any)
	if len(scenarios) != 2 {
		t.Fatalf("scenarios = %v", scenarios)
	}
	first := scenarios[0].(map[string]any)
	cfgMap := first["config"].(map[string]any)
	if cfgMap["context"].(float64) != 8192 || cfgMap["queue_timeout_ms"].(float64) != 10000 || cfgMap["token_positions"].(float64) != 8192 {
		t.Fatalf("flattened config = %v", cfgMap)
	}
	met := first["metrics"].(map[string]any)
	for _, key := range []string{"requests", "ok", "errors", "busy_429", "prompt_tokens", "completion_tokens", "ttft_ms_p50", "ttft_ms_p95", "decode_tokens_per_second", "peak_rss_mib", "queue_wait_ms_p95", "admission_rejected"} {
		if _, ok := met[key]; !ok {
			t.Fatalf("metrics missing %q: %v", key, met)
		}
	}
	fails := doc["failures"].([]any)
	f := fails[0].(map[string]any)
	if f["scenario"] != "memory" || f["check"] != "offload_counters" || f["knob"] == "" || f["hint"] == "" {
		t.Fatalf("failure shape = %v", f)
	}

	table := FormatReport(rep)
	for _, want := range []string{"LIMIT SUMMARY", "SCENARIO", "context", "memory", "FAILURES (1)", "memory/offload_counters", "[knob: sessions, kvOffloadMiB]", "VERDICT: FAIL", "gpu=none detected"} {
		if !strings.Contains(table, want) {
			t.Fatalf("table missing %q:\n%s", want, table)
		}
	}

	dir := t.TempDir()
	if err := writeReport(dir, rep, table); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "report.json")); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(filepath.Join(dir, "summary.txt")); err != nil || !bytes.Contains(b, []byte("VERDICT: FAIL")) {
		t.Fatalf("summary.txt = %q, %v", b, err)
	}
}

func TestListAndDryRunWiring(t *testing.T) {
	var out, errb bytes.Buffer
	if err := run([]string{"--list"}, &out, &errb); err != nil {
		t.Fatal(err)
	}
	for _, name := range defaultScenarioNames(true) {
		if !strings.Contains(out.String(), name) {
			t.Fatalf("--list missing %s:\n%s", name, out.String())
		}
	}
	out.Reset()
	errb.Reset()
	if err := run([]string{"--dry-run", "--only", "memory"}, &out, &errb); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"runtime:", "context: 256", "sessions: 2", "-kv-offload-mib 3", "-lib auto"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("--dry-run missing %q:\n%s", want, out.String())
		}
	}
	out.Reset()
	errb.Reset()
	if err := run([]string{"--only", "bogus"}, &out, &errb); err == nil || !strings.Contains(err.Error(), "unknown scenario") {
		t.Fatalf("bogus scenario error = %v", err)
	}
	if err := run([]string{"--profile", "cuda"}, &out, &errb); err == nil || !strings.Contains(err.Error(), "--lib") {
		t.Fatalf("cuda without lib error = %v", err)
	}
}

func TestLiveLimit(t *testing.T) {
	if os.Getenv("TINGLY_LIMIT_LIVE") != "1" {
		t.Skip("set TINGLY_LIMIT_LIVE=1 to run the live limit scenario (needs a real GGUF)")
	}
	model := testassets.Getenv("TINGLY_QWEN")
	if model == "" {
		model = filepath.Join(".local", "qwen.gguf")
	}
	if _, err := os.Stat(model); err != nil {
		t.Skipf("model %s missing: %v", model, err)
	}
	repo, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	var out, errb bytes.Buffer
	if err := run([]string{"--only", "memory", "--model", model, "--repo", repo, "--out", dir, "--no-digest"}, &out, &errb); err != nil {
		t.Fatalf("live memory scenario failed: %v\n%s\n%s", err, out.String(), errb.String())
	}
	data, err := os.ReadFile(filepath.Join(dir, "report.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rep Report
	if err := json.Unmarshal(data, &rep); err != nil {
		t.Fatal(err)
	}
	if !rep.Passed || len(rep.Scenarios) != 1 || rep.Scenarios[0].Metrics.KVOffloads == 0 {
		t.Fatalf("live report = %+v", rep)
	}
}

func TestVDeviceWorkerArgs(t *testing.T) {
	c := WorkerConfig{Context: 1024, Parallel: 1, VDevice: "2x-rtx4090-pcie4"}
	if got := strings.Join(workerArgs("/cfg.yaml", 18001, "", "", c), " "); !strings.Contains(got, "-lib none -vdevice 2x-rtx4090-pcie4") {
		t.Fatal(got)
	}
	o := &options{vdevice: "2x-rtx4090-pcie4", profile: "cpu", repo: "."}
	if err := o.validate(); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []*options{
		{vdevice: "8x-h100", profile: "cpu", repo: "."},
		{vdevice: "2x-rtx4090-pcie4", lib: "/opt/llama", profile: "cpu", repo: "."},
		{vdevice: "2x-rtx4090-pcie4", profile: "cuda", lib: "/opt/llama", repo: "."},
	} {
		if err := bad.validate(); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
	if err := (&options{vdevice: "2x-rtx4090-pcie4", profile: "cuda", repo: "."}).validate(); err == nil || !strings.Contains(err.Error(), "--vdevice replaces") {
		t.Fatal(err)
	}
	if got := engineName("", "/x/busy.yaml"); got != "sim:busy.yaml" {
		t.Fatal(got)
	}
}

func TestFaultScenarioPlans(t *testing.T) {
	o := &options{contextPrompt: 7900, longTokens: 512, concurrencyClients: 16, batchItems: 32, duration: time.Minute, vdevice: "2x-rtx4090-pcie4"}
	plans, err := plansFor(o, []string{"memory", "oom-recovery", "worker-crash", "slow-device"})
	if err != nil {
		t.Fatal(err)
	}
	if plans[0].Worker.OffloadMiB != 2 {
		t.Fatal("vdevice memory budget", plans[0].Worker.OffloadMiB)
	}
	dir := t.TempDir()
	for _, p := range plans[1:] {
		if want := map[bool]int{true: 1, false: 2}[p.Name == "worker-crash"]; len(p.Faults) != want || p.Requests != 8 {
			t.Fatalf("%s: %+v", p.Name, p)
		}
		path, err := writeFaultScenario(o.vdevice, filepath.Join(dir, p.Name), p)
		if err != nil {
			t.Fatal(err)
		}
		sc, err := vdevice.LoadFile(path)
		if err != nil || len(sc.Faults) != len(p.Faults) || sc.Name != "2x-rtx4090-pcie4+"+p.Name || len(sc.Nodes[0].Devices) != 2 {
			t.Fatal(sc, err)
		}
	}
	if !plans[2].Worker.Isolated || !strings.Contains(workerYAML("x", modelID, "/m.gguf", plans[2].Worker, 1), "isolation: worker") {
		t.Fatal("worker-crash must run isolated")
	}
	if plans[1].Faults[1].Device != "local/CUDA1" || plans[3].Faults[0].Factor != 0.25 {
		t.Fatalf("%+v %+v", plans[1].Faults, plans[3].Faults)
	}
	cpu := *o
	cpu.vdevice = "cpu-laptop-16g"
	if p, err := plansFor(&cpu, []string{"slow-device"}); err != nil || p[0].Faults[0].Device != "local/CPU" {
		t.Fatal(p, err)
	}
}
