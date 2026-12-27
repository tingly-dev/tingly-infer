package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Limits mirrored from internal/runtime/capacity.go and internal/server/http.go.
// They are duplicated here (instead of importing runtime internals) so the
// script states the contract it tests and can explain which knob was hit
// before a worker is even started.
const (
	maxTokenPositions = 8192
	maxParallel       = 4
	minContext        = 128
	maxContext        = 8192
	maxSessions       = 8
	maxQueue          = 128
	maxQueueTimeout   = time.Minute
	maxBatchItems     = 1024
	maxBatchBytes     = 1 << 20
	maxTextBytes      = 32 << 10

	// workspaceMiB mirrors runtime.WorkspaceMiB: a conservative admission
	// guess charged per context for native scratch memory. KV per token is
	// estimated at 32 KiB for the host-memory guard; that is roughly 2.7x the
	// Qwen2.5-0.5B f16 KV size (12 KiB/token) and errs on the safe side.
	workspaceMiB      = 256
	guardKVBytesToken = 32 << 10
	guardHeadroom     = 512 << 20
)

// WorkerConfig is the runtime configuration one scenario launches a worker
// with. It translates directly into an InferenceService YAML plus a few
// process-level CLI flags that YAML does not expose globally (KV offload).
type WorkerConfig struct {
	Context             int           `json:"context"`
	Parallel            int           `json:"parallel"`
	Queue               int           `json:"queue"`
	QueueTimeout        time.Duration `json:"-"`
	QueueTimeoutMS      int64         `json:"queue_timeout_ms"`
	Sessions            int           `json:"sessions"`
	SessionTTL          time.Duration `json:"-"`
	SessionTTLMS        int64         `json:"session_ttl_ms,omitempty"`
	OffloadMiB          int           `json:"kv_offload_mib,omitempty"`
	OffloadDiskMiB      int           `json:"kv_offload_disk_mib,omitempty"`
	OffloadHostLimitMiB int           `json:"kv_offload_host_limit_mib,omitempty"`
	RequestRing         int           `json:"request_ring"`
	ServerTimeout       time.Duration `json:"-"`
	ServerTimeoutMS     int64         `json:"server_timeout_ms"`
	// VDevice runs the worker on simulated hardware (a vdevice profile or
	// scenario file) instead of llama.cpp.
	VDevice string `json:"vdevice,omitempty"`
	// Isolated runs the model in a supervised worker process.
	Isolated bool `json:"isolated,omitempty"`
}

// scenarioConfig is the report-facing description of one scenario's limits
// and workload sizing. The embedded WorkerConfig flattens into the JSON
// object, so config.context, config.parallel and friends sit next to the
// workload fields.
type scenarioConfig struct {
	WorkerConfig
	TokenPositions     int   `json:"token_positions"`
	PromptTargetTokens int   `json:"prompt_target_tokens,omitempty"`
	MaxTokens          int   `json:"max_tokens,omitempty"`
	Clients            int   `json:"clients,omitempty"`
	BatchItems         int   `json:"batch_items,omitempty"`
	DurationMS         int64 `json:"duration_ms,omitempty"`
}

// validateCapacity mirrors runtime.ValidateCapacity for chat instances
// without prefix slots (HTTP requests cannot carry a prefix Scope unless
// trusted identity is on; the limit suite uses explicit sessions instead).
func validateCapacity(context, parallel, sessions, prefixSlots int) error {
	if parallel < 1 || parallel > maxParallel {
		return fmt.Errorf("parallel=%d: knob parallel must be 1..%d", parallel, maxParallel)
	}
	if context < minContext || context > maxContext {
		return fmt.Errorf("context=%d: knob context must be %d..%d", context, minContext, maxContext)
	}
	if sessions < 0 || sessions > maxSessions {
		return fmt.Errorf("sessions=%d: knob sessions must be 0..%d", sessions, maxSessions)
	}
	if prefixSlots < 0 || prefixSlots > 8 {
		return fmt.Errorf("prefix slots=%d: knob prefixSlots must be 0..8", prefixSlots)
	}
	positions := parallel + sessions + prefixSlots
	if positions*context > maxTokenPositions {
		return fmt.Errorf(
			"token positions %d exceed the %d-token budget: (parallel %d + sessions %d + prefix slots %d) * context %d; lower context, parallel, sessions or prefix slots (knobs: context, parallel, sessions)",
			positions*context, maxTokenPositions, parallel, sessions, prefixSlots, context)
	}
	return nil
}

func (c WorkerConfig) validate() error {
	if err := validateCapacity(c.Context, c.Parallel, c.Sessions, 0); err != nil {
		return err
	}
	if c.Queue < 0 || c.Queue > maxQueue {
		return fmt.Errorf("queue=%d: knob queue must be 0..%d", c.Queue, maxQueue)
	}
	if c.QueueTimeout <= 0 || c.QueueTimeout > maxQueueTimeout {
		return fmt.Errorf("queueTimeout=%s: knob queueTimeout must be in (0, %s]", c.QueueTimeout, maxQueueTimeout)
	}
	if c.ServerTimeout <= 0 {
		return fmt.Errorf("server timeout must be positive")
	}
	if c.RequestRing < 1 {
		return fmt.Errorf("request ring must be at least 1 so the limit report can read queue waits and TTFT")
	}
	if c.OffloadMiB < 0 || c.OffloadDiskMiB < 0 || c.OffloadHostLimitMiB < 0 {
		return fmt.Errorf("offload budgets must not be negative (knobs: kv_offload_mib, kv_offload_disk_mib, kv_offload_host_limit_mib)")
	}
	if c.OffloadMiB > 0 && c.Sessions == 0 {
		return fmt.Errorf("KV offload requires sessions or prefix slots; set sessions > 0 (knobs: sessions, kv_offload_mib)")
	}
	return nil
}

// footprint is the host-memory estimate used by the pre-flight OOM guard.
type footprint struct {
	Contexts       int    `json:"contexts"`
	WeightsBytes   int64  `json:"weights_bytes"`
	KVBytes        uint64 `json:"kv_bytes"`
	WorkspaceBytes uint64 `json:"workspace_bytes"`
	TotalBytes     uint64 `json:"total_bytes"`
}

func estimateFootprint(modelBytes int64, context, parallel, sessions, prefixSlots int, kvPerToken uint64) footprint {
	contexts := parallel + sessions + prefixSlots
	if contexts < 1 {
		contexts = 1
	}
	padded := (context + 255) &^ 255
	kv := uint64(padded) * kvPerToken * uint64(contexts)
	workspace := uint64(workspaceMiB) << 20 * uint64(contexts)
	var weights uint64
	if modelBytes > 0 {
		weights = uint64(modelBytes)
	}
	return footprint{
		Contexts:       contexts,
		WeightsBytes:   int64(weights),
		KVBytes:        kv,
		WorkspaceBytes: workspace,
		TotalBytes:     weights + kv + workspace,
	}
}

// checkHostBudget refuses a scenario whose estimated peak exceeds the safe
// share of currently available host memory. An unknown available amount
// (availableBytes == 0, for example on platforms without /proc/meminfo) skips
// the check instead of guessing.
func checkHostBudget(scenario string, fp footprint, availableBytes, totalBytes uint64) error {
	if availableBytes == 0 {
		return nil
	}
	safe := availableBytes * 3 / 4
	if availableBytes > guardHeadroom {
		if byHeadroom := availableBytes - guardHeadroom; byHeadroom < safe {
			safe = byHeadroom
		}
	}
	if fp.TotalBytes <= safe {
		return nil
	}
	return fmt.Errorf(
		"scenario %s refused to protect the host: estimated footprint %.0f MiB (weights %.0f + KV %.0f + workspace %.0f) exceeds safe budget %.0f MiB (MemAvailable %.0f of %.0f MiB); lower context/parallel/sessions or free memory (knobs: context, parallel, sessions)",
		scenario, mib(float64(fp.TotalBytes)), mib(float64(fp.WeightsBytes)), mib(float64(fp.KVBytes)),
		mib(float64(fp.WorkspaceBytes)), mib(float64(safe)), mib(float64(availableBytes)), mib(float64(totalBytes)))
}

// denseWords are short words that the Qwen tokenizer maps to exactly one token
// each, with a trailing space included in the next token. They are dense
// enough (about 2.9 bytes per token) to fit a ~7900-token prompt under the
// HTTP request's 32 KiB text limit while remaining readable to the tokenizer.
var denseWords = []string{"a", "in", "of", "to", "on", "at", "is", "it", "by", "as", "or", "up", "no", "so"}

func densePrompt(words int) string {
	if words < 1 {
		words = 1
	}
	var b strings.Builder
	b.Grow(words * 3)
	for i := range words {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(denseWords[i%len(denseWords)])
	}
	b.WriteByte('.')
	return b.String()
}

// fitPromptWords solves the linear token model p(w) = overhead + slope*w from
// two calibration probes and returns the word count closest to target. The
// result is checked against the HTTP text limit by the caller.
func fitPromptWords(target int, probeA, probeB, wordsA, wordsB int) (words int, slope, overhead float64, err error) {
	if wordsB <= wordsA || probeB <= probeA {
		return 0, 0, 0, fmt.Errorf("prompt calibration probes are not increasing (words %d..%d, tokens %d..%d)", wordsA, wordsB, probeA, probeB)
	}
	slope = float64(probeB-probeA) / float64(wordsB-wordsA)
	if slope <= 0 {
		return 0, 0, 0, fmt.Errorf("prompt calibration produced non-positive slope %.3f tokens/word", slope)
	}
	overhead = float64(probeA) - slope*float64(wordsA)
	if overhead < 0 {
		overhead = 0
	}
	words = int(math.Round((float64(target) - overhead) / slope))
	if words < 1 {
		words = 1
	}
	return words, slope, overhead, nil
}

// workerYAML renders the InferenceService file for one scenario. Offload
// options are process-level runtime flags in this codebase, so they are
// passed on the worker command line rather than written here.
func workerYAML(name, modelID, modelPath string, c WorkerConfig, port int) string {
	var b strings.Builder
	fmt.Fprintf(&b, `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: %s
spec:
  server:
    port: %d
    timeout: %s
    drainTimeout: 15s
    requestRing: %d
  runtime:
    context: %d
    parallel: %d
    queue: %d
    queueTimeout: %s
    sessions: %d
`, yamlQuote(name), port, c.ServerTimeout, c.RequestRing, c.Context, c.Parallel, c.Queue, c.QueueTimeout, c.Sessions)
	if c.VDevice != "" && c.Parallel > 1 {
		// Simulated devices stand in for llama.cpp on a GPU, which needs
		// batching for parallel requests.
		b.WriteString("    batch: true\n")
	}
	if c.Sessions > 0 && c.SessionTTL > 0 {
		fmt.Fprintf(&b, "    sessionTTL: %s\n", c.SessionTTL)
	}
	if c.Isolated {
		b.WriteString("    isolation: worker\n")
	}
	fmt.Fprintf(&b, `  models:
    - id: %s
      path: %s
      lifecycle:
        preload: true
`, yamlQuote(modelID), yamlQuote(modelPath))
	return b.String()
}

func yamlQuote(s string) string {
	return strconv.Quote(s)
}

// workerArgs builds the worker command line for one scenario. With lib empty
// the worker resolves llama.cpp itself (-lib auto: YZMA_LIB or the managed
// lib/ pack); otherwise lib is passed through, and the profile baked into the
// binary selects the device. A VDevice replaces both with the simulated
// engine on that profile or scenario and runs with -lib none.
func workerArgs(cfgPath string, port int, lib, offloadDir string, c WorkerConfig) []string {
	// Bind loopback explicitly: TINGLY_INFER_HOST in the caller's shell must
	// not move the listener away from the address the driver connects to.
	args := []string{"-config", cfgPath, "-host", "127.0.0.1", "-port", strconv.Itoa(port)}
	switch {
	case c.VDevice != "":
		args = append(args, "-lib", "none")
	case lib != "":
		args = append(args, "-lib", lib)
	default:
		args = append(args, "-lib", "auto")
	}
	if c.VDevice != "" {
		args = append(args, "-vdevice", c.VDevice)
	}
	if c.OffloadMiB > 0 {
		args = append(args, "-kv-offload-mib", strconv.Itoa(c.OffloadMiB))
		if c.OffloadDiskMiB > 0 && offloadDir != "" {
			args = append(args, "-kv-offload-disk-mib", strconv.Itoa(c.OffloadDiskMiB), "-kv-offload-dir", offloadDir)
		}
		if c.OffloadHostLimitMiB > 0 {
			args = append(args, "-kv-offload-host-limit-mib", strconv.Itoa(c.OffloadHostLimitMiB))
		}
	}
	return args
}

// hostMemory reads 64-bit Linux /proc/meminfo totals. It returns zeros when
// the file is unavailable (non-Linux or restricted procfs), which disables
// the pre-flight memory guard rather than refusing every run.
func hostMemory() (total, available uint64) {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0, 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		v, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			total = v << 10
		case "MemAvailable:":
			available = v << 10
		}
	}
	return total, available
}

func hostCPUModel() string {
	f, err := os.Open("/proc/cpuinfo")
	if err != nil {
		return ""
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if k, v, ok := strings.Cut(line, ":"); ok && strings.TrimSpace(k) == "model name" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

func hostLoadAvg() []float64 {
	data, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return nil
	}
	fields := strings.Fields(string(data))
	if len(fields) < 3 {
		return nil
	}
	out := make([]float64, 0, 3)
	for _, f := range fields[:3] {
		v, err := strconv.ParseFloat(f, 64)
		if err != nil {
			return nil
		}
		out = append(out, v)
	}
	return out
}

// detectGPU reports whether a local accelerator device node is visible. The
// limit suite never assumes a GPU: without one it sizes for CPU and says so.
func detectGPU() string {
	for _, pattern := range []string{"/dev/nvidia[0-9]*", "/dev/kfd", "/dev/dri/renderD*"} {
		matches, _ := filepath.Glob(pattern)
		if len(matches) > 0 {
			return strings.Join(matches, ",")
		}
	}
	return "none detected"
}

func mib(v float64) float64 { return v / (1 << 20) }
