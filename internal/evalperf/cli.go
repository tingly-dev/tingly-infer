package evalperf

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/atomicfile"
	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

// childConfig is written to a temporary file and passed to the re-executed
// measurement process.
type childConfig struct {
	Mode       string  `json:"mode"` // measure or probe
	Options    Options `json:"options"`
	ReadyPath  string  `json:"ready_path"`
	ResultPath string  `json:"result_path,omitempty"`
}

// readyInfo is written by the child immediately after Open returns so the
// parent can measure order-to-ready from process spawn.
type readyInfo struct {
	ReadyUnixNano int64   `json:"ready_unix_nano"`
	OpenMS        float64 `json:"open_ms"`
}

type flags struct {
	opts        Options
	lib         string
	vdevice     string
	engine      string
	concurrency string
	hardware    string
	out         string
	compare     string
	verbose     bool
	evalChild   string
}

// Main is the entry point used by `tingly-infer eval-perf`. It returns a
// process exit code.
func Main(args []string, stdout, stderr io.Writer) int {
	code, err := runCLI(args, stdout, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "eval-perf: "+err.Error())
		if code == 0 {
			code = 1
		}
		return code
	}
	return code
}

func parseFlags(args []string, stderr io.Writer) (flags, error) {
	var f flags
	fs := flag.NewFlagSet("eval-perf", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&f.opts.Model, "model", envOr("TINGLY_QWEN", ".local/qwen.gguf"), "trusted GGUF path (default $TINGLY_QWEN or .local/qwen.gguf; catalog default qwen2.5-0.5b)")
	fs.StringVar(&f.engine, "engine", EngineAuto, "inference engine: auto or llama (needs -lib; there is no pure-Go engine)")
	fs.StringVar(&f.lib, "lib", envOr("INFER_LIB", "auto"), "llama.cpp directory for -engine llama/auto; auto uses YZMA_LIB then lib/<version>/<target>; none disables (an explicit unusable path is an error for auto/llama)")
	fs.StringVar(&f.vdevice, "vdevice", "", "experimental: predict on simulated hardware, a vdevice profile (e.g. 2x-rtx4090-pcie4) or scenario file; reports engine sim and refuses to compare with real baselines")
	fs.IntVar(&f.opts.Threads, "threads", 8, "GOMAXPROCS and worker threads (1..8)")
	fs.IntVar(&f.opts.Context, "context", 2048, "context window per slot (128..8192)")
	fs.IntVar(&f.opts.Parallel, "parallel", 4, "parallel admission slots of the concurrency runtime (1..4)")
	fs.IntVar(&f.opts.CacheParallel, "cache-parallel", 1, "parallel admission slots of the prefix-cache runtime (1..4)")
	fs.IntVar(&f.opts.PrefixSlots, "prefix-slots", 2, "automatic prefix cache slots of the prefix-cache runtime (1..8)")
	fs.IntVar(&f.opts.Reps, "reps", 3, "recorded repetitions for cheap dimensions")
	fs.IntVar(&f.opts.LongReps, "long-reps", 2, "recorded repetitions for the 1024-token TTFT prompt")
	fs.IntVar(&f.opts.DecodeTokens, "decode-tokens", 32, "generated tokens for the decode throughput dimension")
	fs.IntVar(&f.opts.TTFTMaxTokens, "ttft-tokens", 16, "generated tokens per TTFT request")
	fs.StringVar(&f.concurrency, "concurrency", "1,2,4", "comma-separated concurrency levels (must include 1, max parallel)")
	fs.IntVar(&f.opts.ConcurrencyRounds, "concurrency-rounds", 2, "rounds per concurrency level")
	fs.DurationVar(&f.opts.StabilityDuration, "stability", 6*time.Second, "short stability run duration")
	fs.IntVar(&f.opts.SwitchColdReps, "switch-cold-reps", 2, "cold model-switch repetitions (each reopens the model)")
	fs.IntVar(&f.opts.ColdStartReps, "cold-start-reps", 2, fmt.Sprintf("fresh-process order-to-ready repetitions (1..%d)", maxColdStartReps))
	fs.DurationVar(&f.opts.Timeout, "timeout", 3*time.Minute, "per-request deadline")
	fs.DurationVar(&f.opts.MeasurementTimeout, "measurement-timeout", 0, "overall deadline shared by measure and cold-start probe children (0 derives from the workload and is capped at 30m; explicit 10s..24h overrides the cap)")
	fs.StringVar(&f.opts.Name, "name", "", "override the model name in the report and output filename")
	fs.StringVar(&f.hardware, "hardware", "", "override the generated hardware-engine-version-thread slug in the output filename")
	fs.BoolVar(&f.opts.SharedHost, "shared-host", true, "record in the fingerprint that the host is shared with other work")
	fs.StringVar(&f.opts.Scope, "scope", "eval-perf", "prefix-cache scope used by the cache-hit dimension")
	fs.StringVar(&f.out, "out", "", "report path (default eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json; - prints without writing)")
	fs.StringVar(&f.compare, "compare", "", "baseline report JSON to compare against after measuring")
	fs.BoolVar(&f.verbose, "verbose", false, "print measurement stages and child messages to stderr")
	fs.StringVar(&f.evalChild, "eval-child", "", "internal: run one child measurement from this config file")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: tingly-infer eval-perf [flags]")
		fmt.Fprintln(stderr, "measure local inference performance and write eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return f, err
	}
	if fs.NArg() > 0 {
		return f, fmt.Errorf("unexpected positional arguments: %s (eval-perf takes flags only; see -help)", strings.Join(fs.Args(), " "))
	}
	f.opts.Engine = f.engine
	levels, err := parseLevels(f.concurrency)
	if err != nil {
		return f, err
	}
	f.opts.Concurrency = levels
	f.opts.HardwareLabel = f.hardware
	return f, nil
}

func runCLI(args []string, stdout, stderr io.Writer) (int, error) {
	f, err := parseFlags(args, stderr)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0, nil
		}
		return 1, err
	}
	if f.evalChild != "" {
		if err := runChild(f.evalChild, stderr); err != nil {
			return 1, err
		}
		return 0, nil
	}

	// Resolve the engine/library before validation. An explicit library path
	// that is unusable is an error for auto/llama: silently falling back to
	// another engine would measure something different than the operator asked
	// for. There is no pure-Go fallback: without a library, auto is an error.
	opts := f.opts
	if f.vdevice != "" {
		if opts.Engine != EngineAuto && opts.Engine != EngineSim {
			return 1, fmt.Errorf("-vdevice replaces -engine %s: the simulated engine stands in for llama.cpp", opts.Engine)
		}
		abs, err := filepath.Abs(f.vdevice)
		if st, statErr := os.Stat(f.vdevice); statErr == nil && !st.IsDir() && err == nil {
			f.vdevice = abs // children run in another directory
		}
		opts.Engine, opts.VDevice = EngineSim, f.vdevice
	}
	switch opts.Engine {
	case EngineSim:
		opts.Library = ""
	case EngineAuto, EngineLlama:
		lib, err := resolveLib(f.lib)
		if err != nil {
			return 1, err
		}
		if opts.Engine == EngineAuto {
			if lib != "" {
				opts.Engine = EngineLlama
				opts.Library = lib
			} else {
				return 1, errors.New("performance needs a usable llama.cpp library (-lib or LLAMA_LIB) or -vdevice; there is no pure-Go engine")
			}
		} else {
			if lib == "" {
				return 1, errors.New("llama engine needs a usable library directory (-lib or YZMA_LIB)")
			}
			opts.Library = lib
		}
	default:
		return 1, fmt.Errorf("unknown engine %q: use auto, llama or sim", opts.Engine)
	}
	if err := opts.normalize(); err != nil {
		return 1, err
	}
	if st, err := os.Stat(opts.Model); err != nil {
		return 1, fmt.Errorf("model %q not found: the default catalog model is qwen2.5-0.5b; run `task example:qwen:fetch` or pass -model /path/to/model.gguf: %w", opts.Model, err)
	} else if !st.Mode().IsRegular() {
		return 1, fmt.Errorf("model %q is not a regular file", opts.Model)
	}

	// Read the baseline before measuring or writing anything: a stale or
	// invalid baseline should fail fast, and the comparison must use the
	// baseline bytes even if the new report is written afterwards.
	if f.out != "" && f.out != "-" && f.compare != "" && samePath(f.out, f.compare) {
		return 1, fmt.Errorf("refusing to overwrite compare baseline %s; pass -out to another path", f.compare)
	}
	var baseline *Report
	if f.compare != "" {
		base, err := ReadReport(f.compare)
		if err != nil {
			return 1, fmt.Errorf("compare %s: %w", f.compare, err)
		}
		if (base.Fingerprint.Engine == EngineSim) != (opts.Engine == EngineSim) {
			return 1, fmt.Errorf("compare %s: refusing to compare a simulated report with a real one (engines %s and %s)", f.compare, base.Fingerprint.Engine, opts.Engine)
		}
		baseline = &base
	}

	workDir, err := os.MkdirTemp("", "tingly-eval-perf-")
	if err != nil {
		return 1, err
	}
	defer os.RemoveAll(workDir)

	fmt.Fprintf(stderr, "eval-perf: measuring %s on %s engine (%d threads); this takes about a minute\n", opts.Model, opts.Engine, opts.Threads)
	deadline := time.Now().Add(measurementTimeout(opts))
	measureReady, orderMS, reportPtr, err := runMeasurementChild(opts, workDir, deadline, f.verbose, stderr)
	if err != nil {
		return 1, err
	}
	report := *reportPtr
	coldReps := []float64{orderMS}
	openReps := []float64{measureReady.OpenMS}
	for i := 1; i < opts.ColdStartReps; i++ {
		ready, probeOrder, err := runProbeChild(opts, workDir, i, deadline, f.verbose, stderr)
		if err != nil {
			return 1, err
		}
		coldReps = append(coldReps, probeOrder)
		openReps = append(openReps, ready.OpenMS)
	}
	report.Dimensions.ColdStart = ColdStart{
		Reps:           coldReps,
		OrderToReadyMS: statOf(coldReps),
		OpenReps:       openReps,
		OpenMS:         statOf(openReps),
	}
	if report.Fingerprint.Hardware.SharedHost {
		report.Notes = appendUnique(report.Notes, "host is shared: load average is recorded in fingerprint.hardware and varies with other work; timings drift with host load")
	}

	out, err := chooseOutputPath(f.out, f.compare, opts.HardwareLabel, report)
	if err != nil {
		return 1, err
	}
	fmt.Fprint(stdout, FormatTable(report))
	if out != "-" {
		if err := WriteReport(out, report); err != nil {
			return 1, fmt.Errorf("write %s: %w", out, err)
		}
		fmt.Fprintf(stdout, "\nwritten: %s\n", out)
	}
	if baseline != nil {
		fmt.Fprint(stdout, "\n")
		fmt.Fprint(stdout, FormatComparison(CompareReports(report, *baseline)))
	}
	return 0, nil
}

func runChild(configPath string, stderr io.Writer) error {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return err
	}
	var cfg childConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return fmt.Errorf("decode child config: %w", err)
	}
	opts := cfg.Options
	if err := opts.normalize(); err != nil {
		return err
	}
	runtime.GOMAXPROCS(opts.Threads)
	startLoad := bench.ReadLoadAvg()
	openStart := time.Now()
	rt, err := openMainRuntime(opts)
	if err != nil {
		return fmt.Errorf("open model: %w", err)
	}
	openMS := float64(time.Since(openStart)) / float64(time.Millisecond)
	ready := readyInfo{ReadyUnixNano: time.Now().UnixNano(), OpenMS: openMS}
	if err := writeJSONFile(cfg.ReadyPath, ready); err != nil {
		rt.Close()
		return err
	}
	if cfg.Mode == "probe" {
		return rt.Close()
	}
	info := rt.ModelInfo()
	status := rt.Status()

	progress := func(stage string) {
		if os.Getenv("EVAL_PERF_VERBOSE") != "" {
			fmt.Fprintf(stderr, "eval-perf: %s\n", stage)
		}
	}
	ctx := context.Background()
	dims, err := measureAll(ctx, rt, opts, progress)
	if err != nil {
		return err
	}
	endLoad := bench.ReadLoadAvg()
	date := time.Now().UTC().Format(time.RFC3339)
	report := Report{
		Schema:      Schema,
		GeneratedAt: date,
		Fingerprint: buildFingerprint(info, status, opts, startLoad, endLoad, date),
		Model:       modelInfoOf(info, opts.Model, opts.Name),
		Dimensions:  dims,
	}
	return writeJSONFile(cfg.ResultPath, report)
}

const (
	// maxMeasurementTimeout caps the workload-derived overall measurement
	// deadline shared by the measure child and cold-start probe children. The
	// default workload's worst-case sum is 176m36s (58 request windows x 3m,
	// 6s stability, 30s slack and one 2m probe child) while the actual default
	// run takes about 80s; capping at 30m keeps a stuck or oversized run from
	// blocking for hours while leaving ample headroom. -measurement-timeout
	// overrides the cap.
	maxMeasurementTimeout = 30 * time.Minute
	// minMeasurementTimeout and maxExplicitMeasurementTimeout bound an
	// explicit -measurement-timeout override.
	minMeasurementTimeout         = 10 * time.Second
	maxExplicitMeasurementTimeout = 24 * time.Hour
	// maxColdStartReps bounds fresh-process cold-start measurements so probe
	// children cannot multiply the run length without bound.
	maxColdStartReps = 10
	// defaultProbeTimeout is the per-probe child ceiling; probes also share the
	// overall measurement deadline so they can never outlive the run budget.
	defaultProbeTimeout = 2 * time.Minute
)

// measurementTimeout returns the overall deadline for a measurement run, shared
// by the measure child and the cold-start probe children. An explicit
// opts.MeasurementTimeout overrides the derived budget; otherwise the deadline
// is derived from the configured workload: every measurement request is
// bounded by opts.Timeout, so count the worst-case sequential request windows
// in measureAll plus the model open/close windows, the stability duration,
// the probe child windows and process startup slack. The derived value is
// capped at maxMeasurementTimeout so a large-but-valid configuration cannot
// silently balloon the deadline to hours.
func measurementTimeout(opts Options) time.Duration {
	if opts.MeasurementTimeout > 0 {
		return opts.MeasurementTimeout
	}
	derived := derivedMeasurementTimeout(opts)
	if derived > maxMeasurementTimeout {
		return maxMeasurementTimeout
	}
	return derived
}

// derivedMeasurementTimeout returns the uncapped workload-derived budget.
// Arithmetic saturates instead of overflowing, so extreme repetition counts or
// timeouts yield a value above the cap rather than a negative or tiny deadline.
func derivedMeasurementTimeout(opts Options) time.Duration {
	reps := int64(max(opts.Reps, 1))
	longReps := int64(max(opts.LongReps, 1))
	rounds := int64(max(opts.ConcurrencyRounds, 1))
	switchCold := int64(max(opts.SwitchColdReps, 1))
	levels := int64(len(opts.Concurrency))
	if levels == 0 {
		levels = int64(len(DefaultOptions().Concurrency))
	}
	longTargets := int64(0)
	for _, target := range uniquePromptTargets(opts) {
		if target >= concurrencyPromptTarget {
			longTargets++
		}
	}
	// Calibration: the 16-token point retries up to 4 times after its first
	// probe, one base probe, and up to 4 passes for each long prompt target.
	windows := satAddInt64(6, satMulInt64(4, longTargets))
	windows = satAddInt64(windows, 1) // warm-up
	windows = satAddInt64(windows, satAddInt64(satMulInt64(2, reps), longReps))
	windows = satAddInt64(windows, reps) // decode
	windows = satAddInt64(windows, satMulInt64(levels, rounds))
	windows = satAddInt64(windows, 1) // stability's final in-flight request
	windows = satAddInt64(windows, reps)
	windows = satAddInt64(windows, switchCold)
	windows = satAddInt64(windows, satMulInt64(4, reps))
	windows = satAddInt64(windows, satAddInt64(2, switchCold))
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = DefaultOptions().Timeout
	}
	stability := opts.StabilityDuration
	if stability < 0 {
		stability = 0
	}
	budget := satMulDuration(windows, timeout)
	budget = satAddDuration(budget, stability)
	probes := int64(max(opts.ColdStartReps, 1) - 1)
	budget = satAddDuration(budget, satMulDuration(probes, defaultProbeTimeout))
	return satAddDuration(budget, 30*time.Second)
}

func satAddInt64(a, b int64) int64 {
	if a < 0 {
		a = 0
	}
	if b < 0 {
		b = 0
	}
	if a > math.MaxInt64-b {
		return math.MaxInt64
	}
	return a + b
}

func satMulInt64(a, b int64) int64 {
	if a <= 0 || b <= 0 {
		return 0
	}
	if a > math.MaxInt64/b {
		return math.MaxInt64
	}
	return a * b
}

func satAddDuration(a, b time.Duration) time.Duration {
	if a < 0 {
		a = 0
	}
	if b < 0 {
		b = 0
	}
	if a > time.Duration(math.MaxInt64)-b {
		return time.Duration(math.MaxInt64)
	}
	return a + b
}

func satMulDuration(n int64, d time.Duration) time.Duration {
	if n <= 0 || d <= 0 {
		return 0
	}
	if d > time.Duration(math.MaxInt64)/time.Duration(n) {
		return time.Duration(math.MaxInt64)
	}
	return time.Duration(n) * d
}

// childTimeoutError marks a child killed by its deadline so callers can add
// an actionable hint about which flags or override control the budget.
type childTimeoutError struct {
	name    string
	timeout time.Duration
	runErr  error
	reason  string
}

func (e *childTimeoutError) Error() string {
	msg := fmt.Sprintf("eval-perf %s child: %v: child exceeded %s", e.name, e.runErr, e.timeout)
	if e.reason != "" {
		msg += ": " + e.reason
	}
	return msg
}

func (e *childTimeoutError) Unwrap() error { return e.runErr }

// remainingBudget returns the timeout for one child launched inside the shared
// overall measurement deadline: nominal when it is shorter than the remaining
// budget, otherwise the remaining budget. A non-positive nominal means the
// child may use the whole remaining budget.
func remainingBudget(deadline time.Time, nominal time.Duration) (time.Duration, error) {
	return remainingBudgetAt(time.Now(), deadline, nominal)
}

func remainingBudgetAt(now, deadline time.Time, nominal time.Duration) (time.Duration, error) {
	remaining := deadline.Sub(now)
	if remaining <= 0 {
		return 0, errors.New("overall measurement deadline exceeded")
	}
	if nominal > 0 && nominal < remaining {
		return nominal, nil
	}
	return remaining, nil
}

func runMeasurementChild(opts Options, workDir string, deadline time.Time, verbose bool, stderr io.Writer) (readyInfo, float64, *Report, error) {
	timeout, err := remainingBudget(deadline, 0)
	if err != nil {
		return readyInfo{}, 0, nil, fmt.Errorf("measure child: %w (pass -measurement-timeout to raise the overall budget)", err)
	}
	readyPath := filepath.Join(workDir, "measure-ready.json")
	resultPath := filepath.Join(workDir, "measure-result.json")
	cfg := childConfig{Mode: "measure", Options: opts, ReadyPath: readyPath, ResultPath: resultPath}
	ready, orderMS, err := spawnChild(cfg, opts, workDir, "measure", timeout, verbose, stderr)
	if err != nil {
		var timeoutErr *childTimeoutError
		if errors.As(err, &timeoutErr) {
			hint := "reducing -reps, -long-reps, -concurrency-rounds, -timeout, -stability, -switch-cold-reps or -cold-start-reps"
			if opts.MeasurementTimeout <= 0 {
				if derived := derivedMeasurementTimeout(opts); derived > maxMeasurementTimeout {
					return readyInfo{}, 0, nil, fmt.Errorf("%w (derived measurement budget %s exceeds the %s cap; pass -measurement-timeout to raise the deadline, or reduce flags such that the derived budget falls under the cap: %s)", err, derived, maxMeasurementTimeout, hint)
				}
			}
			return readyInfo{}, 0, nil, fmt.Errorf("%w (pass -measurement-timeout to adjust the deadline, or consider %s)", err, hint)
		}
		return readyInfo{}, 0, nil, err
	}
	data, err := os.ReadFile(resultPath)
	if err != nil {
		return readyInfo{}, 0, nil, fmt.Errorf("read child result: %w", err)
	}
	report, err := ParseReport(data)
	if err != nil {
		return readyInfo{}, 0, nil, err
	}
	return ready, orderMS, &report, nil
}

func runProbeChild(opts Options, workDir string, index int, deadline time.Time, verbose bool, stderr io.Writer) (readyInfo, float64, error) {
	timeout, err := remainingBudget(deadline, defaultProbeTimeout)
	if err != nil {
		return readyInfo{}, 0, fmt.Errorf("probe-%d child: %w (reduce -cold-start-reps or pass -measurement-timeout to raise the overall budget)", index, err)
	}
	readyPath := filepath.Join(workDir, fmt.Sprintf("probe-%d-ready.json", index))
	cfg := childConfig{Mode: "probe", Options: opts, ReadyPath: readyPath}
	ready, orderMS, err := spawnChild(cfg, opts, workDir, fmt.Sprintf("probe-%d", index), timeout, verbose, stderr)
	if err != nil {
		var timeoutErr *childTimeoutError
		if errors.As(err, &timeoutErr) {
			return readyInfo{}, 0, fmt.Errorf("%w (reduce -cold-start-reps to skip probe children or pass -measurement-timeout to raise the overall budget)", err)
		}
		return readyInfo{}, 0, err
	}
	return ready, orderMS, nil
}

// lockedBuffer is a bytes.Buffer safe for concurrent writers. The child's
// stdout and stderr are copied by separate goroutines, and verbose mode tees
// stderr through a MultiWriter, so both streams can write concurrently.
type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func spawnChild(cfg childConfig, opts Options, workDir, name string, timeout time.Duration, verbose bool, stderr io.Writer) (readyInfo, float64, error) {
	cfgPath := filepath.Join(workDir, name+"-config.json")
	data, err := json.Marshal(cfg)
	if err != nil {
		return readyInfo{}, 0, err
	}
	if err := atomicfile.WriteFile(cfgPath, data, 0o600); err != nil {
		return readyInfo{}, 0, err
	}
	self, err := os.Executable()
	if err != nil {
		return readyInfo{}, 0, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, self, "eval-perf", "-eval-child", cfgPath)
	cmd.Env = append(os.Environ(), "GOMAXPROCS="+strconv.Itoa(opts.Threads))
	if verbose {
		cmd.Env = append(cmd.Env, "EVAL_PERF_VERBOSE=1")
	}
	var out lockedBuffer
	cmd.Stdout = &out
	if verbose {
		cmd.Stderr = io.MultiWriter(&out, stderr)
	} else {
		cmd.Stderr = &out
	}
	start := time.Now()
	runErr := cmd.Run()
	if runErr != nil {
		reason := tail(strings.TrimSpace(out.String()), 600)
		if ctx.Err() == context.DeadlineExceeded {
			return readyInfo{}, 0, &childTimeoutError{name: name, timeout: timeout, runErr: runErr, reason: reason}
		}
		return readyInfo{}, 0, fmt.Errorf("eval-perf %s child: %w: %s", name, runErr, reason)
	}
	readyData, err := os.ReadFile(cfg.ReadyPath)
	if err != nil {
		return readyInfo{}, 0, fmt.Errorf("read ready file: %w", err)
	}
	var ready readyInfo
	if err := json.Unmarshal(readyData, &ready); err != nil {
		return readyInfo{}, 0, fmt.Errorf("decode ready file: %w", err)
	}
	orderMS := float64(time.Unix(0, ready.ReadyUnixNano).Sub(start)) / float64(time.Millisecond)
	if orderMS < 0 {
		orderMS = 0
	}
	return ready, orderMS, nil
}

// chooseOutputPath resolves the report path. An auto-generated path that
// would overwrite the comparison baseline is redirected to the ignored
// .local/eval-perf/ directory; an explicit -out that collides is refused so
// the baseline is never silently destroyed.
func chooseOutputPath(explicit, compare, hardwareLabel string, report Report) (string, error) {
	out := explicit
	if out == "" {
		if hardwareLabel != "" {
			out = fmt.Sprintf("eval/perf/%s.%s.json", safeName(report.Model.Name), safeName(hardwareLabel))
		} else {
			out = DefaultOutputPath(report)
		}
		if compare != "" && samePath(out, compare) {
			out = filepath.Join(".local", "eval-perf", filepath.Base(out))
		}
	}
	if out != "-" && compare != "" && samePath(out, compare) {
		return "", fmt.Errorf("refusing to overwrite compare baseline %s; pass -out to another path", compare)
	}
	return out, nil
}

func samePath(a, b string) bool {
	absA, errA := filepath.Abs(a)
	absB, errB := filepath.Abs(b)
	if errA == nil && errB == nil && filepath.Clean(absA) == filepath.Clean(absB) {
		return true
	}
	stA, errA := os.Stat(a)
	stB, errB := os.Stat(b)
	return errA == nil && errB == nil && os.SameFile(stA, stB)
}

func writeJSONFile(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return writeFile(path, append(data, '\n'))
}

func appendUnique(list []string, value string) []string {
	for _, s := range list {
		if s == value {
			return list
		}
	}
	return append(list, value)
}

func parseLevels(s string) ([]int, error) {
	seen := map[int]bool{}
	var levels []int
	for _, field := range strings.Split(s, ",") {
		field = strings.TrimSpace(field)
		if field == "" {
			continue
		}
		n, err := strconv.Atoi(field)
		if err != nil || n < 1 || n > 4 {
			return nil, fmt.Errorf("invalid concurrency level %q: use comma-separated values 1..4", field)
		}
		if seen[n] {
			return nil, fmt.Errorf("duplicate concurrency level %d", n)
		}
		seen[n] = true
		levels = append(levels, n)
	}
	if len(levels) == 0 {
		return nil, errors.New("no concurrency levels selected")
	}
	if !seen[1] {
		return nil, errors.New("concurrency levels must include 1 as the degradation baseline")
	}
	return levels, nil
}

// resolveLib mirrors script/bench: explicit path first, then YZMA_LIB, then
// the managed lib/<version>/<os>-<arch>-* pack (CPU first). An explicit path
// that is not a usable directory returns an error naming the path instead of
// falling back to the auto search.
func resolveLib(value string) (string, error) {
	if value == "none" {
		return "", nil
	}
	if value != "" && value != "auto" {
		if usableDir(value) {
			return value, nil
		}
		return "", fmt.Errorf("llama.cpp library directory %q is not usable: expected an existing directory (use -lib auto for auto-detection or -lib none to disable)", value)
	}
	if env := os.Getenv("YZMA_LIB"); usableDir(env) {
		return env, nil
	}
	pattern := filepath.Join("lib", llamapack.Version, runtime.GOOS+"-"+runtime.GOARCH+"-*")
	dirs, _ := filepath.Glob(pattern)
	sort.Strings(dirs)
	for _, dir := range dirs {
		if strings.HasSuffix(dir, "-cpu") && usableDir(dir) {
			return dir, nil
		}
	}
	for _, dir := range dirs {
		if usableDir(dir) {
			return dir, nil
		}
	}
	return "", nil
}

func usableDir(dir string) bool {
	if dir == "" {
		return false
	}
	st, err := os.Stat(dir)
	return err == nil && st.IsDir()
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
