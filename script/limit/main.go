// Command limit drives a real tingly-infer worker through the runtime's
// configured limits and reports where it breaks or degrades.
//
// It covers a near-8192-token prompt with the full remaining output budget
// (context), parallel=4 queue=8 with 16 concurrent streaming clients
// (concurrency), a 512-token stream plus a mid-stream cancellation (long), a
// 32-item /v1/batches request with count/body boundary probes (batch), tight
// KV offload budgets forcing eviction, spill and restore (memory), and all of
// them together for a bounded duration (mixed).
//
// Each scenario launches its own worker with a generated InferenceService
// YAML, records TTFT, decode rate, queue waits, peak RSS, 429s, admission
// counters and offload metrics, and checks the worker returns to idle and
// exits cleanly. Failures name the limit that was hit and the config knob to
// change. Results are saved as report.json and summary.txt under
// .local/limit/<timestamp>/.
//
//	CGO_ENABLED=0 go run ./script/limit
//	CGO_ENABLED=0 go run ./script/limit --only context,long --context-prompt 7900
//	CGO_ENABLED=0 go run ./script/limit --list
//
// The tool builds ./cmd/tingly-infer unless --bin names an existing binary.
// The worker runs llama.cpp: --lib names the runtime (default auto: YZMA_LIB
// or the managed lib/ pack) and --profile cuda|metal|amd selects a GPU build.
// --vdevice runs the simulated engine instead and needs no native library.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/vdevice"
)

type options struct {
	model              string
	lib                string
	vdevice            string
	bin                string
	repo               string
	out                string
	profile            string
	only               string
	list               bool
	dryRun             bool
	duration           time.Duration
	seed               uint64
	port               int
	contextPrompt      int
	longTokens         int
	concurrencyClients int
	batchItems         int
	excludeDigest      bool
	stdout             io.Writer
	stderr             io.Writer
}

func defaultModel() string {
	if v := os.Getenv("TINGLY_QWEN"); v != "" {
		return v
	}
	return filepath.Join(".local", "qwen.gguf")
}

func parseFlags(args []string, stdout, stderr io.Writer) (*options, error) {
	o := &options{stdout: stdout, stderr: stderr}
	fs := flag.NewFlagSet("limit", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&o.model, "model", defaultModel(), "chat GGUF (default $TINGLY_QWEN or .local/qwen.gguf)")
	fs.StringVar(&o.lib, "lib", "", "llama.cpp runtime directory passed to the worker (default auto: YZMA_LIB or the managed lib/ pack)")
	fs.StringVar(&o.vdevice, "vdevice", "", "run the worker on simulated hardware: a vdevice profile (e.g. 2x-rtx4090-pcie4) or scenario file; excludes --lib")
	fs.StringVar(&o.bin, "bin", "", "existing worker binary (default: build ./cmd/tingly-infer)")
	fs.StringVar(&o.repo, "repo", ".", "repository root for the worker and generated files")
	fs.StringVar(&o.out, "out", "", "output directory (default .local/limit/<timestamp>)")
	fs.StringVar(&o.profile, "profile", "cpu", "worker build profile: cpu, cuda, metal or amd")
	fs.StringVar(&o.only, "only", "", "comma-separated scenarios (default: all of context,concurrency,long,batch,memory,mixed)")
	fs.BoolVar(&o.list, "list", false, "list scenarios, their knobs and defaults, then exit")
	fs.BoolVar(&o.dryRun, "dry-run", false, "print the generated configs and worker commands, then exit")
	fs.DurationVar(&o.duration, "duration", 60*time.Second, "bounded duration of the mixed scenario")
	fs.Uint64Var(&o.seed, "seed", 1, "reserved for deterministic prompt variation")
	fs.IntVar(&o.port, "port", 0, "worker port (0 chooses a free loopback port; every scenario gets its own worker)")
	fs.IntVar(&o.contextPrompt, "context-prompt", 7900, "target prompt tokens for the context scenario (must fit 8192 tokens and 32 KiB of text)")
	fs.IntVar(&o.longTokens, "long-tokens", 512, "max_tokens for the long streaming scenario (512..1024 recommended)")
	fs.IntVar(&o.concurrencyClients, "concurrency-clients", 16, "concurrent streaming clients for the concurrency scenario (default exceeds parallel+queue=12)")
	fs.IntVar(&o.batchItems, "batch-items", 32, "items in the batch scenario (1..1024)")
	fs.BoolVar(&o.excludeDigest, "no-digest", false, "skip whole-file SHA-256 of the model in the report fingerprint")
	if err := fs.Parse(args); err != nil {
		return nil, err
	}
	return o, nil
}

func (o *options) validate() error {
	if o.vdevice != "" {
		if o.lib != "" || o.profile != "cpu" {
			return errors.New("--vdevice replaces --lib and --profile: the simulated engine needs no llama.cpp runtime")
		}
		if st, err := os.Stat(o.vdevice); err == nil && !st.IsDir() {
			if o.vdevice, err = filepath.Abs(o.vdevice); err != nil {
				return err
			}
		}
		if _, err := vdevice.LoadFile(o.vdevice); err != nil {
			return err
		}
	}
	switch o.profile {
	case "cpu", "cuda", "metal", "amd":
	default:
		return fmt.Errorf("profile %q must be cpu, cuda, metal or amd", o.profile)
	}
	if o.profile != "cpu" && o.lib == "" {
		return fmt.Errorf("profile %s requires --lib pointing at the matching llama.cpp directory", o.profile)
	}
	if o.port < 0 || o.port > 65535 {
		return fmt.Errorf("port %d must be 0..65535", o.port)
	}
	if st, err := os.Stat(o.repo); err != nil || !st.IsDir() {
		return fmt.Errorf("repo %s is not a directory", o.repo)
	}
	if o.lib != "" && !o.dryRun {
		abs, err := filepath.Abs(o.lib)
		if err != nil {
			return err
		}
		st, err := os.Stat(abs)
		if err != nil {
			return fmt.Errorf("lib %s: %w", abs, err)
		}
		if !st.IsDir() {
			return fmt.Errorf("lib %s is not a directory", abs)
		}
		o.lib = abs
	}
	return nil
}

func printScenarioList(w io.Writer) {
	fmt.Fprintln(w, "SCENARIO     KNOBS                                                          DESCRIPTION")
	for _, d := range scenarioDefs {
		fmt.Fprintf(w, "%-12s %-62s %s\n", d.Name, d.Knobs, d.Description)
	}
	fmt.Fprintln(w, "\ndefault: the six real scenarios, plus the fault scenarios with --vdevice. Use --only context,long to select a subset.")
}

type runner struct {
	o          *options
	bin        string
	outDir     string
	model      string
	modelBytes int64
	host       HostFingerprint
}

func run(args []string, stdout, stderr io.Writer) error {
	o, err := parseFlags(args, stdout, stderr)
	if err != nil {
		return err
	}
	if o.list {
		printScenarioList(stdout)
		return nil
	}
	if err := o.validate(); err != nil {
		return err
	}
	names, err := parseScenarioList(o.only, o.vdevice != "")
	if err != nil {
		return err
	}
	plans, err := plansFor(o, names)
	if err != nil {
		return err
	}
	for i := range plans {
		plans[i].Worker.VDevice = o.vdevice
		plans[i].Config.VDevice = o.vdevice
	}

	modelAbs, err := filepath.Abs(o.model)
	if err != nil {
		return err
	}
	var modelBytes int64
	if st, statErr := os.Stat(modelAbs); statErr == nil {
		if !st.Mode().IsRegular() {
			return fmt.Errorf("model %s is not a regular file", modelAbs)
		}
		modelBytes = st.Size()
	} else if !o.dryRun {
		return fmt.Errorf("model %s: %w", modelAbs, statErr)
	}
	ramTotal, ramAvail := hostMemory()
	if !o.dryRun {
		for _, p := range plans {
			fp := estimateFootprint(modelBytes, p.Worker.Context, p.Worker.Parallel, p.Worker.Sessions, 0, guardKVBytesToken)
			if err := checkHostBudget(p.Name, fp, ramAvail, ramTotal); err != nil {
				return err
			}
		}
	}
	if o.dryRun {
		for _, p := range plans {
			port := o.port
			if port == 0 {
				port = 18191
			}
			offloadDir := filepath.Join(".local", "limit", "dry-run", p.Name, "offload")
			fmt.Fprintf(stdout, "=== %s ===\n%s", p.Name, workerYAML(p.Name, modelID, modelAbs, p.Worker, port))
			fmt.Fprintf(stdout, "cmd: tingly-infer %s\n\n", strings.Join(workerArgs("<service.yaml>", port, o.lib, offloadDir, p.Worker), " "))
		}
		return nil
	}

	started := time.Now()
	outDir := o.out
	if outDir == "" {
		outDir = filepath.Join(".local", "limit", started.Format("20060102-150405"))
	}
	outDir, err = filepath.Abs(outDir)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	for i, p := range plans {
		if len(p.Faults) == 0 {
			continue
		}
		path, err := writeFaultScenario(o.vdevice, filepath.Join(outDir, p.Name), p)
		if err != nil {
			return fmt.Errorf("scenario %s: %w", p.Name, err)
		}
		plans[i].Worker.VDevice, plans[i].Config.VDevice = path, path
	}
	bin, err := buildWorker(o, outDir)
	if err != nil {
		return err
	}
	r := &runner{o: o, bin: bin, outDir: outDir, model: modelAbs, modelBytes: modelBytes}
	r.host = HostFingerprint{
		OS: runtime.GOOS, Arch: runtime.GOARCH, GoVersion: runtime.Version(),
		CPUs: runtime.NumCPU(), CPUModel: hostCPUModel(),
		RAMTotalBytes: ramTotal, RAMAvailableBytes: ramAvail,
		LoadAvgStart: hostLoadAvg(), GPU: detectGPU(),
	}
	if r.host.GPU == "none detected" {
		r.host.SharedHostNote = "no local GPU device node detected; budgets are sized for CPU memory"
	}
	sha := ""
	if !o.excludeDigest {
		if v, err := sha256File(modelAbs); err == nil {
			sha = v
		}
	}
	rep := &Report{
		Schema: Schema, StartedAt: started, Model: modelAbs, ModelBytes: modelBytes, Host: r.host,
		Options: OptionsSummary{
			Model: o.model, Lib: o.lib, Engine: engineName(o.lib, o.vdevice), Profile: o.profile,
			Scenarios: strings.Join(names, ","), ContextPrompt: o.contextPrompt, LongTokens: o.longTokens,
			ConcurrencyClients: o.concurrencyClients, BatchItems: o.batchItems,
			MixedDurationMS: o.duration.Milliseconds(), Seed: o.seed, ModelSHA256: sha,
			MemoryGuardSkipped: ramAvail == 0,
		},
	}
	fmt.Fprintf(stdout, "limit: model=%s engine=%s profile=%s scenarios=%s out=%s\n",
		modelAbs, rep.Options.Engine, o.profile, strings.Join(names, ","), outDir)
	for _, plan := range plans {
		fmt.Fprintf(stdout, "limit: running %s ...\n", plan.Name)
		t0 := time.Now()
		srep := r.runScenario(plan)
		srep.DurationMS = round(float64(time.Since(t0))/float64(time.Millisecond), 1)
		srep.finish()
		rep.Scenarios = append(rep.Scenarios, srep)
		fmt.Fprintf(stdout, "limit: %s %s in %.1fs (checks: %d, failures: %d)\n",
			plan.Name, srep.Status, srep.DurationMS/1000, len(srep.Checks), len(srep.Failures))
	}
	rep.FinishedAt = time.Now()
	rep.DurationMS = round(float64(rep.FinishedAt.Sub(started))/float64(time.Millisecond), 1)
	rep.Host.LoadAvgEnd = hostLoadAvg()
	rep.finish()
	table := FormatReport(rep)
	if err := writeReport(outDir, rep, table); err != nil {
		return fmt.Errorf("write report: %w", err)
	}
	fmt.Fprint(stdout, table)
	fmt.Fprintf(stdout, "report: %s\n", filepath.Join(outDir, "report.json"))
	if !rep.Passed {
		return fmt.Errorf("%d failure(s) across %d scenario(s); see %s", len(rep.Failures), len(rep.Scenarios), outDir)
	}
	return nil
}

func (r *runner) runScenario(plan scenarioPlan) ScenarioReport {
	sr, err := r.openScenario(plan)
	if err != nil {
		rep := ScenarioReport{Name: plan.Name, Config: plan.Config}
		rep.Notes = append(rep.Notes, plan.Notes...)
		detail := err.Error()
		if len(detail) > 1200 {
			detail = detail[:1200] + "..."
		}
		addCheck(&rep, "startup", false, detail, "context, parallel, sessions, lib, profile",
			"the worker failed to start for this scenario; inspect the scenario worker.log and adjust the named limit")
		rep.finish()
		return rep
	}
	defer sr.w.kill()
	switch plan.Name {
	case "context":
		runContext(sr)
	case "concurrency":
		runConcurrency(sr)
	case "long":
		runLong(sr)
	case "batch":
		runBatch(sr)
	case "memory":
		runMemory(sr)
	case "mixed":
		runMixed(sr)
	case "oom-recovery", "worker-crash", "slow-device", "device-lost":
		runFaults(sr)
	default:
		addCheck(&sr.rep, "scenario", false, fmt.Sprintf("unknown scenario %q", plan.Name), "only", "choose from the scenarios printed by --list")
	}
	return sr.rep
}

func engineName(lib, vdev string) string {
	if vdev != "" {
		return "sim:" + filepath.Base(vdev)
	}
	return "llama"
}

func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(0)
		}
		fmt.Fprintln(os.Stderr, "limit:", err)
		os.Exit(1)
	}
}
