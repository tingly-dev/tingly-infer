package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/parity"
	"github.com/tingly-dev/tingly-infer/internal/parity/engines"
	"github.com/tingly-dev/tingly-infer/profile"
)

func main() {
	// Isolated instances re-execute this binary as their worker.
	infer.MaybeRunWorker()
	err := runMain(os.Args[1:])
	if err == nil {
		return
	}
	// Operator commands already printed their report and summary; keep the
	// exit code without a duplicate log line.
	var status exitStatus
	if errors.As(err, &status) {
		os.Exit(int(status))
	}
	var evalStatus *evalExitError
	if errors.As(err, &evalStatus) {
		if evalStatus.msg != "" {
			fmt.Fprintln(os.Stderr, "eval: "+evalStatus.msg)
		}
		os.Exit(evalStatus.code)
	}
	var reportStatus *evalReportExitError
	if errors.As(err, &reportStatus) {
		if reportStatus.msg != "" {
			fmt.Fprintln(os.Stderr, "eval-report: "+reportStatus.msg)
		}
		os.Exit(reportStatus.code)
	}
	applog.Error(context.Background(), "fatal", "error", err)
	os.Exit(1)
}

// runMain dispatches the operator subcommands and otherwise keeps the
// flag-only serving entry point unchanged.
func runMain(args []string) error {
	if len(args) > 0 {
		switch args[0] {
		case "validate":
			return runValidate(args[1:], os.Stdout)
		case "pull":
			return runPull(args[1:], os.Stdout)
		case "plan":
			return runPlan(args[1:], os.Stdout)
		case "bundle":
			return runBundle(args[1:], os.Stdout)
		case "setup":
			return runSetup(args[1:], os.Stdout)
		case "doctor":
			return runDoctor(args[1:], os.Stdout)
		case "licenses":
			return runLicenses(args[1:], os.Stdout)
		case "eval":
			return runEval(args[1:], os.Stdout)
		case "eval-perf":
			return runEvalPerf(args[1:], os.Stdout)
		case "eval-report":
			return runEvalReport(args[1:], os.Stdout)
		case "vdevice":
			return runVDevice(args[1:], os.Stdout)
		}
	}
	return run()
}

func run() error {
	weights := flag.String("model", "", "path to checkpoint (default stories260K.bin)")
	dir := flag.String("model-dir", "", "trusted directory of GGUF models")
	config := flag.String("config", "", "Kubernetes-style InferenceService YAML file")
	catalog := flag.String("models", "", "trusted JSON array of managed model configurations")
	speechModel := flag.String("speech", "", "path to a whisper ggml model served at /v1/audio/transcriptions")
	speechLib := flag.String("speech-lib", "", "trusted whisper.cpp library directory for -speech (default lib/whisper/<version>/<platform>)")
	speechThreads := flag.Int("speech-threads", 0, "whisper decoder threads for -speech (0 keeps the library default)")
	speechLanguage := flag.String("speech-language", "", "default language for -speech (empty detects it)")
	speechMaxSeconds := flag.Int("speech-max-seconds", 0, "-speech audio duration limit (0 uses the built-in limit)")
	lazy := flag.Bool("lazy", false, "load a single GGUF on first request")
	keep := flag.Duration("keep-alive", 0, "unload a single GGUF after idle time, e.g. 5m")
	tokenizer := flag.String("tokenizer", "tok512.bin", "path to stories260K tokenizer")
	var opts infer.CPUOptions
	svc := defineServiceFlags(flag.CommandLine, &opts)
	lib, timeout, port, maxLoaded, pinned, observe := &svc.lib, &svc.timeout, &svc.port, &svc.maxLoaded, &svc.pinned, &svc.observe
	logFormat := flag.String("log-format", "text", "log output format: text or json")
	logLevel := flag.String("log-level", "info", "minimum log level: debug, info, warn or error")
	drainTimeout := &svc.drain
	budget, contextCost := &svc.budget, &svc.contextCost
	inspect := flag.Bool("inspect", false, "print GGUF metadata as JSON without loading weights or libraries")
	trustIdentity := flag.Bool("trust-identity", false, "accept X-Tingly-Infer-Tenant/User/User-Session from the TINGLY_INFER_API_KEY holder")
	flag.StringVar(&opts.Template.File, "chat-template", "", "trusted Jinja file overriding GGUF")
	flag.StringVar(&opts.Template.LlamaBuiltin, "llama-template", "", "explicit llama.cpp built-in template name")
	flag.BoolVar(&opts.Template.Raw, "raw", false, "one literal user message with no chat framing")
	flag.StringVar(&opts.MMProj, "mmproj", "", "trusted mmproj GGUF enabling llama.cpp image or audio input")
	digestCache := flag.String("digest-cache", "", "comma-separated trusted directories that narrow digest reuse (default: reuse across every configured model path)")
	strictDigest := flag.Bool("strict-digest", false, "hash every model byte on every open, disabling the default in-process digest cache")
	timing := flag.Bool("timing", false, "log per-stage model cold-start timings at info level")
	flag.IntVar(&opts.Policy.MaxOutputTokens, "max-output-tokens", 0, "reject requests over this output budget (0 uses model window)")
	flag.BoolVar(&opts.Policy.DisableTools, "disable-tools", false, "reject tools and tool history")
	flag.BoolVar(&opts.Policy.DisableThinking, "disable-thinking", false, "reject explicit thinking requests")
	checkLib := flag.Bool("check-lib", false, "check llama.cpp and selected device without loading weights")
	listDevices := flag.Bool("list-devices", false, "list local llama.cpp devices (GPU and integrated GPU) from -lib")
	flag.StringVar(&opts.Devices, "devices", "", "comma-separated device names from -list-devices (default first device, managed: automatic)")
	flag.StringVar(&opts.Split, "split", "", "relative layer weights in device order, e.g. 3,2 (default equal)")
	flag.StringVar(&opts.SplitMode, "split-mode", "", "multi-device split: layer (default), row (SYCL only; other backends fall back to layer), tensor (llama.cpp tensor parallelism) or auto (tensor for identical cards on NVLink, else layer)")
	flag.IntVar(&opts.CPUExperts, "cpu-experts", 0, "MoE models: keep routed experts in host memory, -1 all or N blocks (llama.cpp --cpu-moe/--n-cpu-moe); automatic placement chooses N when the model does not fit")
	flag.StringVar(&opts.KVPlacement, "kv-placement", "", "llama KV cache placement with device offload: device (default, follows each layer) or host (KV and attention in host memory, frees device memory, slower attention)")
	flag.Func("override-tensor", "pattern=device: keep GGUF tensors matching the regex on a device or CPU, like llama.cpp -ot (repeatable)", func(s string) error {
		r, err := infer.ParseTensorOverride(s)
		if err == nil {
			opts.TensorOverrides = append(opts.TensorOverrides, r)
		}
		return err
	})
	replicas := flag.Int("replicas", 1, "instances of a single managed GGUF, routed to the least-loaded one")
	flag.StringVar(&opts.Backend, "backend", "auto", "engine: auto or llama (llama.cpp; MLX models are configured with -config)")
	flag.IntVar(&opts.OffloadMiB, "kv-offload-mib", 0, "host RAM per model for evicted session and prefix KV (0 disables)")
	flag.IntVar(&opts.OffloadDiskMiB, "kv-offload-disk-mib", 0, "optional disk budget per model for offloaded KV, requires -kv-offload-dir")
	flag.StringVar(&opts.OffloadDir, "kv-offload-dir", "", "absolute private (0700) directory for offloaded KV files")
	hostLimit := flag.Uint64("kv-offload-host-limit-mib", 0, "process-wide cap on host RAM held by offloaded KV across all models (0 only reports)")
	suite := flag.String("bench-suite", "", "run trusted JSON workload manifest")
	host := flag.String("bench-host", "", "hardware and library label used when comparing runs")
	rounds := flag.Int("bench", 0, "benchmark rounds on a single GGUF, emit JSONL and exit")
	tokens := flag.Int("bench-tokens", 32, "maximum output tokens per benchmark request")
	paired := flag.Bool("bench-cache", true, "compare cold and warm prefix cache during benchmark")
	paritySuite := flag.String("parity", "", "run a trusted YAML parity suite comparing two engines")
	parityReport := flag.String("parity-report", "", "write the parity JSON report to this file instead of stdout")
	parityBaseline := flag.String("parity-baseline", "benchmark/baseline/parity.json", "recorded reference outputs for a suite that selects the baseline engine")
	parityWrite := flag.Bool("parity-write-baseline", false, "record the suite's live engine into -parity-baseline instead of comparing")
	showVersion := flag.Bool("version", false, "print the build version and exit")
	bindHost := flag.String("host", defaultBindHost(), "HTTP bind address; 0.0.0.0 accepts connections from outside the host (default from TINGLY_INFER_HOST)")
	flag.Parse()
	if *showVersion {
		_, err := fmt.Fprintln(os.Stdout, versionString())
		return err
	}
	if err := applog.Setup(os.Stderr, *logFormat, *logLevel); err != nil {
		return err
	}
	if *timing {
		opts.SetTiming(true)
	}
	// Command-line values keep overriding the file on every reload.
	cli := map[string]string{}
	flag.Visit(func(f *flag.Flag) { cli[f.Name] = f.Value.String() })
	var yamlModels []registration
	var reloader *serviceReloader
	if *config != "" {
		if *catalog != "" {
			return errors.New("choose -config or -models")
		}
		var err error
		yamlModels, err = readConfig(*config, flag.CommandLine)
		if err != nil {
			return fmt.Errorf("config %s: %w", *config, err)
		}
		*catalog = *config
	}
	// The cache file may come from spec.runtime.digestCacheFile, so build the
	// cache after the file has been applied to the flags.
	cache, cacheErr := digestCachePolicy(*strictDigest, *digestCache, flagSet("digest-cache"), svc.digestCacheFile)
	if cacheErr != nil {
		return cacheErr
	}
	if cache != nil {
		opts.SetDigestCache(cache)
	}
	explicit := map[string]bool{}
	flag.Visit(func(f *flag.Flag) { explicit[f.Name] = true })
	if *config != "" && !explicit["lib"] && *lib == "" {
		*lib = "auto"
	}
	start := *svc
	if explicit["config"] && *config == "" {
		return errors.New("empty -config")
	}
	if key, ok := os.LookupEnv("TINGLY_INFER_API_KEY"); *trustIdentity && (!ok || strings.TrimSpace(key) == "") {
		return errors.New("-trust-identity requires TINGLY_INFER_API_KEY")
	}
	managed := *catalog != "" || *lazy || *keep != 0 || *speechModel != ""
	if *maxLoaded < 0 || *keep < 0 || explicit["max-loaded"] && *catalog == "" || explicit["models"] && *catalog == "" {
		return errors.New("expected nonnegative limits and a catalog for -max-loaded")
	}
	if managed && (*dir != "" || *inspect || explicit["bench"] || explicit["bench-suite"] || explicit["parity"] || *checkLib || *listDevices) {
		return errors.New("managed models require serving mode without -model-dir")
	}
	if *speechModel == "" && (*speechLib != "" || explicit["speech-threads"] || explicit["speech-language"] || explicit["speech-max-seconds"]) {
		return errors.New("-speech-lib and -speech-* require -speech")
	}
	if *speechModel != "" {
		if *weights != "" || *config != "" || *catalog != "" || *lazy || *keep != 0 {
			return errors.New("-speech serves one whisper model without -model, -config, -models, -lazy or -keep-alive")
		}
		if *speechMaxSeconds < 0 {
			return errors.New("-speech-max-seconds must not be negative")
		}
	}
	if explicit["parity-report"] && *paritySuite == "" {
		return errors.New("-parity-report requires -parity")
	}
	if explicit["parity-baseline"] && *paritySuite == "" {
		return errors.New("-parity-baseline requires -parity")
	}
	if *parityWrite && *paritySuite == "" {
		return errors.New("-parity-write-baseline requires -parity")
	}
	if *catalog != "" && (*weights != "" || *lazy || *keep != 0) {
		return errors.New("use per-entry lifecycle settings with -models or -config, without -model")
	}
	if *replicas < 1 || *replicas > infer.MaxReplicas || *replicas > 1 && (!managed || *catalog != "") {
		return fmt.Errorf("-replicas must be 1..%d and applies to a single -lazy or -keep-alive GGUF", infer.MaxReplicas)
	}
	if managed && *catalog == "" && *speechModel == "" && !strings.EqualFold(filepath.Ext(*weights), ".gguf") {
		return errors.New("-lazy and -keep-alive require a GGUF -model")
	}
	if explicit["bench-suite"] {
		if *suite == "" || *dir != "" || *weights != "" || *inspect || *checkLib || *listDevices || explicit["bench-cache"] || explicit["bench-tokens"] {
			return errors.New("-bench-suite requires a manifest without single-model or inspection flags")
		}
		if !explicit["bench"] {
			*rounds = 3
		}
		if *rounds < 1 || *rounds > 10000 {
			return errors.New("-bench requires 1..10000 rounds")
		}
	} else if explicit["bench"] {
		if *rounds < 1 || *rounds > 10000 || *tokens < 1 || *tokens > 8192 || *dir != "" || !strings.EqualFold(filepath.Ext(*weights), ".gguf") || *inspect || *checkLib || *listDevices {
			return errors.New("-bench requires 1..10000 rounds, 1..8192 tokens and a single GGUF")
		}
		if *paired {
			opts.PrefixSlots = 1
		}
	}
	if *inspect {
		if *weights == "" || *dir != "" {
			return errors.New("-inspect requires a single -model")
		}
		info, err := infer.InspectWithTemplate(*weights, opts.Template)
		if err != nil {
			return err
		}
		if *pinned && !info.Pinned {
			return errors.New("GGUF digest not pinned")
		}
		return json.NewEncoder(os.Stdout).Encode(info)
	}
	if opts.VDevice != "" {
		// A simulated device stands in for llama.cpp; no library is loaded.
		switch {
		case !explicit["backend"] || opts.Backend == "llama":
			opts.Backend = "llama"
		default:
			return fmt.Errorf("-vdevice simulates llama.cpp and cannot run with -backend %s", opts.Backend)
		}
		if opts.OffloadLayers == 0 && !explicit["offload-layers"] {
			opts.OffloadLayers = -1
		}
	}
	// There is no pure-Go engine: a GGUF served without a simulated device
	// runs on llama.cpp, so an unset -lib resolves the managed lib/ pack.
	servesGGUF := !managed && opts.VDevice == "" && (*dir != "" || strings.EqualFold(filepath.Ext(*weights), ".gguf"))
	if *lib == "" && servesGGUF {
		*lib = "auto"
	}
	var libErr error
	*lib, libErr = profile.Library(deviceProfile, *lib, opts.VDevice == "" && (*checkLib || *listDevices || opts.OffloadLayers != 0 || opts.Backend == "llama" || servesGGUF))
	if libErr != nil {
		return libErr
	}
	if *listDevices || *checkLib {
		devices, err := infer.LlamaDevices(*lib)
		if err != nil {
			return err
		}
		if *checkLib {
			selected := "cpu"
			if deviceProfile != "cpu" {
				selected, err = profile.Device(deviceProfile, opts.Devices, devices)
				if err != nil {
					return err
				}
			}
			fmt.Printf("Loaded llama.cpp from %s (profile %s, device %s)\n", *lib, deviceProfile, selected)
		}
		if len(devices) == 0 {
			fmt.Println("No local llama.cpp devices found")
		}
		seen := map[string]string{}
		for _, d := range devices {
			fmt.Printf("%s [%s] %s (free/total MiB: %d/%d) id=%s", d.Name, d.Backend, d.Description, d.FreeBytes>>20, d.TotalBytes>>20, d.ID)
			if first, ok := seen[d.ID]; ok {
				// One card registered by two backends: the ledger and
				// automatic placement treat both names as one device.
				fmt.Printf(" (same device as %s)", first)
			} else {
				seen[d.ID] = d.Name
			}
			fmt.Println()
		}
		return nil
	}
	switch opts.Policy.ContextOverflow {
	case infer.OverflowError, infer.OverflowTruncate:
	default:
		return fmt.Errorf("context overflow policy must be %q or %q", infer.OverflowError, infer.OverflowTruncate)
	}
	if explicit["parity"] {
		if *paritySuite == "" || *dir != "" || *weights != "" || *inspect || *checkLib || *listDevices || explicit["bench"] || explicit["bench-suite"] {
			return errors.New("-parity requires a YAML suite without single-model or inspection flags")
		}
		// A CPU build leaves -lib empty, but parity runs the llama-backed
		// engines. Resolve YZMA_LIB or the managed lib/ pack the same way the
		// serving path does instead of silently skipping every case.
		lib := *lib
		if lib == "" {
			lib = os.Getenv("YZMA_LIB")
			if lib == "" {
				lib = "auto"
			}
			resolved, err := profile.Library(deviceProfile, lib, false)
			if err != nil {
				return err
			}
			lib = resolved
		}
		runner := parity.Runner{
			Engines: engines.Registry(), Library: lib,
			Table: os.Stderr, Report: os.Stdout, ReportPath: *parityReport,
			BaselinePath: *parityBaseline, WriteBaseline: *parityWrite, Pin: llamapack.Version,
		}
		report, err := runner.RunFile(context.Background(), *paritySuite)
		if err != nil {
			return err
		}
		if !report.OK() {
			return fmt.Errorf("parity: %d case(s) failed", report.Failed)
		}
		return nil
	}
	if *timeout < time.Second || *timeout > time.Hour {
		return errors.New("-timeout must be between 1s and 1h")
	}
	if strings.TrimSpace(*bindHost) == "" {
		return errors.New("-host must not be empty")
	}
	if *drainTimeout < 0 || *drainTimeout > time.Hour {
		return errors.New("-drain-timeout must be between 0 and 1h")
	}
	if opts.Parallel < 1 || opts.Context < 1 || opts.QueueTimeout <= 0 {
		return errors.New("-parallel, -context and -queue-timeout must be positive")
	}
	pressure, pressureErr := svc.pressurePolicy()
	if pressureErr != nil {
		return pressureErr
	}
	// Simulated hardware has a simulated host: its host-pressure faults,
	// not the real machine, drive memory pressure.
	pressure.VDevice = opts.VDevice
	addr := net.JoinHostPort(*bindHost, strconv.Itoa(*port))
	server := http.Server{Addr: addr, ReadTimeout: 10 * time.Second, WriteTimeout: *timeout + 10*time.Second, IdleTimeout: 60 * time.Second}
	id := infer.ModelID
	if *dir != "" && *weights != "" {
		return errors.New("choose -model or -model-dir")
	}
	if *lib != "" {
		if opts.Backend != "auto" && opts.Backend != "" && opts.Backend != "llama" {
			return errors.New("-lib requires llama backend")
		}
		opts.Backend = "llama"
		opts.Library = *lib
	}
	var autoDevices []string
	if *catalog == "" && deviceProfile != "cpu" && opts.OffloadLayers != 0 && opts.VDevice == "" {
		if *lib == "" {
			return fmt.Errorf("%s profile requires -lib or YZMA_LIB with compatible llama.cpp libraries", deviceProfile)
		}
		devices, err := infer.LlamaDevices(*lib)
		if err != nil {
			return err
		}
		if managed && opts.Devices == "" && opts.OffloadLayers != infer.AutoMetal {
			// The Manager chooses among matching devices when each replica loads.
			autoDevices, err = profile.Devices(deviceProfile, devices)
		} else if *dir == "" && opts.Devices == "" && opts.OffloadLayers != infer.AutoMetal {
			// A single GGUF opened directly gets the same automatic placement
			// among the matching devices (multi-device, expert tier, partial
			// offload) instead of every layer on the first one.
			opts.AutoDevices, err = profile.Devices(deviceProfile, devices)
		} else {
			opts.Devices, err = profile.Device(deviceProfile, opts.Devices, devices)
		}
		if err != nil {
			return err
		}
	}
	if opts.Backend != "llama" && (opts.OffloadLayers != 0 || opts.Devices != "") {
		return errors.New("device offload controls require -lib")
	}
	var err error
	// Serving-mode lifecycle hooks. closeRuntime drains shared loads and
	// stops isolated children; terminateRuntime is the last resort after the
	// shutdown grace; metricsBase keeps /metrics served behind the drain.
	var closeRuntime func() error
	var terminateRuntime func() int
	var metricsBase func(io.Writer) error
	// adminBackend serves the operator cache endpoints. It stays nil for the
	// tokenizer-only model, which holds no KV.
	var adminBackend cacheAdminBackend
	if opts.Isolation, err = isolation(svc.isolation, svc.hangTimeout); err != nil {
		return err
	}
	// One ledger for every model this process serves.
	opts.OffloadHost = infer.NewHostBudget(*hostLimit)
	if *budget != 0 || *contextCost != 0 || svc.deviceLimits != "" {
		if opts.OffloadLayers == infer.AutoMetal && !explicit["offload-layers"] {
			opts.OffloadLayers = -1
		}
		if opts.OffloadLayers == 0 {
			return errors.New("device budget requires -offload-layers")
		}
		b, err := newDeviceBudget(*budget, *contextCost, svc.deviceLimits)
		if err != nil {
			return err
		}
		opts.DeviceBudget = b
	}
	if *suite != "" {
		return bench.Run(os.Stdout, *suite, *host, opts, *pinned, *rounds, *timeout)
	}
	if !managed && *weights == "" {
		*weights = "stories260K.bin"
	}
	if !managed && *dir == "" && !strings.EqualFold(filepath.Ext(*weights), ".gguf") && opts.Backend != "auto" && opts.Backend != "" {
		return errors.New("selected backend requires GGUF")
	}
	if managed {
		configs := []infer.ModelConfig{{Path: *weights, Options: opts, KeepAlive: *keep, Preload: !*lazy, PinnedOnly: *pinned, AutoDevices: autoDevices}}
		if *speechModel != "" {
			configs = []infer.ModelConfig{{
				Speech: &infer.SpeechModel{
					Path: *speechModel, Library: *speechLib, Threads: *speechThreads,
					Language: *speechLanguage, MaxSeconds: *speechMaxSeconds,
				},
				Options: opts, Preload: true, PinnedOnly: *pinned,
			}}
			if *replicas > 1 {
				configs[0].Replicas = make([]infer.Replica, *replicas)
			}
		}
		if *replicas > 1 && *speechModel == "" {
			configs[0].Replicas = make([]infer.Replica, *replicas)
		}
		if *catalog != "" {
			var err error
			if yamlModels != nil {
				configs, err = resolveModels(*catalog, yamlModels, opts, *pinned)
			} else {
				configs, err = readModels(*catalog, opts, *pinned)
			}
			if err != nil {
				return err
			}
		}
		m, err := infer.NewManager(configs, *maxLoaded)
		if err != nil {
			return err
		}
		if err := m.SetReloadPolicy(svc.reload); err != nil {
			m.Close()
			return err
		}
		if err := m.SetRouteWeights(svc.routing); err != nil {
			m.Close()
			return err
		}
		if err := m.SetMemoryPressure(pressure); err != nil {
			m.Close()
			return err
		}
		defer m.Close()
		closeRuntime, terminateRuntime, metricsBase = m.Close, m.TerminateWorkers, m.WriteMetrics
		id = strings.Join(m.IDs(), ", ")
		server.Handler = m
		adminBackend = m
		if yamlModels != nil {
			reloader = &serviceReloader{path: *config, cli: cli, start: start, base: opts, manager: m}
			if watchService != nil {
				defer watchService(reloader)()
			}
		}
	} else if *dir != "" {
		openDir := infer.OpenDirectoryWithOptions
		if *pinned {
			openDir = infer.OpenPinnedDirectory
		}
		models, err := openDir(*dir, opts)
		if err != nil {
			return err
		}
		defer models.Close()
		closeRuntime, terminateRuntime, metricsBase = models.Close, models.TerminateWorkers, models.WriteMetrics
		if watchReload != nil {
			defer watchReload(models)()
		}
		id = strings.Join(models.IDs(), ", ")
		server.Handler = models
		adminBackend = models
	} else if strings.EqualFold(filepath.Ext(*weights), ".gguf") {
		open := infer.Open
		if *pinned {
			open = infer.OpenPinned
		}
		started := time.Now()
		m, err := open(*weights, opts)
		elapsed := time.Since(started)
		if err != nil {
			return err
		}
		defer m.Close()
		closeRuntime, terminateRuntime, metricsBase = m.Close, m.TerminateWorkers, m.WriteMetrics
		if *rounds > 0 {
			return bench.Single(os.Stdout, m, elapsed, *rounds, *tokens, *timeout, *host)
		}
		id = m.ID()
		if p, ok := m.MetalPlan(); ok {
			applog.Info(context.Background(), "metal_plan", "device", m.Status().Devices, "layers", p.Layers, "blocks", p.Blocks,
				"host_mib", p.Host, "gpu_mib", p.GPU, "kv_mib", p.KV, "sequences", p.Sequences)
		}
		server.Handler = m.Handler()
		adminBackend = m
	} else {
		// The reference backend has no tokenizer window policy; only the
		// default error policy is a no-op there.
		policy := opts.Policy
		if policy.ContextOverflow == infer.OverflowError {
			policy.ContextOverflow = ""
		}
		if policy != (infer.Policy{}) || opts.SessionTTL != 0 || opts.Sessions != 0 {
			return errors.New("policy and sessions require GGUF")
		}
		m, err := infer.Load(*weights, *tokenizer)
		if err != nil {
			return err
		}
		server.Handler = m.Handler()
		closeRuntime = func() error { return nil }
	}
	// The request ring is process-wide and off by default.
	infer.SetRequestRing(svc.requestRing)
	inner := server.Handler
	next := http.Handler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), *timeout)
		defer cancel()
		if *observe {
			ctx = infer.WithObserver(ctx, func(s infer.Sample) { applog.Info(ctx, "inference", "sample", s) })
		}
		inner.ServeHTTP(w, r.WithContext(ctx))
	}))
	// The drain wrapper is outermost so it accounts for and gates every
	// endpoint, including reloads. Readiness and drain share the bearer rule
	// of the rest of the worker: /admin/drain is mounted only when the key is
	// configured, exactly like /admin/reload.
	drainer := newDrain(*drainTimeout, metricsBase)
	if key, ok := os.LookupEnv("TINGLY_INFER_API_KEY"); ok {
		if strings.TrimSpace(key) == "" {
			return errors.New("TINGLY_INFER_API_KEY is empty")
		}
		if reloader != nil {
			// The admin endpoint exists only behind the bearer check.
			next = withReload(next, reloader)
		}
		if adminBackend != nil {
			// Operator cache management holds the same bearer rule as reload.
			next = withCacheAdmin(next, adminBackend)
		}
		next = withDrain(next, drainer, true)
		if *trustIdentity {
			next = infer.TrustIdentity(next, key)
		} else {
			next = infer.RequireBearer(next, key)
		}
	} else {
		next = withDrain(next, drainer, false)
	}
	server.Handler = next
	if _, ok := os.LookupEnv("TINGLY_INFER_API_KEY"); !ok && !loopbackHost(*bindHost) {
		applog.Warn(context.Background(), "non-loopback listener has no API key; model routes, /metrics and /debug/requests are public",
			"host", *bindHost)
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	applog.Info(context.Background(), "serving", "models", id,
		"url", fmt.Sprintf("http://%s/v1", net.JoinHostPort(advertisedHost(*bindHost), strconv.Itoa(*port))))
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(signals)
	return serveUntilSignal(&server, ln, signals, drainer, *drainTimeout, closeRuntime, terminateRuntime, os.Exit)
}

var (
	watchReload  func(*infer.Directory) func()
	watchService func(*serviceReloader) func()
)

// digestCachePolicy decides whether the serving process reuses whole-file
// digests. Reuse is on by default: an unchanged file costs one stat instead of
// a full SHA-256, which matters for reloads and cold starts after idle unload.
// -strict-digest restores the read-every-byte behavior, and -digest-cache
// narrows reuse to explicit directories instead of every configured path. An
// explicitly empty -digest-cache keeps its old meaning and disables reuse.
// -digest-cache-file opts into a cross-process file; strict mode ignores it and
// never writes it.
func digestCachePolicy(strict bool, dirs string, dirsSet bool, file string) (*infer.DigestCache, error) {
	dirs = strings.TrimSpace(dirs)
	if strict {
		if dirs != "" {
			return nil, errors.New("choose -strict-digest or -digest-cache, not both")
		}
		return nil, nil
	}
	if dirsSet {
		if dirs == "" {
			return nil, nil
		}
		cache, err := infer.NewDigestCache(strings.Split(dirs, ",")...)
		if err != nil {
			return nil, fmt.Errorf("-digest-cache: %w", err)
		}
		if file = strings.TrimSpace(file); file != "" {
			if err := cache.EnablePersistent(file); err != nil {
				return nil, fmt.Errorf("-digest-cache-file: %w", err)
			}
		}
		return cache, nil
	}
	cache := infer.NewModelDigestCache()
	if file = strings.TrimSpace(file); file != "" {
		if err := cache.EnablePersistent(file); err != nil {
			return nil, fmt.Errorf("-digest-cache-file: %w", err)
		}
	}
	return cache, nil
}

// flagSet reports whether the named flag appeared on the command line, which
// distinguishes an explicit empty value from an omitted flag.
func flagSet(name string) bool {
	set := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == name {
			set = true
		}
	})
	return set
}

// defaultBindHost keeps the historical loopback-only default while letting
// containers and service managers set the bind address without a flag.
// TINGLY_INFER_HOST is separate from the bench label in INFER_HOST.
func defaultBindHost() string {
	if host := strings.TrimSpace(os.Getenv("TINGLY_INFER_HOST")); host != "" {
		return host
	}
	return "127.0.0.1"
}

// advertisedHost turns a wildcard bind into an address a client can use. The
// listener still binds 0.0.0.0 or ::; only the logged URL changes.
func advertisedHost(host string) string {
	if ip := net.ParseIP(host); ip != nil && ip.IsUnspecified() {
		return "127.0.0.1"
	}
	return host
}

// loopbackHost reports whether the bind address stays on the local host. An
// unresolved hostname is treated as external so the warning errs on the safe
// side.
func loopbackHost(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}
