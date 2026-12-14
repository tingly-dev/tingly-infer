package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/profile"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	weights := flag.String("model", "", "path to checkpoint (default stories260K.bin)")
	dir := flag.String("model-dir", "", "trusted directory of GGUF models")
	config := flag.String("config", "", "Kubernetes-style InferenceService YAML file")
	catalog := flag.String("models", "", "trusted JSON array of managed model configurations")
	lazy := flag.Bool("lazy", false, "load a single GGUF on first request")
	keep := flag.Duration("keep-alive", 0, "unload a single GGUF after idle time, e.g. 5m")
	maxLoaded := flag.Int("max-loaded", 0, "maximum loaded models for -models, 0 unlimited")
	tokenizer := flag.String("tokenizer", "tok512.bin", "path to stories260K tokenizer")
	var defaultLib string
	var defaultLayers int
	if deviceProfile != "cpu" {
		defaultLib = os.Getenv("YZMA_LIB")
		defaultLayers = -1
		if deviceProfile == "metal" {
			defaultLayers = infer.AutoMetal
		}
	}
	lib := flag.String("lib", defaultLib, "trusted llama.cpp directory or auto for managed lib/")
	timeout := flag.Duration("timeout", 3*time.Minute, "request deadline including queue and inference")
	port := flag.Int("port", 18191, "loopback HTTP port")
	inspect := flag.Bool("inspect", false, "print GGUF metadata as JSON without loading weights or libraries")
	trustIdentity := flag.Bool("trust-identity", false, "accept X-Tingly-Infer-Tenant/User/User-Session from the TINGLY_INFER_API_KEY holder")
	pinned := flag.Bool("pinned-only", false, "accept only built-in GGUF digests, including on directory reload")
	var opts infer.CPUOptions
	flag.StringVar(&opts.Template.File, "chat-template", "", "trusted Jinja file overriding GGUF")
	flag.StringVar(&opts.Template.LlamaBuiltin, "llama-template", "", "explicit llama.cpp built-in template name")
	flag.BoolVar(&opts.Template.Raw, "raw", false, "one literal user message with no chat framing")
	flag.IntVar(&opts.Policy.MaxOutputTokens, "max-output-tokens", 0, "reject requests over this output budget (0 uses model window)")
	flag.BoolVar(&opts.Policy.DisableTools, "disable-tools", false, "reject tools and tool history")
	flag.BoolVar(&opts.Policy.DisableThinking, "disable-thinking", false, "reject explicit thinking requests")
	flag.DurationVar(&opts.SessionTTL, "session-ttl", 0, "idle KV session lifetime (0 defaults to 5m)")
	checkLib := flag.Bool("check-lib", false, "check llama.cpp and selected device without loading weights")
	listGPUs := flag.Bool("list-gpus", false, "list local llama.cpp GPUs from -lib")
	budget := flag.Uint64("vram-mib", 0, "per-device reservation limit for llama offload (MiB)")
	contextCost := flag.Uint64("vram-context-mib", 0, "estimated KV and workspace MiB per sequence, required with -vram-mib")
	flag.IntVar(&opts.GPULayers, "gpu-layers", defaultLayers, "llama layers to offload: -2 auto Metal, 0 CPU, -1 all, or a positive count")
	flag.StringVar(&opts.GPUDevice, "gpu-device", "", "comma-separated device names from -list-gpus (default first GPU, managed: automatic)")
	flag.StringVar(&opts.GPUSplit, "gpu-split", "", "relative layer weights in device order, e.g. 3,2 (default equal)")
	flag.StringVar(&opts.GPUSplitMode, "gpu-split-mode", "", "multi-device split: layer (default) or row (llama.cpp row split)")
	replicas := flag.Int("replicas", 1, "instances of a single managed GGUF, routed to the least-loaded one")
	flag.StringVar(&opts.Backend, "backend", "cpu", "cpu, cuda, metal or llama")
	list := flag.Bool("list-backends", false, "list compiled backends and exit")
	flag.StringVar(&opts.Quant, "quant", "auto", "GoInfer quantization: auto, w8a8, w4a8, w4a8-head4")
	flag.IntVar(&opts.Sessions, "sessions", 0, "max idle and active KV sessions per model (0 disables)")
	flag.IntVar(&opts.OffloadMiB, "kv-offload-mib", 0, "host RAM per model for evicted session and prefix KV (0 disables)")
	flag.IntVar(&opts.OffloadDiskMiB, "kv-offload-disk-mib", 0, "optional disk budget per model for offloaded KV, requires -kv-offload-dir")
	flag.StringVar(&opts.OffloadDir, "kv-offload-dir", "", "absolute private (0700) directory for offloaded KV files")
	flag.IntVar(&opts.Parallel, "parallel", 1, "concurrent requests per model (llama GPU concurrency requires -batch)")
	flag.IntVar(&opts.Queue, "queue", 0, "maximum waiting requests per model")
	flag.DurationVar(&opts.QueueTimeout, "queue-timeout", 10*time.Second, "maximum queue wait")
	flag.IntVar(&opts.Context, "context", 2048, "prompt and generation budget per request")
	flag.BoolVar(&opts.Batch, "batch", false, "coalesce concurrent decode steps on supported models")
	flag.IntVar(&opts.BatchTokens, "batch-tokens", 0, "llama -batch: max tokens per shared step, parallel..2048 (default 256)")
	suite := flag.String("bench-suite", "", "run trusted JSON workload manifest")
	host := flag.String("bench-host", "", "hardware and library label used when comparing runs")
	rounds := flag.Int("bench", 0, "benchmark rounds on a single GGUF, emit JSONL and exit")
	tokens := flag.Int("bench-tokens", 32, "maximum output tokens per benchmark request")
	paired := flag.Bool("bench-cache", true, "compare cold and warm prefix cache during benchmark")
	observe := flag.Bool("observe", false, "log request timings and token counts to stderr")
	flag.Parse()
	var yamlModels []registration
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
	explicit := map[string]bool{}
	flag.Visit(func(f *flag.Flag) { explicit[f.Name] = true })
	if *config != "" && !explicit["lib"] && *lib == "" {
		*lib = "auto"
	}
	if explicit["config"] && *config == "" {
		return errors.New("empty -config")
	}
	if key, ok := os.LookupEnv("TINGLY_INFER_API_KEY"); *trustIdentity && (!ok || strings.TrimSpace(key) == "") {
		return errors.New("-trust-identity requires TINGLY_INFER_API_KEY")
	}
	managed := *catalog != "" || *lazy || *keep != 0
	if *maxLoaded < 0 || *keep < 0 || explicit["max-loaded"] && *catalog == "" || explicit["models"] && *catalog == "" {
		return errors.New("expected nonnegative limits and a catalog for -max-loaded")
	}
	if managed && (*dir != "" || *inspect || explicit["bench"] || explicit["bench-suite"] || *checkLib || *listGPUs || *list) {
		return errors.New("managed models require serving mode without -model-dir")
	}
	if *catalog != "" && (*weights != "" || *lazy || *keep != 0) {
		return errors.New("use per-entry lifecycle settings with -models or -config, without -model")
	}
	if *replicas < 1 || *replicas > infer.MaxReplicas || *replicas > 1 && (!managed || *catalog != "") {
		return fmt.Errorf("-replicas must be 1..%d and applies to a single -lazy or -keep-alive GGUF", infer.MaxReplicas)
	}
	if managed && *catalog == "" && !strings.EqualFold(filepath.Ext(*weights), ".gguf") {
		return errors.New("-lazy and -keep-alive require a GGUF -model")
	}
	if explicit["bench-suite"] {
		if *suite == "" || *dir != "" || *weights != "" || *inspect || *list || *checkLib || *listGPUs || explicit["bench-cache"] || explicit["bench-tokens"] {
			return errors.New("-bench-suite requires a manifest without single-model or inspection flags")
		}
		if !explicit["bench"] {
			*rounds = 3
		}
		if *rounds < 1 || *rounds > 10000 {
			return errors.New("-bench requires 1..10000 rounds")
		}
	} else if explicit["bench"] {
		if *rounds < 1 || *rounds > 10000 || *tokens < 1 || *tokens > 8192 || *dir != "" || !strings.EqualFold(filepath.Ext(*weights), ".gguf") || *inspect || *list || *checkLib || *listGPUs {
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
	var libErr error
	*lib, libErr = profile.Library(deviceProfile, *lib, *checkLib || *listGPUs || opts.GPULayers != 0 || opts.Backend == "llama")
	if libErr != nil {
		return libErr
	}
	if *listGPUs || *checkLib {
		devices, err := infer.LlamaGPUs(*lib)
		if err != nil {
			return err
		}
		if *checkLib {
			selected := "cpu"
			if deviceProfile != "cpu" {
				selected, err = profile.Device(deviceProfile, opts.GPUDevice, devices)
				if err != nil {
					return err
				}
			}
			fmt.Printf("Loaded llama.cpp from %s (profile %s, device %s)\n", *lib, deviceProfile, selected)
		}
		if len(devices) == 0 {
			fmt.Println("No local llama.cpp GPUs found")
		}
		for _, gpu := range devices {
			fmt.Printf("%s [%s] %s (free/total MiB: %d/%d)\n", gpu.Name, gpu.Backend, gpu.Description, gpu.FreeBytes>>20, gpu.TotalBytes>>20)
		}
		return nil
	}
	if *list {
		fmt.Println(strings.Join(append(infer.CompiledBackends(), "llama"), ", "))
		return nil
	}
	if *timeout < time.Second || *timeout > time.Hour {
		return errors.New("-timeout must be between 1s and 1h")
	}
	if opts.Parallel < 1 || opts.Context < 1 || opts.QueueTimeout <= 0 {
		return errors.New("-parallel, -context and -queue-timeout must be positive")
	}
	addr := fmt.Sprintf("127.0.0.1:%d", *port)
	server := http.Server{Addr: addr, ReadTimeout: 10 * time.Second, WriteTimeout: *timeout + 10*time.Second, IdleTimeout: 60 * time.Second}
	id := infer.ModelID
	if *dir != "" && *weights != "" {
		return errors.New("choose -model or -model-dir")
	}
	if *lib != "" {
		if opts.Backend != "cpu" && opts.Backend != "llama" {
			return errors.New("-lib requires llama backend")
		}
		opts.Backend = "llama"
		opts.Library = *lib
	}
	var autoDevices []string
	if *catalog == "" && deviceProfile != "cpu" && opts.GPULayers != 0 {
		if *lib == "" {
			return fmt.Errorf("%s profile requires -lib or YZMA_LIB with compatible llama.cpp libraries", deviceProfile)
		}
		devices, err := infer.LlamaGPUs(*lib)
		if err != nil {
			return err
		}
		if managed && opts.GPUDevice == "" && opts.GPULayers != infer.AutoMetal {
			// The Manager chooses among matching devices when each replica loads.
			autoDevices, err = profile.Devices(deviceProfile, devices)
		} else {
			opts.GPUDevice, err = profile.Device(deviceProfile, opts.GPUDevice, devices)
		}
		if err != nil {
			return err
		}
	}
	if opts.Backend != "llama" && (opts.GPULayers != 0 || opts.GPUDevice != "") {
		return errors.New("GPU layer controls require -lib")
	}
	if *budget != 0 || *contextCost != 0 {
		if opts.GPULayers == infer.AutoMetal && !explicit["gpu-layers"] {
			opts.GPULayers = -1
		}
		if opts.GPULayers == 0 {
			return errors.New("VRAM budget requires -gpu-layers")
		}
		b, err := infer.NewVRAMBudget(*budget, *contextCost)
		if err != nil {
			return err
		}
		opts.VRAM = b
	}
	if *suite != "" {
		return bench.Run(os.Stdout, *suite, *host, opts, *pinned, *rounds, *timeout)
	}
	if !managed && *weights == "" {
		*weights = "stories260K.bin"
	}
	if !managed && *dir == "" && !strings.EqualFold(filepath.Ext(*weights), ".gguf") && (opts.Backend != "cpu" || opts.Quant != "auto") {
		return errors.New("selected backend or quantization requires GGUF")
	}
	if managed {
		configs := []infer.ModelConfig{{Path: *weights, Options: opts, KeepAlive: *keep, Preload: !*lazy, PinnedOnly: *pinned, AutoDevices: autoDevices}}
		if *replicas > 1 {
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
		defer m.Close()
		id = strings.Join(m.IDs(), ", ")
		server.Handler = m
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
		if watchReload != nil {
			defer watchReload(models)()
		}
		id = strings.Join(models.IDs(), ", ")
		server.Handler = models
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
		if *rounds > 0 {
			return bench.Single(os.Stdout, m, elapsed, *rounds, *tokens, *timeout, *host)
		}
		id = m.ID()
		if p, ok := m.MetalPlan(); ok {
			log.Printf("Metal plan device=%s layers=%d blocks=%d unified=%d MiB working_set=%d MiB KV=%d MiB/sequence sequences=%d", m.Status().GPUDevice, p.Layers, p.Blocks, p.Host, p.GPU, p.KV, p.Sequences)
		}
		server.Handler = m.Handler()
	} else {
		if opts.Policy != (infer.Policy{}) || opts.SessionTTL != 0 || opts.Sessions != 0 {
			return errors.New("policy and sessions require GGUF")
		}
		m, err := infer.Load(*weights, *tokenizer)
		if err != nil {
			return err
		}
		server.Handler = m.Handler()
	}
	next := server.Handler
	server.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), *timeout)
		defer cancel()
		if *observe {
			ctx = infer.WithObserver(ctx, func(s infer.Sample) { b, _ := json.Marshal(s); log.Printf("inference %s", b) })
		}
		next.ServeHTTP(w, r.WithContext(ctx))
	})
	if key, ok := os.LookupEnv("TINGLY_INFER_API_KEY"); ok {
		if strings.TrimSpace(key) == "" {
			return errors.New("TINGLY_INFER_API_KEY is empty")
		}
		if *trustIdentity {
			server.Handler = infer.TrustIdentity(server.Handler, key)
		} else {
			server.Handler = infer.RequireBearer(server.Handler, key)
		}
	}
	log.Printf("tingly-infer serving %s at http://%s/v1", id, addr)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	done := make(chan error, 1)
	go func() { done <- server.ListenAndServe() }()
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
		stop()
		return server.Shutdown(context.Background())
	}
}

var watchReload func(*infer.Directory) func()
