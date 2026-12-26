// Command soak runs a bounded leak soak against a real tingly-infer worker.
//
// It starts the worker with a generated InferenceService YAML, drives mixed
// HTTP traffic (streaming and non-streaming chat, cancellations, sessions,
// small batches and embeddings when a model is supplied), hot-reloads the
// configuration midway, and samples the worker every interval through
// /metrics, /healthz and /debug/requests. It then drains the traffic, waits
// for sessions to expire, takes a final sample and asserts that goroutines,
// file descriptors, the device ledger and the request ring came back to
// baseline. RSS growth is reported, not failed on, because the Go allocator
// keeps spans after the live heap shrinks.
//
// CGO_ENABLED=0 go run ./script/soak -duration 30s
// TINGLY_QWEN=/path/qwen.gguf go run ./script/soak -duration 5m -replicas 2 -second-model /path/q4.gguf
//
// With -vdevice the worker runs on simulated hardware (experimental, see
// .design/vdevice.md); -fault-every adds a device-lost script, so the leak
// checks also cover unloading and re-placing models whose card disappears:
//
// go run ./script/soak -vdevice 2x-rtx4090-pcie4 -fault-every 1m -duration 5m
//
// The tool builds ./cmd/tingly-infer unless -bin names an existing binary.
// Samples are JSONL under .local/soak/<timestamp>/ with a summary table.
package main

import (
	"bufio"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/vdevice"
	"go.yaml.in/yaml/v3"
)

const (
	chatID   = "soak-chat"
	secondID = "soak-chat-2"
	embedID  = "soak-embed"
)

type options struct {
	model       string
	secondModel string
	embedModel  string
	lib         string
	vdevice     string        // simulated hardware: a vdevice profile or scenario file
	faultEvery  time.Duration // with vdevice: lose an accelerator this often, for half the period
	bin         string
	repo        string
	out         string
	duration    time.Duration
	interval    time.Duration
	reloadAt    time.Duration
	settle      time.Duration
	drainWait   time.Duration
	stopWait    time.Duration
	replicas    int
	clients     int
	port        int
	sessions    int
	parallel    int
	queue       int
	context     int
	requestRing int
	offloadMiB  int
	offloadDisk int
	goroutineΔ  int
	fdΔ         int
	maxErrRate  float64
	maxRSSMiB   float64
	seed        uint64
	noReload    bool
	dryRun      bool
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "soak:", err)
		os.Exit(1)
	}
}

func parseFlags() options {
	var o options
	flag.StringVar(&o.model, "model", defaultModel(), "chat GGUF (default $TINGLY_QWEN or .local/qwen.gguf)")
	flag.StringVar(&o.secondModel, "second-model", "", "optional second chat GGUF added by the midway reload")
	flag.StringVar(&o.embedModel, "embed-model", "", "optional embedding GGUF; needs -lib so the worker uses llama.cpp")
	flag.StringVar(&o.lib, "lib", "", "llama.cpp directory passed to the worker; makes every model use llama.cpp")
	flag.StringVar(&o.vdevice, "vdevice", "", "experimental: run on simulated hardware, a vdevice profile (e.g. 2x-rtx4090-pcie4) or scenario file; excludes -lib")
	flag.DurationVar(&o.faultEvery, "fault-every", 0, "with -vdevice: lose an accelerator (in turn) this often for half the period (e.g. 10m); 0 injects nothing")
	flag.StringVar(&o.bin, "bin", "", "existing worker binary (default: build ./cmd/tingly-infer)")
	flag.StringVar(&o.repo, "repo", ".", "repository root")
	flag.StringVar(&o.out, "out", "", "output directory (default .local/soak/<timestamp>)")
	flag.DurationVar(&o.duration, "duration", 5*time.Minute, "traffic duration before the drain")
	flag.DurationVar(&o.interval, "interval", 10*time.Second, "sampling interval")
	flag.DurationVar(&o.reloadAt, "reload-at", 0, "when to hot-reload (default: half the duration)")
	flag.DurationVar(&o.settle, "settle", 20*time.Second, "idle time before the final sample, longer than sessionTTL")
	flag.DurationVar(&o.drainWait, "drain-wait", 30*time.Second, "how long to wait for in-flight requests to finish")
	flag.DurationVar(&o.stopWait, "stop-wait", 45*time.Second, "how long to wait for the worker to exit after SIGTERM")
	flag.IntVar(&o.replicas, "replicas", 1, "replicas of the primary chat model (1..16)")
	flag.IntVar(&o.clients, "clients", 4, "concurrent traffic clients")
	flag.IntVar(&o.port, "port", 0, "worker port (0 chooses a free loopback port)")
	flag.IntVar(&o.sessions, "sessions", 2, "explicit KV sessions per replica")
	flag.IntVar(&o.parallel, "parallel", 2, "admission slots per replica")
	flag.IntVar(&o.queue, "queue", 8, "admission queue length per replica")
	flag.IntVar(&o.context, "context", 512, "per-request token window")
	flag.IntVar(&o.requestRing, "request-ring", 64, "request traces retained for /debug/requests")
	flag.IntVar(&o.offloadMiB, "kv-offload-mib", 32, "host RAM budget for offloaded KV per replica (0 disables)")
	flag.IntVar(&o.offloadDisk, "kv-offload-disk-mib", 32, "disk budget for offloaded KV per replica (0 disables)")
	flag.IntVar(&o.goroutineΔ, "goroutine-delta", 8, "allowed goroutines above the baseline at the end")
	flag.IntVar(&o.fdΔ, "fd-delta", 8, "allowed open fds above the baseline at the end")
	flag.Float64Var(&o.maxErrRate, "max-error-rate", 0.02, "maximum fraction of failed requests")
	flag.Float64Var(&o.maxRSSMiB, "max-rss-growth-mib", 0, "fail when RSS grows more than this (0 reports only)")
	flag.Uint64Var(&o.seed, "seed", 1, "traffic plan seed")
	flag.BoolVar(&o.noReload, "no-reload", false, "skip the midway config hot reload")
	flag.BoolVar(&o.dryRun, "dry-run", false, "print the worker command and config, then exit")
	flag.Parse()
	return o
}

func defaultModel() string {
	if v := os.Getenv("TINGLY_QWEN"); v != "" {
		return v
	}
	return filepath.Join(".local", "qwen.gguf")
}

func (o *options) validate() error {
	if o.duration < 10*time.Second {
		return errors.New("-duration must be at least 10s")
	}
	if o.interval < time.Second || o.interval >= o.duration {
		return errors.New("-interval must be at least 1s and shorter than -duration")
	}
	if o.replicas < 1 || o.replicas > 16 {
		return errors.New("-replicas must be 1..16")
	}
	if o.clients < 1 || o.clients > 64 {
		return errors.New("-clients must be 1..64")
	}
	if o.parallel < 1 || o.queue < 0 || o.sessions < 0 {
		return errors.New("-parallel must be positive, -queue and -sessions nonnegative")
	}
	if o.context < 128 {
		return errors.New("-context must be at least 128")
	}
	if (o.offloadMiB == 0) != (o.offloadDisk == 0) {
		return errors.New("-kv-offload-disk-mib and -kv-offload-mib must both be set or both zero")
	}
	if o.maxErrRate < 0 || o.maxErrRate > 1 {
		return errors.New("-max-error-rate must be 0..1")
	}
	if o.reloadAt == 0 {
		o.reloadAt = o.duration / 2
	}
	if !o.noReload && (o.reloadAt < 5*time.Second || o.reloadAt > o.duration-5*time.Second) {
		return errors.New("-reload-at must leave at least 5s of traffic on each side")
	}
	if o.settle < 20*time.Second {
		return errors.New("-settle must be at least 20s; the generated session TTL is 15s")
	}
	if o.requestRing < 1 {
		return errors.New("-request-ring must be at least 1; the soak asserts the ring is enabled and bounded")
	}
	if o.embedModel != "" && o.lib == "" {
		return errors.New("-embed-model needs -lib: embedding models require llama.cpp")
	}
	if o.vdevice != "" && o.lib != "" {
		return errors.New("-vdevice replaces -lib: the simulated engine needs no llama.cpp runtime")
	}
	if o.faultEvery < 0 || o.faultEvery > 0 && o.vdevice == "" {
		return errors.New("-fault-every needs -vdevice and a positive period")
	}
	if o.vdevice != "" {
		if _, err := vdevice.LoadFile(o.vdevice); err != nil {
			return err
		}
	}
	if o.embedModel != "" && (o.sessions > 0 || o.offloadMiB > 0) {
		return errors.New("-embed-model needs -sessions 0 and -kv-offload-mib 0: runtime options are host-wide and an embedding-only model rejects chat KV")
	}
	if !o.dryRun {
		for _, p := range []string{o.model, o.secondModel, o.embedModel} {
			if p == "" {
				continue
			}
			st, err := os.Stat(p)
			if err != nil {
				return fmt.Errorf("model %s: %w", p, err)
			}
			if !st.Mode().IsRegular() {
				return fmt.Errorf("model %s is not a regular file", p)
			}
		}
		for _, pair := range [][2]string{{o.model, o.secondModel}, {o.model, o.embedModel}, {o.secondModel, o.embedModel}} {
			if pair[0] != "" && pair[1] != "" && samePath(pair[0], pair[1]) {
				return fmt.Errorf("model files must differ: %s and %s", pair[0], pair[1])
			}
		}
	}
	return nil
}

// samePath treats hard links and symlinks to one file as the same model.
func samePath(a, b string) bool {
	if ai, err := os.Stat(a); err == nil {
		if bi, err := os.Stat(b); err == nil {
			return os.SameFile(ai, bi)
		}
	}
	absA, errA := filepath.Abs(a)
	absB, errB := filepath.Abs(b)
	return errA == nil && errB == nil && absA == absB
}

func (o options) maxLoaded() int {
	n := o.replicas + 1 // room for the second model added by the reload
	if o.embedModel != "" {
		n++
	}
	return n
}

// ttlLine is omitted when sessions are disabled: a positive TTL without
// caching is rejected by the runtime.
func ttlLine(sessions int) string {
	if sessions == 0 {
		return ""
	}
	return "    sessionTTL: 15s\n"
}

func (o options) reloadParallel() int {
	if o.parallel > 1 {
		return o.parallel - 1
	}
	return o.parallel
}

// serviceYAML renders the InferenceService file. addSecond, parallel and
// queue are the fields the midway reload mutates.
func serviceYAML(o options, port int, addSecond bool, parallel, queue int) string {
	var b strings.Builder
	fmt.Fprintf(&b, `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: soak
spec:
  server:
    port: %d
    timeout: 2m
    drainTimeout: 20s
    requestRing: %d
  runtime:
    context: %d
    parallel: %d
    queue: %d
    sessions: %d
%s%s  resources:
    maxLoaded: %d
  reload:
    wait: 25s
    inPlace: true
  models:
    - id: %s
      path: %s
`, port, o.requestRing, o.context, parallel, queue, o.sessions, ttlLine(o.sessions), batchLine(o, parallel), o.maxLoaded(), chatID, strconv.Quote(o.model))
	if o.replicas > 1 {
		fmt.Fprintf(&b, "      replicas:\n        count: %d\n", o.replicas)
	}
	b.WriteString("      lifecycle:\n        preload: true\n")
	if o.embedModel != "" {
		fmt.Fprintf(&b, "    - id: %s\n      path: %s\n      lifecycle:\n        preload: false\n", embedID, strconv.Quote(o.embedModel))
	}
	if addSecond {
		fmt.Fprintf(&b, "    - id: %s\n      path: %s\n      lifecycle:\n        preload: true\n", secondID, strconv.Quote(o.secondModel))
	}
	return b.String()
}

type soak struct {
	vdevice string // the scenario file the worker runs on, with the fault script
	o       options
	dir     string
	cfgPath string
	logPath string
	worker  *exec.Cmd
	waited  chan struct{}
	exitErr error
	logFile *os.File
	baseURL string
	client  *http.Client
	traffic *traffic

	started time.Time
	samples []sample
	jsonl   *bufio.Writer
	jsonlF  *os.File

	initialGeneration int
	reloadGen         int
	reloadAt          time.Duration
	reloadErr         error
	reloadLatency     time.Duration
	scrapeErrors      int

	baseline    sample
	postReload  sample
	hasReloaded bool
	final       sample
	checks      []check
	exitCode    int
}

func run() error {
	o := parseFlags()
	if err := o.validate(); err != nil {
		return err
	}
	started := time.Now()
	if o.out == "" {
		o.out = filepath.Join(".local", "soak", started.Format("20060102-150405"))
	}
	dir, err := filepath.Abs(o.out)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	// The output directory belongs to this run; a SIGKILLed previous run may
	// have left offload files that would otherwise fail this run's check.
	if err := os.RemoveAll(filepath.Join(dir, "offload")); err != nil {
		return err
	}
	port, err := choosePort(o.port)
	if err != nil {
		return err
	}
	s := &soak{o: o, dir: dir, cfgPath: filepath.Join(dir, "service.yaml"), logPath: filepath.Join(dir, "worker.log"),
		baseURL: fmt.Sprintf("http://127.0.0.1:%d", port), reloadAt: o.reloadAt}
	s.client = &http.Client{Timeout: 3 * time.Minute, Transport: &http.Transport{}}
	if o.vdevice != "" {
		if s.vdevice, err = soakScenario(o, dir); err != nil {
			return err
		}
	}
	if err := writeFile(s.cfgPath, serviceYAML(o, port, false, o.parallel, o.queue)); err != nil {
		return err
	}
	if o.dryRun {
		fmt.Printf("worker: %s\nconfig: %s\n%s", s.workerCommand(port), s.cfgPath, serviceYAML(o, port, false, o.parallel, o.queue))
		return nil
	}
	fmt.Printf("soak: model=%s replicas=%d clients=%d duration=%s interval=%s out=%s\n", o.model, o.replicas, o.clients, o.duration, o.interval, dir)
	if err := s.startWorker(port); err != nil {
		return err
	}
	defer s.cleanup()
	if err := s.waitReady(); err != nil {
		return err
	}
	if err := s.warmup(); err != nil {
		return err
	}
	if s.initialGeneration = s.generation(); s.initialGeneration < 0 {
		return errors.New("worker did not report a configuration generation")
	}
	// Duration and reload timing start once the worker is warm.
	s.started = time.Now()
	if s.baseline, err = s.scrape(0); err != nil {
		return fmt.Errorf("baseline scrape: %w", err)
	}
	if err := s.openJSONL(); err != nil {
		return err
	}
	s.record(s.baseline)
	fmt.Printf("baseline: goroutines=%.0f rss=%.1fMiB fds=%.0f\n", s.baseline.Goroutines, mib(s.baseline.RSSBytes), s.baseline.OpenFDs)

	s.traffic = newTraffic(s)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		s.traffic.run(ctx)
		close(done)
	}()
	s.sampleLoop(cancel, done)
	if err := s.finish(); err != nil {
		return err
	}
	if failures := s.printSummary(); failures > 0 {
		return fmt.Errorf("%d hard check(s) failed; see %s", failures, s.dir)
	}
	return nil
}

// sampleLoop samples until the duration elapses, performs the reload and then
// cancels the traffic. It stops early only if the traffic itself ended.
func (s *soak) sampleLoop(cancel context.CancelFunc, done <-chan struct{}) {
	ticker := time.NewTicker(s.o.interval)
	defer ticker.Stop()
	reloaded := false
	for {
		select {
		case <-done:
			return
		case <-ticker.C:
			elapsed := time.Since(s.started)
			if !reloaded && !s.o.noReload && elapsed >= s.reloadAt {
				reloaded = true
				s.reload()
			}
			smp, err := s.scrape(elapsed)
			if err != nil {
				s.scrapeErrors++
				fmt.Printf("[%s] scrape failed: %v\n", clock(elapsed), err)
			} else {
				s.record(smp)
				if !s.hasReloaded && !s.o.noReload && s.reloadErr == nil && s.reloadGen > s.initialGeneration && elapsed >= s.reloadAt {
					s.postReload, s.hasReloaded = smp, true
				}
				d := s.traffic.snapshot()
				fmt.Printf("[%s] goroutines=%.0f rss=%.1fMiB fds=%.0f reqs=%d ok=%d err=%d cancel=%d busy=%d ring=%.0f\n",
					clock(elapsed), smp.Goroutines, mib(smp.RSSBytes), smp.OpenFDs, d.Sent, d.OK, d.Failed, d.Canceled, d.Busy, smp.Ring.Stored)
			}
			// Stop on the deadline even when every scrape is failing, and stop
			// at once if the worker is gone instead of spinning forever.
			if elapsed >= s.o.duration || s.workerExited() {
				if s.workerExited() {
					fmt.Printf("[%s] worker exited; stopping traffic\n", clock(elapsed))
				}
				cancel()
				return
			}
		}
	}
}

// workerArgs is the worker command line after the binary.
func (s *soak) workerArgs(port int) []string {
	args := []string{"-config", s.cfgPath, "-port", strconv.Itoa(port)}
	if s.o.lib != "" {
		args = append(args, "-lib", s.o.lib)
	}
	if s.vdevice != "" {
		args = append(args, "-lib", "none", "-vdevice", s.vdevice)
	}
	if s.o.offloadMiB > 0 {
		args = append(args, "-kv-offload-mib", strconv.Itoa(s.o.offloadMiB), "-kv-offload-dir", filepath.Join(s.dir, "offload"))
		if s.o.offloadDisk > 0 {
			args = append(args, "-kv-offload-disk-mib", strconv.Itoa(s.o.offloadDisk))
		}
	}
	return args
}

func (s *soak) workerCommand(port int) string {
	args := s.workerArgs(port)
	bin := s.o.bin
	if bin == "" {
		bin = filepath.Join(s.dir, "tingly-infer")
	}
	return bin + " " + strings.Join(args, " ")
}

func (s *soak) startWorker(port int) error {
	bin := s.o.bin
	if bin == "" {
		bin = filepath.Join(s.dir, "tingly-infer")
		fmt.Printf("building worker: %s\n", bin)
		build := exec.Command("go", "build", "-trimpath", "-o", bin, "./cmd/tingly-infer")
		build.Dir = s.o.repo
		build.Env = append(os.Environ(), "CGO_ENABLED=0")
		build.Stdout, build.Stderr = os.Stderr, os.Stderr
		if err := build.Run(); err != nil {
			return fmt.Errorf("build worker: %w", err)
		}
	} else if _, err := os.Stat(bin); err != nil {
		return fmt.Errorf("worker binary: %w", err)
	}
	logFile, err := os.Create(s.logPath)
	if err != nil {
		return err
	}
	s.logFile = logFile
	cmd := exec.Command(bin, s.workerArgs(port)...)
	cmd.Dir = s.o.repo
	// A key in the parent shell would make the worker demand a bearer token
	// the soak does not send. The soak owns this child; never inherit it.
	cmd.Env = withoutEnv(os.Environ(), "TINGLY_INFER_API_KEY")
	cmd.Stdout, cmd.Stderr = logFile, logFile
	if err := cmd.Start(); err != nil {
		return err
	}
	s.worker = cmd
	s.waited = make(chan struct{})
	go func() {
		s.exitErr = cmd.Wait()
		close(s.waited)
	}()
	return nil
}

func (s *soak) waitReady() error {
	deadline := time.Now().Add(2 * time.Minute)
	for time.Now().Before(deadline) {
		if s.workerExited() {
			return fmt.Errorf("worker exited during startup: %v\n%s", s.exitError(), tail(s.logPath, 20))
		}
		h, err := s.health()
		if err == nil && h.Status == "ready" {
			if m, ok := h.Models[chatID]; ok && (m.State == "idle" || m.State == "running") {
				return nil
			}
		}
		time.Sleep(250 * time.Millisecond)
	}
	return fmt.Errorf("worker not ready after 2m\n%s", tail(s.logPath, 20))
}

func (s *soak) warmup() error {
	for range 3 {
		code, _, _, err := postChat(context.Background(), s.client, s.baseURL, chatID, []message{{Role: "user", Content: "Say hello in one word."}}, 4, false, "")
		if err == nil && code == 200 {
			time.Sleep(300 * time.Millisecond)
			return nil
		}
		time.Sleep(time.Second)
	}
	return errors.New("warmup chat failed")
}

func (s *soak) reload() {
	prev := s.initialGeneration
	addSecond := s.o.secondModel != ""
	parallel, queue := s.o.parallel, s.o.queue
	if !addSecond {
		// No second model: change a runtime knob instead so the reload still
		// replaces the endpoint and exercises load-then-swap.
		parallel = s.o.reloadParallel()
		if parallel == s.o.parallel {
			queue = s.o.queue + 1
		}
	}
	body := serviceYAML(s.o, s.port(), addSecond, parallel, queue)
	if err := writeFile(s.cfgPath, body); err != nil {
		s.reloadErr = err
		return
	}
	start := time.Now()
	if err := signalReload(s.worker.Process); err != nil {
		s.reloadErr = err
		return
	}
	fmt.Printf("[%s] reloading config (second=%v parallel=%d queue=%d)\n", clock(time.Since(s.started)), addSecond, parallel, queue)
	deadline := time.Now().Add(60 * time.Second)
	for time.Now().Before(deadline) {
		if g := s.generation(); g > prev {
			s.reloadGen, s.reloadLatency = g, time.Since(start)
			if addSecond {
				s.traffic.addModel(secondID)
			}
			fmt.Printf("[%s] reload accepted generation %d in %s\n", clock(time.Since(s.started)), g, s.reloadLatency.Round(time.Millisecond))
			return
		}
		if s.workerExited() {
			s.reloadErr = errors.New("worker exited during reload")
			return
		}
		time.Sleep(250 * time.Millisecond)
	}
	s.reloadErr = fmt.Errorf("generation stayed at %d for 60s", prev)
	fmt.Printf("[%s] reload failed: %v\n", clock(time.Since(s.started)), s.reloadErr)
}

func (s *soak) port() int {
	_, p, err := net.SplitHostPort(strings.TrimPrefix(s.baseURL, "http://"))
	if err != nil {
		return 0
	}
	n, _ := strconv.Atoi(p)
	return n
}

func (s *soak) generation() int {
	h, err := s.health()
	if err != nil {
		return -1
	}
	return h.Generation
}

// finish drains traffic, waits for idle state and records the final sample,
// then stops the worker and evaluates every assertion.
func (s *soak) finish() error {
	if s.workerExited() {
		return fmt.Errorf("worker exited during the run: %v\n%s", s.exitErr, tail(s.logPath, 20))
	}
	s.traffic.wait(s.o.drainWait)
	deadline := time.Now().Add(s.o.drainWait)
	for time.Now().Before(deadline) {
		smp, err := s.scrape(time.Since(s.started))
		if err == nil && smp.totalActive() == 0 && s.traffic.snapshot().Inflight == 0 {
			break
		}
		time.Sleep(500 * time.Millisecond)
	}
	s.closeIdle()
	time.Sleep(s.o.settle)
	smp, err := s.scrape(time.Since(s.started))
	if err != nil {
		s.scrapeErrors++
		return fmt.Errorf("final scrape: %w", err)
	}
	s.final = smp
	s.record(s.final)
	s.closeIdle()
	s.stopWorker()
	s.evaluate()
	return nil
}

func (s *soak) closeIdle() {
	s.client.CloseIdleConnections()
}

func (s *soak) stopWorker() {
	if s.worker == nil || s.worker.Process == nil || s.waited == nil {
		return
	}
	_ = signalStop(s.worker.Process)
	select {
	case <-s.waited:
		s.exitCode = 0
		if s.exitErr != nil {
			var exit *exec.ExitError
			if errors.As(s.exitErr, &exit) {
				s.exitCode = exit.ExitCode()
			} else {
				s.exitCode = -1
			}
		}
	case <-time.After(s.o.stopWait):
		_ = s.worker.Process.Kill()
		<-s.waited
		s.exitCode = -1
	}
	if s.logFile != nil {
		s.logFile.Close()
		s.logFile = nil
	}
}

func (s *soak) exitError() error {
	select {
	case <-s.waited:
		return s.exitErr
	default:
		return nil
	}
}

func (s *soak) workerExited() bool {
	select {
	case <-s.waited:
		return true
	default:
		return false
	}
}

func (s *soak) cleanup() {
	if s.worker != nil && s.worker.Process != nil && s.waited != nil {
		select {
		case <-s.waited:
		default:
			_ = s.worker.Process.Kill()
			<-s.waited
		}
	}
	if s.jsonlF != nil {
		s.jsonl.Flush()
		s.jsonlF.Close()
	}
	if s.logFile != nil {
		s.logFile.Close()
	}
}

func (s *soak) openJSONL() error {
	f, err := os.Create(filepath.Join(s.dir, "samples.jsonl"))
	if err != nil {
		return err
	}
	s.jsonlF, s.jsonl = f, bufio.NewWriter(f)
	return nil
}

func (s *soak) record(smp sample) {
	s.samples = append(s.samples, smp)
	if s.jsonl == nil {
		return
	}
	data, err := json.Marshal(smp)
	if err != nil {
		return
	}
	s.jsonl.Write(data)
	s.jsonl.WriteByte('\n')
	s.jsonl.Flush()
}

func choosePort(port int) (int, error) {
	if port != 0 {
		return port, nil
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

// withoutEnv copies env without key, so the child starts unauthenticated.
func withoutEnv(env []string, key string) []string {
	out := make([]string, 0, len(env))
	for _, e := range env {
		if !strings.HasPrefix(e, key+"=") {
			out = append(out, e)
		}
	}
	return out
}

func writeFile(path, body string) error {
	return os.WriteFile(path, []byte(body), 0o600)
}

// tail returns at most n trailing lines of a log for an error message.
func tail(path string, n int) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	lines := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}

func clock(d time.Duration) string {
	d = d.Round(time.Second)
	return fmt.Sprintf("%02d:%02d", int(d.Minutes()), int(d.Seconds())%60)
}

func mib(bytes float64) float64 { return bytes / (1 << 20) }

// batchLine enables batching on simulated hardware, which stands in for
// llama.cpp on a GPU: parallel requests there need it.
func batchLine(o options, parallel int) string {
	if o.vdevice != "" && parallel > 1 {
		return "    batch: true\n"
	}
	return ""
}

// soakScenario writes the scenario the worker runs on: -vdevice plus, with
// -fault-every, a device-lost every period that lasts half of it, taking the
// first node's accelerators in turn, over the traffic duration.
func soakScenario(o options, dir string) (string, error) {
	sc, err := vdevice.LoadFile(o.vdevice)
	if err != nil {
		return "", err
	}
	sc.Name, sc.Extends = cmp.Or(sc.Name, "custom")+"+soak", ""
	if o.faultEvery > 0 {
		if len(sc.Nodes) == 0 {
			return "", errors.New("-vdevice scenario has no nodes")
		}
		devs := sc.Nodes[0].Devices
		if len(devs) == 0 {
			return "", errors.New("-fault-every needs a scenario with an accelerator to lose")
		}
		// Take the accelerators in turn, so a model sitting on any of them
		// is hit and moves to one that came back.
		k := 0
		for at := o.faultEvery; at < o.duration; at += o.faultEvery {
			when := vdevice.Duration(at)
			dev := devs[k%len(devs)]
			k++
			sc.Faults = append(sc.Faults, vdevice.Fault{Kind: vdevice.FaultDeviceLost, Device: sc.NodeID(0) + "/" + dev.Name, At: &when, For: vdevice.Duration(o.faultEvery / 2)})
		}
	}
	if err := sc.Validate(); err != nil {
		return "", err
	}
	data, err := yaml.Marshal(sc)
	if err != nil {
		return "", err
	}
	path := filepath.Join(dir, "vdevice.yaml")
	return path, writeFile(path, string(data))
}
