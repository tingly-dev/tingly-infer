package mlxgo

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgraph/oracle"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxrt"
)

// TestPerformance measures prefill/decode throughput, time to first token and
// memory for one MLX model. It is a manual benchmark; the `bench:mlx` Taskfile
// task sets the environment:
//
//	MLX_PERF_MODEL_DIR=<dir>    a model directory
//	MLX_PERF_MODEL=<org/name>   or an HF repo id (cache first, download if missing)
//	MLX_PERF_OUT=<file>         JSON output (required)
//	MLX_PERF_DEVICE=cpu|gpu     default cpu; gpu is Metal on Apple Silicon
//	MLX_PERF_OFFLINE=1          forbid downloads
//	MLX_PERF_ENDPOINT=<url>     mirror base URL (HF_ENDPOINT also works)
//	MLX_PERF_PROMPTS            default "128,1024"
//	MLX_PERF_STEPS              default 16
//
// MLX_GO_MODELS sets the HF cache root; otherwise HF_HUB_CACHE, HF_HOME/hub and
// ~/.cache/huggingface/hub are searched. `-- -endpoint URL` selects a mirror
// explicitly. The CPU reference build is slow, so the 1024-token case can take
// tens of minutes per model.

// endpointFlag must be registered with the flag package: testing calls
// flag.Parse before any test runs, and an unregistered -endpoint would make
// `go test -args -endpoint URL` (and `task bench:mlx ... -- -endpoint URL`)
// exit with "flag provided but not defined".
var endpointFlag = flag.String("endpoint", "", "Hugging Face mirror base URL (overrides MLX_PERF_ENDPOINT and HF_ENDPOINT)")

type perfMachine struct {
	OS              string  `json:"os"`
	Arch            string  `json:"arch"`
	CPU             string  `json:"cpu"`
	LogicalCPUs     int     `json:"logical_cpus"`
	GOMAXPROCS      int     `json:"gomaxprocs"`
	ExecutorThreads int     `json:"executor_threads"`
	BlasThreads     string  `json:"blas_threads"`
	MemTotal        uint64  `json:"mem_total_bytes"`
	Load1           float64 `json:"load1_start"`
	Load1End        float64 `json:"load1_end"`
	MLX             string  `json:"mlx"`
}

type perfCase struct {
	PromptTokens  int     `json:"prompt_tokens"`
	Load1         float64 `json:"load1"`
	PrefillSec    float64 `json:"prefill_seconds"`
	PrefillTokSec float64 `json:"prefill_tokens_per_second"`
	TTFTSec       float64 `json:"ttft_seconds"`
	DecodeSteps   int     `json:"decode_steps"`
	DecodeSec     float64 `json:"decode_seconds"`
	DecodeTokSec  float64 `json:"decode_tokens_per_second"`
	MLXPeakBytes  uint64  `json:"mlx_peak_bytes"`
	RSSBytes      uint64  `json:"rss_bytes"`
	RSSPeakBytes  uint64  `json:"rss_peak_bytes"`
}

type perfReport struct {
	Model        string      `json:"model"`
	Revision     string      `json:"revision"`
	Family       string      `json:"family"`
	Quantization string      `json:"quantization"`
	Device       string      `json:"device"`
	LoadSec      float64     `json:"load_seconds"`
	WarmupSec    float64     `json:"warmup_seconds"`
	MLXActive    uint64      `json:"mlx_active_bytes_after_load"`
	Machine      perfMachine `json:"machine"`
	Cases        []perfCase  `json:"cases"`
}

func TestPerformance(t *testing.T) {
	repo := os.Getenv("MLX_PERF_MODEL")
	dir := os.Getenv("MLX_PERF_MODEL_DIR")
	out := os.Getenv("MLX_PERF_OUT")
	if out == "" || (repo == "" && dir == "") {
		t.Skip("set MLX_PERF_MODEL_DIR or MLX_PERF_MODEL, plus MLX_PERF_OUT, to measure")
	}
	spec := dir
	if spec == "" {
		spec = repo
	}
	device := mlxrt.CPU
	deviceName := "cpu"
	switch strings.ToLower(os.Getenv("MLX_PERF_DEVICE")) {
	case "", "cpu":
	case "gpu", "metal":
		device, deviceName = mlxrt.GPU, "gpu"
	default:
		t.Fatalf("bad MLX_PERF_DEVICE %q (cpu or gpu)", os.Getenv("MLX_PERF_DEVICE"))
	}
	library := openLib(t)
	if ok, err := library.DeviceAvailable(device); err != nil {
		t.Fatal(err)
	} else if !ok {
		t.Fatalf("MLX device %s is not available", deviceName)
	}

	cacheDir := os.Getenv("MLX_GO_MODELS")
	offline := false
	switch strings.ToLower(os.Getenv("MLX_PERF_OFFLINE")) {
	case "1", "true", "yes":
		offline = true
	}
	// Mirrors are first-class: -endpoint/--endpoint (after `go test -args`, or
	// `task bench:mlx ... -- -endpoint URL`) overrides MLX_PERF_ENDPOINT;
	// hfcache then falls back to HF_ENDPOINT when the value is empty.
	endpoint := *endpointFlag
	if endpoint == "" {
		endpoint = os.Getenv("MLX_PERF_ENDPOINT")
	}
	// Prefer the revision the committed prompt came from; it is cache-only so
	// a missing snapshot falls back to main instead of re-downloading old
	// weights.
	var prompt []int32
	var refRevision string
	if repo != "" {
		refPath := filepath.Join(refDir(), strings.ReplaceAll(repo, "/", "--")+".json")
		if _, err := os.Stat(refPath); err == nil {
			ref, err := oracle.Load(refPath)
			if err != nil {
				t.Fatalf("reference for %s: %v", repo, err)
			}
			prompt, refRevision = ref.Prompt, ref.Revision
		}
	}
	resolve := func(revision string, cacheOnly bool) (hfcache.Result, error) {
		r, err := hfcache.New(hfcache.Options{
			CacheDir: cacheDir, Endpoint: endpoint, Offline: cacheOnly || offline,
			Progress: func(p hfcache.Progress) {
				note := ""
				if p.SHA256 {
					note = " (sha256 ok)"
				}
				t.Logf("[hf] %d/%d %s %s%s", p.Index, p.Total, p.Path, hfcache.HumanBytes(p.Bytes), note)
			},
		})
		if err != nil {
			return hfcache.Result{}, err
		}
		return r.Resolve(context.Background(), spec, revision)
	}
	var res hfcache.Result
	var err error
	if refRevision != "" {
		if res, err = resolve(refRevision, true); err != nil {
			res, err = resolve("", false)
		}
	} else {
		res, err = resolve("", false)
	}
	if err != nil {
		t.Fatal(err)
	}
	dir, revision := res.Dir, res.Revision
	t.Logf("model %s: source=%s path=%s revision=%s downloaded=%s (sha256 verified %d, size-only %d)",
		spec, res.Source, dir, revision, hfcache.HumanBytes(res.Bytes), res.Verified, res.SizeOnly)

	start := time.Now()
	m, err := Open(dir, Options{Library: library, Device: device})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	load := time.Since(start)

	plan := m.Plan()
	if len(prompt) == 0 {
		prompt = syntheticPrompt(plan.Dims.Vocab, 26)
	}
	active, err := library.Memory().Active()
	if err != nil {
		t.Fatal(err)
	}
	quant := "unquantized"
	if plan.Quantization.Enabled {
		quant = fmt.Sprintf("%d-bit group %d %s", plan.Quantization.Bits, plan.Quantization.GroupSize, plan.Quantization.Mode)
	}
	name := repo
	if name == "" {
		name = dir
	}
	rep := perfReport{
		Model: name, Revision: revision, Family: string(plan.Architecture.Family),
		Quantization: quant, Device: deviceName, LoadSec: load.Seconds(), MLXActive: active,
		Machine: machineInfo(library),
	}

	// Warm up the graph: the first evaluation pays MLX's lazy compile/cache
	// costs, which would otherwise land in the first measured case.
	warm := time.Now()
	if _, err := m.Prefill(prompt); err != nil {
		t.Fatal(err)
	}
	rep.WarmupSec = time.Since(warm).Seconds()

	prompts := []int{128, 1024}
	if v := os.Getenv("MLX_PERF_PROMPTS"); v != "" {
		prompts = nil
		for _, s := range strings.Split(v, ",") {
			n, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil || n <= 0 {
				t.Fatalf("bad MLX_PERF_PROMPTS %q", v)
			}
			prompts = append(prompts, n)
		}
	}
	steps := 16
	if v := os.Getenv("MLX_PERF_STEPS"); v != "" {
		if steps, err = strconv.Atoi(v); err != nil || steps <= 0 {
			t.Fatalf("bad MLX_PERF_STEPS %q", v)
		}
	}

	rep.Machine.Load1End = load1()
	writeReport := func() {
		rep.Machine.Load1End = load1()
		rep.Machine.MLX = library.Version()
		b, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(out, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, n := range prompts {
		tokens, err := promptTokens(prompt, n)
		if err != nil {
			t.Fatal(err)
		}
		if err := library.Memory().ResetPeak(); err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		logits, err := m.Prefill(tokens)
		if err != nil {
			t.Fatal(err)
		}
		prefill := time.Since(t0)
		tok := argmax32(logits)

		t1 := time.Now()
		if _, err := m.Step(tok); err != nil {
			t.Fatal(err)
		}
		first := time.Since(t1)

		t2 := time.Now()
		for i := 0; i < steps; i++ {
			logits, err := m.Step(tok)
			if err != nil {
				t.Fatal(err)
			}
			tok = argmax32(logits)
		}
		decode := time.Since(t2)

		peak, err := library.Memory().Peak()
		if err != nil {
			t.Fatal(err)
		}
		c := perfCase{
			PromptTokens: n, Load1: load1(), PrefillSec: prefill.Seconds(),
			PrefillTokSec: float64(n) / prefill.Seconds(),
			TTFTSec:       prefill.Seconds() + first.Seconds(),
			DecodeSteps:   steps, DecodeSec: decode.Seconds(),
			DecodeTokSec: float64(steps) / decode.Seconds(),
			MLXPeakBytes: peak, RSSBytes: rssNow(), RSSPeakBytes: rssPeak(),
		}
		rep.Cases = append(rep.Cases, c)
		writeReport() // keep earlier cases if a long later case is interrupted
		t.Logf("%s: prompt %d (load1 %.1f): prefill %.1f s (%.3f tok/s), TTFT %.1f s, decode %d steps %.1f s (%.3f tok/s), mlx peak %.0f MiB, rss peak %.0f MiB",
			name, n, c.Load1, c.PrefillSec, c.PrefillTokSec, c.TTFTSec, steps, c.DecodeSec, c.DecodeTokSec,
			float64(c.MLXPeakBytes)/(1<<20), float64(c.RSSPeakBytes)/(1<<20))
	}
	writeReport()
	t.Logf("wrote %s", out)
}

func promptTokens(base []int32, n int) ([]int32, error) {
	if len(base) == 0 {
		return nil, fmt.Errorf("empty reference prompt")
	}
	out := make([]int32, n)
	for i := range out {
		out[i] = base[i%len(base)]
	}
	return out, nil
}

// syntheticPrompt builds a valid prompt for a model directory with no
// committed reference: token ids 1..vocab-1 cycled.
func syntheticPrompt(vocab, n int) []int32 {
	if vocab <= 1 {
		return []int32{0}
	}
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(1 + i%(vocab-1))
	}
	return out
}

func argmax32(v []float32) int32 {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return int32(best)
}

func machineInfo(lib *mlxrt.Library) perfMachine {
	return perfMachine{
		OS: runtime.GOOS, Arch: runtime.GOARCH, CPU: cpuModel(),
		LogicalCPUs: runtime.NumCPU(), GOMAXPROCS: runtime.GOMAXPROCS(0),
		ExecutorThreads: 1, BlasThreads: blasThreads(),
		MemTotal: memTotal(), Load1: load1(), MLX: lib.Version(),
	}
}

// blasThreads records the thread limits in the environment. The harness does
// not set them; the MLX CPU backend's own pool is not visible from Go.
func blasThreads() string {
	var set []string
	for _, k := range []string{"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"} {
		if v := os.Getenv(k); v != "" {
			set = append(set, k+"="+v)
		}
	}
	if len(set) == 0 {
		return "unset (library default)"
	}
	return strings.Join(set, ",")
}

func cpuModel() string {
	b, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "model name") {
			if _, v, ok := strings.Cut(line, ":"); ok {
				return strings.TrimSpace(v)
			}
		}
	}
	return ""
}

func memTotal() uint64 {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "MemTotal:") {
			f := strings.Fields(line)
			if len(f) >= 2 {
				n, _ := strconv.ParseUint(f[1], 10, 64)
				return n * 1024
			}
		}
	}
	return 0
}

func load1() float64 {
	b, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return 0
	}
	f := strings.Fields(string(b))
	if len(f) == 0 {
		return 0
	}
	v, _ := strconv.ParseFloat(f[0], 64)
	return v
}

func rssNow() uint64 { return statusKB("VmRSS:") * 1024 }

func rssPeak() uint64 { return statusKB("VmHWM:") * 1024 }

func statusKB(key string) uint64 {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, key) {
			f := strings.Fields(line)
			if len(f) >= 2 {
				n, _ := strconv.ParseUint(f[1], 10, 64)
				return n
			}
		}
	}
	return 0
}
