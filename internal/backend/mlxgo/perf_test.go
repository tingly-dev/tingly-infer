package mlxgo

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgraph/oracle"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxrt"
)

// TestPerformance measures prefill/decode throughput, time to first token and
// memory for one model. It is a manual benchmark: set MLX_PERF_MODEL to an HF
// repo id, MLX_PERF_OUT to a JSON path (and the usual MLX_LIB/MLX_GO_MODELS),
// then run
//
//	go test ./internal/backend/mlxgo -run TestPerformance -v -timeout 3h
//
// MLX_PERF_PROMPTS (default "128,1024") and MLX_PERF_STEPS (default 16) tune
// the cases. The CPU reference build is slow, so the 1024-token case can take
// tens of minutes per model.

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
	LoadSec      float64     `json:"load_seconds"`
	WarmupSec    float64     `json:"warmup_seconds"`
	MLXActive    uint64      `json:"mlx_active_bytes_after_load"`
	Machine      perfMachine `json:"machine"`
	Cases        []perfCase  `json:"cases"`
}

func TestPerformance(t *testing.T) {
	repo := os.Getenv("MLX_PERF_MODEL")
	out := os.Getenv("MLX_PERF_OUT")
	root := os.Getenv("MLX_GO_MODELS")
	if repo == "" || out == "" || root == "" {
		t.Skip("set MLX_PERF_MODEL, MLX_PERF_OUT and MLX_GO_MODELS to measure")
	}
	library := openLib(t)

	ref, err := oracle.Load(filepath.Join(refDir(), strings.ReplaceAll(repo, "/", "--")+".json"))
	if err != nil {
		t.Fatalf("reference for %s: %v", repo, err)
	}
	dir, err := modelDir(root, repo, ref.Revision)
	if err != nil {
		t.Fatalf("%s: %v", repo, err)
	}

	start := time.Now()
	m, err := Open(dir, Options{Library: library})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	load := time.Since(start)

	plan := m.Plan()
	active, err := library.Memory().Active()
	if err != nil {
		t.Fatal(err)
	}
	quant := "unquantized"
	if plan.Quantization.Enabled {
		quant = fmt.Sprintf("%d-bit group %d %s", plan.Quantization.Bits, plan.Quantization.GroupSize, plan.Quantization.Mode)
	}
	rep := perfReport{
		Model: repo, Revision: ref.Revision, Family: string(plan.Architecture.Family),
		Quantization: quant, LoadSec: load.Seconds(), MLXActive: active,
		Machine: machineInfo(library),
	}

	// Warm up the graph: the first evaluation pays MLX's lazy compile/cache
	// costs, which would otherwise land in the first measured case.
	warm := time.Now()
	if _, err := m.Prefill(ref.Prompt); err != nil {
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

	for _, n := range prompts {
		tokens, err := promptTokens(ref.Prompt, n)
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
			PromptTokens: n, PrefillSec: prefill.Seconds(),
			PrefillTokSec: float64(n) / prefill.Seconds(),
			TTFTSec:       prefill.Seconds() + first.Seconds(),
			DecodeSteps:   steps, DecodeSec: decode.Seconds(),
			DecodeTokSec: float64(steps) / decode.Seconds(),
			MLXPeakBytes: peak, RSSBytes: rssNow(), RSSPeakBytes: rssPeak(),
		}
		rep.Cases = append(rep.Cases, c)
		t.Logf("%s: prompt %d: prefill %.1f s (%.3f tok/s), TTFT %.1f s, decode %d steps %.1f s (%.3f tok/s), mlx peak %.0f MiB, rss peak %.0f MiB",
			repo, n, c.PrefillSec, c.PrefillTokSec, c.TTFTSec, steps, c.DecodeSec, c.DecodeTokSec,
			float64(c.MLXPeakBytes)/(1<<20), float64(c.RSSPeakBytes)/(1<<20))
	}
	rep.Machine.Load1End = load1()
	rep.Machine.MLX = library.Version()

	b, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(out, append(b, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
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
