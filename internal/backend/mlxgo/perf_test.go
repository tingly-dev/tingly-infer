package mlxgo

import (
	"context"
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
	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/benchmlx"
	"github.com/tingly-dev/tingly-infer/mlx"
	"github.com/tingly-dev/tingly-infer/mlx/graph/oracle"
)

// TestPerformance measures prefill/decode throughput, time to first token and
// memory for one MLX model. It is a manual benchmark; the `bench:mlx` Taskfile
// task sets the environment:
//
//	MLX_PERF_MODEL_DIR=<dir>    a model directory
//	MLX_PERF_MODEL=<org/name>   or an HF repo id (cache first, download if missing)
//	MLX_PERF_OUT=<file>         JSON output (default eval/perf/<model>.<hardware>-mlx-<version>-<threads>t.json under the repo root)
//	MLX_PERF_DEVICE=cpu|gpu     default cpu; gpu is Metal on Apple Silicon
//	MLX_PERF_OFFLINE=1          forbid downloads
//	MLX_PERF_ENDPOINT=<url>     mirror base URL (HF_ENDPOINT also works)
//	MLX_PERF_PROMPTS            default "128,1024"
//	MLX_PERF_STEPS              default 16
//
// MLX_GO_MODELS sets the HF cache root; otherwise HF_HUB_CACHE, HF_HOME/hub and
// ~/.cache/huggingface/hub are searched. `-- -endpoint URL` selects a mirror
// explicitly. The report uses the shared self-describing metadata format
// (schema tingly-infer/bench-mlx-v1 with the internal/artifact fingerprint) so
// machine, model, engine and config provenance is recorded alongside results.
// The CPU reference build is slow, so the 1024-token case can take tens of
// minutes per model.

// endpointFlag must be registered with the flag package: testing calls
// flag.Parse before any test runs, and an unregistered -endpoint would make
// `go test -args -endpoint URL` (and `task bench:mlx ... -- -endpoint URL`)
// exit with "flag provided but not defined".
var endpointFlag = flag.String("endpoint", "", "Hugging Face mirror base URL (overrides MLX_PERF_ENDPOINT and HF_ENDPOINT)")

func TestPerformance(t *testing.T) {
	repo := os.Getenv("MLX_PERF_MODEL")
	dir := os.Getenv("MLX_PERF_MODEL_DIR")
	out := os.Getenv("MLX_PERF_OUT")
	if repo == "" && dir == "" {
		t.Skip("set MLX_PERF_MODEL_DIR or MLX_PERF_MODEL to measure")
	}
	spec := dir
	if spec == "" {
		spec = repo
	}
	device := mlx.CPU
	deviceName := "cpu"
	switch strings.ToLower(os.Getenv("MLX_PERF_DEVICE")) {
	case "", "cpu":
	case "gpu", "metal":
		device, deviceName = mlx.GPU, "gpu"
	default:
		t.Fatalf("bad MLX_PERF_DEVICE %q (cpu or gpu)", os.Getenv("MLX_PERF_DEVICE"))
	}
	library := openLib(t)
	if ok, err := library.DeviceAvailable(device); err != nil {
		t.Fatal(err)
	} else if !ok {
		t.Fatalf("MLX device %s is not available", deviceName)
	}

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
		n, err := strconv.Atoi(v)
		if err != nil || n <= 0 {
			t.Fatalf("bad MLX_PERF_STEPS %q", v)
		}
		steps = n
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
	if revision == "" {
		// The unified evaluator resolves a pinned snapshot itself and passes
		// the directory; keep the revision in the shared report metadata.
		revision = strings.TrimSpace(os.Getenv("MLX_PERF_REVISION"))
	}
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
	host := artifact.DetectHost()
	rep := BuildPerfReport(PerfOptions{
		ModelName:      name,
		Repo:           repo,
		Revision:       revision,
		Family:         string(plan.Architecture.Family),
		Quantization:   quant,
		Device:         deviceName,
		ModelBytes:     benchmlx.DirBytes(dir),
		LoadSeconds:    load.Seconds(),
		MLXActiveBytes: active,
		MLXVersion:     library.Version(),
		Prompts:        prompts,
		Steps:          steps,
		Host:           host,
	})

	outPath := out
	root := benchmlx.FindRepoRoot(".")
	if outPath != "" && !filepath.IsAbs(outPath) && root != "" {
		outPath = filepath.Join(root, outPath)
	}
	if outPath == "" {
		rel := benchmlx.DefaultOutputPath(name, rep.Fingerprint, runtime.GOMAXPROCS(0))
		if root != "" {
			outPath = filepath.Join(root, rel)
		} else {
			outPath = rel
		}
	}

	// Warm up the graph: the first evaluation pays MLX's lazy compile/cache
	// costs, which would otherwise land in the first measured case.
	warm := time.Now()
	if _, err := m.Prefill(prompt); err != nil {
		t.Fatal(err)
	}
	rep.WarmupSeconds = time.Since(warm).Seconds()

	writeReport := func() {
		rep.Stamp(time.Now())
		if err := benchmlx.WriteReport(outPath, rep); err != nil {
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
			logits, err = m.Step(tok)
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
		c := benchmlx.Case{
			PromptTokens: n, Load1: load1(), PrefillSeconds: prefill.Seconds(),
			PrefillTokensPerSecond: float64(n) / prefill.Seconds(),
			TTFTSeconds:            prefill.Seconds() + first.Seconds(),
			DecodeSteps:            steps, DecodeSeconds: decode.Seconds(),
			DecodeTokensPerSecond: float64(steps) / decode.Seconds(),
			MLXPeakBytes:          peak, RSSBytes: artifact.ProcessRSS(), RSSPeakBytes: artifact.ProcessPeakRSS(),
		}
		rep.Cases = append(rep.Cases, c)
		writeReport() // keep earlier cases if a long later case is interrupted
		t.Logf("%s: prompt %d (load1 %.1f): prefill %.1f s (%.3f tok/s), TTFT %.1f s, decode %d steps %.1f s (%.3f tok/s), mlx peak %.0f MiB, rss peak %.0f MiB",
			name, n, c.Load1, c.PrefillSeconds, c.PrefillTokensPerSecond, c.TTFTSeconds, steps, c.DecodeSeconds, c.DecodeTokensPerSecond,
			float64(c.MLXPeakBytes)/(1<<20), float64(c.RSSPeakBytes)/(1<<20))
	}
	writeReport()
	t.Logf("wrote %s", outPath)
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

func load1() float64 {
	if l := artifact.LoadAvg(); len(l) > 0 {
		return l[0]
	}
	return 0
}
