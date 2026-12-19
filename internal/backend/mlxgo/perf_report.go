package mlxgo

import (
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/benchmlx"
	"github.com/tingly-dev/tingly-infer/mlx"
)

// PerfOptions describes the provenance of one MLX graph benchmark run. The
// report builder records the shared internal/artifact fingerprint so MLX
// results use the same self-describing metadata as eval-perf and quality
// baselines.
type PerfOptions struct {
	ModelName      string
	Repo           string
	Revision       string
	Family         string
	Quantization   string
	Device         string // cpu or gpu
	ModelBytes     int64
	LoadSeconds    float64
	WarmupSeconds  float64
	MLXActiveBytes uint64
	MLXVersion     string
	Prompts        []int
	Steps          int
	Host           artifact.Host
	Now            time.Time
}

// BuildPerfReport assembles the unified bench-mlx report header (metadata and
// model block) with no cases yet. Callers append measured cases and write the
// result with benchmlx.WriteReport/benchmlx.MarshalReport.
func BuildPerfReport(opts PerfOptions) benchmlx.Report {
	now := opts.Now
	if now.IsZero() {
		now = time.Now()
	}
	device := strings.ToLower(strings.TrimSpace(opts.Device))
	if device == "" {
		device = "cpu"
	}
	gpu := "none"
	if device != "cpu" {
		gpu = opts.Host.GPU
		if gpu == "" {
			gpu = "metal"
		}
	}
	model := artifact.Model{
		Name:         opts.ModelName,
		ID:           opts.ModelName,
		Repo:         opts.Repo,
		Revision:     opts.Revision,
		Architecture: opts.Family,
		Family:       opts.Family,
		Quantization: opts.Quantization,
		FileBytes:    opts.ModelBytes,
		FileMiB:      float64(opts.ModelBytes) / (1 << 20),
	}
	runtimeVersion := runtime.Version()
	if opts.MLXVersion != "" {
		runtimeVersion += " mlx=" + opts.MLXVersion
	}
	cfg := map[string]any{
		"device":           device,
		"threads":          runtime.GOMAXPROCS(0),
		"executor_threads": 1,
		"blas_threads":     blasThreads(),
		"prompts":          append([]int(nil), opts.Prompts...),
		"steps":            opts.Steps,
		"mlx_c_commit":     mlx.MlxCCommit,
	}
	host := opts.Host
	fp := artifact.Build(artifact.BuildInput{
		Model:          model,
		Engine:         "mlx",
		EngineVersion:  opts.MLXVersion,
		ModuleVersion:  mlx.MLXVersion,
		RuntimeVersion: runtimeVersion,
		GoVersion:      runtime.Version(),
		Config:         cfg,
		GPU:            gpu,
		SharedHost:     true,
		Date:           now,
		LoadAvgStart:   host.LoadAvg,
		LoadAvgEnd:     host.LoadAvg,
		Host:           &host,
	})
	return benchmlx.Report{
		Schema:                  benchmlx.Schema,
		GeneratedAt:             fp.Date,
		Fingerprint:             fp,
		Model:                   model,
		LoadSeconds:             opts.LoadSeconds,
		WarmupSeconds:           opts.WarmupSeconds,
		MLXActiveBytesAfterLoad: opts.MLXActiveBytes,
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
