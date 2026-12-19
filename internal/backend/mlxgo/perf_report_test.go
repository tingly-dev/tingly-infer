package mlxgo

import (
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/benchmlx"
	"github.com/tingly-dev/tingly-infer/mlx"
)

func TestBuildPerfReportUnifiedMetadata(t *testing.T) {
	host := artifact.Host{
		OS:        "darwin",
		OSVersion: "macOS 15.5 (24F74)",
		Arch:      "arm64",
		CPUModel:  "Apple M2 Max",
		Cores:     12,
		RAMBytes:  68719476736,
		LoadAvg:   []float64{1.25, 2.5, 3.75},
		GPU:       "Apple M2 Max",
	}
	at := time.Date(2026, 12, 19, 2, 21, 0, 0, time.UTC)
	rep := BuildPerfReport(PerfOptions{
		ModelName:      "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
		Repo:           "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
		Revision:       "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
		Family:         "qwen2",
		Quantization:   "4-bit group 64 affine",
		Device:         "gpu",
		ModelBytes:     281161472,
		LoadSeconds:    0.06,
		WarmupSeconds:  0.03,
		MLXActiveBytes: 281161472,
		MLXVersion:     "0.32.5",
		Prompts:        []int{128, 1024},
		Steps:          16,
		Host:           host,
		Now:            at,
	})
	if err := rep.Validate(); err != nil {
		t.Fatalf("report invalid: %v", err)
	}
	fp := rep.Fingerprint
	if fp.Engine != "mlx" || fp.EngineVersion != "0.32.5" || fp.ModuleVersion != mlx.MLXVersion {
		t.Fatalf("engine = %+v", fp)
	}
	if fp.ModelName != rep.Model.Repo || fp.ModelRevision != rep.Model.Revision || fp.ModelFamily != "qwen2" ||
		fp.Quant != "4-bit group 64 affine" || fp.ModelSHA256 != "" {
		t.Fatalf("model identity = %+v", fp)
	}
	if fp.OS != "darwin/arm64" || fp.OSVersion != "macOS 15.5 (24F74)" || fp.Arch != "arm64" {
		t.Fatalf("os = %+v", fp)
	}
	if fp.Hardware.CPUModel != "Apple M2 Max" || fp.Hardware.RAMBytes != 68719476736 || fp.Hardware.GPU != "Apple M2 Max" ||
		fp.Hardware.Cores != 12 || !fp.Hardware.SharedHost {
		t.Fatalf("hardware = %+v", fp.Hardware)
	}
	if fp.Config["device"] != "gpu" || fp.Config["steps"] != 16 || fp.Config["mlx_c_commit"] != mlx.MlxCCommit {
		t.Fatalf("config = %+v", fp.Config)
	}
	if prompts, ok := fp.Config["prompts"].([]int); !ok || len(prompts) != 2 || prompts[1] != 1024 {
		t.Fatalf("prompts config = %#v", fp.Config["prompts"])
	}
	if rep.GeneratedAt != "2026-12-19T02:21:00Z" || fp.Date != rep.GeneratedAt {
		t.Fatalf("dates = %q / %q", rep.GeneratedAt, fp.Date)
	}
	if rep.Model.FileBytes != 281161472 || rep.Model.FileMiB <= 0 {
		t.Fatalf("model files = %+v", rep.Model)
	}
	// CPU device records gpu=none even on an Apple Silicon host.
	cpu := BuildPerfReport(PerfOptions{ModelName: "local/dir", Device: "cpu", Revision: "r", Quantization: "unquantized", Host: host, Now: at})
	if cpu.Fingerprint.Hardware.GPU != "none" || cpu.Fingerprint.OS != "darwin/arm64" {
		t.Fatalf("cpu report = %+v", cpu.Fingerprint)
	}
	if _, err := benchmlx.MarshalReport(rep); err != nil {
		t.Fatal(err)
	}
}
