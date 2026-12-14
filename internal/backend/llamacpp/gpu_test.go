package llamacpp

import (
	"testing"

	"github.com/hybridgroup/yzma/pkg/llama"
)

func TestGPUSelection(t *testing.T) {
	devices := []LlamaGPU{{Name: "CUDA0", handle: 11}, {Name: "CUDA1", handle: 12}}
	if gpu, err := selectGPU(devices, ""); err != nil || gpu.Name != "CUDA0" {
		t.Fatal(gpu, err)
	}
	if _, err := selectGPU(nil, ""); err == nil {
		t.Fatal("accepted missing GPU")
	}
	if _, err := selectGPU(devices, "CUDA2"); err == nil {
		t.Fatal("silently changed GPU")
	}
	gpu, err := selectGPU(devices, "CUDA1")
	if err != nil || gpu.handle != 12 {
		t.Fatal(gpu, err)
	}
	for _, count := range []int{7, -1} {
		p := llama.ModelParams{MainGpu: 4, SplitMode: llama.SplitModeLayer}
		list, err := configureGPU(&p, gpu.handle, count)
		if err != nil || len(list) != 2 || list[0] != 12 || list[1] != 0 || p.Devices == 0 || p.MainGpu != 0 || p.SplitMode != llama.SplitModeNone {
			t.Fatal(list, p, err)
		}
		if count == 7 && p.NGpuLayers != 7 || count == -1 && p.NGpuLayers != 65535 {
			t.Fatal(p.NGpuLayers)
		}
	}
}

func TestLayers(t *testing.T) {
	for _, bad := range [][2]string{{"A", "1"}, {"A,A", ""}, {"A,", ""}, {"A,B", "1"}, {"A,B", "NaN,1"}, {"A,B", "1,0"}, {"A,B", "-1,1"}, {"A,B", "1,Inf"}} {
		if _, err := LayerRatios(bad[0], bad[1], -1); err == nil {
			t.Fatal(bad)
		}
	}
	split, err := LayerRatios("B,A", "3,2", -1)
	if err != nil || split[1] != 2 {
		t.Fatal(split, err)
	}
	p := llama.ModelParams{}
	group := []LlamaGPU{{handle: 12}, {handle: 11}}
	list, err := configureGroup(&p, group, -1, split, "")
	if err != nil || p.SplitMode != llama.SplitModeLayer || p.TensorSplit != &split[0] || len(list) != 3 || list[0] != 12 || list[1] != 11 || list[2] != 0 {
		t.Fatal(p, list, err)
	}
	if _, err := configureGroup(&p, group, -1, split, "row"); err != nil || p.SplitMode != llama.SplitModeRow {
		t.Fatal(p.SplitMode, err)
	}
	if _, err := configureGroup(&p, group[:1], -1, nil, "row"); err != nil || p.SplitMode != llama.SplitModeNone {
		t.Fatal("single device must not split", p.SplitMode, err)
	}
	if _, err := configureGroup(&p, group, -1, split, "tensor"); err == nil {
		t.Fatal("accepted unsupported split mode")
	}
	group[1].Backend = "other"
	if _, err := configureGroup(&p, group, 2, split, ""); err == nil {
		t.Fatal("mixed backends")
	}
}
