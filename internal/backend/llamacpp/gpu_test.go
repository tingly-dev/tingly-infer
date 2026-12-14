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
