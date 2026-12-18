package runtime

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/device/metal"
	"github.com/tingly-dev/tingly-infer/internal/memory"
)

func TestLlamaOffloadOptions(t *testing.T) {
	for _, o := range []CPUOptions{
		{Backend: "cpu", GPULayers: -1}, {Backend: "cuda", GPUDevice: "CUDA0"},
		{Backend: "llama", GPULayers: -3}, {Backend: "llama", GPULayers: 65536},
		{Backend: "llama", GPUDevice: "CUDA0"}, {Backend: "llama", GPULayers: 4, Parallel: 2},
	} {
		if _, err := o.normalized(); err == nil {
			t.Fatal(o)
		}
	}
	b, err := memory.NewVRAMBudget(1024, 128)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := (CPUOptions{VRAM: b}).normalized(); err == nil {
		t.Fatal("accepted CPU budget")
	}
}

// Run without a GPU to exercise rejection, or explicitly name a device to
// require an actual model load and generation. Check llama loader logs for placement.
func TestLlamaGPUCheckpoint(t *testing.T) {
	lib, path := os.Getenv("YZMA_LIB"), os.Getenv("TINGLY_QWEN")
	if lib == "" || path == "" {
		t.Skip("set YZMA_LIB and TINGLY_QWEN")
	}
	devices, err := llamacpp.LlamaGPUs(lib)
	if err != nil {
		t.Fatal(err)
	}
	t.Log("devices", devices)
	opts := CPUOptions{Backend: "llama", Library: lib, GPULayers: -1, GPUDevice: "__not_a_device__"}
	if r, err := Open(path, opts); err == nil {
		r.Close()
		t.Fatal("GPU request fell back to CPU")
	} else if !strings.Contains(err.Error(), "no matching local llama GPU") &&
		(!strings.Contains(err.Error(), "no GPU device matching") || !strings.Contains(err.Error(), "CPU only")) {
		// No eligible GPU devices yields the CPU-only message; a GPU host
		// rejects the bogus name with the available-device list instead.
		t.Fatal(err)
	}
	opts.GPUDevice = os.Getenv("TINGLY_INFER_GPU_DEVICE")
	opts.GPUSplit = os.Getenv("TINGLY_INFER_GPU_SPLIT")
	if opts.GPUDevice == "" {
		t.Log("rejection verified, no GPU inference requested")
		return
	}
	r, err := Open(path, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if name, n := r.GPUOffload(); name != opts.GPUDevice || n != -1 {
		t.Fatal(name, n)
	}
	res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "只回答数字：一加一等于几？"}}, contracts.ChatOptions{MaxTokens: 16}, nil)
	if err != nil || !strings.Contains(res.Text, "2") {
		t.Fatal(res, err)
	}
	t.Log(res)
}

// BenchmarkLlamaChat compares request latency including context allocation,
// without model loading. The first visible text may span multiple tokens.
func BenchmarkLlamaChat(b *testing.B) {
	lib, path := os.Getenv("YZMA_LIB"), os.Getenv("TINGLY_QWEN")
	if lib == "" || path == "" {
		b.Skip("set YZMA_LIB and TINGLY_QWEN")
	}
	run := func(b *testing.B, device string, layers int) {
		r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, GPUDevice: device, GPULayers: layers})
		if err != nil {
			b.Fatal(err)
		}
		defer r.Close()
		msgs := []contracts.Message{{Role: "user", Content: "Write a short story about a bird flying over the sea."}}
		opt := contracts.ChatOptions{MaxTokens: 48}
		var first, total time.Duration
		var generated int
		for b.Loop() {
			start := time.Now()
			seen := false
			res, err := r.Chat(b.Context(), msgs, opt, func(text string) error {
				if !seen {
					first += time.Since(start)
					seen = true
				}
				return nil
			})
			total += time.Since(start)
			if err != nil || !seen {
				b.Fatal(res, err)
			}
			generated += res.CompletionTokens
		}
		b.ReportMetric(float64(first)/float64(time.Millisecond)/float64(b.N), "ms/first-text")
		b.ReportMetric(float64(generated)/total.Seconds(), "output-tok/s")
	}
	b.Run("cpu", func(b *testing.B) { run(b, "", 0) })
	if d := os.Getenv("TINGLY_INFER_GPU_DEVICE"); d != "" {
		b.Run("gpu", func(b *testing.B) { run(b, d, -1) })
	}
}

// Native Metal smoke test. It must not pass via CPU fallback.
func TestAutoMetalPrefix(t *testing.T) {
	lib, path := os.Getenv("YZMA_LIB"), os.Getenv("TINGLY_QWEN")
	if os.Getenv("TINGLY_TEST_METAL") != "1" {
		t.Skip("set TINGLY_TEST_METAL=1, YZMA_LIB and TINGLY_QWEN")
	}
	r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, GPULayers: metal.Auto, PrefixSlots: 2, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	p, ok := r.MetalPlan()
	before := r.Status()
	if !ok || p.Sequences != 3 || p.KV != 6 || p.Blocks != 24 || before.GPUDevice == "" || before.VRAM == nil {
		t.Fatal(p, before)
	}
	opt := contracts.ChatOptions{MaxTokens: 8, Prefix: cache.PrefixKey{Scope: "metal-test"}}
	msgs := []contracts.Message{{Role: "user", Content: "Please answer briefly in English. What is the capital of France?"}}
	cold, err := r.Chat(t.Context(), msgs, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	warm, err := r.Chat(t.Context(), msgs, opt, nil)
	if err != nil || cold.CachedTokens != 0 || warm.CachedTokens == 0 || warm.Text != cold.Text || cold.Text == "" {
		t.Fatal(cold, warm, err)
	}
	if r.Status().VRAM.Reserved != before.VRAM.Reserved+p.Context {
		t.Fatal(r.Status().VRAM)
	}
	if err := r.ForgetPrefixes(opt.Prefix.Scope); err != nil || r.Status().VRAM.Reserved != before.VRAM.Reserved {
		t.Fatal(r.Status().VRAM, err)
	}
	t.Log(p, warm.CachedTokens)
}
