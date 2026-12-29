package runtime

import (
	"os"
	goruntime "runtime"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/metal"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/internal/textmatch"
)

func TestLlamaOffloadOptions(t *testing.T) {
	for _, o := range []CPUOptions{
		{Backend: "mlx", OffloadLayers: -1}, {Backend: "mlx", Devices: "CUDA0"},
		{Backend: "llama", OffloadLayers: -3}, {Backend: "llama", OffloadLayers: 65536},
		{Backend: "llama", Devices: "CUDA0"}, {Backend: "llama", OffloadLayers: 4, Parallel: 2},
	} {
		if _, err := o.normalized(); err == nil {
			t.Fatal(o)
		}
	}
	b, err := memory.NewDeviceBudget(1024, 128)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := (CPUOptions{DeviceBudget: b}).normalized(); err == nil {
		t.Fatal("accepted CPU budget")
	}
}

// Run without a GPU to exercise rejection, or explicitly name a device to
// require an actual model load and generation. Check llama loader logs for placement.
func TestLlamaDeviceCheckpoint(t *testing.T) {
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_QWEN")
	if lib == "" || path == "" {
		testassets.Skip(t, "set YZMA_LIB and TINGLY_QWEN")
	}
	devices, err := llamacpp.Devices(lib)
	if err != nil {
		t.Fatal(err)
	}
	t.Log("devices", devices)
	opts := CPUOptions{Backend: "llama", Library: lib, OffloadLayers: -1, Devices: "__not_a_device__"}
	if r, err := Open(path, opts); err == nil {
		r.Close()
		t.Fatal("GPU request fell back to CPU")
	} else if !strings.Contains(err.Error(), "no matching local llama GPU") &&
		(!strings.Contains(err.Error(), "no GPU device matching") || !strings.Contains(err.Error(), "CPU only")) {
		// No eligible GPU devices yields the CPU-only message; a GPU host
		// rejects the bogus name with the available-device list instead.
		t.Fatal(err)
	}
	opts.Devices = os.Getenv("TINGLY_INFER_DEVICES")
	opts.Split = os.Getenv("TINGLY_INFER_SPLIT")
	if opts.Devices == "" {
		t.Log("rejection verified, no GPU inference requested")
		return
	}
	r, err := Open(path, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if name, n := r.Offload(); name != opts.Devices || n != -1 {
		t.Fatal(name, n)
	}
	// An echo prompt: "一加一等于几？" put "2" only 0.94 nat ahead of "两" on
	// Qwen2.5-0.5B CPU, so GPU numerics could flip it; this one leads by 4.4.
	res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "只回复数字 2，不要输出其他内容。"}}, contracts.ChatOptions{MaxTokens: 16}, nil)
	if err != nil || !textmatch.Echoes(res.Text, "2", "两", "二") {
		t.Fatal(res, err)
	}
	t.Log(res)
}

// BenchmarkLlamaChat compares request latency including context allocation,
// without model loading. The first visible text may span multiple tokens.
func BenchmarkLlamaChat(b *testing.B) {
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_QWEN")
	if lib == "" || path == "" {
		testassets.Skip(b, "set YZMA_LIB and TINGLY_QWEN")
	}
	run := func(b *testing.B, device string, layers int) {
		r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Devices: device, OffloadLayers: layers})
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
	if d := os.Getenv("TINGLY_INFER_DEVICES"); d != "" {
		b.Run("gpu", func(b *testing.B) { run(b, d, -1) })
	}
}

// Native Metal smoke test. It must not pass via CPU fallback. It runs by
// default on Apple Silicon (TINGLY_TEST_METAL=0 opts out) and elsewhere only
// with TINGLY_TEST_METAL=1.
func TestAutoMetalPrefix(t *testing.T) {
	switch os.Getenv("TINGLY_TEST_METAL") {
	case "1":
	case "":
		if goruntime.GOOS != "darwin" || goruntime.GOARCH != "arm64" {
			t.Skip("Metal smoke runs on Apple Silicon; set TINGLY_TEST_METAL=1 to force it")
		}
	default:
		t.Skip("TINGLY_TEST_METAL=" + os.Getenv("TINGLY_TEST_METAL"))
	}
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_QWEN")
	if lib == "" || path == "" {
		testassets.Skip(t, "Metal smoke needs YZMA_LIB and TINGLY_QWEN")
	}
	r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, OffloadLayers: metal.Auto, PrefixSlots: 2, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	p, ok := r.MetalPlan()
	before := r.Status()
	if !ok || p.Sequences != 3 || p.KV != 6 || p.Blocks != 24 || before.Devices == "" || before.DeviceBudget == nil {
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
	if r.Status().DeviceBudget.Reserved != before.DeviceBudget.Reserved+p.Context {
		t.Fatal(r.Status().DeviceBudget)
	}
	if err := r.ForgetPrefixes(opt.Prefix.Scope); err != nil || r.Status().DeviceBudget.Reserved != before.DeviceBudget.Reserved {
		t.Fatal(r.Status().DeviceBudget, err)
	}
	t.Log(p, warm.CachedTokens)
}
