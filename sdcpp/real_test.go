package sdcpp

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestRealGenerate loads the real library and generates one image on CPU.
// TINGLY_SD_LIB is the directory of libstable-diffusion; TINGLY_SD_MODEL a
// single-file checkpoint, e.g. SD-Turbo sd_turbo-f16-q8_0.gguf. TINGLY_SD_OUT
// optionally names a PNG to keep.
func TestRealGenerate(t *testing.T) {
	lib, model := testassets.Getenv("TINGLY_SD_LIB"), testassets.Getenv("TINGLY_SD_MODEL")
	if lib == "" || model == "" {
		testassets.Skip(t, "set TINGLY_SD_LIB and TINGLY_SD_MODEL")
	}
	l, err := Load(lib)
	if err != nil {
		t.Fatal(err)
	}
	v, c := l.Version()
	t.Logf("stable-diffusion.cpp %s (%s)", v, c)
	t.Logf("devices: %q", l.Devices())
	l.SetLogger(func(level int, text string) {
		if level >= 3 {
			t.Logf("sd[%d] %s", level, strings.TrimSpace(text))
		}
	})
	defer l.SetLogger(nil)

	ctx, err := l.NewContext(ContextOptions{ModelPath: model, Threads: 16})
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()

	seed := int64(42)
	req := Request{Prompt: "a lovely cat sitting on a wooden table, photo", Width: 512, Height: 512,
		Steps: 1, CFG: 1, Seed: &seed, Sampler: "euler_a"}
	var events []Progress
	start := time.Now()
	res, err := ctx.Generate(context.Background(), req, func(p Progress) {
		if p.Stage == "sampling" {
			events = append(events, p)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("generated %d image(s) in %v, %d sampling events", len(res.Images), time.Since(start), len(events))
	im := res.Images[0]
	if im.Width != 512 || im.Height != 512 || im.Channels != 3 {
		t.Fatalf("image %dx%dx%d", im.Width, im.Height, im.Channels)
	}
	if len(events) == 0 || events[len(events)-1].Completed != events[len(events)-1].Total {
		t.Fatalf("sampling progress %+v", events)
	}
	var lo, hi byte = 255, 0
	for _, b := range im.Pix {
		lo, hi = min(lo, b), max(hi, b)
	}
	if hi-lo < 32 {
		t.Fatalf("flat image: pixel range %d..%d", lo, hi)
	}
	out := os.Getenv("TINGLY_SD_OUT")
	if out == "" {
		out = filepath.Join(t.TempDir(), "cat.png")
	}
	f, err := os.Create(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := im.PNG(f); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %s", out)

	// Cancel a longer run shortly after sampling starts.
	cctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req.Steps = 20
	start = time.Now()
	_, err = ctx.Generate(cctx, req, func(p Progress) {
		if p.Stage == "sampling" && p.Completed >= 1 {
			cancel()
		}
	})
	if err == nil {
		t.Fatal("cancelled generation succeeded")
	}
	t.Logf("cancel returned after %v: %v", time.Since(start), err)
	if _, err := ctx.Generate(context.Background(), Request{Prompt: "a red cube", Width: 256, Height: 256, Steps: 1, CFG: 1, Seed: &seed}, nil); err != nil {
		t.Fatalf("context unusable after cancel: %v", err)
	}
}
