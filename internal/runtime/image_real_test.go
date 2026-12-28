package runtime

import (
	"bytes"
	"context"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestRealImageManager runs SD-Turbo through the Manager on CPU: the model
// loads eagerly when first requested (probing its components), reports its
// footprint and idle-unloads. TINGLY_SD_LIB is the sd.cpp directory (or the
// library file) and TINGLY_SD_MODEL a single-file checkpoint. TINGLY_SD_OUT
// optionally keeps the PNG.
func TestRealImageManager(t *testing.T) {
	lib, model := testassets.Getenv("TINGLY_SD_LIB"), testassets.Getenv("TINGLY_SD_MODEL")
	if lib == "" || model == "" {
		testassets.Skip(t, "set TINGLY_SD_LIB and TINGLY_SD_MODEL")
	}
	cfg := ModelConfig{
		ID: "sd-turbo",
		Image: &ImageModel{
			Diffusion: model, Library: lib, Threads: 16,
			Defaults: ImageDefaults{Steps: 1, Width: 256, Height: 256, CFG: 1, Sampler: "euler_a", MaxWidth: 256, MaxHeight: 256},
		},
		KeepAlive: 2 * time.Second,
	}
	m, err := NewManager([]ModelConfig{cfg}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if s := m.Status()["sd-turbo"]; s.State != "registered" {
		t.Fatalf("image model loaded eagerly: %+v", s)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	seed := int64(42)
	var steps, total int
	start := time.Now()
	res, err := m.GenerateImage(ctx, "sd-turbo", ImageRequest{
		Prompt: "a lovely cat sitting on a wooden table, photo", Width: 256, Height: 256,
		Steps: 1, CFG: 1, Seed: &seed, Sampler: "euler_a",
		OnProgress: func(p ImageProgress) {
			if p.Stage == "sampling" {
				steps, total = p.Step, p.Steps
			}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("generated %d image(s) in %v; last sampling progress %d/%d; usage %+v",
		len(res.Images), time.Since(start), steps, total, res.Usage)
	if len(res.Images) != 1 || res.Seed != seed {
		t.Fatalf("result %+v", res)
	}
	im, err := png.Decode(bytes.NewReader(res.Images[0].PNG))
	if err != nil || im.Bounds().Dx() != 256 || im.Bounds().Dy() != 256 {
		t.Fatalf("PNG: %v %v", im.Bounds(), err)
	}
	if res.Usage.Steps != 1 || res.Usage.Megapixels <= 0 {
		t.Fatalf("usage %+v", res.Usage)
	}
	out := os.Getenv("TINGLY_SD_OUT")
	if out == "" {
		out = filepath.Join(t.TempDir(), "manager.png")
	}
	if err := os.WriteFile(out, res.Images[0].PNG, 0o600); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %s", out)
	if s := m.Status()["sd-turbo"]; s.Runtime == nil || s.Runtime.Image == nil || s.Runtime.Image.EstimatedMiB == 0 {
		t.Fatalf("status: %+v", s)
	} else {
		t.Logf("estimated %d MiB, measured %d MiB, step histogram %+v",
			s.Runtime.Image.EstimatedMiB, s.Runtime.Image.MeasuredMiB, s.Runtime.Image.Stats.StepSeconds)
	}

	// Idle unload: the native context is released after KeepAlive.
	deadline := time.Now().Add(30 * time.Second)
	for m.Status()["sd-turbo"].State != "registered" && time.Now().Before(deadline) {
		time.Sleep(50 * time.Millisecond)
	}
	if s := m.Status()["sd-turbo"]; s.State != "registered" || s.Unloads != 1 {
		t.Fatalf("idle unload failed: %+v", s)
	}
}
