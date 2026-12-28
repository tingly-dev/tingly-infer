package runtime

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestRealImageManagerEdit runs the img2img and inpainting paths end to end
// on CPU with SD-Turbo: a text-to-image baseline, one img2img pass over that
// image with a changed prompt, and one masked inpainting pass. It is gated on
// TINGLY_SD_LIB and TINGLY_SD_MODEL; TINGLY_SD_EDIT_DIR optionally keeps the
// three PNGs.
func TestRealImageManagerEdit(t *testing.T) {
	lib, model := testassets.Getenv("TINGLY_SD_LIB"), testassets.Getenv("TINGLY_SD_MODEL")
	if lib == "" || model == "" {
		testassets.Skip(t, "set TINGLY_SD_LIB and TINGLY_SD_MODEL")
	}
	cfg := ModelConfig{
		ID: "sd-turbo",
		Image: &ImageModel{
			Diffusion: model, Library: lib, Threads: 16,
			Defaults: ImageDefaults{Steps: 2, Width: 256, Height: 256, CFG: 1, Sampler: "euler_a", MaxWidth: 256, MaxHeight: 256},
		},
	}
	m, err := NewManager([]ModelConfig{cfg}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	dir := os.Getenv("TINGLY_SD_EDIT_DIR")
	if dir == "" {
		dir = t.TempDir()
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	seed := int64(42)
	run := func(name string, req ImageRequest) ImageResult {
		t.Helper()
		start := time.Now()
		res, err := m.GenerateImage(ctx, "sd-turbo", req)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(res.Images) != 1 {
			t.Fatalf("%s: %d images", name, len(res.Images))
		}
		im, err := png.Decode(bytes.NewReader(res.Images[0].PNG))
		if err != nil {
			t.Fatalf("%s: decode PNG: %v", name, err)
		}
		if im.Bounds().Dx() != 256 || im.Bounds().Dy() != 256 {
			t.Fatalf("%s: PNG size %v", name, im.Bounds())
		}
		var lo, hi uint8 = 255, 0
		b := im.Bounds()
		for y := b.Min.Y; y < b.Max.Y; y++ {
			for x := b.Min.X; x < b.Max.X; x++ {
				r, _, _, _ := im.At(x, y).RGBA()
				v := uint8(r >> 8)
				lo, hi = min(lo, v), max(hi, v)
			}
		}
		if hi-lo < 8 {
			t.Fatalf("%s: flat output", name)
		}
		out := filepath.Join(dir, name+".png")
		if err := os.WriteFile(out, res.Images[0].PNG, 0o600); err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: %v, usage %+v, wrote %s", name, time.Since(start), res.Usage, out)
		return res
	}

	base := run("01-txt2img", ImageRequest{
		Prompt: "a lovely cat sitting on a wooden table, photo", Width: 256, Height: 256,
		Steps: 2, CFG: 1, Seed: &seed, Sampler: "euler_a",
	})

	// img2img: repaint half of the generated image from a changed prompt.
	edited := run("02-img2img", ImageRequest{
		Prompt: "a red fox sitting on a wooden table, photo", Width: 256, Height: 256,
		Steps: 2, CFG: 1, Seed: &seed, Sampler: "euler_a",
		InitImage: base.Images[0].PNG, Strength: .5,
	})
	if bytes.Equal(edited.Images[0].PNG, base.Images[0].PNG) {
		t.Fatal("img2img returned the baseline unchanged")
	}

	// Inpainting: regenerate a white centre rectangle while keeping the rest
	// of the baseline. SD-Turbo is not an inpaint checkpoint, so sd.cpp uses
	// its generic masked denoise path.
	mask := image.NewGray(image.Rect(0, 0, 256, 256))
	for y := range 256 {
		for x := range 256 {
			v := uint8(0)
			if x >= 96 && x < 160 && y >= 96 && y < 160 {
				v = 255
			}
			mask.SetGray(x, y, color.Gray{Y: v})
		}
	}
	var maskPNG bytes.Buffer
	if err := png.Encode(&maskPNG, mask); err != nil {
		t.Fatal(err)
	}
	run("03-inpaint", ImageRequest{
		Prompt: "a bright red ball on a wooden table", Width: 256, Height: 256,
		Steps: 2, CFG: 1, Seed: &seed, Sampler: "euler_a",
		InitImage: base.Images[0].PNG, Mask: maskPNG.Bytes(), Strength: .75,
	})
}
