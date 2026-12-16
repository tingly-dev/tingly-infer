package sdcpp_test

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"path/filepath"
	"testing"

	"github.com/tingly-dev/tingly-infer/sdcpp"
)

// TestPublicSurface uses only the exported API. It needs no native library:
// Load on a missing path must fail cleanly, and image decoding is pure Go.
func TestPublicSurface(t *testing.T) {
	if got := sdcpp.LibraryFile(); got == "" {
		t.Fatal("LibraryFile is empty")
	}
	if got := sdcpp.StatusCancelled.String(); got != "cancelled" {
		t.Fatalf("StatusCancelled.String() = %q, want cancelled", got)
	}
	if _, err := sdcpp.Load(filepath.Join(t.TempDir(), "absent")); err == nil {
		t.Fatal("Load of a missing library succeeded")
	}

	img := image.NewNRGBA(image.Rect(0, 0, 2, 3))
	img.Set(1, 2, color.NRGBA{R: 255, A: 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	got, err := sdcpp.DecodeImage(buf.Bytes())
	if err != nil {
		t.Fatalf("DecodeImage: %v", err)
	}
	if got.Width != 2 || got.Height != 3 || got.Channels != 3 || len(got.Pix) != 2*3*3 {
		t.Fatalf("decoded image = %dx%dx%d with %d bytes", got.Width, got.Height, got.Channels, len(got.Pix))
	}
}
