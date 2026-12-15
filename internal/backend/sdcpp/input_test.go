package sdcpp

import (
	"bytes"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"testing"
)

func pngBytes(t *testing.T, m image.Image) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, m); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestDecodeImageRGBAndAlpha(t *testing.T) {
	m := image.NewNRGBA(image.Rect(0, 0, 2, 1))
	m.SetNRGBA(0, 0, color.NRGBA{R: 200, G: 100, B: 50, A: 255})
	// Half-transparent red composites over white.
	m.SetNRGBA(1, 0, color.NRGBA{R: 200, G: 0, B: 0, A: 128})
	im, err := DecodeImage(pngBytes(t, m))
	if err != nil {
		t.Fatal(err)
	}
	if im.Channels != 3 || im.Width != 2 || im.Height != 1 || len(im.Pix) != 6 {
		t.Fatalf("image %+v", im)
	}
	if im.Pix[0] != 200 || im.Pix[1] != 100 || im.Pix[2] != 50 {
		t.Fatalf("opaque pixel %v", im.Pix[:3])
	}
	if im.Pix[3] < 227 || im.Pix[4] < 127 || im.Pix[5] < 127 {
		t.Fatalf("alpha composite %v", im.Pix[3:])
	}
}

func TestDecodeImageJPEG(t *testing.T) {
	m := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for i := range m.Pix {
		m.Pix[i] = 200
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, m, nil); err != nil {
		t.Fatal(err)
	}
	im, err := DecodeImage(buf.Bytes())
	if err != nil || im.Width != 8 || im.Height != 8 || im.Channels != 3 {
		t.Fatalf("jpeg %+v %v", im, err)
	}
}

func TestDecodeMaskLuminanceAndAlpha(t *testing.T) {
	// An opaque black-and-white mask uses luminance: white regenerates.
	m := image.NewNRGBA(image.Rect(0, 0, 2, 1))
	m.SetNRGBA(0, 0, color.NRGBA{R: 255, G: 255, B: 255, A: 255})
	m.SetNRGBA(1, 0, color.NRGBA{A: 255})
	im, err := DecodeMask(pngBytes(t, m))
	if err != nil {
		t.Fatal(err)
	}
	if im.Channels != 1 || im.Pix[0] != 255 || im.Pix[1] != 0 {
		t.Fatalf("luminance mask %+v", im)
	}

	// Transparent pixels follow the OpenAI convention (transparent
	// regenerates) while opaque pixels keep using luminance. The decision is
	// per pixel, so one stray alpha value cannot flip the whole mask.
	m = image.NewNRGBA(image.Rect(0, 0, 3, 1))
	m.SetNRGBA(0, 0, color.NRGBA{R: 10, G: 20, B: 30, A: 255})
	m.SetNRGBA(1, 0, color.NRGBA{R: 10, G: 20, B: 30, A: 0})
	m.SetNRGBA(2, 0, color.NRGBA{R: 255, G: 255, B: 255, A: 254})
	im, err = DecodeMask(pngBytes(t, m))
	if err != nil {
		t.Fatal(err)
	}
	if im.Pix[0] != 18 || im.Pix[1] != 255 || im.Pix[2] != 1 {
		t.Fatalf("alpha mask %v", im.Pix)
	}
}

func TestImageInputSizeCaps(t *testing.T) {
	if err := checkInputSize(maxImageDimension, 16); err != nil {
		t.Fatalf("boundary rejected: %v", err)
	}
	if err := checkInputSize(maxImageDimension+1, 1); err == nil {
		t.Fatal("oversized axis accepted")
	}
	if err := checkInputSize(4096, 4097); err == nil {
		t.Fatal("oversized pixel count accepted")
	}
}

func TestImageSizeRejectsGarbage(t *testing.T) {
	if _, _, err := ImageSize([]byte("not an image")); err == nil {
		t.Fatal("garbage accepted")
	}
	m := image.NewRGBA(image.Rect(0, 0, 7, 9))
	w, h, err := ImageSize(pngBytes(t, m))
	if err != nil || w != 7 || h != 9 {
		t.Fatalf("size %d %d %v", w, h, err)
	}
}
