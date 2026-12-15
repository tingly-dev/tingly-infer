package sdcpp

import (
	"bytes"
	"fmt"
	"image"
	"image/draw"
	_ "image/jpeg" // register the JPEG decoder
	_ "image/png"  // register the PNG decoder
)

// Input images are decoded by the process that runs the model, so their
// declared dimensions are a memory bound independent of the encoded byte
// cap. 4096×4096 (or an equivalent aspect) covers the supported models; the
// per-axis cap keeps a tiny crafted PNG from allocating gigabytes.
const (
	maxImageDimension = 8192
	maxImagePixels    = 1 << 24
)

// ImageSize reports the pixel dimensions of a PNG or JPEG without decoding
// the pixels, so admission can derive a default size and reject malformed or
// oversized inputs before any native call.
func ImageSize(data []byte) (width, height int, err error) {
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return 0, 0, fmt.Errorf("%w: %v", ErrInvalidImage, err)
	}
	if err := checkFormat(format); err != nil {
		return 0, 0, err
	}
	if cfg.Width <= 0 || cfg.Height <= 0 {
		return 0, 0, fmt.Errorf("%w: empty image", ErrInvalidImage)
	}
	if err := checkInputSize(cfg.Width, cfg.Height); err != nil {
		return 0, 0, err
	}
	return cfg.Width, cfg.Height, nil
}

func checkInputSize(w, h int) error {
	if w > maxImageDimension || h > maxImageDimension || w*h > maxImagePixels {
		return fmt.Errorf("%w: %dx%d exceeds the %d-pixel input cap (%d per axis)",
			ErrInvalidImage, w, h, maxImagePixels, maxImageDimension)
	}
	return nil
}

// DecodeImage decodes a PNG or JPEG into a 3-channel RGB image for sd.cpp's
// init_image tensor. Transparent pixels are composited over white, matching
// the opaque background an edit expects.
func DecodeImage(data []byte) (Image, error) {
	m, err := decodeNRGBA(data)
	if err != nil {
		return Image{}, err
	}
	w, h := m.Bounds().Dx(), m.Bounds().Dy()
	pix := make([]byte, w*h*3)
	for i := range w * h {
		s, d := m.Pix[i*4:], pix[i*3:]
		a := uint32(s[3])
		if a == 255 {
			d[0], d[1], d[2] = s[0], s[1], s[2]
			continue
		}
		// Composite over white: c*a + 255*(255-a), rounded.
		d[0] = uint8((uint32(s[0])*a + 255*(255-a) + 127) / 255)
		d[1] = uint8((uint32(s[1])*a + 255*(255-a) + 127) / 255)
		d[2] = uint8((uint32(s[2])*a + 255*(255-a) + 127) / 255)
	}
	return Image{Width: w, Height: h, Channels: 3, Pix: pix}, nil
}

// DecodeMask decodes an inpainting mask into one grayscale channel. Transparent
// pixels regenerate (the OpenAI convention); opaque pixels use luminance,
// where white regenerates and black keeps the init image. The rule is applied
// per pixel so one anti-aliased pixel cannot flip an entire luminance mask.
func DecodeMask(data []byte) (Image, error) {
	m, err := decodeNRGBA(data)
	if err != nil {
		return Image{}, err
	}
	w, h := m.Bounds().Dx(), m.Bounds().Dy()
	pix := make([]byte, w*h)
	for i := range w * h {
		s := m.Pix[i*4:]
		if s[3] != 255 {
			pix[i] = 255 - s[3]
			continue
		}
		pix[i] = uint8((299*uint32(s[0]) + 587*uint32(s[1]) + 114*uint32(s[2]) + 500) / 1000)
	}
	return Image{Width: w, Height: h, Channels: 1, Pix: pix}, nil
}

func decodeNRGBA(data []byte) (*image.NRGBA, error) {
	// Validate the declared dimensions before Decode allocates pixel buffers;
	// a few-KB PNG header can otherwise claim a multi-gigabyte image.
	if _, _, err := ImageSize(data); err != nil {
		return nil, err
	}
	m, format, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidImage, err)
	}
	if err := checkFormat(format); err != nil {
		return nil, err
	}
	b := m.Bounds()
	if b.Dx() <= 0 || b.Dy() <= 0 {
		return nil, fmt.Errorf("%w: empty image", ErrInvalidImage)
	}
	out := image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(out, out.Bounds(), m, b.Min, draw.Src)
	return out, nil
}

// checkFormat keeps init images and masks to the documented PNG/JPEG inputs
// even when another package registered more decoders in this process.
func checkFormat(format string) error {
	if format != "png" && format != "jpeg" {
		return fmt.Errorf("%w: format %q, use PNG or JPEG", ErrInvalidImage, format)
	}
	return nil
}
