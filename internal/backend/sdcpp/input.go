package sdcpp

import (
	"bytes"
	"fmt"
	"image"
	"image/draw"
	_ "image/jpeg" // register the JPEG decoder
	_ "image/png"  // register the PNG decoder
)

// ImageSize reports the pixel dimensions of a PNG or JPEG without decoding
// the pixels, so admission can derive a default size and reject malformed
// inputs before any native call.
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
	return cfg.Width, cfg.Height, nil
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

// DecodeMask decodes an inpainting mask into one grayscale channel. A mask
// with transparency uses the alpha channel (transparent = regenerate, the
// OpenAI convention); an opaque mask uses luminance, where white regenerates
// and black keeps the init image.
func DecodeMask(data []byte) (Image, error) {
	m, err := decodeNRGBA(data)
	if err != nil {
		return Image{}, err
	}
	w, h := m.Bounds().Dx(), m.Bounds().Dy()
	transparent := false
	for i := range w * h {
		if m.Pix[i*4+3] != 255 {
			transparent = true
			break
		}
	}
	pix := make([]byte, w*h)
	for i := range w * h {
		s := m.Pix[i*4:]
		if transparent {
			pix[i] = 255 - s[3]
			continue
		}
		pix[i] = uint8((299*uint32(s[0]) + 587*uint32(s[1]) + 114*uint32(s[2]) + 500) / 1000)
	}
	return Image{Width: w, Height: h, Channels: 1, Pix: pix}, nil
}

func decodeNRGBA(data []byte) (*image.NRGBA, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("%w: empty", ErrInvalidImage)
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
