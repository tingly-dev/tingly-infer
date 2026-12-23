package media

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// DecodeWAV parses a RIFF/WAVE file into mono float32 samples and its sample
// rate. PCM (8/16/24/32-bit) and IEEE float (32/64-bit) are accepted; other
// codecs, including MP3, are rejected. Multi-channel input is downmixed by
// averaging, matching what the speech encoders expect.
func DecodeWAV(data []byte) ([]float32, int, error) {
	return decodeWAV(data, nil)
}

// DecodeWAVResampled decodes a WAV whose samples will be resampled to
// targetRate and output at most maxOutput samples. The frame cap is computed
// from the header's real sample rate before the output slice is allocated, so
// a low-rate WAV cannot expand past the output budget.
func DecodeWAVResampled(data []byte, targetRate, maxOutput int) ([]float32, int, error) {
	if targetRate <= 0 || maxOutput <= 0 {
		return nil, 0, errors.New("invalid WAV resample limit")
	}
	return decodeWAV(data, func(rate int) int64 {
		limit := int64(maxOutput) * int64(rate) / int64(targetRate)
		if limit < 1 {
			return 1
		}
		return limit
	})
}

func decodeWAV(data []byte, maxFrames func(rate int) int64) ([]float32, int, error) {
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, 0, errors.New("not a RIFF/WAVE file")
	}
	var (
		format        uint16
		channels      int
		rate          int
		bits          int
		blockAlign    int
		haveFmt       bool
		pcm           []byte
		extensibleSub uint16
	)
	for off := 12; off+8 <= len(data); {
		id := string(data[off : off+4])
		size := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		body := off + 8
		if id == "data" && (size == 0 || uint32(size) == math.MaxUint32) {
			// A streaming writer may leave the data size open.
			size = len(data) - body
		} else if size < 0 || body+size > len(data) {
			return nil, 0, fmt.Errorf("truncated %q chunk", id)
		}
		switch id {
		case "fmt ":
			if size < 16 {
				return nil, 0, errors.New("malformed fmt chunk")
			}
			format = binary.LittleEndian.Uint16(data[body : body+2])
			channels = int(binary.LittleEndian.Uint16(data[body+2 : body+4]))
			rate = int(binary.LittleEndian.Uint32(data[body+4 : body+8]))
			blockAlign = int(binary.LittleEndian.Uint16(data[body+12 : body+14]))
			bits = int(binary.LittleEndian.Uint16(data[body+14 : body+16]))
			if format == 0xfffe {
				// WAVE_FORMAT_EXTENSIBLE: the first two bytes of the
				// sub-format GUID repeat the actual codec tag.
				if size < 40 {
					return nil, 0, errors.New("malformed extensible fmt chunk")
				}
				extensibleSub = binary.LittleEndian.Uint16(data[body+24 : body+26])
			}
			haveFmt = true
		case "data":
			if pcm == nil {
				pcm = data[body : body+size]
			}
		}
		off = body + size
		if off%2 == 1 {
			off++
		}
	}
	if !haveFmt {
		return nil, 0, errors.New("WAV file has no fmt chunk")
	}
	if pcm == nil {
		return nil, 0, errors.New("WAV file has no data chunk")
	}
	if channels < 1 || channels > 8 {
		return nil, 0, fmt.Errorf("unsupported WAV channel count %d", channels)
	}
	// Speech input is 8 kHz and up. A rejected rate also keeps a tiny file
	// from expanding into a huge resample (1 Hz -> the projector rate).
	if rate < 8000 || rate > 192000 {
		return nil, 0, fmt.Errorf("unsupported WAV sample rate %d", rate)
	}
	codec := format
	if format == 0xfffe {
		codec = extensibleSub
	}
	if blockAlign != 0 && blockAlign != channels*bits/8 {
		return nil, 0, fmt.Errorf("WAV block align %d does not match %d channels of %d bits", blockAlign, channels, bits)
	}
	frameBytes := channels * bits / 8
	if frameBytes == 0 {
		return nil, 0, fmt.Errorf("unsupported WAV bit depth %d", bits)
	}
	frames := len(pcm) / frameBytes
	if frames == 0 {
		return nil, 0, errors.New("WAV file has no samples")
	}
	if maxFrames != nil {
		if limit := maxFrames(rate); int64(frames) > limit {
			return nil, 0, fmt.Errorf("WAV audio exceeds the resampled sample limit (%d frames at %d Hz)", limit, rate)
		}
	}
	out := make([]float32, frames)
	for f := range frames {
		var sum float64
		for c := range channels {
			base := f*frameBytes + c*bits/8
			v, err := sample(pcm[base:], codec, bits)
			if err != nil {
				return nil, 0, err
			}
			sum += v
		}
		out[f] = float32(sum / float64(channels))
	}
	return out, rate, nil
}

// sample decodes one sample at the start of b.
func sample(b []byte, codec uint16, bits int) (float64, error) {
	switch codec {
	case 1: // PCM
		switch bits {
		case 8:
			// 8-bit WAV is unsigned with 128 as zero.
			return (float64(b[0]) - 128) / 128, nil
		case 16:
			return float64(int16(binary.LittleEndian.Uint16(b))) / 32768, nil
		case 24:
			v := int32(b[0]) | int32(b[1])<<8 | int32(b[2])<<16
			if v&0x800000 != 0 {
				v |= ^0xffffff
			}
			return float64(v) / 8388608, nil
		case 32:
			return float64(int32(binary.LittleEndian.Uint32(b))) / 2147483648, nil
		}
	case 3: // IEEE float
		switch bits {
		case 32:
			return float64(math.Float32frombits(binary.LittleEndian.Uint32(b))), nil
		case 64:
			return math.Float64frombits(binary.LittleEndian.Uint64(b)), nil
		}
	}
	return 0, fmt.Errorf("unsupported WAV codec %d with %d bits", codec, bits)
}

// Resample converts mono float32 samples from one rate to another with linear
// interpolation. Speech clips are short and the projector's encoder is the
// quality bottleneck; a windowed resampler is not needed here. It returns nil
// for an empty clip, an implausible ratio, or an output beyond maxResampled:
// the caller reports that instead of allocating an unbounded buffer.
const (
	maxResampleRatio = 8
	maxResampled     = 1 << 24 // 16.7M samples, 64 MiB as float32
)

func Resample(samples []float32, from, to int) []float32 {
	return ResampleN(samples, from, to, maxResampled)
}

// ResampleN is Resample with an explicit output-sample cap. maxOut <= 0 uses
// maxResampled. A caller that reads a trusted local file (the transcription
// CLI) can raise it; request paths keep the default bound.
func ResampleN(samples []float32, from, to, maxOut int) []float32 {
	if maxOut <= 0 {
		maxOut = maxResampled
	}
	if from == to || len(samples) == 0 {
		return samples
	}
	if from <= 0 || to <= 0 || to > from*maxResampleRatio {
		return nil
	}
	n := int(int64(len(samples)) * int64(to) / int64(from))
	if n < 1 || n > maxOut {
		return nil
	}
	out := make([]float32, n)
	step := float64(from) / float64(to)
	for i := range out {
		x := float64(i) * step
		j := int(x)
		frac := x - float64(j)
		if j+1 < len(samples) {
			out[i] = samples[j] + float32(frac)*(samples[j+1]-samples[j])
		} else {
			out[i] = samples[min(j, len(samples)-1)]
		}
	}
	return out
}
