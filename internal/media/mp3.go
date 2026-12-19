package media

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"

	"github.com/hajimehoshi/go-mp3"
)

// maxDecodedSamples bounds the number of PCM frames a compressed clip may
// decode to, matching maxResampled (16.7M mono float32 samples, 64 MiB). The
// encoded byte limit alone is not enough for MP3: a small low-bitrate stream
// can expand to tens of minutes of PCM. DecodeMP3 checks the frame-header
// total before allocating the output and enforces the cap while reading, so a
// corrupt header cannot bypass it.
const maxDecodedSamples = maxResampled

// DecodeMP3 decodes an MPEG-1/2 Layer III stream into mono float32 samples
// and its sample rate. It uses the pure-Go go-mp3 decoder (no CGO), averages
// stereo frames to mono like DecodeWAV, and accepts ID3v2 tags and leading
// junk before the first frame. Decoding returns every frame the file carries,
// including encoder delay and padding: unlike players, it does not parse the
// optional Xing/LAME gapless metadata. MPEG-2.5, Layer I/II and free-bitrate
// streams are rejected.
func DecodeMP3(data []byte) (samples []float32, rate int, err error) {
	return decodeMP3(data, maxDecodedSamples)
}

func decodeMP3(data []byte, maxSamples int) (samples []float32, rate int, err error) {
	// go-mp3 is not written for hostile input; a corrupt frame must produce
	// an error rather than crash the request goroutine.
	defer func() {
		if r := recover(); r != nil {
			samples, rate, err = nil, 0, fmt.Errorf("malformed MP3: %v", r)
		}
	}()
	if maxSamples < 1 {
		maxSamples = maxDecodedSamples
	}
	off, err := skipID3v2(data)
	if err != nil {
		return nil, 0, err
	}
	start := firstMP3Frame(data[off:])
	if start < 0 {
		return nil, 0, errors.New("not an MP3 stream: no MPEG Layer III frame found")
	}
	// Passing only the first frame onward keeps the library from scanning a
	// long non-MP3 prefix byte by byte.
	dec, err := mp3.NewDecoder(bytes.NewReader(data[off+start:]))
	if err != nil {
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return nil, 0, errors.New("invalid MP3: no complete audio frame")
		}
		return nil, 0, fmt.Errorf("invalid MP3: %w", err)
	}
	rate = dec.SampleRate()
	if rate < 8000 || rate > 192000 {
		return nil, 0, fmt.Errorf("unsupported MP3 sample rate %d", rate)
	}
	overLimit := func() error {
		return fmt.Errorf("MP3 audio exceeds %d decoded samples (%.1f s at %d Hz)", maxSamples, float64(maxSamples)/float64(rate), rate)
	}
	// NewDecoder scans the frame headers of a seekable input, so Length is
	// the decoded stereo PCM16 size the stream claims before any frame is
	// decoded. Reject an over-long clip before allocating its output buffer.
	length := dec.Length()
	if length > int64(maxSamples)*4 {
		return nil, 0, overLimit()
	}
	capFrames := 0
	if length > 0 {
		capFrames = int(length / 4)
	}
	out := make([]float32, 0, capFrames)
	chunk := make([]byte, 16<<10) // multiple of the 4-byte stereo frame
	var carry [4]byte
	carryLen := 0
	for {
		n, rerr := dec.Read(chunk)
		b := chunk[:n]
		if carryLen > 0 {
			need := 4 - carryLen
			if len(b) < need {
				copy(carry[carryLen:], b)
				carryLen += len(b)
				b = nil
			} else {
				copy(carry[carryLen:], b[:need])
				l := int16(binary.LittleEndian.Uint16(carry[0:2]))
				r := int16(binary.LittleEndian.Uint16(carry[2:4]))
				if len(out) >= maxSamples {
					return nil, 0, overLimit()
				}
				out = append(out, float32(int32(l)+int32(r))/65536)
				b = b[need:]
				carryLen = 0
			}
		}
		full := len(b) / 4
		if full > 0 {
			if len(out)+full > maxSamples {
				return nil, 0, overLimit()
			}
			for i := 0; i < full; i++ {
				f := b[i*4 : i*4+4]
				l := int16(binary.LittleEndian.Uint16(f[0:2]))
				r := int16(binary.LittleEndian.Uint16(f[2:4]))
				out = append(out, float32(int32(l)+int32(r))/65536)
			}
		}
		if rem := b[full*4:]; len(rem) > 0 {
			copy(carry[:], rem)
			carryLen = len(rem)
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return nil, 0, fmt.Errorf("MP3 decode: %w", rerr)
		}
	}
	if carryLen != 0 {
		return nil, 0, errors.New("truncated MP3 frame")
	}
	if len(out) == 0 {
		return nil, 0, errors.New("MP3 file has no samples")
	}
	return out, rate, nil
}

// skipID3v2 returns the offset of the audio after any leading ID3v2 tags.
// The syncsafe size is validated against the remaining input before it is
// used, so a hostile header cannot make the decoder allocate a huge tag
// buffer or look past the data.
func skipID3v2(data []byte) (int, error) {
	off := 0
	for off+3 <= len(data) && string(data[off:off+3]) == "ID3" {
		if off+10 > len(data) {
			return 0, errors.New("invalid MP3: truncated ID3v2 header")
		}
		sizeBytes := data[off+6 : off+10]
		for _, b := range sizeBytes {
			if b&0x80 != 0 {
				return 0, errors.New("invalid MP3: malformed ID3v2 size")
			}
		}
		size := int(sizeBytes[0])<<21 | int(sizeBytes[1])<<14 | int(sizeBytes[2])<<7 | int(sizeBytes[3])
		total := 10 + size
		if data[off+5]&0x10 != 0 { // ID3v2.4 footer
			total += 10
		}
		if total > len(data)-off {
			return 0, errors.New("invalid MP3: truncated ID3v2 tag")
		}
		off += total
	}
	return off, nil
}

// firstMP3Frame returns the offset of the first plausible MPEG Layer III frame
// header, or -1. It mirrors the checks go-mp3's frame reader applies so the
// wrapper can skip non-audio prefixes without feeding megabytes of junk to the
// byte-at-a-time sync scanner.
func firstMP3Frame(data []byte) int {
	for i := 0; i+4 <= len(data); i++ {
		if data[i] != 0xff || data[i+1]&0xe0 != 0xe0 {
			continue
		}
		h := binary.BigEndian.Uint32(data[i : i+4])
		if mp3HeaderValid(h) {
			return i
		}
	}
	return -1
}

func mp3HeaderValid(h uint32) bool {
	if (h>>19)&0x3 == 0x1 { // reserved MPEG version
		return false
	}
	if (h>>17)&0x3 != 0x1 { // only Layer III
		return false
	}
	if bitrate := (h >> 12) & 0xf; bitrate == 0 || bitrate == 0xf { // free/bad bitrate
		return false
	}
	if (h>>10)&0x3 == 0x3 { // reserved sample rate
		return false
	}
	if h&0x3 == 0x2 { // reserved emphasis
		return false
	}
	return true
}
