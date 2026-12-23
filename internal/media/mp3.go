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
// stereo frames to mono like DecodeWAV, and accepts leading ID3v2 tags and
// leading/trailing metadata or junk around the confirmed frame span. Decoding
// returns every frame the file carries,
// including encoder delay and padding: unlike players, it does not parse the
// optional Xing/LAME gapless metadata. MPEG-2.5, Layer I/II and free-bitrate
// streams are rejected.
func DecodeMP3(data []byte) (samples []float32, rate int, err error) {
	return decodeMP3(data, maxDecodedSamples)
}

// DecodeMP3Limit is DecodeMP3 with an explicit decoded-frame cap. A
// maxSamples <= 0 uses maxDecodedSamples. The transcription CLI raises it for
// long recordings read from a trusted local file; request paths keep the
// default bound.
func DecodeMP3Limit(data []byte, maxSamples int) (samples []float32, rate int, err error) {
	if maxSamples <= 0 {
		maxSamples = maxDecodedSamples
	}
	return decodeMP3With(data, func(int) int { return maxSamples })
}

// DecodeMP3Resampled decodes an MP3 whose samples will be resampled to
// targetRate and output at most maxOutput samples. The source-sample cap is
// derived from the stream's actual sample rate after the header scan, instead
// of assuming a fixed factor: a low-rate MPEG-2 stream (16 kHz) cannot decode
// three times as many samples just because a 48 kHz source could.
func DecodeMP3Resampled(data []byte, targetRate, maxOutput int) (samples []float32, rate int, err error) {
	if targetRate <= 0 || maxOutput <= 0 {
		return nil, 0, errors.New("invalid MP3 resample limit")
	}
	return decodeMP3With(data, func(rate int) int {
		if rate <= 0 {
			return 1
		}
		limit := int64(maxOutput) * int64(rate) / int64(targetRate)
		if limit < 1 {
			return 1
		}
		if limit > int64(maxDecodedSamples)*8 {
			limit = int64(maxDecodedSamples) * 8
		}
		return int(limit)
	})
}

func decodeMP3(data []byte, maxSamples int) (samples []float32, rate int, err error) {
	if maxSamples <= 0 {
		maxSamples = maxDecodedSamples
	}
	return decodeMP3With(data, func(int) int { return maxSamples })
}

func decodeMP3With(data []byte, maxFor func(rate int) int) (samples []float32, rate int, err error) {
	// go-mp3 is not written for hostile input; a corrupt frame must produce
	// an error rather than crash the request goroutine.
	defer func() {
		if r := recover(); r != nil {
			samples, rate, err = nil, 0, fmt.Errorf("malformed MP3: %v", r)
		}
	}()
	data = trimMP3Tail(data)
	off, err := skipID3v2(data)
	if err != nil {
		return nil, 0, err
	}
	stream := data[off:]
	start, end, ok := findMP3Stream(stream)
	if !ok {
		if hasMPEG25Stream(stream) {
			return nil, 0, errors.New("unsupported MP3: MPEG version 2.5 is not supported")
		}
		return nil, 0, errors.New("not an MP3 stream: no complete MPEG Layer III frame found")
	}
	span := stream[start:end]
	if hasGoMP3PaddedMPEG2(span) {
		return nil, 0, errors.New("unsupported MP3: padded MPEG-2 frames are not supported by the pure-Go decoder")
	}
	// Passing only the confirmed frame span keeps the library from scanning a
	// long non-MP3 prefix or trailing metadata byte by byte.
	dec, err := mp3.NewDecoder(bytes.NewReader(span))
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
	maxSamples := maxFor(rate)
	if maxSamples < 1 {
		maxSamples = maxDecodedSamples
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

// mp3Layer3Bitrates are the MPEG-1 and MPEG-2/2.5 Layer III bitrate tables in
// bit/s, indexed by the 4-bit bitrate index. Index 0 (free) and 15 (invalid)
// are zero and rejected before indexing.
var (
	mpeg1Layer3Bitrates = [16]int{0, 32000, 40000, 48000, 56000, 64000, 80000, 96000,
		112000, 128000, 160000, 192000, 224000, 256000, 320000, 0}
	mpeg2Layer3Bitrates = [16]int{0, 8000, 16000, 24000, 32000, 40000, 48000, 56000,
		64000, 80000, 96000, 112000, 128000, 144000, 160000, 0}
	mpegSampleRates = [3]int{44100, 48000, 32000}
)

// mp3FrameSize parses one MPEG-1/2 Layer III frame header using the same
// rules as the go-mp3 frame reader: reserved versions, MPEG-2.5 (which go-mp3
// does not decode), other layers, free/invalid bit rates, reserved sample
// rates and reserved emphasis are rejected. It returns the complete frame
// size in bytes and the sampling rate.
func mp3FrameSize(h uint32) (size, rate int, ok bool) {
	return mp3FrameGeometry(h, false)
}

// mp3FrameGeometry implements mp3FrameSize. allowMPEG25 lets the detector
// recognize MPEG-2.5 frames so they can be reported as unsupported instead of
// treated as non-MP3 data; decode paths always pass false.
func mp3FrameGeometry(h uint32, allowMPEG25 bool) (size, rate int, ok bool) {
	if h>>21 != 0x7ff { // 11-bit frame sync
		return 0, 0, false
	}
	version := (h >> 19) & 0x3 // 3=MPEG1, 2=MPEG2, 0=MPEG2.5, 1=reserved
	switch version {
	case 3, 2:
	case 0:
		if !allowMPEG25 {
			return 0, 0, false
		}
	default: // reserved
		return 0, 0, false
	}
	if (h>>17)&0x3 != 0x1 { // only Layer III
		return 0, 0, false
	}
	brIdx := (h >> 12) & 0xf
	if brIdx == 0 || brIdx == 0xf {
		return 0, 0, false
	}
	srIdx := (h >> 10) & 0x3
	if srIdx == 0x3 {
		return 0, 0, false
	}
	if h&0x3 == 0x2 { // reserved emphasis
		return 0, 0, false
	}
	bitrate := mpeg1Layer3Bitrates[brIdx]
	shift := 0
	if version != 3 {
		bitrate = mpeg2Layer3Bitrates[brIdx]
		shift = 1
		if version == 0 {
			shift = 2 // MPEG-2.5 sample rates are half of MPEG-2
		}
	}
	rate = mpegSampleRates[srIdx] >> uint(shift)
	if rate == 0 {
		return 0, 0, false
	}
	padding := int((h >> 9) & 0x1)
	if version == 3 {
		size = (144*bitrate)/rate + padding
	} else {
		// MPEG-2/2.5 Layer III carries 576 samples per frame (72 * bitrate /
		// rate) and the padding bit adds a whole byte, not half a byte.
		size = (72*bitrate)/rate + padding
	}
	if size < 4 {
		return 0, 0, false
	}
	return size, rate, true
}

// mpeg25FrameAt reports whether a complete MPEG-2.5 Layer III frame starts at
// pos, using the MPEG-2.5 sample-rate shift (half of MPEG-2).
func mpeg25FrameAt(data []byte, pos int) (size int, ok bool) {
	if pos < 0 || pos+4 > len(data) {
		return 0, false
	}
	h := binary.BigEndian.Uint32(data[pos : pos+4])
	if (h>>19)&0x3 != 0 {
		return 0, false
	}
	size, _, ok = mp3FrameGeometry(h, true)
	if !ok || size > len(data)-pos {
		return 0, false
	}
	return size, true
}

// hasMPEG25Stream reports whether data contains a confirmed chain of MPEG-2.5
// Layer III frames, so the caller can return an explicit unsupported-version
// error instead of a generic non-MP3 error.
func hasMPEG25Stream(data []byte) bool {
	for i := 0; i+4 <= len(data); i++ {
		if data[i] != 0xff || data[i+1]&0xe0 != 0xe0 {
			continue
		}
		size, ok := mpeg25FrameAt(data, i)
		if !ok {
			continue
		}
		if _, ok := mpeg25FrameAt(data, i+size); ok {
			return true
		}
	}
	return false
}

// goMP3MisFramed reports whether go-mp3 v0.3.4 computes the wrong frame size
// for this header: it adds the padding bit before halving for MPEG-2, so a
// padded MPEG-2 frame whose unpadded byte size is even loses one byte from its
// main-data window and corrupts bit-reservoir decoding. decodeMP3 refuses
// these streams with an explicit error instead of returning wrong PCM.
func goMP3MisFramed(h uint32) bool {
	if (h>>19)&0x3 != 2 { // only MPEG-2 frames take the half-rate shift
		return false
	}
	if (h>>9)&1 == 0 { // unpadded frames are sized correctly
		return false
	}
	bitrate := mpeg2Layer3Bitrates[(h>>12)&0xf]
	rate := mpegSampleRates[(h>>10)&0x3] >> 1
	if bitrate == 0 || rate == 0 {
		return false
	}
	return ((144*bitrate)/rate)%2 == 0
}

// hasGoMP3PaddedMPEG2 reports whether a framed MPEG span contains a padded
// MPEG-2 frame that go-mp3 can mis-frame.
func hasGoMP3PaddedMPEG2(span []byte) bool {
	for pos := 0; pos < len(span); {
		if pos+4 > len(span) {
			return false
		}
		h := binary.BigEndian.Uint32(span[pos : pos+4])
		size, _, ok := mp3FrameSize(h)
		if !ok || size > len(span)-pos {
			return false
		}
		if goMP3MisFramed(h) {
			return true
		}
		pos += size
	}
	return false
}

// frameAt reports whether a complete Layer III frame starts at pos.
func frameAt(data []byte, pos int) (size int, ok bool) {
	if pos < 0 || pos+4 > len(data) {
		return 0, false
	}
	size, _, ok = mp3FrameSize(binary.BigEndian.Uint32(data[pos : pos+4]))
	if !ok || size > len(data)-pos {
		return 0, false
	}
	return size, true
}

// confirmedFrame requires the header at pos to be followed by another valid
// complete frame. A single random sync word in leading junk, trailing metadata
// or unsupported-format payload therefore cannot anchor a stream.
func confirmedFrame(data []byte, pos int) (size int, ok bool) {
	size, ok = frameAt(data, pos)
	if !ok {
		return 0, false
	}
	if _, nextOK := frameAt(data, pos+size); nextOK {
		return size, true
	}
	return 0, false
}

// findMP3Stream locates the first confirmed frame chain and the end of the
// last complete frame, skipping leading junk (including false sync words),
// corrupt gaps and trailing metadata or junk. Passing only [start:end] to the
// decoder keeps it from rescanning and misinterpreting trailing bytes and
// stops a long tail from costing byte-at-a-time resync work.
func findMP3Stream(data []byte) (start, end int, ok bool) {
	singleStart, singleEnd := -1, -1
	for i := 0; i+4 <= len(data); i++ {
		if data[i] != 0xff || data[i+1]&0xe0 != 0xe0 {
			continue
		}
		if size, confirmed := confirmedFrame(data, i); confirmed {
			start, end = i, i+size
			pos := end
			for pos < len(data) {
				if size, next := frameAt(data, pos); next {
					pos += size
					end = pos
					continue
				}
				// Skip a corrupt gap only when a confirmed frame chain
				// resumes after it.
				nextPos, nextSize := -1, 0
				for j := pos + 1; j+4 <= len(data); j++ {
					if data[j] != 0xff || data[j+1]&0xe0 != 0xe0 {
						continue
					}
					if sz, confirmed := confirmedFrame(data, j); confirmed {
						nextPos, nextSize = j, sz
						break
					}
				}
				if nextPos < 0 {
					break
				}
				pos = nextPos + nextSize
				end = pos
			}
			return start, end, true
		}
		// A lone frame is only trusted at the very start of the trimmed span
		// (for example one frame followed by unrecognized trailing bytes); a
		// random header later in payload or junk must not anchor a stream.
		if i == 0 {
			if size, one := frameAt(data, 0); one {
				singleStart, singleEnd = 0, size
			}
		}
	}
	if singleStart >= 0 {
		return singleStart, singleEnd, true
	}
	return 0, 0, false
}

// trimMP3Tail removes common trailing metadata (ID3v1, APEv2, appended ID3v2)
// iteratively. Appended tags are not audio and may contain arbitrary binary
// bytes that look like frame headers or unsupported stream versions.
func trimMP3Tail(data []byte) []byte {
	for {
		n := len(data)
		// ID3v1: 128-byte "TAG" block.
		if n >= 128 && string(data[n-128:n-125]) == "TAG" {
			data = data[:n-128]
			continue
		}
		// APEv2 footer: "APETAGEX", version, tag size (LE, includes footer but
		// not the optional 32-byte header), item count, flags, reserved.
		if n >= 32 && string(data[n-32:n-24]) == "APETAGEX" {
			size := int(binary.LittleEndian.Uint32(data[n-20 : n-16]))
			flags := binary.LittleEndian.Uint32(data[n-12 : n-8])
			if size >= 32 && size <= n {
				start := n - size
				if flags&0x80000000 != 0 {
					start -= 32
				}
				if start >= 0 {
					data = data[:start]
					continue
				}
			}
		}
		// Appended ID3v2.4 tag: header, body and 10-byte "3DI" footer.
		if n >= 20 && string(data[n-10:n-7]) == "3DI" {
			sizeBytes := data[n-4 : n]
			valid := true
			for _, b := range sizeBytes {
				if b&0x80 != 0 {
					valid = false
					break
				}
			}
			size := int(sizeBytes[0])<<21 | int(sizeBytes[1])<<14 | int(sizeBytes[2])<<7 | int(sizeBytes[3])
			total := 10 + size + 10
			if valid && total <= n && string(data[n-total:n-total+3]) == "ID3" {
				data = data[:n-total]
				continue
			}
		}
		return data
	}
}
