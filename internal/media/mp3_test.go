package media

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func readFixture(t *testing.T, name string) []byte {
	t.Helper()
	data, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// referencePCM reads a fixture's committed reference decode: mono little-
// endian PCM16 produced by ffmpeg's MP3 decoder. Comparing in float samples
// keeps the tolerance in s16 LSB units regardless of the decoder's output
// conversion.
func referencePCM(t *testing.T, name string) []float32 {
	t.Helper()
	data := readFixture(t, name)
	if len(data)%2 != 0 {
		t.Fatalf("%s has an odd byte length %d", name, len(data))
	}
	out := make([]float32, len(data)/2)
	for i := range out {
		out[i] = float32(int16(binary.LittleEndian.Uint16(data[i*2:]))) / 32768
	}
	return out
}

// checkMP3Reference decodes an MP3 fixture and compares it with ffmpeg's
// reference PCM. Two independent MP3 decoders differ in rounding (fixed vs
// float synthesis, rounding of the requantized spectrum), so the agreed
// tolerance is 2 LSB RMS and 4 LSB peak error in PCM16 units. The fixtures
// omit the Xing/LAME gapless header so both decoders emit the same frame
// count from sample 0; the committed reference is not trimmed.
func checkMP3Reference(t *testing.T, mp3Name, pcmName string, wantRate int) []float32 {
	t.Helper()
	mp3 := readFixture(t, mp3Name)
	ref := referencePCM(t, pcmName)
	samples, rate, err := DecodeMP3(mp3)
	if err != nil {
		t.Fatalf("DecodeMP3(%s): %v", mp3Name, err)
	}
	if rate != wantRate {
		t.Fatalf("%s rate = %d, want %d", mp3Name, rate, wantRate)
	}
	if len(samples) != len(ref) {
		t.Fatalf("%s decoded %d samples, reference has %d", mp3Name, len(samples), len(ref))
	}
	var sumSq, maxAbs float64
	for i := range ref {
		d := math.Abs(float64(samples[i]-ref[i])) * 32768
		sumSq += d * d
		if d > maxAbs {
			maxAbs = d
		}
	}
	rms := math.Sqrt(sumSq / float64(len(ref)))
	t.Logf("%s: %d samples at %d Hz, vs ffmpeg reference rms=%.2f LSB max=%.2f LSB", mp3Name, len(samples), rate, rms, maxAbs)
	if rms > 2 || maxAbs > 4 {
		t.Fatalf("%s differs from reference: rms=%.2f LSB max=%.2f LSB (want rms<=2, max<=4)", mp3Name, rms, maxAbs)
	}
	return samples
}

func TestDecodeMP3ReferenceMono(t *testing.T) {
	samples := checkMP3Reference(t, "fox-16k-mono.mp3", "fox-16k-mono.pcm", 16000)
	// The Quick Brown Fox clip is ~3 s of speech, not silence.
	var peak float32
	for _, s := range samples {
		if a := float32(math.Abs(float64(s))); a > peak {
			peak = a
		}
	}
	if peak < 0.05 {
		t.Fatalf("decoded clip looks silent: peak %v", peak)
	}
}

func TestDecodeMP3ReferenceStereoDownmix(t *testing.T) {
	samples := checkMP3Reference(t, "stereo-44k.mp3", "stereo-44k.pcm", 44100)
	// 44.1 kHz stereo clip resamples through the existing path to the
	// projector's 16 kHz rate; length follows the same ratio as WAV.
	resampled := Resample(samples, 44100, 16000)
	want := len(samples) * 16000 / 44100
	if len(resampled) != want || want == 0 {
		t.Fatalf("resampled length = %d, want %d", len(resampled), want)
	}
}

func checkDecodedReference(t *testing.T, name string, got []float32, rate int, ref []float32) {
	t.Helper()
	if rate != 16000 || len(got) != len(ref) {
		t.Fatalf("%s: rate=%d len=%d want 16000/%d", name, rate, len(got), len(ref))
	}
	for i := range ref {
		if math.Abs(float64(got[i]-ref[i]))*32768 > 4 {
			t.Fatalf("%s sample %d differs from reference", name, i)
		}
	}
}

func syncsafe(n int) []byte {
	return []byte{byte((n >> 21) & 0x7f), byte((n >> 14) & 0x7f), byte((n >> 7) & 0x7f), byte(n & 0x7f)}
}

func TestDecodeMP3ID3AndJunk(t *testing.T) {
	mp3 := readFixture(t, "fox-16k-mono.mp3")
	ref := referencePCM(t, "fox-16k-mono.pcm")
	// A minimal ID3v2.4 tag with 10 bytes of payload.
	tag := append([]byte("ID3\x04\x00\x00\x00\x00\x00\x0a"), make([]byte, 10)...)
	// False sync words that pass the single-header check but cannot form a
	// frame chain must not anchor the stream: one is MPEG-1 Layer III and the
	// other MPEG-2.5, which go-mp3 would reject if it were chosen as the start.
	for name, data := range map[string][]byte{
		"id3":           append(append([]byte{}, tag...), mp3...),
		"junk":          append([]byte("not audio junk"), mp3...),
		"false sync":    append([]byte{0xff, 0xfb, 0x90, 0x00}, mp3...),
		"false sync 25": append([]byte{0xff, 0xe3, 0x50, 0x00}, mp3...),
	} {
		samples, rate, err := DecodeMP3(data)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		checkDecodedReference(t, name, samples, rate, ref)
	}
}

func TestDecodeMP3MPEG25(t *testing.T) {
	// A real 11025 Hz MPEG-2.5 Layer III clip from ffmpeg must be rejected
	// with an explicit version error, not as generic non-MP3 data.
	if _, _, err := DecodeMP3(readFixture(t, "mpeg25-11025.mp3")); err == nil || !strings.Contains(err.Error(), "MPEG version 2.5 is not supported") {
		t.Fatalf("11025 Hz MPEG-2.5 clip: got %v", err)
	}
	// Padded MPEG-2.5 frames (23,5 -> 53 bytes: 72*8000/11025 + 1) must also
	// be recognized as MPEG-2.5 instead of falling through to a generic error.
	padded := make([]byte, 53)
	copy(padded, []byte{0xff, 0xe3, 0x12, 0x00})
	if _, _, err := DecodeMP3(append(append([]byte{}, padded...), padded...)); err == nil || !strings.Contains(err.Error(), "MPEG version 2.5 is not supported") {
		t.Fatalf("padded MPEG-2.5 frames: got %v", err)
	}
	// The scanner rejects MPEG-2.5 headers, while the detector still parses
	// their geometry (11025 Hz, 32 kbit/s -> 208-byte frames) for the error.
	if _, _, ok := mp3FrameSize(0xffe340c4); ok {
		t.Fatal("mp3FrameSize accepted an MPEG-2.5 header")
	}
	if size, rate, ok := mp3FrameGeometry(0xffe340c4, true); !ok || size != 208 || rate != 11025 {
		t.Fatalf("MPEG-2.5 geometry = size %d rate %d ok %v, want 208/11025", size, rate, ok)
	}
	// A leading false chain of MPEG-2.5 frames must be skipped when a real
	// MPEG-1/2 Layer III stream follows.
	fox := readFixture(t, "fox-16k-mono.mp3")
	ref := referencePCM(t, "fox-16k-mono.pcm")
	data := append(append([]byte{}, mpeg25Frame()...), mpeg25Frame()...)
	data = append(data, fox...)
	samples, rate, err := DecodeMP3(data)
	if err != nil {
		t.Fatalf("MPEG-2.5 prefix before valid stream: %v", err)
	}
	checkDecodedReference(t, "mpeg25 prefix", samples, rate, ref)
}

func TestDecodeMP3PaddedMPEG2Rejected(t *testing.T) {
	// go-mp3 v0.3.4 computes padded MPEG-2 frames one byte short when the
	// unpadded size is even (22.05 kHz, 16 kbit/s here), which corrupts the
	// bit reservoir. Reject it explicitly instead of returning wrong PCM.
	data := readFixture(t, "mpeg2-22050-16k-padded.mp3")
	if _, _, err := DecodeMP3(data); err == nil || !strings.Contains(err.Error(), "padded MPEG-2 frames") {
		t.Fatalf("padded MPEG-2 clip: got %v", err)
	}
	// An unpadded MPEG-2 header is not mis-framed by go-mp3.
	if goMP3MisFramed(0xfff320c4) { // 22050 Hz, 16 kbit/s, padding bit 0
		t.Fatal("unpadded MPEG-2 header flagged as mis-framed")
	}
	// Verify the ISO frame size of a padded MPEG-2 frame: 16 kbit/s at
	// 22050 Hz is floor(72*16000/22050)+1 = 53 bytes.
	h := uint32(0xfff322c4) // same header with padding bit set
	if size, rate, ok := mp3FrameSize(h); !ok || size != 53 || rate != 22050 {
		t.Fatalf("padded MPEG-2 geometry = size %d rate %d ok %v, want 53/22050", size, rate, ok)
	}
	if !goMP3MisFramed(h) {
		t.Fatal("padded even-base MPEG-2 header not flagged as mis-framed")
	}
}

func TestDecodeMP3LoneFrameRules(t *testing.T) {
	fox := readFixture(t, "fox-16k-mono.mp3")
	audio := fox[44:] // after the fixture's ID3v2 header
	frameSize := 216
	if _, _, err := DecodeMP3(fox[:44]); err == nil || !strings.Contains(err.Error(), "not an MP3") {
		t.Fatalf("ID3-only prefix should not decode: %v", err)
	}
	// One complete frame at the start followed by unrecognized trailing bytes
	// is accepted as that single frame; the trailing bytes are not decoded.
	one := append(append([]byte{}, audio[:frameSize]...), make([]byte, 64)...)
	samples, rate, err := DecodeMP3(one)
	if err != nil || rate != 16000 || len(samples) != 576 {
		t.Fatalf("lone frame with trailing bytes: rate=%d samples=%d err=%v", rate, len(samples), err)
	}
	// A lone header after a junk prefix whose frame ends exactly at EOF must
	// not anchor a stream.
	junk := append([]byte("junk prefix"), 0xff, 0xfb, 0x90, 0x00)
	junk = append(junk, make([]byte, 417-4)...) // frame size 417 from this header
	if _, _, err := DecodeMP3(junk); err == nil || !strings.Contains(err.Error(), "not an MP3") {
		t.Fatalf("junk + lone header should be rejected: %v", err)
	}
}

func TestDecodeMP3TrailingMetadataAndJunk(t *testing.T) {
	mp3 := readFixture(t, "fox-16k-mono.mp3")
	ref := referencePCM(t, "fox-16k-mono.pcm")
	appendData := func(parts ...[]byte) []byte {
		out := append([]byte{}, mp3...)
		for _, p := range parts {
			out = append(out, p...)
		}
		return out
	}
	// Random-looking binary tail including a false MPEG-2.5 sync.
	randomTail := make([]byte, 20<<10)
	for i := range randomTail {
		randomTail[i] = byte(i*73 + 17)
	}
	copy(randomTail[100:], []byte{0xff, 0xe3, 0x50, 0x00})
	// ID3v1 containing another false sync.
	id3v1 := make([]byte, 128)
	copy(id3v1, "TAG")
	copy(id3v1[3:], []byte{0xff, 0xe3, 0x50, 0x00})
	// Appended ID3v2.4 tag with binary payload and footer.
	payload := bytes.Repeat([]byte{0xff, 0xe3, 0x50, 0x00}, 1280)
	appended := append([]byte("ID3\x04\x00\x00"), syncsafe(len(payload))...)
	appended = append(appended, payload...)
	appended = append(appended, "3DI\x04\x00\x00"...)
	appended = append(appended, syncsafe(len(payload))...)
	// Bare APEv2 footer (32 bytes) before the ID3v1 block.
	ape := make([]byte, 32)
	copy(ape, "APETAGEX")
	binary.LittleEndian.PutUint32(ape[8:12], 2000)
	binary.LittleEndian.PutUint32(ape[12:16], 32)
	apeFooter := append(append([]byte{}, ape...), id3v1...)
	for name, data := range map[string][]byte{
		"binary tail":   appendData(randomTail),
		"id3v1":         appendData(id3v1),
		"appended id3":  appendData(appended),
		"ape and id3v1": appendData(apeFooter),
	} {
		samples, rate, err := DecodeMP3(data)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		checkDecodedReference(t, name, samples, rate, ref)
	}
}

// mpeg25Frame is one complete 261-byte MPEG-2.5 Layer III frame (40 kbit/s,
// 11025 Hz) with a zero payload, using the MPEG-2.5 frame-size formula.
func mpeg25Frame() []byte {
	frame := make([]byte, 261)
	copy(frame, []byte{0xff, 0xe3, 0x50, 0x00})
	return frame
}

func TestDecodeMP3Rejections(t *testing.T) {
	fox := readFixture(t, "fox-16k-mono.mp3")
	cases := []struct {
		name string
		data []byte
		want string
	}{
		{"empty", nil, "not an MP3"},
		{"text", []byte("hello world"), "not an MP3"},
		{"layer 2", []byte{0xff, 0xfd, 0x90, 0x00}, "not an MP3"},
		{"header only", []byte{0xff, 0xfb, 0x90, 0x00}, "not an MP3"},
		{"truncated id3 header", []byte("ID3\x04\x00"), "truncated ID3v2 header"},
		{"bad id3 size", []byte("ID3\x04\x00\x00\x80\x00\x00\x01"), "malformed ID3v2 size"},
		{"huge id3 size", []byte("ID3\x04\x00\x00\x7f\x7f\x7f\x7f"), "truncated ID3v2 tag"},
		{"mpeg 2.5", append(mpeg25Frame(), mpeg25Frame()...), "2.5"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, _, err := DecodeMP3(c.data)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}
	// A frame header followed by a truncated frame must not panic or return
	// garbage; the library may end at the last complete frame or report an
	// error, but the sample cap and rate invariants still hold.
	for _, cut := range []int{8, 64, len(fox) / 2, len(fox) - 1} {
		samples, rate, err := DecodeMP3(fox[:cut])
		if err != nil {
			continue
		}
		if rate != 16000 || len(samples) == 0 || len(samples) > maxDecodedSamples {
			t.Fatalf("cut %d: rate=%d samples=%d", cut, rate, len(samples))
		}
	}
}

func TestDecodeMP3SampleLimit(t *testing.T) {
	fox := readFixture(t, "fox-16k-mono.mp3")
	// The header scan reports the total before decoding; a small cap rejects
	// it without allocating the full output.
	_, _, err := decodeMP3(fox, 100)
	if err == nil || !strings.Contains(err.Error(), "exceeds 100 decoded samples") {
		t.Fatalf("got %v", err)
	}
	// The cap is enforced during decode too: asking for one sample fewer than
	// the stream contains rejects it rather than returning a truncated clip.
	_, _, err = decodeMP3(fox, 48959)
	if err == nil || !strings.Contains(err.Error(), "exceeds 48959 decoded samples") {
		t.Fatalf("got %v", err)
	}
	if samples, rate, err := decodeMP3(fox, 48960); err != nil || len(samples) != 48960 || rate != 16000 {
		t.Fatalf("exact limit: rate=%d len=%d err=%v", rate, len(samples), err)
	}
}

func TestResolveAudioMP3(t *testing.T) {
	mp3 := readFixture(t, "fox-16k-mono.mp3")
	for _, mt := range []string{"audio/mpeg", "audio/mp3", "audio/mpeg; codecs=mp3"} {
		src := &contracts.MediaSource{Type: "base64", MediaType: mt, Data: base64.StdEncoding.EncodeToString(mp3)}
		audio, err := ResolveAudio(src, DefaultPolicy())
		if err != nil {
			t.Fatalf("%s: %v", mt, err)
		}
		if audio.MediaType != "audio/mpeg" || audio.Rate != 16000 || len(audio.Samples) != 48960 || audio.Digest == [32]byte{} {
			t.Fatalf("%s: media=%q rate=%d samples=%d", mt, audio.MediaType, audio.Rate, len(audio.Samples))
		}
	}
	// A well-formed MP3 sent as WAV is rejected by the WAV parser, and WAV
	// bytes declared as MP3 are rejected by the MP3 path.
	asWAV := &contracts.MediaSource{Type: "base64", MediaType: "audio/wav", Data: base64.StdEncoding.EncodeToString(mp3)}
	if _, err := ResolveAudio(asWAV, DefaultPolicy()); err == nil || !strings.Contains(err.Error(), "RIFF") {
		t.Fatalf("mp3 as wav: %v", err)
	}
	wav := wavBytes(1, 1, 16000, 16, pcm16(0, 1))
	asMP3 := &contracts.MediaSource{Type: "base64", MediaType: "audio/mpeg", Data: base64.StdEncoding.EncodeToString(wav)}
	if _, err := ResolveAudio(asMP3, DefaultPolicy()); err == nil || !strings.Contains(err.Error(), "not an MP3") {
		t.Fatalf("wav as mp3: %v", err)
	}
	// AAC and unknown types are refused with a message naming the supported
	// formats.
	for _, tc := range []struct{ mt, want string }{
		{"audio/aac", "not supported"},
		{"audio/mp4", "not supported"},
		{"audio/ogg", "must be audio/wav or audio/mpeg"},
	} {
		if _, err := NormalizeAudioType(tc.mt); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s: got %v, want %q", tc.mt, err, tc.want)
		}
	}
	// The encoded-size guard applies to MP3 before any decoding.
	src := &contracts.MediaSource{Type: "base64", MediaType: "audio/mpeg", Data: base64.StdEncoding.EncodeToString(mp3)}
	if _, err := ResolveAudio(src, Policy{MaxAudioBytes: int64(len(mp3) - 1)}); err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("size limit: %v", err)
	}
}

func TestFuzzDecodeMP3Seeds(t *testing.T) {
	fox := readFixture(t, "fox-16k-mono.mp3")
	for _, cut := range []int{0, 1, 3, 4, 11, 20, len(fox) / 3, len(fox) - 4} {
		data := append([]byte{}, fox[:cut]...)
		if len(data) > 2 {
			data[len(data)-1] ^= 0xa5
		}
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("panic on corrupt prefix %d: %v", cut, r)
				}
			}()
			_, _, _ = DecodeMP3(data)
		}()
	}
}

func FuzzDecodeMP3(f *testing.F) {
	fox, err := os.ReadFile("testdata/fox-16k-mono.mp3")
	if err != nil {
		f.Fatal(err)
	}
	stereo, err := os.ReadFile("testdata/stereo-44k.mp3")
	if err != nil {
		f.Fatal(err)
	}
	for _, seed := range [][]byte{
		fox,
		stereo,
		fox[:4],
		fox[:64],
		append([]byte("ID3\x04\x00\x00\x00\x00\x00\x0a"), make([]byte, 10)...),
		[]byte("ID3\x04\x00\x00\x7f\x7f\x7f\x7f"),
		[]byte{0xff, 0xe3, 0x50, 0x00},
		nil,
	} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 256<<10 {
			return
		}
		samples, rate, err := DecodeMP3(data)
		if err != nil {
			return
		}
		if rate < 8000 || rate > 192000 {
			t.Fatalf("accepted rate %d", rate)
		}
		if len(samples) == 0 || len(samples) > maxDecodedSamples {
			t.Fatalf("bad sample count %d", len(samples))
		}
		limit := min(len(samples), 64)
		for i := 0; i < limit; i++ {
			s := float64(samples[i])
			if math.IsNaN(s) || math.IsInf(s, 0) || s < -1.001 || s > 1.001 {
				t.Fatalf("sample %d out of range: %v", i, s)
			}
		}
	})
}

func TestDecodeMP3Limit(t *testing.T) {
	data := readFixture(t, "fox-16k-mono.mp3")
	if _, _, err := DecodeMP3Limit(data, 10); err == nil {
		t.Fatal("accepted a cap below the stream length")
	}
	samples, rate, err := DecodeMP3Limit(data, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if rate != 16000 || len(samples) == 0 || len(samples) > 1<<20 {
		t.Fatalf("decoded %d samples at %d Hz", len(samples), rate)
	}
}

// TestDecodeMP3ResampledCapUsesStreamRate keeps a low-rate stream from being
// decoded past the output budget under a fixed 3x (48 kHz) assumption: the
// 16 kHz fixture must reject a cap below its real length at the header scan.
func TestDecodeMP3ResampledCapUsesStreamRate(t *testing.T) {
	data := readFixture(t, "fox-16k-mono.mp3")
	if _, _, err := DecodeMP3Resampled(data, 16000, 20000); err == nil || !strings.Contains(err.Error(), "exceeds 20000 decoded samples") {
		t.Fatalf("below-length cap: %v", err)
	}
	samples, rate, err := DecodeMP3Resampled(data, 16000, 48960)
	if err != nil || rate != 16000 || len(samples) != 48960 {
		t.Fatalf("exact cap: rate=%d len=%d err=%v", rate, len(samples), err)
	}
}
