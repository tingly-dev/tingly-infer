package media

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

// wavBytes builds a minimal RIFF/WAVE file. pcm is the raw data chunk.
func wavBytes(format uint16, channels, rate, bits int, pcm []byte) []byte {
	var b bytes.Buffer
	put := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	b.WriteString("RIFF")
	put(uint32(36 + len(pcm)))
	b.WriteString("WAVE")
	b.WriteString("fmt ")
	put(uint32(16))
	put(format)
	put(uint16(channels))
	put(uint32(rate))
	put(uint32(rate * channels * bits / 8))
	put(uint16(channels * bits / 8))
	put(uint16(bits))
	b.WriteString("data")
	put(uint32(len(pcm)))
	b.Write(pcm)
	return b.Bytes()
}

func pcm16(values ...int16) []byte {
	out := make([]byte, 2*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint16(out[i*2:], uint16(v))
	}
	return out
}

func TestDecodeWAVPCM16(t *testing.T) {
	samples, rate, err := DecodeWAV(wavBytes(1, 1, 16000, 16, pcm16(0, 16384, -32768, 32767)))
	if err != nil || rate != 16000 || len(samples) != 4 {
		t.Fatalf("%v rate=%d samples=%d", err, rate, len(samples))
	}
	want := []float32{0, 0.5, -1, 32767.0 / 32768.0}
	for i := range want {
		if math.Abs(float64(samples[i]-want[i])) > 1e-6 {
			t.Fatalf("sample %d = %v, want %v", i, samples[i], want[i])
		}
	}
}

func TestDecodeWAVDownmix(t *testing.T) {
	// Two stereo frames: (1, -1) and (0.5, 0).
	pcm := pcm16(32767, -32768, 16384, 0)
	samples, _, err := DecodeWAV(wavBytes(1, 2, 44100, 16, pcm))
	if err != nil || len(samples) != 2 {
		t.Fatalf("%v %d", err, len(samples))
	}
	if math.Abs(float64(samples[0])) > 1e-4 || math.Abs(float64(samples[1])-0.25) > 1e-4 {
		t.Fatalf("downmix %v", samples)
	}
}

func TestDecodeWAVFloatAnd8Bit(t *testing.T) {
	var f32 []byte
	for _, v := range []float32{0.25, -0.5} {
		var buf [4]byte
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		f32 = append(f32, buf[:]...)
	}
	samples, _, err := DecodeWAV(wavBytes(3, 1, 16000, 32, f32))
	if err != nil || len(samples) != 2 || samples[0] != 0.25 || samples[1] != -0.5 {
		t.Fatalf("%v %v", err, samples)
	}

	samples, _, err = DecodeWAV(wavBytes(1, 1, 8000, 8, []byte{128, 255, 0}))
	if err != nil || len(samples) != 3 || samples[0] != 0 || math.Abs(float64(samples[1])-127.0/128) > 1e-6 || samples[2] != -1 {
		t.Fatalf("%v %v", err, samples)
	}
}

func TestDecodeWAV24Bit(t *testing.T) {
	// 0x7fffff = max positive, 0x800000 = min negative.
	pcm := []byte{0xff, 0xff, 0x7f, 0x00, 0x00, 0x80}
	samples, _, err := DecodeWAV(wavBytes(1, 1, 16000, 24, pcm))
	if err != nil || len(samples) != 2 || math.Abs(float64(samples[0])-1) > 1e-6 || samples[1] != -1 {
		t.Fatalf("%v %v", err, samples)
	}
}

func TestDecodeWAVRejections(t *testing.T) {
	cases := map[string][]byte{
		"not riff":     []byte("RIFFxxxxWAVE"),
		"truncated":    wavBytes(1, 1, 16000, 16, pcm16(1))[:20],
		"compressed":   wavBytes(2, 1, 16000, 4, []byte{0x11, 0x22}),
		"no data":      append(wavBytes(1, 1, 16000, 16, nil)[:36], 0, 0),
		"empty data":   wavBytes(1, 1, 16000, 16, nil),
		"bad channels": wavBytes(1, 0, 16000, 16, pcm16(1)),
		"tiny rate":    wavBytes(1, 1, 1, 16, pcm16(1)),
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			if _, _, err := DecodeWAV(data); err == nil {
				t.Fatal("decoded an invalid file")
			}
		})
	}
}

func TestResample(t *testing.T) {
	in := []float32{0, 1, 0, -1}
	out := Resample(in, 4, 2)
	if len(out) != 2 || out[0] != 0 || out[1] != 0 {
		t.Fatalf("%v", out)
	}
	if got := Resample(in, 4, 4); len(got) != 4 || &got[0] != &in[0] {
		t.Fatal("same-rate resampling must pass samples through")
	}
	if got := Resample(nil, 44100, 16000); got != nil {
		t.Fatalf("%v", got)
	}
	// Linear interpolation between the first two samples.
	half := Resample([]float32{0, 1}, 2, 4)
	if len(half) != 4 || half[1] != 0.5 || half[2] != 1 {
		t.Fatalf("%v", half)
	}
	// An implausible upsampling ratio is refused instead of allocating.
	if got := Resample(make([]float32, 64), 8000, 192000); got != nil {
		t.Fatalf("ratio accepted: %d samples", len(got))
	}
	// The explicit cap applies to the output, not the input.
	if got := ResampleN(in, 4, 2, 1); got != nil {
		t.Fatalf("cap accepted: %d samples", len(got))
	}
	if got := ResampleN(in, 4, 2, 2); len(got) != 2 {
		t.Fatalf("cap 2 produced %d samples", len(got))
	}
	if got := ResampleN(make([]float32, 64), 8000, 16000, 0); len(got) != 128 {
		t.Fatalf("zero cap should use the default: %d samples", len(got))
	}
}

func TestResolveAudio(t *testing.T) {
	wav := wavBytes(1, 1, 16000, 16, pcm16(0, 1000))
	src := &contracts.MediaSource{Type: "base64", MediaType: "audio/wav", Data: base64.StdEncoding.EncodeToString(wav)}
	audio, err := ResolveAudio(src, DefaultPolicy())
	if err != nil || audio.MediaType != "audio/wav" || audio.Rate != 16000 || len(audio.Samples) != 2 || audio.Digest == [32]byte{} {
		t.Fatalf("%v %+v", err, audio)
	}

	cases := []struct {
		name string
		src  *contracts.MediaSource
		want string
	}{
		{"nil", nil, "audio source is required"},
		{"url", &contracts.MediaSource{Type: "url", URL: "https://example.com/a.wav"}, "unsupported"},
		{"no data", &contracts.MediaSource{Type: "base64", MediaType: "audio/wav"}, "audio data is required"},
		{"aac type", &contracts.MediaSource{Type: "base64", MediaType: "audio/aac", Data: "AAA="}, "not supported"},
		{"bad base64", &contracts.MediaSource{Type: "base64", MediaType: "audio/wav", Data: "%%%"}, "base64"},
		{"bad wav", &contracts.MediaSource{Type: "base64", MediaType: "audio/wav", Data: base64.StdEncoding.EncodeToString([]byte("hello"))}, "RIFF"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if _, err := ResolveAudio(c.src, DefaultPolicy()); err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}

	if _, err := ResolveAudio(src, Policy{MaxAudioBytes: 8}); err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("size limit: %v", err)
	}
}

func TestCheckAudio(t *testing.T) {
	wav := wavBytes(1, 1, 16000, 16, pcm16(0, 1))
	src := &contracts.MediaSource{Type: "base64", MediaType: "audio/wav", Data: base64.StdEncoding.EncodeToString(wav)}
	msgs := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockAudio, Source: src}}}}
	stats, err := Check(msgs, DefaultPolicy())
	if err != nil || stats.Audios != 1 || stats.AudioBytes != int64(len(wav)) || stats.Images != 0 {
		t.Fatalf("%+v %v", stats, err)
	}
	if !HasAudio(msgs) || HasImages(msgs) {
		t.Fatal("audio detection")
	}
	if _, err := Check([]contracts.Message{{Role: "assistant", Blocks: []contracts.Block{{Type: contracts.BlockAudio, Source: src}}}}, DefaultPolicy()); err == nil || !strings.Contains(err.Error(), "user messages") {
		t.Fatalf("assistant audio: %v", err)
	}
	if _, err := Check([]contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockToolResult, Content: []contracts.Block{{Type: contracts.BlockAudio}}},
	}}}, DefaultPolicy()); err == nil || !strings.Contains(err.Error(), "text blocks only") {
		t.Fatalf("tool result audio: %v", err)
	}
}

// TestDecodeWAVResampledCapUsesStreamRate rejects a low-rate WAV whose decoded
// frames would exceed the output budget before allocating the sample slice.
func TestDecodeWAVResampledCapUsesStreamRate(t *testing.T) {
	data := wavBytes(1, 1, 8000, 8, bytes.Repeat([]byte{128}, 1000))
	// 1000 frames at 8 kHz resample to 2000 samples at 16 kHz.
	if _, _, err := DecodeWAVResampled(data, 16000, 1500); err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("below-budget cap: %v", err)
	}
	samples, rate, err := DecodeWAVResampled(data, 16000, 2000)
	if err != nil || rate != 8000 || len(samples) != 1000 {
		t.Fatalf("cap at budget: rate=%d len=%d err=%v", rate, len(samples), err)
	}
}
