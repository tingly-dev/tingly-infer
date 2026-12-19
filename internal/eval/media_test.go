package eval

import (
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func TestMediaTypeForPathAudio(t *testing.T) {
	cases := []struct {
		path, want, errWant string
	}{
		{"a.wav", "audio/wav", ""},
		{"a.WAV", "audio/wav", ""},
		{"a.mp3", "audio/mpeg", ""},
		{"a.MP3", "audio/mpeg", ""},
		{"a.ogg", "", "must end in .wav or .mp3"},
		{"a.m4a", "", "must end in .wav or .mp3"},
	}
	for _, c := range cases {
		got, err := mediaTypeForPath("audio", c.path)
		if c.errWant != "" {
			if err == nil || !strings.Contains(err.Error(), c.errWant) {
				t.Fatalf("%s: got %q %v, want error %q", c.path, got, err, c.errWant)
			}
			continue
		}
		if err != nil || got != c.want {
			t.Fatalf("%s: got %q %v, want %q", c.path, got, err, c.want)
		}
	}
}

func TestWireMessagesAudioFormats(t *testing.T) {
	for _, tc := range []struct{ mt, format string }{
		{"audio/wav", "wav"},
		{"audio/mpeg", "mp3"},
	} {
		msgs := []contracts.Message{{Role: "user", Blocks: []contracts.Block{
			{Type: contracts.BlockAudio, Source: &contracts.MediaSource{Type: "base64", MediaType: tc.mt, Data: "UklGRg=="}},
		}}}
		out, err := wireMessages(msgs)
		if err != nil {
			t.Fatalf("%s: %v", tc.mt, err)
		}
		part := out[0].(map[string]any)["content"].([]map[string]any)[0]
		ia := part["input_audio"].(map[string]any)
		if part["type"] != "input_audio" || ia["data"] != "UklGRg==" || ia["format"] != tc.format {
			t.Fatalf("%s: %+v", tc.mt, part)
		}
	}
	bad := []contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockAudio, Source: &contracts.MediaSource{Type: "base64", MediaType: "audio/aac", Data: "AAA="}},
	}}}
	if _, err := wireMessages(bad); err == nil || !strings.Contains(err.Error(), "audio/wav and audio/mpeg") {
		t.Fatalf("aac wire error: %v", err)
	}
}
