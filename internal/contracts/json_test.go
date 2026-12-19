package contracts

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/png"
	"strings"
	"testing"
)

func testPNG(t *testing.T) string {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 4, 4))); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func TestOpenAIContentArrayPreservesOrder(t *testing.T) {
	uri := testPNG(t)
	raw := `{"role":"user","content":[{"type":"text","text":"before"},{"type":"image_url","image_url":{"url":"` + uri + `","detail":"high"}},{"type":"text","text":"after"}]}`
	var m Message
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		t.Fatal(err)
	}
	if m.Content != "" || len(m.Blocks) != 3 {
		t.Fatalf("%+v", m)
	}
	if m.Blocks[0].Type != BlockText || m.Blocks[0].Text != "before" || m.Blocks[1].Type != BlockImage ||
		m.Blocks[1].Source == nil || m.Blocks[1].Source.Type != "base64" || m.Blocks[1].Source.MediaType != "image/png" ||
		m.Blocks[2].Type != BlockText || m.Blocks[2].Text != "after" {
		t.Fatalf("%+v", m.Blocks)
	}
}

func TestOpenAITextArrayKeepsStringForm(t *testing.T) {
	var m Message
	if err := json.Unmarshal([]byte(`{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}`), &m); err != nil {
		t.Fatal(err)
	}
	if m.Content != "ab" || len(m.Blocks) != 0 {
		t.Fatalf("%+v", m)
	}
}

func TestOpenAIImageRejections(t *testing.T) {
	cases := []struct {
		name string
		body string
		want string
	}{
		{"remote", `{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}`, "remote image URLs"},
		{"missing url", `{"role":"user","content":[{"type":"image_url","image_url":{}}]}`, "requires image_url.url"},
		{"system role", `{"role":"system","content":[{"type":"image_url","image_url":{"url":"` + testPNG(t) + `"}}]}`, "user messages"},
		{"part type", `{"role":"user","content":[{"type":"file"}]}`, "unsupported content part"},
		{"audio missing data", `{"role":"user","content":[{"type":"input_audio"}]}`, "requires input_audio.data"},
		{"audio aac", `{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAA=","format":"aac"}}]}`, "not supported"},
		{"audio missing format", `{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAA="}}]}`, "format is required (wav or mp3)"},
		{"audio unknown format", `{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAA=","format":"ogg"}}]}`, "only wav and mp3"},
		{"audio system role", `{"role":"system","content":[{"type":"input_audio","input_audio":{"data":"AAA=","format":"wav"}}]}`, "user messages"},
		{"non base64", `{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png,abc"}}]}`, "base64"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var m Message
			err := json.Unmarshal([]byte(c.body), &m)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}
}

func TestOpenAIAudioPartPreservesOrder(t *testing.T) {
	for _, tc := range []struct{ format, mt string }{{"wav", "audio/wav"}, {"mp3", "audio/mpeg"}, {"MPEG", "audio/mpeg"}} {
		raw := `{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"` + tc.format + `"}},{"type":"text","text":"transcribe"}]}`
		var m Message
		if err := json.Unmarshal([]byte(raw), &m); err != nil {
			t.Fatal(err)
		}
		if m.Content != "" || len(m.Blocks) != 2 || m.Blocks[0].Type != BlockAudio || m.Blocks[0].Source == nil ||
			m.Blocks[0].Source.Type != "base64" || m.Blocks[0].Source.MediaType != tc.mt ||
			m.Blocks[0].Source.Data != "UklGRg==" || m.Blocks[1].Type != BlockText || m.Blocks[1].Text != "transcribe" {
			t.Fatalf("%s: %+v", tc.format, m.Blocks)
		}
	}
}

func TestImageSourceJSON(t *testing.T) {
	b, err := json.Marshal(Block{Type: BlockImage, Source: &ImageSource{Type: "base64", MediaType: "image/png", Data: "abc"}})
	if err != nil || !strings.Contains(string(b), `"source":{"type":"base64","media_type":"image/png","data":"abc"}`) {
		t.Fatalf("%s %v", b, err)
	}
}
