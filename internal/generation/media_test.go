package generation

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"image"
	"image/png"
	"os"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/tokenizer"
	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
)

const mediaTemplate = `{%- for message in messages %}{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}`

func mediaModel(t *testing.T) *Model {
	t.Helper()
	vocab := map[string]int{}
	n := 0
	for b := range 256 {
		r := rune(b)
		if !(b >= '!' && b <= '~' || b >= 0xA1 && b <= 0xAC || b >= 0xAE) {
			r = rune(256 + n)
			n++
		}
		vocab[string(r)] = b
	}
	doc := map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"Ā ā"}},
		"decoder":       map[string]any{"type": "ByteLevel"},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
		"added_tokens": []map[string]any{
			{"id": 256, "content": "<|im_start|>", "special": true},
			{"id": 257, "content": "<|im_end|>", "special": true},
		},
	}
	raw, _ := json.Marshal(doc)
	tok, err := tokenizer.LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	format, err := chat.Detect(chat.Meta{ChatTemplate: mediaTemplate, HasToken: tok.Has})
	if err != nil {
		t.Fatal(err)
	}
	spec := model.Spec{Info: model.Info{ID: "vlm"}, Tokens: tok, Format: format}
	m := Prepare(spec, 1024, nil)
	m.Vision = true
	return m
}

func pngSource(t *testing.T) *contracts.ImageSource {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 6, 6))); err != nil {
		t.Fatal(err)
	}
	return &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(buf.Bytes())}
}

func scriptDecoder(text string, promptTokens int) MediaDecode {
	ids := make([]int, len(text))
	for i := range text {
		ids[i] = int(text[i])
	}
	return func(_ context.Context, parts []Part, limit int, _ bool, _ cache.State, _ Sampling, yield func(decoder.SampleInfo) error) (int, int, int, error) {
		for _, id := range ids {
			if err := yield(decoder.SampleInfo{ID: id}); err != nil {
				return 0, 0, 0, err
			}
		}
		return promptTokens, 0, limit, nil
	}
}

func TestChatImagePartsPreserveOrder(t *testing.T) {
	m := mediaModel(t)
	var parts []Part
	m.MediaDecode = func(_ context.Context, got []Part, limit int, _ bool, _ cache.State, _ Sampling, yield func(decoder.SampleInfo) error) (int, int, int, error) {
		parts = got
		if limit != 8 {
			t.Errorf("limit = %d", limit)
		}
		for _, id := range []int{'R', 'e', 'd'} {
			if err := yield(decoder.SampleInfo{ID: id}); err != nil {
				return 0, 0, 0, err
			}
		}
		return 42, 0, limit, nil
	}
	res, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockText, Text: "what"},
		{Type: contracts.BlockImage, Source: pngSource(t)},
		{Type: contracts.BlockText, Text: "color?"},
	}}}, contracts.ChatOptions{MaxTokens: 8, Temperature: 0}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "Red" || res.PromptTokens != 42 {
		t.Fatalf("%+v", res)
	}
	var images, texts int
	var seenImage bool
	var text strings.Builder
	for _, p := range parts {
		if p.Image != nil {
			images++
			seenImage = true
			if p.Special {
				t.Error("image part marked special")
			}
			continue
		}
		texts++
		text.WriteString(p.Text)
		if !seenImage && strings.Contains(p.Text, "color?") {
			t.Errorf("text after the image appeared before it: %q", p.Text)
		}
	}
	if images != 1 || texts == 0 || !strings.Contains(text.String(), "what") || !strings.Contains(text.String(), "color?") {
		t.Fatalf("images=%d parts=%+v", images, parts)
	}
}

func TestChatRejectsUnsupportedPlacements(t *testing.T) {
	m := mediaModel(t)
	m.MediaDecode = scriptDecoder("Red", 1)
	img := contracts.Block{Type: contracts.BlockImage, Source: pngSource(t)}
	cases := []struct {
		name string
		msgs []contracts.Message
		opt  contracts.ChatOptions
		want string
	}{
		{"assistant image", []contracts.Message{{Role: "user", Content: "hi"}, {Role: "assistant", Blocks: []contracts.Block{img}}}, contracts.ChatOptions{MaxTokens: 8}, "user messages"},
		{"marker injection", []contracts.Message{{Role: "user", Content: "x " + MediaMarker}}, contracts.ChatOptions{MaxTokens: 8}, "reserved media marker"},
		{"cache control", []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockText, Text: "hi", CacheControl: &contracts.CacheControl{Type: "ephemeral"}}, img}}}, contracts.ChatOptions{MaxTokens: 8}, "cache_control cannot be combined"},
		{"invalid source", []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockImage, Source: &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: "not-base64"}}}}}, contracts.ChatOptions{MaxTokens: 8}, "base64"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := m.Chat(context.Background(), c.msgs, contracts.ChatOptions{MaxTokens: 8, Temperature: 0}, nil)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}
}

func TestChatRejectsImagesWithoutVision(t *testing.T) {
	m := mediaModel(t)
	m.Vision = false
	m.MediaDecode = scriptDecoder("Red", 1)
	_, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockImage, Source: pngSource(t)}}}}, contracts.ChatOptions{MaxTokens: 8}, nil)
	if err == nil || !strings.Contains(err.Error(), "does not support image input") {
		t.Fatal(err)
	}
}

func TestChatImagesBypassPrefixLease(t *testing.T) {
	m := mediaModel(t)
	var leased bool
	var ids []int
	m.MediaDecode = scriptDecoder("Red", 7)
	opt := contracts.ChatOptions{MaxTokens: 8, Temperature: 0}
	contracts.BindPrefix(&opt, func(got []int, _ []cache.Breakpoint) cache.State {
		leased = true
		ids = got
		return nil
	})
	res, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockImage, Source: pngSource(t)}}}}, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !leased || len(ids) != 0 {
		t.Fatalf("media request leased a prefix with %d ids", len(ids))
	}
	if res.PromptTokens != 7 || res.CachedTokens != 0 {
		t.Fatalf("%+v", res)
	}
}

type staticState struct {
	match, retained int
	disposed        bool
}

func (s *staticState) Dispose()        { s.disposed = true }
func (s *staticState) Match([]int) int { return s.match }
func (s *staticState) Retained() int   { return s.retained }

func TestChatImageSessionReceivesState(t *testing.T) {
	m := mediaModel(t)
	state := &staticState{}
	var got cache.State
	m.MediaDecode = func(_ context.Context, _ []Part, limit int, _ bool, s cache.State, _ Sampling, yield func(decoder.SampleInfo) error) (int, int, int, error) {
		got = s
		for _, id := range []int{'o', 'k'} {
			if err := yield(decoder.SampleInfo{ID: id}); err != nil {
				return 0, 0, 0, err
			}
		}
		return 3, 0, limit, nil
	}
	opt := contracts.ChatOptions{MaxTokens: 8, Temperature: 0}
	contracts.BindSession(&opt, state)
	if _, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockImage, Source: pngSource(t)}}}}, opt, nil); err != nil {
		t.Fatal(err)
	}
	if got != state {
		t.Fatalf("media decode did not receive the bound session state: %v", got)
	}
}

func TestChatMediaDecodeError(t *testing.T) {
	m := mediaModel(t)
	m.MediaDecode = func(context.Context, []Part, int, bool, cache.State, Sampling, func(decoder.SampleInfo) error) (int, int, int, error) {
		return 0, 0, 0, errors.New("projector failed")
	}
	_, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockImage, Source: pngSource(t)}}}}, contracts.ChatOptions{MaxTokens: 8, Temperature: 0}, nil)
	if err == nil || !strings.Contains(err.Error(), "projector failed") {
		t.Fatal(err)
	}
}

func TestChatMediaFitReportsLength(t *testing.T) {
	m := mediaModel(t)
	m.MediaDecode = func(_ context.Context, _ []Part, _ int, _ bool, _ cache.State, _ Sampling, yield func(decoder.SampleInfo) error) (int, int, int, error) {
		for _, id := range []int{'a', 'b', 'c'} {
			if err := yield(decoder.SampleInfo{ID: id}); err != nil {
				return 0, 0, 0, err
			}
		}
		return 10, 0, 3, nil
	}
	res, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockImage, Source: pngSource(t)}}}},
		contracts.ChatOptions{MaxTokens: 0, FitContext: true, Temperature: 0}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.CompletionTokens != 3 || res.FinishReason != "length" || res.StopReason != contracts.StopMaxTokens {
		t.Fatalf("%+v", res)
	}
}

func TestChatRejectsToolsAndThinkingWithImages(t *testing.T) {
	m := mediaModel(t)
	m.MediaDecode = scriptDecoder("Red", 1)
	var tool contracts.Tool
	tool.Type = "function"
	tool.Function.Name = "get_weather"
	img := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockImage, Source: pngSource(t)}}}}
	m.Tools = true
	if _, err := m.Chat(context.Background(), img, contracts.ChatOptions{MaxTokens: 8, Temperature: 0, Tools: []contracts.Tool{tool}}, nil); err == nil || !strings.Contains(err.Error(), "tools cannot be combined") {
		t.Fatalf("tools: %v", err)
	}
	if _, err := m.Chat(context.Background(), img, contracts.ChatOptions{MaxTokens: 8, Temperature: 0, EnableThinking: true}, nil); err == nil || !strings.Contains(err.Error(), "thinking cannot be combined") {
		t.Fatalf("thinking: %v", err)
	}
}

// wavSource builds a 16 kHz mono PCM16 WAV with two samples as a base64
// audio block source. Audio content never reaches the tokenizer here: these
// tests exercise placement, capability and cache behaviour only.
func wavSource(t *testing.T) *contracts.MediaSource {
	t.Helper()
	var b bytes.Buffer
	put := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	b.WriteString("RIFF")
	put(uint32(40))
	b.WriteString("WAVEfmt ")
	put(uint32(16))
	put(uint16(1))
	put(uint16(1))
	put(uint32(16000))
	put(uint32(32000))
	put(uint16(2))
	put(uint16(16))
	b.WriteString("data")
	put(uint32(4))
	put(int16(0))
	put(int16(1000))
	return &contracts.MediaSource{Type: "base64", MediaType: "audio/wav", Data: base64.StdEncoding.EncodeToString(b.Bytes())}
}

func TestChatAudioPartsPreserveOrder(t *testing.T) {
	m := mediaModel(t)
	m.Audio = true
	var parts []Part
	m.MediaDecode = func(_ context.Context, got []Part, limit int, _ bool, _ cache.State, _ Sampling, yield func(decoder.SampleInfo) error) (int, int, int, error) {
		parts = got
		for _, id := range []int{'N', 'e', 'w'} {
			if err := yield(decoder.SampleInfo{ID: id}); err != nil {
				return 0, 0, 0, err
			}
		}
		return 90, 0, limit, nil
	}
	res, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockAudio, Source: wavSource(t)},
		{Type: contracts.BlockText, Text: "transcribe"},
	}}}, contracts.ChatOptions{MaxTokens: 8, Temperature: 0}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "New" || res.PromptTokens != 90 || res.CachedTokens != 0 {
		t.Fatalf("%+v", res)
	}
	var audios int
	var text strings.Builder
	for _, p := range parts {
		if p.Audio != nil {
			audios++
			if p.Audio.Rate != 16000 || len(p.Audio.Samples) != 2 {
				t.Fatalf("audio part %+v", p.Audio)
			}
			if p.Special {
				t.Error("audio part marked special")
			}
			continue
		}
		text.WriteString(p.Text)
	}
	if audios != 1 || !strings.Contains(text.String(), "transcribe") {
		t.Fatalf("audios=%d parts=%+v", audios, parts)
	}
}

func TestChatRejectsAudioPlacementsAndCombinations(t *testing.T) {
	m := mediaModel(t)
	m.Vision, m.Audio = true, true
	m.MediaDecode = scriptDecoder("ok", 1)
	audio := contracts.Block{Type: contracts.BlockAudio, Source: wavSource(t)}
	img := contracts.Block{Type: contracts.BlockImage, Source: pngSource(t)}
	cases := []struct {
		name string
		msgs []contracts.Message
		want string
	}{
		{"assistant audio", []contracts.Message{{Role: "user", Content: "hi"}, {Role: "assistant", Blocks: []contracts.Block{audio}}}, "user messages"},
		{"audio and image", []contracts.Message{{Role: "user", Blocks: []contracts.Block{audio, img}}}, "cannot be combined"},
		{"audio cache control", []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockText, Text: "hi", CacheControl: &contracts.CacheControl{Type: "ephemeral"}}, audio}}}, "cache_control cannot be combined with audio"},
		{"audio marker injection", []contracts.Message{{Role: "user", Blocks: []contracts.Block{audio, {Type: contracts.BlockText, Text: MediaMarker}}}}, "reserved media marker"},
		{"invalid audio source", []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockAudio, Source: &contracts.MediaSource{Type: "url", URL: "https://example.com/a.wav"}}}}}, "unsupported"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := m.Chat(context.Background(), c.msgs, contracts.ChatOptions{MaxTokens: 8, Temperature: 0}, nil)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}
}

func TestChatRejectsAudioWithoutSupport(t *testing.T) {
	m := mediaModel(t)
	m.Audio = false
	m.MediaDecode = scriptDecoder("ok", 1)
	_, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockAudio, Source: wavSource(t)}}}}, contracts.ChatOptions{MaxTokens: 8}, nil)
	if err == nil || !strings.Contains(err.Error(), "does not support audio input") {
		t.Fatal(err)
	}
}

func TestChatAudioBypassesPrefixLease(t *testing.T) {
	m := mediaModel(t)
	m.Audio = true
	var leased bool
	var ids []int
	m.MediaDecode = scriptDecoder("ok", 5)
	opt := contracts.ChatOptions{MaxTokens: 8, Temperature: 0}
	contracts.BindPrefix(&opt, func(got []int, _ []cache.Breakpoint) cache.State {
		leased = true
		ids = got
		return nil
	})
	if _, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockAudio, Source: wavSource(t)}}}}, opt, nil); err != nil {
		t.Fatal(err)
	}
	if !leased || len(ids) != 0 {
		t.Fatalf("audio request leased a prefix with %d ids", len(ids))
	}
}

func TestChatCapsMediaAcrossTurns(t *testing.T) {
	m := mediaModel(t)
	m.Vision, m.Audio = true, true
	m.MediaDecode = scriptDecoder("ok", 1)
	audio := func() contracts.Block { return contracts.Block{Type: contracts.BlockAudio, Source: wavSource(t)} }
	msgs := []contracts.Message{
		{Role: "user", Blocks: []contracts.Block{audio(), audio(), audio()}},
		{Role: "assistant", Content: "ok"},
		{Role: "user", Blocks: []contracts.Block{audio(), audio()}},
	}
	_, err := m.Chat(context.Background(), msgs, contracts.ChatOptions{MaxTokens: 8, Temperature: 0}, nil)
	if err == nil || !strings.Contains(err.Error(), "at most 4 audio clips per request") {
		t.Fatalf("got %v", err)
	}
}

// TestChatDecodesMP3Audio runs a real MP3 fixture through ResolveAudio and
// the media part splitter: it must arrive as mono float32 at the stream rate,
// exactly like WAV.
func TestChatDecodesMP3Audio(t *testing.T) {
	mp3, err := os.ReadFile("../media/testdata/fox-16k-mono.mp3")
	if err != nil {
		t.Fatal(err)
	}
	m := mediaModel(t)
	m.Audio = true
	var parts []Part
	m.MediaDecode = func(_ context.Context, got []Part, limit int, _ bool, _ cache.State, _ Sampling, yield func(decoder.SampleInfo) error) (int, int, int, error) {
		parts = got
		return 90, 0, limit, nil
	}
	src := &contracts.MediaSource{Type: "base64", MediaType: "audio/mp3", Data: base64.StdEncoding.EncodeToString(mp3)}
	if _, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockAudio, Source: src},
		{Type: contracts.BlockText, Text: "transcribe"},
	}}}, contracts.ChatOptions{MaxTokens: 8, Temperature: 0}, nil); err != nil {
		t.Fatal(err)
	}
	var audios int
	for _, p := range parts {
		if p.Audio == nil {
			continue
		}
		audios++
		if p.Audio.Rate != 16000 || len(p.Audio.Samples) != 48960 {
			t.Fatalf("audio part rate=%d samples=%d", p.Audio.Rate, len(p.Audio.Samples))
		}
	}
	if audios != 1 {
		t.Fatalf("audios=%d parts=%+v", audios, parts)
	}
}
