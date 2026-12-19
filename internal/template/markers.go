package template

import (
	"github.com/tingly-dev/tingly-infer/tokenizer"
	"github.com/townsendmerino/goinfer/chat"
)

// prepareTokenizer mirrors what goinfer's chat.DetectFor did for its own
// tokenizer: the template's structural markup becomes the marker set that
// content segments must keep literal. We call chat.Detect directly and set the
// markers on our tokenizer, so the template layer does not need to own a
// goinfer tokenizer instance.
func prepareTokenizer(t *chat.Template, tok *tokenizer.Tokenizer) {
	tok.SetContentMarkers(markerSources(t, tok.ChatTemplate())...)
}

func markerSources(t *chat.Template, jinja string) []string {
	src := []string{jinja}
	add := func(segs []chat.Segment) {
		for _, s := range segs {
			if s.Special {
				src = append(src, s.Text)
			}
		}
	}
	call := chat.ToolCall{ID: "call_0", Name: "probe", Arguments: []byte(`{"a":1}`)}
	turns := []chat.Turn{
		{Role: "user", Content: "u"},
		{Role: "assistant", Content: "a", Reasoning: "r", ToolCalls: []chat.ToolCall{call}},
		{Role: "tool", Content: "t", ToolName: "probe", ToolCallID: "call_0"},
		{Role: "assistant", Content: "a", Reasoning: "r"},
		{Role: "user", Content: "u"},
	}
	tools := []chat.Tool{{Name: "probe", Description: "d", Parameters: []byte(`{"type":"object","properties":{"a":{"type":"integer"}}}`)}}
	modes := []*chat.Template{t}
	if r := t.Reasoning(); r != nil {
		src = append(src, r.Open(), r.Close(), r.OpenToken(), r.CloseToken())
		for _, m := range []chat.ThinkMode{chat.ThinkTemplate, chat.ThinkOn, chat.ThinkOff} {
			modes = append(modes, t.WithThinking(m))
		}
	}
	for _, m := range modes {
		add(m.RenderSegments("s", turns))
		add(m.RenderToolsSegments("s", turns, tools))
	}
	src = append(src, t.Stops().Strings...)
	if opener, ok := t.ToolCallOpener(); ok {
		src = append(src, opener)
	}
	return append(src, mediaSentinels...)
}

// mediaSentinels are the image/audio sentinel strings multimodal blocks are
// spliced in with, kept literal in content segments like goinfer's
// chat.prepareTokenizer does.
var mediaSentinels = []string{
	"<image_soft_token>", "<start_of_image>", "<end_of_image>",
	"<|image|>", "<|image>", "<image|>",
	"<|audio|>", "<|audio>", "<audio|>",
	"<|image_pad|>", "<|vision_start|>", "<|vision_end|>",
	"[IMG]", "[IMG_BREAK]", "[IMG_END]",
	"<|begin_of_image|>", "<|image|>", "<|end_of_image|>",
	"<image>", "<|image_start|>", "<|image_end|>", "<|img_thumbnail|>",
	"<|audio_start|>", "<|audio_pad|>", "<|audio_end|>",
}
