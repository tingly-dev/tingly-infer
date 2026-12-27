package generation

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
)

// A media prompt is tokenized only by the multimodal backend, and its image or
// audio chunks are embeddings that cannot be trimmed. Even under the truncate
// policy the conversation reaches the backend intact and an over-long prompt
// is an error, never a silently dropped image.
func TestContextOverflowMediaIsNeverTruncated(t *testing.T) {
	m := mediaModel(t)
	m.Window = 64
	sawParts, sawImage := 0, false
	var overflow *contracts.ContextOverflowError
	m.MediaDecode = func(_ context.Context, parts []Part, limit int, _ bool, _ cache.State, _ Sampling, _ func(sampling.Result) error) (int, int, int, error) {
		sawParts = len(parts)
		for _, p := range parts {
			if p.Image != nil {
				sawImage = true
			}
		}
		overflow = &contracts.ContextOverflowError{PromptTokens: 500, Context: 64, MaxTokens: limit, Media: true}
		return 0, 0, 0, overflow
	}
	image := contracts.Block{Type: contracts.BlockImage, Source: pngSource(t)}
	msgs := []contracts.Message{
		{Role: "user", Blocks: []contracts.Block{image, {Type: contracts.BlockText, Text: strings.Repeat("old ", 40)}}},
		{Role: "assistant", Content: "an old answer"},
		{Role: "user", Content: "NEW"},
	}
	opt := contracts.ChatOptions{MaxTokens: 8}
	contracts.BindOverflow(&opt, contracts.OverflowTruncate)
	_, err := m.Chat(context.Background(), msgs, opt, nil)
	var got *contracts.ContextOverflowError
	if !errors.As(err, &got) || !got.Media {
		t.Fatalf("want a media overflow error, got %v", err)
	}
	if !sawImage || sawParts == 0 {
		t.Fatalf("the media prompt was trimmed before the backend saw it (%d parts)", sawParts)
	}
}
