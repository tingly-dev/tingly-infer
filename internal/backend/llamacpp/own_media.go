package llamacpp

import (
	"context"
	"errors"
	"fmt"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
	"github.com/townsendmerino/goinfer/decoder"
)

// decodeMediaOwn evaluates an ordered text/image/audio prompt through mtmd on
// the self-owned binding and then samples like decodeOwn. Media prompts always
// recompute prefill: image and audio chunks are embeddings, not tokens, so
// token-based KV matching cannot validate them. The state keeps no tokens,
// which also stops the session pool from offering this KV to a later request.
func (m *ownModel) decodeMediaOwn(ctx context.Context, parts []generation.Part, limit int, fit bool, stateCache cache.State, sampling generation.Sampling, yield func(decoder.SampleInfo) error) (promptTokens, cached, effective int, err error) {
	// Tools cannot be combined with media (Chat rejects the pair), so
	// sampling.Grammar is always empty here; the goinfer masker can still come
	// from response_format.
	lora, err := m.ownAdapter(sampling.Adapter)
	if err != nil {
		return 0, 0, 0, err
	}
	params := sampling.SamplingParams
	if err := ctx.Err(); err != nil {
		return 0, 0, 0, err
	}
	if m.projector == nil {
		return 0, 0, 0, errors.New("model has no multimodal projector")
	}
	chunks, err := m.buildMediaSerial(parts)
	if err != nil {
		return 0, 0, 0, err
	}
	defer chunks.Free()
	positions, promptTokens, textTokens, err := ownChunkStats(chunks)
	if err != nil {
		return 0, 0, 0, err
	}
	if positions == 0 {
		return 0, 0, 0, errors.New("empty prompt")
	}
	if positions >= m.window {
		return 0, 0, 0, &contracts.ContextOverflowError{PromptTokens: positions, Context: m.window, MaxTokens: max(limit, 1), Media: true}
	}
	if limit < 1 {
		return 0, 0, 0, errors.New("max_tokens must be positive")
	}
	if positions+limit > m.window {
		if !fit {
			return 0, 0, 0, &contracts.ContextOverflowError{PromptTokens: positions, Context: m.window, MaxTokens: limit, Media: true}
		}
		limit = m.window - positions
		if limit < 1 {
			return 0, 0, 0, fmt.Errorf("conversation fills the %d-token context", m.window)
		}
	}

	kv, persistent := stateCache.(*ownKV)
	if !persistent {
		kv = &ownKV{}
		defer kv.Dispose()
	}
	// A media request needs a batch sized for the media chunks. Recreate the
	// context so a session created by a text request cannot constrain it, and
	// drop any token history so this KV is never offered as a text prefix.
	kv.release()
	batch := min(max(1, positions), maxMediaBatch)
	if err := m.initContext(kv, 1, batch); err != nil {
		return 0, 0, 0, err
	}
	if lora != nil {
		if err := kv.state.SetAdapters([]*llamabind.Adapter{lora}, []float32{sampling.Adapter.Scale}); err != nil {
			return 0, 0, 0, fmt.Errorf("%w: set LoRA adapter %q: %v", contracts.ErrBackend, sampling.Adapter.Name, err)
		}
	}
	trace := observe.From(ctx)
	trace.Begin(positions)
	trace.StartPrefill(positions)
	next, err := m.evalMediaChunks(kv, chunks, batch)
	if err != nil {
		return 0, 0, 0, fmt.Errorf("%w: mtmd eval chunks: %v", contracts.ErrBackend, err)
	}
	trace.FirstLogits()
	logits, err := kv.state.Logits(-1)
	if err != nil || len(logits) == 0 {
		return 0, 0, 0, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
	}
	sampler := decoder.NewSampler(params)
	sampler.Observe(textTokens...)
	step, err := m.batch(kv, 1)
	if err != nil {
		return 0, 0, 0, err
	}
	generated := make([]int, 0, limit)
	for len(generated) < limit {
		if err := ctx.Err(); err != nil {
			return 0, 0, 0, err
		}
		if params.LogitProcessor != nil {
			params.LogitProcessor(generated, logits)
		}
		info, err := sampler.SampleWithInfo(logits)
		if err != nil {
			return 0, 0, 0, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		token := info.ID
		eog, err := m.model.IsEOG(int32(token))
		if err != nil {
			return 0, 0, 0, err
		}
		if contains(params.StopIDs, token) || eog {
			break
		}
		if err := yield(info); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				break
			}
			return 0, 0, 0, err
		}
		generated = append(generated, token)
		if err := step.Clear(); err != nil {
			return 0, 0, 0, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		if err := step.Add(int32(token), next, 0, true); err != nil {
			return 0, 0, 0, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		if err := kv.state.Decode(step); err != nil {
			return 0, 0, 0, fmt.Errorf("%w: decode: %v", contracts.ErrBackend, err)
		}
		next++
		if logits, err = kv.state.Logits(-1); err != nil || len(logits) == 0 {
			return 0, 0, 0, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
		}
		trace.Step()
	}
	return promptTokens, 0, limit, nil
}

// buildMediaSerial holds the projector lock across tokenization so a
// concurrent request cannot evaluate chunks while the shared mtmd
// preprocessor is running.
func (m *ownModel) buildMediaSerial(parts []generation.Part) (*llamabind.Chunks, error) {
	m.mediaMu.Lock()
	defer m.mediaMu.Unlock()
	return m.buildMedia(parts)
}

// evalMediaChunks holds the same lock across eval; Projector.EvalChunks also
// locks the projector itself, but tokenization is serialized against it here.
func (m *ownModel) evalMediaChunks(kv *ownKV, chunks *llamabind.Chunks, batch int) (int32, error) {
	m.mediaMu.Lock()
	defer m.mediaMu.Unlock()
	return m.projector.EvalChunks(kv.state, chunks, 0, 0, int32(batch), true)
}

// buildMedia turns ordered prompt parts into mtmd chunks. It mirrors the yzma
// prepareParts: image bytes are decoded by the helper, audio is resampled to
// the projector's rate, and every text part keeps its special-token policy.
// The returned bitmaps are freed by the caller after tokenization.
func (m *ownModel) buildMedia(parts []generation.Part) (*llamabind.Chunks, error) {
	chunks, err := m.projector.NewChunks()
	if err != nil {
		return nil, err
	}
	var input []llamabind.InputPart
	var bitmaps []*llamabind.Bitmap
	fail := func(err error) (*llamabind.Chunks, error) {
		for _, b := range bitmaps {
			b.Free()
		}
		chunks.Free()
		return nil, err
	}
	for i, p := range parts {
		switch {
		case p.Image != nil:
			if len(p.Image.Data) == 0 {
				return fail(fmt.Errorf("image %d has no data", i+1))
			}
			bitmap, err := m.projector.BitmapFromBytes(p.Image.Data)
			if err != nil {
				return fail(fmt.Errorf("image %d: %w", i+1, err))
			}
			bitmaps = append(bitmaps, bitmap)
			input = append(input, llamabind.InputPart{Bitmap: bitmap})
		case p.Audio != nil:
			if len(p.Audio.Samples) == 0 {
				return fail(fmt.Errorf("audio %d has no samples", i+1))
			}
			samples := p.Audio.Samples
			if rate := m.projector.AudioSampleRate(); rate > 0 && p.Audio.Rate != rate {
				samples = media.Resample(samples, p.Audio.Rate, rate)
				if len(samples) == 0 {
					return fail(fmt.Errorf("audio %d cannot be resampled from %d Hz to %d Hz", i+1, p.Audio.Rate, rate))
				}
			}
			bitmap, err := m.projector.BitmapFromAudio(samples)
			if err != nil {
				return fail(fmt.Errorf("audio %d: %w", i+1, err))
			}
			bitmaps = append(bitmaps, bitmap)
			input = append(input, llamabind.InputPart{Bitmap: bitmap})
		case p.Text != "":
			input = append(input, llamabind.InputPart{Text: p.Text, Special: p.Special})
		}
	}
	if len(input) == 0 {
		return fail(errors.New("empty prompt"))
	}
	if err := m.projector.TokenizeParts(chunks, input, false); err != nil {
		return fail(err)
	}
	// Chunks copy the preprocessed media, so the bitmaps can go now.
	for _, b := range bitmaps {
		b.Free()
	}
	return chunks, nil
}

// ownChunkStats sums positions and tokens and collects text token IDs for the
// sampler's repetition penalties. A chunk that cannot be read is an error:
// undercounting here would let an over-long prompt pass the window check.
func ownChunkStats(chunks *llamabind.Chunks) (positions, promptTokens int, text []int, err error) {
	for i := 0; i < chunks.Size(); i++ {
		c, err := chunks.Chunk(i)
		if err != nil {
			return 0, 0, nil, fmt.Errorf("%w: media chunk %d: %v", contracts.ErrBackend, i, err)
		}
		nt := c.NTokens()
		pos := int(c.NPos())
		if pos == 0 {
			pos = nt
		}
		promptTokens += nt
		positions += pos
		if c.Type() == llamabind.MtmdInputChunkTypeText {
			for _, t := range c.TextTokens() {
				text = append(text, int(t))
			}
		}
	}
	return positions, promptTokens, text, nil
}
