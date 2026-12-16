package llamacpp

import (
	"context"
	"errors"
	"fmt"
	"runtime"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/hybridgroup/yzma/pkg/mtmd"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/townsendmerino/goinfer/decoder"
)

// maxMediaBatch bounds one mtmd helper batch. The helper splits larger
// chunks itself; this only needs to fit the context's batch allocation.
const maxMediaBatch = 2048

// builtParts keeps the Go and FFI objects behind an ordered mtmd prompt
// alive until TokenizeFromParts has copied them into chunks.
type builtParts struct {
	parts   []*mtmd.InputPart
	inputs  []*mtmd.InputText
	bitmaps []mtmd.Bitmap
	// audio holds resampled sample buffers whose memory the bitmap copied at
	// init; keeping them referenced until tokenization is cheap insurance.
	audio [][]float32
}

func (b *builtParts) free() {
	b.freeBitmaps()
	b.parts, b.inputs = nil, nil
}

func (b *builtParts) freeBitmaps() {
	for _, bitmap := range b.bitmaps {
		mtmd.BitmapFree(bitmap)
	}
	b.bitmaps, b.audio = nil, nil
}

func (m *llamaModel) prepareParts(parts []generation.Part) (*builtParts, error) {
	b := new(builtParts)
	for i, p := range parts {
		if p.Image != nil {
			if len(p.Image.Data) == 0 {
				b.free()
				return nil, fmt.Errorf("image %d has no data", i+1)
			}
			w := mtmd.BitmapInitFromBuf(m.mtmd, &p.Image.Data[0], uint64(len(p.Image.Data)), false, mtmd.InitOptDefault())
			if w.Bitmap == 0 {
				b.free()
				return nil, errors.New("projector could not decode the image (supported: PNG, JPEG, GIF)")
			}
			b.bitmaps = append(b.bitmaps, w.Bitmap)
			b.parts = append(b.parts, mtmd.NewInputBitmapPart(w.Bitmap))
			runtime.KeepAlive(p.Image.Data)
			continue
		}
		if p.Audio != nil {
			if len(p.Audio.Samples) == 0 {
				b.free()
				return nil, fmt.Errorf("audio %d has no samples", i+1)
			}
			samples := p.Audio.Samples
			if rate := mtmd.GetAudioSampleRate(m.mtmd); rate > 0 && p.Audio.Rate != rate {
				samples = media.Resample(samples, p.Audio.Rate, rate)
				if len(samples) == 0 {
					b.free()
					return nil, fmt.Errorf("audio %d cannot be resampled from %d Hz to %d Hz", i+1, p.Audio.Rate, rate)
				}
			}
			if len(samples) == 0 {
				b.free()
				return nil, fmt.Errorf("audio %d has no samples", i+1)
			}
			bitmap := mtmd.BitmapInitFromAudio(uint64(len(samples)), &samples[0])
			if bitmap == 0 {
				b.free()
				return nil, errors.New("projector could not read the audio samples")
			}
			b.bitmaps = append(b.bitmaps, bitmap)
			b.audio = append(b.audio, samples)
			b.parts = append(b.parts, mtmd.NewInputBitmapPart(bitmap))
			runtime.KeepAlive(p.Audio.Samples)
			continue
		}
		if p.Text == "" {
			continue
		}
		in := mtmd.NewInputText(p.Text, false, p.Special)
		b.inputs = append(b.inputs, in)
		b.parts = append(b.parts, mtmd.NewInputTextPart(in))
	}
	if len(b.parts) == 0 {
		b.free()
		return nil, errors.New("empty prompt")
	}
	return b, nil
}

// tokenizeMedia prepares and tokenizes ordered parts under the projector
// lock. mtmd_tokenize_from_parts has no documented thread-safety guarantee,
// so it must not overlap another request's eval on the shared projector.
func (m *llamaModel) tokenizeMedia(parts []generation.Part, chunks mtmd.InputChunks) (positions, promptTokens int, text []int, err error) {
	m.mediaMu.Lock()
	defer m.mediaMu.Unlock()
	built, err := m.prepareParts(parts)
	if err != nil {
		return 0, 0, nil, err
	}
	defer built.free()
	if code := mtmd.TokenizeFromParts(m.mtmd, chunks, built.parts, false); code != 0 {
		return 0, 0, nil, fmt.Errorf("mtmd tokenize: %d", code)
	}
	// Chunks own the preprocessed media data.
	built.freeBitmaps()
	positions, promptTokens, text = chunkStats(chunks)
	return positions, promptTokens, text, nil
}

// evalMediaChunks evaluates chunks under the same projector lock.
func (m *llamaModel) evalMediaChunks(kv *llamaKV, chunks mtmd.InputChunks, batch int) (llama.Pos, error) {
	m.mediaMu.Lock()
	defer m.mediaMu.Unlock()
	var nPast llama.Pos
	if code := mtmd.HelperEvalChunks(m.mtmd, kv.state, chunks, 0, 0, int32(batch), true, &nPast); code != 0 {
		return 0, fmt.Errorf("%w: mtmd eval chunks %d", contracts.ErrBackend, code)
	}
	return nPast, nil
}

// chunkStats sums positions and tokens and collects text token IDs for the
// sampler's repetition penalties.
func chunkStats(chunks mtmd.InputChunks) (positions, promptTokens int, text []int) {
	n := mtmd.InputChunksSize(chunks)
	for i := range n {
		c := mtmd.InputChunksGet(chunks, i)
		nt := int(mtmd.InputChunkGetNTokens(c))
		pos := int(mtmd.InputChunkGetNPos(c))
		if pos == 0 {
			pos = nt
		}
		promptTokens += nt
		positions += pos
		if mtmd.InputChunkGetType(c) == mtmd.InputChunkTypeText {
			for _, t := range mtmd.InputChunkGetTokensText(c) {
				text = append(text, int(t))
			}
		}
	}
	return positions, promptTokens, text
}

// decodeMedia evaluates an ordered text/image/audio prompt through mtmd and
// then samples like decodeLlama. Media prompts always recompute prefill: image
// and audio chunks are embeddings, not tokens, so token-based KV matching
// cannot validate them. The state keeps no tokens, which also stops the session
// pool from offering this KV to a later request.
func (m *llamaModel) decodeMedia(ctx context.Context, parts []generation.Part, limit int, fit bool, stateCache cache.State, sampling generation.Sampling, yield func(decoder.SampleInfo) error) (promptTokens, cached, effective int, err error) {
	// Tools cannot be combined with media (Chat rejects the pair), so
	// sampling.Grammar is always empty here; the goinfer masker can still come
	// from response_format.
	lora, err := m.loraHandle(sampling.Adapter)
	if err != nil {
		return 0, 0, 0, err
	}
	params := sampling.SamplingParams
	if err := ctx.Err(); err != nil {
		return 0, 0, 0, err
	}
	if m.mtmd == 0 {
		return 0, 0, 0, errors.New("model has no multimodal projector")
	}
	chunks := mtmd.InputChunksInit()
	defer mtmd.InputChunksFree(chunks)
	positions, promptTokens, textTokens, err := m.tokenizeMedia(parts, chunks)
	if err != nil {
		return 0, 0, 0, err
	}
	if positions == 0 {
		return 0, 0, 0, errors.New("empty prompt")
	}
	if positions >= m.Window {
		return 0, 0, 0, &contracts.ContextOverflowError{PromptTokens: positions, Context: m.Window, MaxTokens: max(limit, 1), Media: true}
	}
	if limit < 1 {
		return 0, 0, 0, errors.New("max_tokens must be positive")
	}
	if positions+limit > m.Window {
		if !fit {
			return 0, 0, 0, &contracts.ContextOverflowError{PromptTokens: positions, Context: m.Window, MaxTokens: limit, Media: true}
		}
		limit = m.Window - positions
		if limit < 1 {
			return 0, 0, 0, fmt.Errorf("conversation fills the %d-token context", m.Window)
		}
	}

	kv, persistent := stateCache.(*llamaKV)
	if !persistent {
		kv = &llamaKV{}
		defer kv.Dispose()
	}
	// A media request needs a batch sized for the media chunks. Recreate the
	// context so a session created by a text request cannot constrain it.
	kv.resetContext()
	batch := min(max(1, positions), maxMediaBatch)
	if err := m.initContext(kv, 1, batch); err != nil {
		return 0, 0, 0, err
	}
	if lora != 0 {
		if code := llama.SetAdaptersLora(kv.state, []llama.AdapterLora{lora}, []float32{sampling.Adapter.Scale}); code != 0 {
			return 0, 0, 0, fmt.Errorf("%w: set LoRA adapter %q (code %d)", contracts.ErrBackend, sampling.Adapter.Name, code)
		}
	}
	trace := observe.From(ctx)
	trace.Begin(positions)
	trace.StartPrefill(positions)
	nPast, err := m.evalMediaChunks(kv, chunks, batch)
	if err != nil {
		return 0, 0, 0, err
	}
	trace.FirstLogits()
	logits, err := llama.GetLogitsIth(kv.state, -1, m.VocabSize)
	if err != nil || len(logits) == 0 {
		return 0, 0, 0, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
	}
	sampler := decoder.NewSampler(params)
	sampler.Observe(textTokens...)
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
		if contains(params.StopIDs, token) || llama.VocabIsEOG(m.vocab, llama.Token(token)) {
			break
		}
		if err := yield(info); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				break
			}
			return 0, 0, 0, err
		}
		generated = append(generated, token)
		batch := llama.BatchGetOne([]llama.Token{llama.Token(token)})
		batch.Pos = &nPast
		if code, err := llama.Decode(kv.state, batch); err != nil || code != 0 {
			return 0, 0, 0, fmt.Errorf("%w: decode %d (%v)", contracts.ErrBackend, code, err)
		}
		nPast++
		if logits, err = llama.GetLogitsIth(kv.state, -1, m.VocabSize); err != nil || len(logits) == 0 {
			return 0, 0, 0, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
		}
		trace.Step()
	}
	return promptTokens, 0, limit, nil
}

func contains(ids []int, id int) bool {
	for _, v := range ids {
		if v == id {
			return true
		}
	}
	return false
}
