package llama

import (
	"fmt"
	"math"
	"runtime"
	"strings"
	"unsafe"
)

// AudioGenInfo describes the audio-generation pipeline a projector carries.
// Type is MtmdGenAudioTypeNone when the projector only encodes audio input.
type AudioGenInfo struct {
	Type       MtmdGenAudioType
	SampleRate int
	Channels   int
	Voices     int
	Variant    string
}

// AudioGenInput is one text-to-speech or music request. Prompt is the text to
// speak (or the song description/lyrics for the music pipelines). SpeakerRef is
// optional; a model with predefined voices uses Voice instead.
type AudioGenInput struct {
	Prompt         string
	Lang           string
	SpeakerRef     *Bitmap
	SpeakerRefText string
	// Nil sampling fields keep the pipeline defaults from
	// mtmd_helper_gen_audio_inp_default (model temperature, top-k 50, top-p
	// 1.0, random seed). TopK/TopP must be positive when set; Temp=0 is
	// greedy. Seed is fixed when set, including zero.
	TopK   *int32
	TopP   *float32
	Temp   *float32
	Seed   *uint32
	Stream bool
}

// AudioGen drives the libmtmd audio-generation helper. It keeps the context
// and projector alive; free it before them.
type AudioGen struct {
	lib      *Library
	mtmd     *MTMD
	ctx      *Context
	proj     *Projector
	speaker  *Bitmap
	h        mtmdHelperGenAudioHandle
	nEmbd    int
	codec0   int32
	codecMax int32
	codecEos int32
	codecOK  bool
	freed    bool
}

// AudioGenInfo reports the pipeline kind and output format of the projector.
func (p *Projector) AudioGenInfo() (AudioGenInfo, error) {
	if err := p.usable(); err != nil {
		return AudioGenInfo{}, err
	}
	info := p.mtmd.sym.mtmdGenAudioGetInfo(p.h)
	return AudioGenInfo{
		Type:       info.type_,
		SampleRate: int(info.sampleRate),
		Channels:   int(info.nChannels),
		Voices:     int(info.nVoices),
		Variant:    goCString(info.modelVariant),
	}, nil
}

// VoiceNames lists the predefined voices stored in the projector. It returns
// nil when the model has no predefined voices.
func (p *Projector) VoiceNames() ([]string, error) {
	if err := p.usable(); err != nil {
		return nil, err
	}
	var names []string
	for i := 0; ; i++ {
		name := p.mtmd.sym.mtmdGenAudioVoiceName(p.h, int32(i))
		if name == "" {
			return names, nil
		}
		names = append(names, name)
	}
}

// Voice returns a predefined voice as a speaker reference bitmap. The caller
// owns the bitmap.
func (p *Projector) Voice(name string) (*Bitmap, error) {
	if err := p.usable(); err != nil {
		return nil, err
	}
	if strings.IndexByte(name, 0) >= 0 {
		return nil, fmt.Errorf("%w: voice name contains NUL", ErrBadParam)
	}
	h := p.mtmd.sym.mtmdGenAudioGetVoice(p.h, name)
	if h == 0 {
		return nil, fmt.Errorf("%w: unknown voice %q", ErrBadParam, name)
	}
	return &Bitmap{mtmd: p.mtmd, h: h}, nil
}

// NewAudioGen initializes the audio-generation helper for a context and
// projector. The context must have embeddings enabled.
func (l *Library) NewAudioGen(ctx *Context, p *Projector) (*AudioGen, error) {
	if err := ctx.usable(); err != nil {
		return nil, err
	}
	if err := p.usable(); err != nil {
		return nil, err
	}
	if ctx.lib != l || p.mtmd.lib != l {
		return nil, fmt.Errorf("%w: context or projector belongs to another library", ErrBadParam)
	}
	if ctx.model != p.model {
		return nil, fmt.Errorf("%w: projector belongs to another model", ErrBadParam)
	}
	if !ctx.embeddings {
		return nil, fmt.Errorf("%w: audio generation needs llama_context_params.embeddings", ErrBadParam)
	}
	h := p.mtmd.sym.mtmdHelperGenAudioInit(ctx.h, p.h)
	if h == 0 {
		return nil, fmt.Errorf("%w: the context cannot run this model's audio generation", ErrBadParam)
	}
	nEmbd, err := ctx.model.NEmbd()
	if err != nil {
		p.mtmd.sym.mtmdHelperGenAudioFree(h)
		return nil, err
	}
	if nEmbd <= 0 {
		p.mtmd.sym.mtmdHelperGenAudioFree(h)
		return nil, fmt.Errorf("%w: model has no embedding width", ErrBadParam)
	}
	g := &AudioGen{lib: l, mtmd: p.mtmd, ctx: ctx, proj: p, h: h, nEmbd: nEmbd}
	info, err := p.AudioGenInfo()
	if err != nil {
		p.mtmd.sym.mtmdHelperGenAudioFree(h)
		return nil, err
	}
	if info.Type == MtmdGenAudioTypeQwen3tts {
		if err := g.resolveCodecRange(); err != nil {
			p.mtmd.sym.mtmdHelperGenAudioFree(h)
			return nil, err
		}
	}
	return g, nil
}

// resolveCodecRange finds the Qwen3-TTS codec token range. The pipeline
// computes code0 = sampled - <|codec_0|> and indexes the codec table without a
// bounds check; sampling a text token would abort in ggml. Caching the range
// lets StepGen reject such a token before the native call.
func (g *AudioGen) resolveCodecRange() error {
	lookup := func(name string) (int32, error) {
		ids, err := g.ctx.model.Tokenize(name, false, true)
		if err != nil || len(ids) != 1 {
			return 0, fmt.Errorf("%w: token %s not found", ErrBadParam, name)
		}
		return ids[0], nil
	}
	codec0, err := lookup("<|codec_0|>")
	if err != nil {
		return err
	}
	codecLast, err := lookup("<|codec_3071|>")
	if err != nil {
		return err
	}
	eos, err := lookup("<|codec_eos_token|>")
	if err != nil {
		return err
	}
	if codecLast-codec0 != 3071 {
		return fmt.Errorf("%w: codec tokens are not contiguous", ErrBadParam)
	}
	g.codec0, g.codecMax, g.codecEos, g.codecOK = codec0, codecLast, eos, true
	return nil
}

// MaxFrames returns the frame limit of the loaded pipeline. Zero means the
// pipeline stops by itself.
func (g *AudioGen) MaxFrames() int {
	if g.usable() != nil {
		return 0
	}
	return int(g.mtmd.sym.mtmdHelperGenAudioMaxFrames(g.h))
}

// SetInput starts a new request. It clears the context KV and resets any
// previous generation state, so the context must be dedicated to this AudioGen.
func (g *AudioGen) SetInput(in AudioGenInput) error {
	if err := g.usable(); err != nil {
		return err
	}
	if in.Prompt == "" {
		return fmt.Errorf("%w: empty prompt", ErrBadParam)
	}
	if strings.IndexByte(in.Prompt, 0) >= 0 || strings.IndexByte(in.Lang, 0) >= 0 || strings.IndexByte(in.SpeakerRefText, 0) >= 0 {
		return fmt.Errorf("%w: prompt, language and speaker transcript must not contain NUL", ErrBadParam)
	}
	if in.SpeakerRef != nil {
		if err := in.SpeakerRef.usable(); err != nil {
			return err
		}
		if in.SpeakerRef.mtmd != g.mtmd {
			return fmt.Errorf("%w: speaker bitmap belongs to another projector", ErrBadParam)
		}
	}
	mem, err := g.ctx.Memory()
	if err != nil {
		return err
	}
	// The helper has no reset hook for the llama sequence, so start from a
	// cold KV. The context is expected to be dedicated to this AudioGen.
	if err := mem.Clear(true); err != nil {
		return err
	}
	native := g.mtmd.sym.mtmdHelperGenAudioInpDefault()
	native.stream = in.Stream
	native.seqId = 0
	native.outMode = MtmdHelperGenAudioOutAuto
	native.outType = MtmdHelperGenAudioOuttypeWav
	if in.TopK != nil {
		if *in.TopK <= 0 {
			return fmt.Errorf("%w: TopK must be positive", ErrBadParam)
		}
		native.topK = *in.TopK
	}
	if in.TopP != nil {
		if math.IsNaN(float64(*in.TopP)) || math.IsInf(float64(*in.TopP), 0) || *in.TopP <= 0 || *in.TopP > 1 {
			return fmt.Errorf("%w: TopP must be a finite number in (0,1]", ErrBadParam)
		}
		native.topP = *in.TopP
	}
	if in.Temp != nil {
		if math.IsNaN(float64(*in.Temp)) || math.IsInf(float64(*in.Temp), 0) || *in.Temp < 0 {
			return fmt.Errorf("%w: temperature must be finite and non-negative", ErrBadParam)
		}
		native.temp = *in.Temp
	}
	if in.Seed != nil {
		native.seed = *in.Seed
	}
	prompt := append([]byte(in.Prompt), 0)
	native.prompt = &prompt[0]
	native.promptLen = uintptr(len(in.Prompt))
	var lang, refText []byte
	if in.Lang != "" {
		lang = append([]byte(in.Lang), 0)
		native.lang = &lang[0]
	}
	if in.SpeakerRefText != "" {
		refText = append([]byte(in.SpeakerRefText), 0)
		native.speakerRefText = &refText[0]
	}
	if in.SpeakerRef != nil {
		native.speakerRef = in.SpeakerRef.h
	}
	g.speaker = in.SpeakerRef
	ret := g.mtmd.sym.mtmdHelperGenAudioSetInput(g.h, &native)
	runtime.KeepAlive(prompt)
	runtime.KeepAlive(lang)
	runtime.KeepAlive(refText)
	runtime.KeepAlive(in.SpeakerRef)
	if ret != 0 {
		return fmt.Errorf("%w: audio input rejected (status %d)", ErrBadParam, ret)
	}
	return nil
}

// StepPrompt processes at most nBatch prompt tokens. It returns the number of
// prompt tokens remaining, or zero when the prompt is fully processed.
func (g *AudioGen) StepPrompt(nBatch int) (int, error) {
	if err := g.usable(); err != nil {
		return 0, err
	}
	if nBatch <= 0 {
		return 0, fmt.Errorf("%w: nBatch must be positive", ErrBadParam)
	}
	if maxBatch := g.ctx.NBatch(); maxBatch > 0 && nBatch > maxBatch {
		nBatch = maxBatch
	}
	ret := g.mtmd.sym.mtmdHelperGenAudioStepPrompt(g.h, int32(nBatch))
	if ret < 0 {
		return 0, fmt.Errorf("%w: prompt processing failed", ErrBadParam)
	}
	return int(ret), nil
}

// StepGen generates one audio frame from the token sampled at the backbone and
// the backbone hidden state. It returns the hidden state for the next step and
// whether the model signalled end-of-speech.
func (g *AudioGen) StepGen(sampled int32, hState []float32) (hNext []float32, stop bool, err error) {
	if err := g.usable(); err != nil {
		return nil, false, err
	}
	if len(hState) != g.nEmbd {
		return nil, false, fmt.Errorf("%w: hidden state has %d values, want %d", ErrBadParam, len(hState), g.nEmbd)
	}
	if g.codecOK && sampled != g.codecEos {
		if isEOG, err := g.ctx.model.IsEOG(sampled); err != nil {
			return nil, false, err
		} else if !isEOG && (sampled < g.codec0 || sampled > g.codecMax) {
			return nil, false, fmt.Errorf("%w: token %d is outside the codec range [%d,%d]", ErrBadParam, sampled, g.codec0, g.codecMax)
		}
	}
	var hp *float32
	ret := g.mtmd.sym.mtmdHelperGenAudioStepGen(g.h, sampled, &hState[0], &hp, &stop)
	runtime.KeepAlive(hState)
	if ret != 0 {
		return nil, false, fmt.Errorf("%w: audio generation step failed", ErrBadParam)
	}
	if hp == nil {
		return nil, stop, nil
	}
	out := make([]float32, g.nEmbd)
	copy(out, unsafe.Slice(hp, g.nEmbd))
	return out, stop, nil
}

// Flush forces buffered audio codes through the vocoder.
func (g *AudioGen) Flush() error {
	if err := g.usable(); err != nil {
		return err
	}
	if ret := g.mtmd.sym.mtmdHelperGenAudioFlush(g.h); ret != 0 {
		return fmt.Errorf("%w: audio flush failed", ErrBadParam)
	}
	return nil
}

// Output returns the generated audio as a 16-bit PCM WAV file, with the
// sample rate and the number of samples per channel.
func (g *AudioGen) Output() (wav []byte, sampleRate int, samples int64, err error) {
	if err := g.usable(); err != nil {
		return nil, 0, 0, err
	}
	var (
		rate  int32
		data  *byte
		n     uintptr
		nSamp int64
	)
	if ret := g.mtmd.sym.mtmdHelperGenAudioGetOutput(g.h, &rate, &data, &n, &nSamp); ret != 0 {
		return nil, 0, 0, fmt.Errorf("%w: reading generated audio failed", ErrBadParam)
	}
	if data != nil && n > 0 {
		wav = make([]byte, int(n))
		copy(wav, unsafe.Slice(data, int(n)))
	}
	return wav, int(rate), nSamp, nil
}

// usable rejects a freed helper or a helper whose context or projector was
// released first; both native handles are borrowed by the helper.
func (g *AudioGen) usable() error {
	if g == nil || g.freed {
		return ErrClosed
	}
	if err := g.ctx.usable(); err != nil {
		return err
	}
	return g.proj.usable()
}

// Free releases the audio-generation helper. It is idempotent.
func (g *AudioGen) Free() error {
	if g == nil {
		return ErrClosed
	}
	if g.freed {
		return nil
	}
	if g.mtmd == nil || g.h == 0 {
		return ErrClosed
	}
	g.mtmd.sym.mtmdHelperGenAudioFree(g.h)
	g.h = 0
	g.speaker = nil
	g.freed = true
	return nil
}

// EmbeddingsIth returns a copy of the output embeddings of batch row i (-1 is
// the last row). nEmbd is the model's embedding width.
func (c *Context) EmbeddingsIth(i int32, nEmbd int) ([]float32, error) {
	if err := c.usable(); err != nil {
		return nil, err
	}
	if nEmbd <= 0 {
		return nil, fmt.Errorf("%w: embedding width must be positive", ErrBadParam)
	}
	p := c.lib.sym.llamaGetEmbeddingsIth(c.h, i)
	if p == nil {
		return nil, fmt.Errorf("%w: no token embeddings available", ErrBadParam)
	}
	out := make([]float32, nEmbd)
	copy(out, unsafe.Slice(p, nEmbd))
	return out, nil
}

// NBatch returns the logical batch capacity of the context.
func (c *Context) NBatch() int {
	if c == nil || c.freed {
		return 0
	}
	return int(c.lib.sym.llamaNBatch(c.h))
}

// NewTempSampler creates a temperature sampler.
func (l *Library) NewTempSampler(temp float32) (*Sampler, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	h := l.sym.llamaSamplerInitTemp(temp)
	if h == 0 {
		return nil, fmt.Errorf("%w: temperature sampler init failed", ErrBadParam)
	}
	return &Sampler{lib: l, h: h}, nil
}

// NewTopKSampler creates a top-k sampler.
func (l *Library) NewTopKSampler(k int32) (*Sampler, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	h := l.sym.llamaSamplerInitTopK(k)
	if h == 0 {
		return nil, fmt.Errorf("%w: top-k sampler init failed", ErrBadParam)
	}
	return &Sampler{lib: l, h: h}, nil
}

// NewTopPSampler creates a top-p (nucleus) sampler.
func (l *Library) NewTopPSampler(p float32, minKeep uintptr) (*Sampler, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	h := l.sym.llamaSamplerInitTopP(p, minKeep)
	if h == 0 {
		return nil, fmt.Errorf("%w: top-p sampler init failed", ErrBadParam)
	}
	return &Sampler{lib: l, h: h}, nil
}

// NewDistSampler creates a distribution sampler with a fixed seed.
func (l *Library) NewDistSampler(seed uint32) (*Sampler, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	h := l.sym.llamaSamplerInitDist(seed)
	if h == 0 {
		return nil, fmt.Errorf("%w: distribution sampler init failed", ErrBadParam)
	}
	return &Sampler{lib: l, h: h}, nil
}

// String returns the pipeline name used by the upstream docs.
func (t MtmdGenAudioType) String() string {
	switch t {
	case MtmdGenAudioTypeNone:
		return "none"
	case MtmdGenAudioTypeQwen3tts:
		return "qwen3-tts"
	case MtmdGenAudioTypePockettts:
		return "pocket-tts"
	case MtmdGenAudioTypeSoprano:
		return "soprano"
	case MtmdGenAudioTypeLfm3a:
		return "lfm3-audio"
	case MtmdGenAudioTypeChatterbox:
		return "chatterbox"
	case MtmdGenAudioTypeDrama3:
		return "drama-3"
	case MtmdGenAudioTypeZonos3:
		return "zonos3"
	case MtmdGenAudioTypeYue2:
		return "yue2"
	case MtmdGenAudioTypeMinimaxMusic3:
		return "minimax-music3"
	case MtmdGenAudioTypeFishS2:
		return "fish-s2"
	case MtmdGenAudioTypeMoshi:
		return "moshi"
	case MtmdGenAudioTypeKokoro:
		return "kokoro"
	case MtmdGenAudioTypeTinyVoca:
		return "tiny-voca"
	case MtmdGenAudioTypeVoxcpm2:
		return "voxcpm2"
	case MtmdGenAudioTypeReverb:
		return "reverb"
	default:
		return fmt.Sprintf("unknown(%d)", int32(t))
	}
}

// NEmbd returns the width of the model's token embeddings. libmtmd builds its
// hidden-state buffers with this width, which can differ from NEmbdOut on a
// pooled model.
func (m *Model) NEmbd() (int, error) {
	if err := m.usable(); err != nil {
		return 0, err
	}
	return int(m.lib.sym.llamaModelNEmbd(m.h)), nil
}
