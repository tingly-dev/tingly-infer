package llama

import (
	"fmt"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"
)

// MTMD is the libmtmd companion library that turns images and audio into
// token chunks for a llama.cpp model. It is loaded separately from libllama:
// the mtmd_* symbols live in libmtmd.so/.dylib next to the llama library that
// New opened. Like libllama, the handle stays mapped for the process
// lifetime.
type MTMD struct {
	lib    *Library
	handle uintptr
	sym    mtmdSymbols
}

func mtmdLibraryFileName() string {
	switch runtime.GOOS {
	case "darwin":
		return "libmtmd.dylib"
	default:
		return "libmtmd.so"
	}
}

// MTMD opens the libmtmd library that sits next to the loaded libllama and
// caches it on the Library. The full mtmd surface is resolved before the
// handle is returned, so a build missing an mtmd export fails here rather than
// during a request; only symbol presence is checked, not an mtmd ABI version
// (the library has no version query).
func (l *Library) MTMD() (*MTMD, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	l.mtmdMu.Lock()
	defer l.mtmdMu.Unlock()
	if l.mtmd != nil {
		return l.mtmd, nil
	}
	path := filepath.Join(filepath.Dir(l.path), mtmdLibraryFileName())
	h, err := openLibrary(path)
	if err != nil {
		return nil, fmt.Errorf("%w: %s: %v", ErrLoad, path, err)
	}
	m := &MTMD{lib: l, handle: h}
	if missing := m.sym.bind(h); len(missing) > 0 {
		return nil, &MissingSymbolsError{Path: path, Symbols: missing}
	}
	l.mtmd = m
	return m, nil
}

// ProjectorParams controls how a multimodal projector is initialized. Obtain
// it from MTMD.DefaultProjectorParams so unexposed library defaults are kept.
type ProjectorParams struct {
	UseGPU        bool
	NThreads      int32
	FlashAttnType FlashAttnType

	raw         mtmdContextParams
	initialized bool
}

// DefaultProjectorParams returns mtmd's defaults with the exposed fields
// populated.
func (m *MTMD) DefaultProjectorParams() ProjectorParams {
	if m == nil {
		return ProjectorParams{}
	}
	raw := m.sym.mtmdContextParamsDefault()
	return ProjectorParams{
		UseGPU:        raw.useGpu,
		NThreads:      raw.nThreads,
		FlashAttnType: raw.flashAttnType,
		raw:           raw,
		initialized:   true,
	}
}

func (p ProjectorParams) native(m *MTMD) mtmdContextParams {
	raw := p.raw
	if !p.initialized {
		if m == nil {
			return raw
		}
		raw = m.sym.mtmdContextParamsDefault()
	}
	apply := func(cond bool) bool { return p.initialized || cond }
	if apply(p.UseGPU) {
		raw.useGpu = p.UseGPU
	}
	if apply(p.NThreads != 0) {
		raw.nThreads = p.NThreads
	}
	if apply(p.FlashAttnType != 0) {
		raw.flashAttnType = p.FlashAttnType
	}
	return raw
}

// Projector is one initialized multimodal projector bound to a text model.
type Projector struct {
	mtmd  *MTMD
	h     mtmdContextHandle
	model *Model
	// mu serializes eval: mtmd_helper_eval_chunks is documented as not
	// thread-safe for one projector.
	mu    sync.Mutex
	freed bool
}

// LoadProjector initializes a projector GGUF against model. The projector
// keeps the model alive; Free it before the model when possible.
func (m *MTMD) LoadProjector(model *Model, path string, params ProjectorParams) (*Projector, error) {
	if m == nil || m.handle == 0 {
		return nil, ErrNotLoaded
	}
	if err := model.usable(); err != nil {
		return nil, err
	}
	if model.lib != m.lib {
		return nil, fmt.Errorf("%w: model belongs to another library", ErrBadParam)
	}
	h := m.sym.mtmdInitFromFile(path, model.h, params.native(m))
	if h == 0 {
		return nil, fmt.Errorf("%w: %s", ErrModelLoad, path)
	}
	model.refs++
	return &Projector{mtmd: m, h: h, model: model}, nil
}

func (p *Projector) usable() error {
	if p == nil || p.h == 0 || p.freed {
		return ErrClosed
	}
	return nil
}

// Free releases the projector and drops its reference on the model. Free is
// idempotent.
func (p *Projector) Free() error {
	if p == nil {
		return ErrClosed
	}
	if p.freed {
		return nil
	}
	if p.h == 0 {
		return ErrClosed
	}
	p.mtmd.sym.mtmdFree(p.h)
	p.h = 0
	p.freed = true
	p.model.release()
	return nil
}

// Marker returns the media marker this projector expects in a prompt.
func (p *Projector) Marker() string {
	if p.usable() != nil {
		return ""
	}
	if marker := p.mtmd.sym.mtmdGetMarker(p.h); marker != "" {
		return marker
	}
	return p.mtmd.sym.mtmdDefaultMarker()
}

// SupportsVision reports whether the projector can encode images.
func (p *Projector) SupportsVision() bool {
	return p.usable() == nil && p.mtmd.sym.mtmdSupportVision(p.h)
}

// SupportsAudio reports whether the projector can encode audio.
func (p *Projector) SupportsAudio() bool {
	return p.usable() == nil && p.mtmd.sym.mtmdSupportAudio(p.h)
}

// AudioSampleRate returns the sample rate the projector expects. A negative
// value means the projector does not accept audio.
func (p *Projector) AudioSampleRate() int {
	if p.usable() != nil {
		return -1
	}
	return int(p.mtmd.sym.mtmdGetAudioSampleRate(p.h))
}

// Bitmap is one decoded image or audio buffer, owned by the caller until Free.
type Bitmap struct {
	mtmd  *MTMD
	h     mtmdBitmapHandle
	freed bool
}

// Free releases the bitmap. It is idempotent.
func (b *Bitmap) Free() error {
	if b == nil {
		return ErrClosed
	}
	if b.freed {
		return nil
	}
	if b.h == 0 {
		return ErrClosed
	}
	b.mtmd.sym.mtmdBitmapFree(b.h)
	b.h = 0
	b.freed = true
	return nil
}

// BitmapFromFile decodes an image file (PNG, JPEG, GIF, BMP, WebP) through
// mtmd's media helper. Video input is not supported through this method.
func (p *Projector) BitmapFromFile(path string) (*Bitmap, error) {
	if err := p.usable(); err != nil {
		return nil, err
	}
	opt := p.mtmd.sym.mtmdHelperInitOptDefault()
	w := p.mtmd.sym.mtmdHelperBitmapInitFromFile(p.h, path, false, opt)
	if w.videoCtx != 0 {
		// The helper opened a video stream; this surface accepts still media
		// only, so release the stream and any first-frame bitmap instead of
		// leaking them.
		p.mtmd.sym.mtmdHelperVideoFree(w.videoCtx)
		if w.bitmap != 0 {
			p.mtmd.sym.mtmdBitmapFree(w.bitmap)
		}
		return nil, fmt.Errorf("%w: video input is not supported", ErrBadParam)
	}
	if w.bitmap == 0 {
		return nil, fmt.Errorf("%w: projector could not decode %s", ErrBadParam, filepath.Base(path))
	}
	return &Bitmap{mtmd: p.mtmd, h: w.bitmap}, nil
}

// BitmapFromAudio wraps mono PCM samples (float32) as an audio bitmap. The
// projector copies the samples during the call.
func (p *Projector) BitmapFromAudio(samples []float32) (*Bitmap, error) {
	if err := p.usable(); err != nil {
		return nil, err
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("%w: empty audio", ErrBadParam)
	}
	h := p.mtmd.sym.mtmdBitmapInitFromAudio(uintptr(len(samples)), &samples[0])
	runtime.KeepAlive(samples)
	if h == 0 {
		return nil, fmt.Errorf("%w: projector could not read the audio samples", ErrBadParam)
	}
	return &Bitmap{mtmd: p.mtmd, h: h}, nil
}

// BitmapFromBytes decodes an image (or an audio file) held in memory through
// mtmd's media helper. It accepts the formats the helper supports, for example
// PNG, JPEG, GIF, BMP and WebP images; video input is not supported.
func (p *Projector) BitmapFromBytes(data []byte) (*Bitmap, error) {
	if err := p.usable(); err != nil {
		return nil, err
	}
	if len(data) == 0 {
		return nil, fmt.Errorf("%w: no media data", ErrBadParam)
	}
	opt := p.mtmd.sym.mtmdHelperInitOptDefault()
	w := p.mtmd.sym.mtmdHelperBitmapInitFromBuf(p.h, &data[0], uintptr(len(data)), false, opt)
	runtime.KeepAlive(data)
	if w.videoCtx != 0 {
		p.mtmd.sym.mtmdHelperVideoFree(w.videoCtx)
		if w.bitmap != 0 {
			p.mtmd.sym.mtmdBitmapFree(w.bitmap)
		}
		return nil, fmt.Errorf("%w: video input is not supported", ErrBadParam)
	}
	if w.bitmap == 0 {
		return nil, fmt.Errorf("%w: projector could not decode the media", ErrBadParam)
	}
	return &Bitmap{mtmd: p.mtmd, h: w.bitmap}, nil
}

// Chunks is the ordered list of text/media chunks produced by Tokenize. It
// owns its chunks; Free it after evaluation.
type Chunks struct {
	mtmd  *MTMD
	h     mtmdInputChunksHandle
	freed bool
}

// NewChunks allocates an empty chunk list.
func (p *Projector) NewChunks() (*Chunks, error) {
	if err := p.usable(); err != nil {
		return nil, err
	}
	h := p.mtmd.sym.mtmdInputChunksInit()
	if h == 0 {
		return nil, fmt.Errorf("%w: mtmd_input_chunks_init failed", ErrBadParam)
	}
	return &Chunks{mtmd: p.mtmd, h: h}, nil
}

// Free releases the chunk list. It is idempotent and invalidates every Chunk
// obtained from it.
func (c *Chunks) Free() error {
	if c == nil {
		return ErrClosed
	}
	if c.freed {
		return nil
	}
	if c.h == 0 {
		return ErrClosed
	}
	c.mtmd.sym.mtmdInputChunksFree(c.h)
	c.h = 0
	c.freed = true
	return nil
}

func (c *Chunks) usable() error {
	if c == nil || c.h == 0 || c.freed {
		return ErrClosed
	}
	return nil
}

// Tokenize splits text and media into chunks. The prompt must contain one
// media marker (Projector.Marker) per bitmap, in order. Special tokens in the
// text are parsed: media prompts carry the model's chat markers, and a literal
// "<|im_start|>" must become one token rather than ordinary text.
func (p *Projector) Tokenize(chunks *Chunks, text string, bitmaps []*Bitmap) error {
	if err := p.usable(); err != nil {
		return err
	}
	if err := chunks.usable(); err != nil {
		return err
	}
	if chunks.mtmd != p.mtmd {
		return fmt.Errorf("%w: chunks belong to another projector", ErrBadParam)
	}
	handles := make([]mtmdBitmapHandle, len(bitmaps))
	for i, b := range bitmaps {
		if b == nil || b.freed || b.h == 0 {
			return fmt.Errorf("%w: bitmap %d is closed", ErrBadParam, i)
		}
		if b.mtmd != p.mtmd {
			return fmt.Errorf("%w: bitmap %d belongs to another library", ErrBadParam, i)
		}
		handles[i] = b.h
	}
	buf := append([]byte(text), 0)
	in := mtmdInputText{text: &buf[0], textLen: uintptr(len(text)), parseSpecial: true}
	var bp *mtmdBitmapHandle
	if len(handles) > 0 {
		bp = &handles[0]
	}
	if code := p.mtmd.sym.mtmdTokenize(p.h, chunks.h, &in, bp, uintptr(len(handles))); code != 0 {
		return fmt.Errorf("%w: mtmd_tokenize returned %d", ErrBadParam, code)
	}
	runtime.KeepAlive(buf)
	runtime.KeepAlive(handles)
	return nil
}

// InputPart is one element of an ordered text/media prompt for TokenizeParts.
// Exactly one of Text or Bitmap must be set. Special marks trusted template
// text, whose control tokens are parsed instead of tokenized as ordinary text.
type InputPart struct {
	Text    string
	Special bool
	Bitmap  *Bitmap
}

// TokenizeParts splits ordered text and media parts into chunks without media
// markers, so text between two images stays distinct and each text part keeps
// its own special-token policy. It mirrors mtmd_tokenize_from_parts; per-part
// add_special is ignored and addSpecial applies to every text part. A part
// with both or neither field set is rejected.
func (p *Projector) TokenizeParts(chunks *Chunks, parts []InputPart, addSpecial bool) error {
	if err := p.usable(); err != nil {
		return err
	}
	if err := chunks.usable(); err != nil {
		return err
	}
	if chunks.mtmd != p.mtmd {
		return fmt.Errorf("%w: chunks belong to another projector", ErrBadParam)
	}
	b, err := buildPartBuffers(parts, addSpecial, p.mtmd)
	if err != nil {
		return err
	}
	code := p.mtmd.sym.mtmdTokenizeFromParts(p.h, chunks.h, &b.refs[0], uintptr(len(b.refs)), addSpecial)
	runtime.KeepAlive(b)
	if code != 0 {
		return fmt.Errorf("%w: mtmd_tokenize_from_parts returned %d", ErrBadParam, code)
	}
	return nil
}

// partBuffers owns the Go-side text buffers and the native part descriptors
// for one mtmd_tokenize_from_parts call. The text pointers address elements of
// texts and the byte slices in bufs, so the value must stay alive until the
// native call returns.
type partBuffers struct {
	raw   []mtmdInputPart
	texts []mtmdInputText
	bufs  [][]byte
	refs  []*mtmdInputPart
}

// buildPartBuffers assembles the ordered text/media descriptors. It is split
// out of TokenizeParts so the ordering and pointer lifetimes can be tested
// without a native library.
func buildPartBuffers(parts []InputPart, addSpecial bool, mtmd *MTMD) (*partBuffers, error) {
	if len(parts) == 0 {
		return nil, fmt.Errorf("%w: empty prompt", ErrBadParam)
	}
	b := &partBuffers{
		raw:   make([]mtmdInputPart, len(parts)),
		texts: make([]mtmdInputText, 0, len(parts)),
		bufs:  make([][]byte, 0, len(parts)),
		refs:  make([]*mtmdInputPart, len(parts)),
	}
	for i, part := range parts {
		switch {
		case part.Bitmap != nil && part.Text != "":
			return nil, fmt.Errorf("%w: part %d has both text and media", ErrBadParam, i)
		case part.Bitmap != nil:
			bitmap := part.Bitmap
			if bitmap.freed || bitmap.h == 0 {
				return nil, fmt.Errorf("%w: bitmap %d is closed", ErrBadParam, i)
			}
			if bitmap.mtmd != mtmd {
				return nil, fmt.Errorf("%w: bitmap %d belongs to another library", ErrBadParam, i)
			}
			b.raw[i].bitmap = bitmap.h
		case part.Text != "":
			buf := append([]byte(part.Text), 0)
			b.bufs = append(b.bufs, buf)
			b.texts = append(b.texts, mtmdInputText{text: &buf[0], textLen: uintptr(len(part.Text)), addSpecial: addSpecial, parseSpecial: part.Special})
		default:
			return nil, fmt.Errorf("%w: part %d has neither text nor media", ErrBadParam, i)
		}
	}
	// Publish text pointers against the final texts backing array and pair each
	// raw entry with its own address for the C array of pointers.
	t := 0
	for i, part := range parts {
		b.refs[i] = &b.raw[i]
		if part.Text != "" && part.Bitmap == nil {
			b.raw[i].text = &b.texts[t]
			t++
		}
	}
	return b, nil
}

// Size returns the number of chunks.
func (c *Chunks) Size() int {
	if c.usable() != nil {
		return 0
	}
	return int(c.mtmd.sym.mtmdInputChunksSize(c.h))
}

// TokenCount returns the total number of tokens, including media tokens.
func (c *Chunks) TokenCount() int {
	if c.usable() != nil {
		return 0
	}
	return int(c.mtmd.sym.mtmdHelperGetNTokens(c.h))
}

// PositionCount returns the total number of decoder positions. It differs
// from TokenCount for M-RoPE models.
func (c *Chunks) PositionCount() int32 {
	if c.usable() != nil {
		return 0
	}
	return c.mtmd.sym.mtmdHelperGetNPos(c.h)
}

// Chunk is one entry of a Chunks list. It is owned by the list and must not be
// used after Chunks.Free.
type Chunk struct {
	chunks *Chunks
	h      mtmdInputChunkHandle
}

// Chunk returns the chunk at index i.
func (c *Chunks) Chunk(i int) (*Chunk, error) {
	if err := c.usable(); err != nil {
		return nil, err
	}
	if i < 0 || i >= c.Size() {
		return nil, fmt.Errorf("%w: chunk index %d outside [0,%d)", ErrBadParam, i, c.Size())
	}
	h := c.mtmd.sym.mtmdInputChunksGet(c.h, uintptr(i))
	if h == 0 {
		return nil, fmt.Errorf("%w: chunk %d is empty", ErrBadParam, i)
	}
	return &Chunk{chunks: c, h: h}, nil
}

func (c *Chunk) usable() error {
	if c == nil || c.h == 0 {
		return ErrClosed
	}
	return c.chunks.usable()
}

// Type reports whether the chunk is text, image or audio.
func (c *Chunk) Type() MtmdInputChunkType {
	if c.usable() != nil {
		return MtmdInputChunkTypeCount
	}
	return c.chunks.mtmd.sym.mtmdInputChunkGetType(c.h)
}

// NTokens returns the number of tokens in the chunk.
func (c *Chunk) NTokens() int {
	if c.usable() != nil {
		return 0
	}
	return int(c.chunks.mtmd.sym.mtmdInputChunkGetNTokens(c.h))
}

// NPos returns the number of decoder positions in the chunk.
func (c *Chunk) NPos() int32 {
	if c.usable() != nil {
		return 0
	}
	return c.chunks.mtmd.sym.mtmdInputChunkGetNPos(c.h)
}

// TextTokens returns a copy of the token ids of a text chunk. A media chunk
// returns no ids.
func (c *Chunk) TextTokens() []int32 {
	if c.usable() != nil || c.Type() != MtmdInputChunkTypeText {
		return nil
	}
	var n uintptr
	p := c.chunks.mtmd.sym.mtmdInputChunkGetTokensText(c.h, &n)
	if p == nil || n == 0 {
		return nil
	}
	out := make([]int32, n)
	copy(out, unsafe.Slice(p, n))
	return out
}

// EvalChunks runs the chunks through the decoder: text chunks decode as
// tokens, media chunks encode and decode as embeddings. It returns the new
// position after the last chunk.
func (p *Projector) EvalChunks(ctx *Context, chunks *Chunks, nPast, seq, nBatch int32, logitsLast bool) (int32, error) {
	if err := p.usable(); err != nil {
		return 0, err
	}
	if err := ctx.usable(); err != nil {
		return 0, err
	}
	if err := chunks.usable(); err != nil {
		return 0, err
	}
	if chunks.mtmd != p.mtmd {
		return 0, fmt.Errorf("%w: chunks belong to another projector", ErrBadParam)
	}
	if ctx.model != p.model {
		return 0, fmt.Errorf("%w: chunks were built for another model", ErrBadParam)
	}
	if nBatch <= 0 {
		return 0, fmt.Errorf("%w: nBatch must be positive", ErrBadParam)
	}
	if ctx.lib != p.mtmd.lib {
		return 0, fmt.Errorf("%w: context belongs to another library", ErrBadParam)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	next := nPast
	code := p.mtmd.sym.mtmdHelperEvalChunks(p.h, ctx.h, chunks.h, nPast, seq, nBatch, logitsLast, &next)
	if code != 0 {
		return 0, fmt.Errorf("%w: mtmd_helper_eval_chunks returned %d", ErrBadParam, code)
	}
	return next, nil
}

func (b *Bitmap) usable() error {
	if b == nil || b.h == 0 || b.freed {
		return ErrClosed
	}
	return nil
}
