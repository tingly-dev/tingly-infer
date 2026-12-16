package llamacpp

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/hybridgroup/yzma/pkg/mtmd"
	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/parity"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// ParityEngine exposes the yzma-backed llama.cpp path through the parity
// contract. It deliberately reuses the production loader, prompt renderer and
// decode loop so the harness compares real backend behaviour, not a parallel
// implementation.
type ParityEngine struct{}

func (ParityEngine) Name() string { return "yzma" }

func (ParityEngine) Open(o parity.Options) (parity.Model, error) {
	if o.Library == "" {
		return nil, fmt.Errorf("%w: no llama.cpp library directory (set -lib or YZMA_LIB)", parity.ErrUnsupported)
	}
	if o.Context <= 0 {
		return nil, errors.New("parity context must be positive")
	}
	var spec model.Spec
	var hasSpec bool
	if !o.Embeddings {
		s, err := model.Resolve(o.Path, false)
		switch {
		case err == nil:
			if err := model.AttachTokens(o.Path, &s); err != nil {
				return nil, err
			}
			if err := s.CheckBackend("llama"); err != nil {
				return nil, err
			}
			spec, hasSpec = s, true
		case o.Projector == "":
			return nil, err
		}
	}
	if err := initLlama(o.Library); err != nil {
		return nil, err
	}
	path := o.Path
	llm, _, weights, _, err := loadLlamaWeights(path, backend.Config{Library: o.Library, Context: o.Context})
	if err != nil {
		return nil, err
	}
	pm := &parityModel{
		opts:    o,
		model:   llm,
		vocab:   llama.ModelGetVocab(llm),
		window:  o.Context,
		weights: weights,
		threads: o.Threads,
	}
	pm.vocabSize = int(llama.VocabNTokens(pm.vocab))
	cleanup := func() {
		pm.Close()
	}
	if hasSpec {
		var encode func([]tokenizer.Segment, bool) ([]int, error)
		chatModel := &llamaModel{}
		if spec.NativeTokenizer {
			encode = chatModel.encodeNative
		}
		chat := generation.Prepare(spec, o.Context, encode)
		if spec.Program != nil && spec.Program.Renderer == "llama" {
			name := spec.Program.Builtin
			if !slices.Contains(llama.ChatBuiltinTemplates(), name) {
				cleanup()
				return nil, fmt.Errorf("unknown llama.cpp chat template %q", name)
			}
			chat.NativeRender = func(input []tpl.Message) (string, error) { return renderNative(name, input) }
		}
		chatModel.Model, chatModel.model, chatModel.vocab = chat, llm, pm.vocab
		chatModel.VocabSize = pm.vocabSize
		chatModel.Decode = chatModel.decodeLlama
		// Match the production loader so the tools case compares the real
		// native-grammar path, not a prompt-parser variant of it.
		chat.NativeGrammar = true
		pm.chat = chat
	}
	if o.Embeddings {
		pm.embedding = true
		pm.embedDim = int(llama.ModelNEmbdOut(llm))
		if pm.embedDim <= 0 {
			cleanup()
			return nil, errors.New("embedding model reports no output width")
		}
	}
	if o.Projector != "" {
		if err := initMtmd(o.Library); err != nil {
			cleanup()
			return nil, err
		}
		ctx, err := mtmd.InitFromFile(o.Projector, llm, mtmd.ContextParamsDefault())
		if err != nil {
			cleanup()
			return nil, fmt.Errorf("multimodal projector: %w", err)
		}
		pm.mtmd = ctx
	}
	if len(o.Adapters) > 0 {
		for _, a := range o.Adapters {
			h, err := llama.AdapterLoraInit(llm, a.Path)
			if err != nil {
				cleanup()
				return nil, fmt.Errorf("adapter %s: %w", filepath.Base(a.Path), err)
			}
			pm.adapters = append(pm.adapters, parityAdapter{handle: h, scale: a.Scale})
		}
	}
	return pm, nil
}

type parityAdapter struct {
	handle llama.AdapterLora
	scale  float32
}

type parityModel struct {
	opts      parity.Options
	model     llama.Model
	vocab     llama.Vocab
	vocabSize int
	window    int
	threads   int
	weights   *memory.Reservation
	chat      *generation.Model
	mtmd      mtmd.Context
	embedding bool
	embedDim  int
	adapters  []parityAdapter
}

func (m *parityModel) Info() parity.ModelInfo {
	return parity.ModelInfo{
		Backend: "llama", VocabSize: m.vocabSize, Context: m.window,
		Embeddings: m.embedding, Media: m.mtmd != 0, Adapters: len(m.adapters) > 0,
	}
}

func (m *parityModel) Chat(ctx context.Context, messages []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
	if m.chat == nil {
		return contracts.Result{}, fmt.Errorf("%w: model has no chat surface", parity.ErrUnsupported)
	}
	return m.chat.Chat(ctx, messages, opt, emit)
}

func (m *parityModel) Tokenize(text string, addBOS, special bool) ([]int, error) {
	tokens := llama.Tokenize(m.vocab, text, addBOS, special)
	out := make([]int, len(tokens))
	for i, t := range tokens {
		out[i] = int(t)
	}
	return out, nil
}

func (m *parityModel) Detokenize(tokens []int) (string, error) {
	var b strings.Builder
	buf := make([]byte, 64)
	for _, id := range tokens {
		n := llama.TokenToPiece(m.vocab, llama.Token(id), buf, 0, false)
		if n < 0 {
			// A negative result is the negated size the piece needs.
			if -n > 1<<20 {
				return "", fmt.Errorf("token %d needs %d bytes", id, -n)
			}
			buf = make([]byte, -n)
			n = llama.TokenToPiece(m.vocab, llama.Token(id), buf, 0, false)
		}
		if n > 0 && int(n) <= len(buf) {
			b.Write(buf[:n])
		}
	}
	return b.String(), nil
}

func (m *parityModel) IsEOG(token int) bool {
	return llama.VocabIsEOG(m.vocab, llama.Token(token))
}

func (m *parityModel) NewSession() (parity.Session, error) {
	p := llama.ContextDefaultParams()
	p.NCtx = uint32(m.window)
	p.NBatch = uint32(min(m.window, 256))
	p.NUbatch = p.NBatch
	p.NSeqMax = 1
	threads := m.threads
	if threads <= 0 {
		threads = min(runtime.GOMAXPROCS(0), 8)
	}
	p.NThreads = int32(threads)
	p.NThreadsBatch = p.NThreads
	p.Offload_kqv = 0
	p.OpOffload = 0
	switch m.opts.KVType {
	case "", "f16":
	case "q8_0":
		p.TypeK = llama.GGMLTypeQ8_0
		p.TypeV = llama.GGMLTypeQ8_0
	default:
		return nil, fmt.Errorf("%w: kv type %q", parity.ErrUnsupported, m.opts.KVType)
	}
	state, err := llama.InitFromModel(m.model, p)
	if err != nil {
		return nil, fmt.Errorf("%w: init context: %v", contracts.ErrBackend, err)
	}
	if len(m.adapters) > 0 {
		handles := make([]llama.AdapterLora, len(m.adapters))
		scales := make([]float32, len(m.adapters))
		for i, a := range m.adapters {
			handles[i], scales[i] = a.handle, a.scale
		}
		if code := llama.SetAdaptersLora(state, handles, scales); code != 0 {
			llama.Free(state)
			return nil, fmt.Errorf("apply adapters: code %d", code)
		}
	}
	return &paritySession{
		model: m, state: state, batch: int(p.NBatch), logits: make([]float32, 0, m.vocabSize),
	}, nil
}

func (m *parityModel) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	if !m.embedding {
		return nil, fmt.Errorf("%w: model is not loaded for embeddings", parity.ErrUnsupported)
	}
	out := make([][]float32, len(texts))
	for i, text := range texts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		vec, err := m.embedOne(text)
		if err != nil {
			return nil, err
		}
		out[i] = vec
	}
	return out, nil
}

func (m *parityModel) embedOne(text string) ([]float32, error) {
	tokens := llama.Tokenize(m.vocab, text, true, false)
	if len(tokens) == 0 {
		return nil, errors.New("text tokenized to no tokens")
	}
	p := llama.ContextDefaultParams()
	p.Embeddings = 1
	p.NSeqMax = 1
	p.NCtx = uint32(max(len(tokens), 256))
	p.NBatch = uint32(len(tokens))
	p.NUbatch = p.NBatch
	threads := m.threads
	if threads <= 0 {
		threads = min(runtime.GOMAXPROCS(0), 8)
	}
	p.NThreads = int32(threads)
	p.NThreadsBatch = p.NThreads
	state, err := llama.InitFromModel(m.model, p)
	if err != nil {
		return nil, fmt.Errorf("%w: init embedding context: %v", contracts.ErrBackend, err)
	}
	defer llama.Free(state)
	batch := llama.BatchInit(int32(len(tokens)), 0, 1)
	defer llama.BatchFree(batch)
	for i, t := range tokens {
		if err := batch.Add(t, llama.Pos(i), []llama.SeqId{0}, i == len(tokens)-1); err != nil {
			return nil, err
		}
	}
	var code int32
	if m.opts.Encoder {
		code, err = llama.Encode(state, batch)
	} else {
		code, err = llama.Decode(state, batch)
	}
	runtime.KeepAlive(tokens)
	if err != nil || code != 0 {
		return nil, fmt.Errorf("%w: embed %d (%v)", contracts.ErrBackend, code, err)
	}
	vec, err := llama.GetEmbeddingsSeq(state, 0, int32(m.embedDim))
	if err != nil || len(vec) != m.embedDim {
		return nil, fmt.Errorf("%w: embedding unavailable (%v)", contracts.ErrBackend, err)
	}
	out := append([]float32(nil), vec...)
	var norm float64
	for _, v := range out {
		norm += float64(v) * float64(v)
	}
	if norm == 0 {
		return nil, errors.New("embedding has zero norm")
	}
	norm = 1 / math.Sqrt(norm)
	for i := range out {
		out[i] = float32(float64(out[i]) * norm)
	}
	return out, nil
}

func (m *parityModel) Answer(ctx context.Context, prompt string, files []string, maxTokens int) (string, error) {
	if m.mtmd == 0 {
		return "", fmt.Errorf("%w: no multimodal projector", parity.ErrUnsupported)
	}
	images, audio := 0, 0
	for _, f := range files {
		switch {
		case isImage(f):
			images++
		case isAudio(f):
			audio++
		default:
			return "", fmt.Errorf("%w: unsupported media %q", parity.ErrUnsupported, filepath.Ext(f))
		}
	}
	if images > 0 && audio > 0 {
		return "", fmt.Errorf("%w: image and audio cannot be mixed in one prompt", parity.ErrUnsupported)
	}
	if maxTokens < 1 {
		return "", errors.New("max_tokens must be positive")
	}
	marker := mtmd.GetMarker(m.mtmd)
	if marker == "" {
		marker = mtmd.DefaultMarker()
	}
	text := strings.ReplaceAll(prompt, "{{media}}", marker)
	chunks := mtmd.InputChunksInit()
	defer mtmd.InputChunksFree(chunks)
	bitmaps := make([]mtmd.Bitmap, 0, len(files))
	for _, f := range files {
		if isAudio(f) {
			bitmap, err := m.audioBitmap(f)
			if err != nil {
				return "", err
			}
			defer mtmd.BitmapFree(bitmap)
			bitmaps = append(bitmaps, bitmap)
			continue
		}
		w := mtmd.BitmapInitFromFile(m.mtmd, f, false, mtmd.InitOptDefault())
		if w.Bitmap == 0 {
			return "", fmt.Errorf("projector could not decode %s", filepath.Base(f))
		}
		defer mtmd.BitmapFree(w.Bitmap)
		bitmaps = append(bitmaps, w.Bitmap)
	}
	if code := mtmd.Tokenize(m.mtmd, chunks, mtmd.NewInputText(text, false, false), bitmaps); code != 0 {
		return "", fmt.Errorf("mtmd tokenize failed: %d", code)
	}
	positions := int(mtmd.HelperGetNPos(chunks))
	if positions <= 0 {
		positions = int(mtmd.HelperGetNTokens(chunks))
	}
	if positions <= 0 {
		return "", errors.New("media prompt produced no positions")
	}
	p := llama.ContextDefaultParams()
	p.NCtx = uint32(max(m.window, positions+maxTokens+8))
	p.NBatch = uint32(min(max(positions, 1), 2048))
	p.NUbatch = p.NBatch
	p.NSeqMax = 1
	p.Offload_kqv = 0
	p.OpOffload = 0
	state, err := llama.InitFromModel(m.model, p)
	if err != nil {
		return "", fmt.Errorf("%w: init media context: %v", contracts.ErrBackend, err)
	}
	defer llama.Free(state)
	var nPast llama.Pos
	if code := mtmd.HelperEvalChunks(m.mtmd, state, chunks, 0, 0, int32(p.NBatch), true, &nPast); code != 0 {
		return "", fmt.Errorf("%w: mtmd eval chunks %d", contracts.ErrBackend, code)
	}
	logits, err := llama.GetLogitsIth(state, -1, m.vocabSize)
	if err != nil || len(logits) == 0 {
		return "", fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
	}
	generated := make([]int, 0, maxTokens)
	for len(generated) < maxTokens {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		id := parityArgmax(logits)
		if llama.VocabIsEOG(m.vocab, llama.Token(id)) {
			break
		}
		generated = append(generated, id)
		if len(generated) == maxTokens {
			break
		}
		batch := llama.BatchGetOne([]llama.Token{llama.Token(id)})
		batch.Pos = &nPast
		code, err := llama.Decode(state, batch)
		if err != nil || code != 0 {
			return "", fmt.Errorf("%w: decode %d (%v)", contracts.ErrBackend, code, err)
		}
		nPast++
		logits, err = llama.GetLogitsIth(state, -1, m.vocabSize)
		if err != nil || len(logits) == 0 {
			return "", fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
		}
	}
	return m.Detokenize(generated)
}

func isImage(path string) bool {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp":
		return true
	}
	return false
}

func isAudio(path string) bool {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".wav":
		return true
	}
	return false
}

// audioBitmap decodes a WAV file and resamples it to the projector's rate.
func (m *parityModel) audioBitmap(path string) (mtmd.Bitmap, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	if len(data) > 8<<20 {
		return 0, fmt.Errorf("%s exceeds the 8 MiB audio limit", filepath.Base(path))
	}
	samples, rate, err := media.DecodeWAV(data)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	if target := mtmd.GetAudioSampleRate(m.mtmd); target > 0 && rate != target {
		samples = media.Resample(samples, rate, target)
	}
	if len(samples) == 0 {
		return 0, fmt.Errorf("%s has no audio samples", filepath.Base(path))
	}
	bitmap := mtmd.BitmapInitFromAudio(uint64(len(samples)), &samples[0])
	runtime.KeepAlive(samples)
	if bitmap == 0 {
		return 0, errors.New("projector could not read the audio samples")
	}
	return bitmap, nil
}

func parityArgmax(logits []float32) int {
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return best
}

func (m *parityModel) Close() error {
	if m.mtmd != 0 {
		mtmd.Free(m.mtmd)
		m.mtmd = 0
	}
	for _, a := range m.adapters {
		llama.AdapterLoraFree(a.handle)
	}
	m.adapters = nil
	if m.model != 0 {
		llama.ModelFree(m.model)
		m.model = 0
	}
	if m.weights != nil {
		m.weights.Release()
		m.weights = nil
	}
	return nil
}

// paritySession is one llama.cpp context with sequence 0.
type paritySession struct {
	model  *parityModel
	state  llama.Context
	batch  int
	pos    int
	logits []float32
}

func (s *paritySession) Prefill(tokens []int) error {
	for len(tokens) > 0 {
		n := min(len(tokens), s.batch)
		batch := llama.BatchInit(int32(n), 0, 1)
		for i, id := range tokens[:n] {
			if err := batch.Add(llama.Token(id), llama.Pos(s.pos+i), []llama.SeqId{0}, i == n-1); err != nil {
				llama.BatchFree(batch)
				return err
			}
		}
		code, err := llama.Decode(s.state, batch)
		llama.BatchFree(batch)
		if err != nil || code != 0 {
			return fmt.Errorf("%w: decode %d (%v)", contracts.ErrBackend, code, err)
		}
		s.pos += n
		tokens = tokens[n:]
	}
	return s.capture()
}

func (s *paritySession) Decode(token int) error {
	if token < 0 || token >= s.model.vocabSize {
		return fmt.Errorf("invalid token %d", token)
	}
	batch := llama.BatchInit(1, 0, 1)
	if err := batch.Add(llama.Token(token), llama.Pos(s.pos), []llama.SeqId{0}, true); err != nil {
		llama.BatchFree(batch)
		return err
	}
	code, err := llama.Decode(s.state, batch)
	llama.BatchFree(batch)
	if err != nil || code != 0 {
		return fmt.Errorf("%w: decode %d (%v)", contracts.ErrBackend, code, err)
	}
	s.pos++
	return s.capture()
}

func (s *paritySession) capture() error {
	raw, err := llama.GetLogitsIth(s.state, -1, s.model.vocabSize)
	if err != nil || len(raw) == 0 {
		return fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
	}
	s.logits = append(s.logits[:0], raw...)
	return nil
}

func (s *paritySession) Logits() ([]float32, error) {
	if len(s.logits) == 0 {
		return nil, errors.New("no logits captured")
	}
	return s.logits, nil
}

func (s *paritySession) Truncate(n int) error {
	if n < 0 || n > s.pos {
		return fmt.Errorf("truncate position %d outside [0,%d]", n, s.pos)
	}
	mem, err := llama.GetMemory(s.state)
	if err != nil {
		return err
	}
	ok, err := llama.MemorySeqRm(mem, 0, llama.Pos(n), -1)
	if err != nil {
		return err
	}
	if !ok {
		return errors.New("sequence truncation rejected")
	}
	s.pos = n
	s.logits = s.logits[:0]
	return nil
}

func (s *paritySession) Clear() error {
	mem, err := llama.GetMemory(s.state)
	if err != nil {
		return err
	}
	if err := llama.MemoryClear(mem, true); err != nil {
		return err
	}
	s.pos = 0
	s.logits = s.logits[:0]
	return nil
}

func (s *paritySession) Position() int { return s.pos }

// Save copies the sequence KV with the same call the production yzma offload
// path uses.
func (s *paritySession) Save() ([]byte, error) {
	size := llama.StateSeqGetSize(s.state, 0)
	if size == 0 {
		return nil, errors.New("sequence has no state to save")
	}
	buf := make([]byte, size)
	if n := llama.StateSeqGetData(s.state, buf, 0); n != size {
		return nil, fmt.Errorf("state copied %d of %d bytes", n, size)
	}
	return buf, nil
}

// Restore copies a saved payload into an empty session and derives the
// position from llama.cpp's metadata.
func (s *paritySession) Restore(data []byte) error {
	if s.pos != 0 || len(s.logits) != 0 {
		return errors.New("restore into a used session")
	}
	if n := llama.StateSeqSetData(s.state, data, 0); n != uint64(len(data)) {
		return fmt.Errorf("state restored %d of %d bytes", n, len(data))
	}
	mem, err := llama.GetMemory(s.state)
	if err != nil {
		return err
	}
	last, err := llama.MemorySeqPosMax(mem, 0)
	if err != nil {
		return err
	}
	if last < 0 {
		return errors.New("restored sequence is empty")
	}
	s.pos = int(last) + 1
	return nil
}

func (s *paritySession) Close() error {
	if s.state != 0 {
		llama.Free(s.state)
		s.state = 0
	}
	return nil
}
