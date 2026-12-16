package engines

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

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/parity"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/tingly-dev/tingly-infer/llama"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// LlamaRT exposes the self-owned llama binding through the parity contract. It
// implements the text path (prefill/decode, logits, tokenization, greedy and
// sampler-driven chat, KV sequence operations, llama.cpp built-in chat template
// rendering), pooled embeddings, LoRA adapters and the mtmd image/audio media
// path.
type LlamaRT struct{}

func (LlamaRT) Name() string { return "llamart" }

func (LlamaRT) Open(o parity.Options) (parity.Model, error) {
	if o.Library == "" {
		return nil, fmt.Errorf("%w: no llama.cpp library directory (set -lib or YZMA_LIB)", parity.ErrUnsupported)
	}
	if o.Context <= 0 {
		return nil, errors.New("parity context must be positive")
	}
	// Mirror the production adapter: an embeddings case skips prompt
	// resolution entirely, and a media case may load a checkpoint whose
	// descriptor is not in the model catalog.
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
	lib, err := llamacpp.SharedOwnLibrary(o.Library)
	if errors.Is(err, llama.ErrUnsupportedPlatform) {
		// A platform without purego struct-by-value support has no binding,
		// not a broken case: report it as a skip.
		return nil, fmt.Errorf("%w: %v", parity.ErrUnsupported, err)
	}
	if err != nil {
		return nil, err
	}
	params, err := lib.DefaultModelParams()
	if err != nil {
		return nil, err
	}
	model, err := lib.LoadModel(o.Path, params)
	if err != nil {
		return nil, err
	}
	vocabSize, err := model.VocabSize()
	if err != nil {
		model.Free()
		return nil, err
	}
	if hasSpec && spec.Tokens != nil && vocabSize < spec.Tokens.Size() {
		model.Free()
		return nil, errors.New("llama vocabulary smaller than the tokenizer")
	}
	m := &llamartModel{
		lib:       lib,
		model:     model,
		vocabSize: vocabSize,
		window:    o.Context,
		threads:   o.Threads,
		kvType:    o.KVType,
	}
	if hasSpec {
		var encode func([]tokenizer.Segment, bool) ([]int, error)
		if spec.NativeTokenizer {
			encode = m.encodeNative
		}
		chat := generation.Prepare(spec, o.Context, encode)
		chat.VocabSize = vocabSize
		chat.Decode = m.decodeChat
		chat.Logprobs = true
		// Match the production loader: tool calls use llama.cpp's native grammar
		// sampler, both the full grammar for forced calls and the lazy trigger
		// grammar for auto calls.
		chat.NativeGrammar = true
		if spec.Program != nil && spec.Program.Renderer == "llama" {
			// The adapter selected one llama.cpp built-in renderer for every
			// text request. Validate the name against the loaded library, then
			// render the whole prompt through llama_chat_apply_template.
			name := spec.Program.Builtin
			builtins, err := lib.ChatBuiltinTemplates()
			if err != nil {
				m.Close()
				return nil, err
			}
			if !slices.Contains(builtins, name) {
				m.Close()
				return nil, fmt.Errorf("unknown llama.cpp chat template %q", name)
			}
			chat.NativeRender = func(input []tpl.Message) (string, error) {
				messages := make([]llama.ChatMessage, len(input))
				for i, message := range input {
					messages[i] = llama.ChatMessage{Role: message.Role, Content: message.Content}
				}
				return lib.ChatApplyTemplate(name, messages, true)
			}
		}
		m.chat = chat
	}
	if o.Embeddings {
		dim, err := model.NEmbdOut()
		if err != nil {
			m.Close()
			return nil, err
		}
		m.embedding, m.embedDim = true, dim
		m.encoder = o.Encoder
	}
	if o.Projector != "" {
		mtmd, err := lib.MTMD()
		if err != nil {
			m.Close()
			return nil, err
		}
		projector, err := mtmd.LoadProjector(model, o.Projector, mtmd.DefaultProjectorParams())
		if err != nil {
			m.Close()
			return nil, fmt.Errorf("multimodal projector: %w", err)
		}
		m.mtmd, m.projector = mtmd, projector
	}
	for _, a := range o.Adapters {
		handle, err := lib.LoadAdapter(model, a.Path)
		if err != nil {
			m.Close()
			return nil, fmt.Errorf("adapter %s: %w", filepath.Base(a.Path), err)
		}
		m.adapters = append(m.adapters, llamartAdapter{handle: handle, scale: a.Scale})
	}
	return m, nil
}

// sharedLibrary used to load the build here. The self-owned binding now goes
// through llamacpp.SharedOwnLibrary so the parity run shares one llama.cpp
// backend initialization with the yzma engine; re-running
// ggml_backend_load_all_from_path would register duplicate devices.

type llamartAdapter struct {
	handle *llama.Adapter
	scale  float32
}

type llamartModel struct {
	lib       *llama.Library
	model     *llama.Model
	chat      *generation.Model
	vocabSize int
	window    int
	threads   int
	kvType    string
	embedding bool
	embedDim  int
	encoder   bool
	mtmd      *llama.MTMD
	projector *llama.Projector
	adapters  []llamartAdapter
}

func (m *llamartModel) Info() parity.ModelInfo {
	return parity.ModelInfo{
		Backend: "llama", VocabSize: m.vocabSize, Context: m.window,
		Embeddings: m.embedding, Media: m.projector != nil, Adapters: len(m.adapters) > 0,
	}
}

func (m *llamartModel) Chat(ctx context.Context, messages []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
	if m.chat == nil {
		return contracts.Result{}, fmt.Errorf("%w: model has no chat surface", parity.ErrUnsupported)
	}
	return m.chat.Chat(ctx, messages, opt, emit)
}

func (m *llamartModel) Tokenize(text string, addBOS, special bool) ([]int, error) {
	tokens, err := m.model.Tokenize(text, addBOS, special)
	if err != nil {
		return nil, err
	}
	out := make([]int, len(tokens))
	for i, t := range tokens {
		out[i] = int(t)
	}
	return out, nil
}

func (m *llamartModel) Detokenize(tokens []int) (string, error) {
	var b strings.Builder
	for _, id := range tokens {
		piece, err := m.model.TokenToPiece(int32(id), false)
		if err != nil {
			return "", err
		}
		b.WriteString(piece)
	}
	return b.String(), nil
}

func (m *llamartModel) IsEOG(token int) bool {
	eog, err := m.model.IsEOG(int32(token))
	return err == nil && eog
}

// Embed is reachable only for a model opened with Embeddings; Open leaves the
// chat surface nil for an embeddings load instead of building a renderer.
func (m *llamartModel) Embed(ctx context.Context, texts []string) ([][]float32, error) {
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

// embedOne mirrors the yzma embed path: an embeddings context over the
// tokenized text, llama_encode for encoder-only checkpoints, then the pooled
// per-sequence vector normalized to unit length.
func (m *llamartModel) embedOne(text string) ([]float32, error) {
	tokens, err := m.model.Tokenize(text, true, false)
	if err != nil {
		return nil, err
	}
	if len(tokens) == 0 {
		return nil, errors.New("text tokenized to no tokens")
	}
	p, err := m.lib.DefaultContextParams()
	if err != nil {
		return nil, err
	}
	p.Embeddings = true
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
	state, err := m.lib.NewContext(m.model, p)
	if err != nil {
		return nil, fmt.Errorf("%w: init embedding context: %v", contracts.ErrBackend, err)
	}
	defer state.Free()
	batch, err := m.lib.NewBatch(len(tokens))
	if err != nil {
		return nil, err
	}
	defer batch.Free()
	for i, t := range tokens {
		if err := batch.Add(t, int32(i), 0, i == len(tokens)-1); err != nil {
			return nil, err
		}
	}
	if m.encoder {
		err = state.Encode(batch)
	} else {
		err = state.Decode(batch)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: embed: %v", contracts.ErrBackend, err)
	}
	vec, err := state.EmbeddingsSeq(0, m.embedDim)
	if err != nil || len(vec) != m.embedDim {
		return nil, fmt.Errorf("%w: embedding unavailable (%v)", contracts.ErrBackend, err)
	}
	var norm float64
	for _, v := range vec {
		norm += float64(v) * float64(v)
	}
	if norm == 0 {
		return nil, errors.New("embedding has zero norm")
	}
	norm = 1 / math.Sqrt(norm)
	for i := range vec {
		vec[i] = float32(float64(vec[i]) * norm)
	}
	return vec, nil
}

// encodeNative mirrors the yzma backend: the native vocabulary encodes every
// segment, adding BOS only at the start and parsing special tokens only in
// trusted template segments.
func (m *llamartModel) encodeNative(parts []tokenizer.Segment, addBOS bool) ([]int, error) {
	var ids []int
	for _, part := range parts {
		if part.Text == "" {
			continue
		}
		tokens, err := m.model.Tokenize(part.Text, addBOS && len(ids) == 0, part.Special)
		if err != nil {
			return nil, err
		}
		if len(tokens) == 0 {
			return nil, errors.New("empty tokenization for nonempty segment")
		}
		for _, t := range tokens {
			ids = append(ids, int(t))
		}
	}
	return ids, nil
}

// decodeChat mirrors the production yzma decode loop without the shared-lane
// scheduler, KV persistence or adapters. Parity runs one prompt per request
// with a fresh context, which is exactly that subset.
func (m *llamartModel) decodeChat(ctx context.Context, prompt []int, limit int, _ cache.State, sampling generation.Sampling, yield func(decoder.SampleInfo) error) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if sampling.Adapter.Name != "" {
		// The binding exposes Context.SetAdapters, but the parity contract
		// selects a per-request adapter by name and this engine has no name
		// registry; the matrix applies adapters at Open instead.
		return 0, fmt.Errorf("%w: per-request adapter selection is not wired in the parity engine", parity.ErrUnsupported)
	}
	for _, id := range prompt {
		if id < 0 || id >= m.vocabSize {
			return 0, fmt.Errorf("%w: invalid token", contracts.ErrBackend)
		}
	}
	state, err := m.newContext()
	if err != nil {
		if errors.Is(err, parity.ErrUnsupported) {
			return 0, err
		}
		return 0, fmt.Errorf("%w: init context: %v", contracts.ErrBackend, err)
	}
	defer state.Free()

	// A tool call arrives with a GBNF document compiled for this template. Use
	// llama.cpp's native grammar sampler, lazily when the request carries
	// trigger patterns, and fall back to the prompt parser when the library
	// rejects the grammar.
	var grammar *llama.Sampler
	var tokenData []llama.TokenData
	if sampling.Grammar != "" {
		var g *llama.Sampler
		var gerr error
		if len(sampling.Triggers) > 0 {
			g, gerr = m.model.NewGrammarSamplerLazy(sampling.Grammar, "root", sampling.Triggers)
		} else {
			g, gerr = m.model.NewGrammarSampler(sampling.Grammar, "root")
		}
		if gerr != nil || g == nil {
			if sampling.OnGrammarFallback != nil {
				sampling.OnGrammarFallback()
			}
		} else {
			grammar = g
			defer grammar.Free()
			tokenData = make([]llama.TokenData, m.vocabSize)
		}
	}

	params := sampling.SamplingParams
	sampler := decoder.NewSampler(params)
	sampler.Observe(prompt...)

	// Prefill in the same chunk shape as the yzma loop and read logits only
	// after the final chunk.
	pos := 0
	var logits []float32
	ids := prompt
	for len(ids) > 0 {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		n := min(len(ids), 256)
		batch, err := m.lib.NewBatch(n)
		if err != nil {
			return 0, err
		}
		for i, id := range ids[:n] {
			if err := batch.Add(int32(id), int32(pos+i), 0, i == n-1); err != nil {
				batch.Free()
				return 0, err
			}
		}
		err = state.Decode(batch)
		batch.Free()
		if err != nil {
			return 0, fmt.Errorf("%w: decode: %v", contracts.ErrBackend, err)
		}
		pos += n
		if len(ids) == n {
			if logits, err = state.Logits(-1); err != nil || len(logits) == 0 {
				return 0, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
			}
		}
		ids = ids[n:]
	}

	generated := make([]int, 0, limit)
	for len(generated) < limit {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if params.LogitProcessor != nil {
			params.LogitProcessor(generated, logits)
		}
		if grammar != nil {
			// The grammar sampler masks logits for tokens that would break the
			// call; the goinfer sampler still chooses among the rest.
			n := min(len(logits), len(tokenData))
			for i := 0; i < n; i++ {
				tokenData[i] = llama.TokenData{ID: int32(i), Logit: logits[i]}
			}
			if err := grammar.Apply(tokenData[:n]); err != nil {
				return 0, err
			}
			for i := 0; i < n; i++ {
				logits[i] = tokenData[i].Logit
			}
		}
		info, err := sampler.SampleWithInfo(logits)
		if err != nil {
			return 0, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		token := info.ID
		eog, err := m.model.IsEOG(int32(token))
		if err != nil {
			return 0, err
		}
		if slices.Contains(params.StopIDs, token) || eog {
			break
		}
		if grammar != nil {
			if err := grammar.Accept(int32(token)); err != nil {
				return 0, err
			}
		}
		if err := yield(info); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				break
			}
			return 0, err
		}
		generated = append(generated, token)
		batch, err := m.lib.NewBatch(1)
		if err != nil {
			return 0, err
		}
		werr := batch.Add(int32(token), int32(pos), 0, true)
		if werr == nil {
			werr = state.Decode(batch)
		}
		batch.Free()
		if werr != nil {
			return 0, fmt.Errorf("%w: decode: %v", contracts.ErrBackend, werr)
		}
		pos++
		if logits, err = state.Logits(-1); err != nil || len(logits) == 0 {
			return 0, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
		}
	}
	return 0, nil
}

// Answer runs one media prompt through the mtmd helper and greedy decoding,
// mirroring the yzma parity adapter: same marker substitution, same bitmap
// construction, same context parameters and the same single-token decode loop.
func (m *llamartModel) Answer(ctx context.Context, prompt string, files []string, maxTokens int) (string, error) {
	if m.projector == nil {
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
	text := strings.ReplaceAll(prompt, "{{media}}", m.projector.Marker())
	chunks, err := m.projector.NewChunks()
	if err != nil {
		return "", err
	}
	defer chunks.Free()
	bitmaps := make([]*llama.Bitmap, 0, len(files))
	defer func() {
		for _, b := range bitmaps {
			b.Free()
		}
	}()
	for _, f := range files {
		var bitmap *llama.Bitmap
		if isAudio(f) {
			bitmap, err = m.audioBitmap(f)
		} else {
			bitmap, err = m.projector.BitmapFromFile(f)
		}
		if err != nil {
			return "", err
		}
		bitmaps = append(bitmaps, bitmap)
	}
	if err := m.projector.Tokenize(chunks, text, bitmaps); err != nil {
		return "", err
	}
	positions := int(chunks.PositionCount())
	if positions <= 0 {
		positions = chunks.TokenCount()
	}
	if positions <= 0 {
		return "", errors.New("media prompt produced no positions")
	}
	p, err := m.lib.DefaultContextParams()
	if err != nil {
		return "", err
	}
	p.NCtx = uint32(max(m.window, positions+maxTokens+8))
	p.NBatch = uint32(min(max(positions, 1), 2048))
	p.NUbatch = p.NBatch
	p.NSeqMax = 1
	p.OffloadKQV = false
	p.OpOffload = false
	state, err := m.lib.NewContext(m.model, p)
	if err != nil {
		return "", fmt.Errorf("%w: init media context: %v", contracts.ErrBackend, err)
	}
	defer state.Free()
	if err := m.applyAdapters(state); err != nil {
		return "", err
	}
	next, err := m.projector.EvalChunks(state, chunks, 0, 0, int32(p.NBatch), true)
	if err != nil {
		return "", fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	logits, err := state.Logits(-1)
	if err != nil || len(logits) == 0 {
		return "", fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
	}
	generated := make([]int, 0, maxTokens)
	for len(generated) < maxTokens {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		id := parityArgmax(logits)
		if m.IsEOG(id) {
			break
		}
		generated = append(generated, id)
		if len(generated) == maxTokens {
			break
		}
		batch, err := m.lib.NewBatch(1)
		if err != nil {
			return "", err
		}
		werr := batch.Add(int32(id), next, 0, true)
		if werr == nil {
			werr = state.Decode(batch)
		}
		batch.Free()
		if werr != nil {
			return "", fmt.Errorf("%w: decode: %v", contracts.ErrBackend, werr)
		}
		next++
		if logits, err = state.Logits(-1); err != nil || len(logits) == 0 {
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
	return strings.EqualFold(filepath.Ext(path), ".wav")
}

// audioBitmap decodes a WAV file and resamples it to the projector's rate, the
// same conversion the yzma parity adapter applies.
func (m *llamartModel) audioBitmap(path string) (*llama.Bitmap, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) > 8<<20 {
		return nil, fmt.Errorf("%s exceeds the 8 MiB audio limit", filepath.Base(path))
	}
	samples, rate, err := media.DecodeWAV(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	if target := m.projector.AudioSampleRate(); target > 0 && rate != target {
		samples = media.Resample(samples, rate, target)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("%s has no audio samples", filepath.Base(path))
	}
	return m.projector.BitmapFromAudio(samples)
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

// applyAdapters installs the adapters loaded at Open on one context.
func (m *llamartModel) applyAdapters(state *llama.Context) error {
	if len(m.adapters) == 0 {
		return nil
	}
	handles := make([]*llama.Adapter, len(m.adapters))
	scales := make([]float32, len(m.adapters))
	for i, a := range m.adapters {
		handles[i], scales[i] = a.handle, a.scale
	}
	if err := state.SetAdapters(handles, scales); err != nil {
		return fmt.Errorf("%w: apply adapters: %v", contracts.ErrBackend, err)
	}
	return nil
}

func (m *llamartModel) NewSession() (parity.Session, error) {
	params, err := m.contextParams()
	if err != nil {
		return nil, err
	}
	state, err := m.lib.NewContext(m.model, params)
	if err != nil {
		return nil, err
	}
	if err := m.applyAdapters(state); err != nil {
		state.Free()
		return nil, err
	}
	return &llamartSession{model: m, state: state, batch: int(params.NBatch)}, nil
}

// newContext creates one sequence context with the options the serving
// runtime uses for a single-request context.
func (m *llamartModel) newContext() (*llama.Context, error) {
	params, err := m.contextParams()
	if err != nil {
		return nil, err
	}
	return m.lib.NewContext(m.model, params)
}

func (m *llamartModel) contextParams() (llama.ContextParams, error) {
	p, err := m.lib.DefaultContextParams()
	if err != nil {
		return llama.ContextParams{}, err
	}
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
	// Parity is CPU-only; keep KQV and host-op offload off as the yzma parity
	// adapter does.
	p.OffloadKQV = false
	p.OpOffload = false
	switch m.kvType {
	case "", "f16":
	case "q8_0":
		// A quantized V cache requires flash attention; AUTO enables it where
		// the backend supports it and init reports the rest.
		p.TypeK, p.TypeV = llama.GgmlTypeQ80, llama.GgmlTypeQ80
		p.FlashAttnType = llama.FlashAttnTypeAuto
	default:
		return llama.ContextParams{}, fmt.Errorf("%w: kv type %q", parity.ErrUnsupported, m.kvType)
	}
	return p, nil
}

func (m *llamartModel) Close() error {
	m.chat = nil
	if m.projector != nil {
		m.projector.Free()
		m.projector = nil
	}
	m.mtmd = nil
	for _, a := range m.adapters {
		a.handle.Free()
	}
	m.adapters = nil
	if m.model != nil {
		err := m.model.Free()
		m.model = nil
		return err
	}
	return nil
}

// llamartSession is one llama.cpp context with sequence 0.
type llamartSession struct {
	model  *llamartModel
	state  *llama.Context
	batch  int
	pos    int
	logits []float32
}

func (s *llamartSession) Prefill(tokens []int) error {
	for len(tokens) > 0 {
		n := min(len(tokens), s.batch)
		batch, err := s.model.lib.NewBatch(n)
		if err != nil {
			return err
		}
		for i, id := range tokens[:n] {
			if id < 0 || id >= s.model.vocabSize {
				batch.Free()
				return fmt.Errorf("invalid token %d", id)
			}
			if err := batch.Add(int32(id), int32(s.pos+i), 0, i == n-1); err != nil {
				batch.Free()
				return err
			}
		}
		err = s.state.Decode(batch)
		batch.Free()
		if err != nil {
			return fmt.Errorf("%w: decode: %v", contracts.ErrBackend, err)
		}
		s.pos += n
		tokens = tokens[n:]
	}
	return s.capture()
}

func (s *llamartSession) Decode(token int) error {
	if token < 0 || token >= s.model.vocabSize {
		return fmt.Errorf("invalid token %d", token)
	}
	batch, err := s.model.lib.NewBatch(1)
	if err != nil {
		return err
	}
	werr := batch.Add(int32(token), int32(s.pos), 0, true)
	if werr == nil {
		werr = s.state.Decode(batch)
	}
	batch.Free()
	if werr != nil {
		return fmt.Errorf("%w: decode: %v", contracts.ErrBackend, werr)
	}
	s.pos++
	return s.capture()
}

func (s *llamartSession) capture() error {
	raw, err := s.state.Logits(-1)
	if err != nil || len(raw) == 0 {
		return fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
	}
	s.logits = append(s.logits[:0], raw...)
	return nil
}

func (s *llamartSession) Logits() ([]float32, error) {
	if len(s.logits) == 0 {
		return nil, errors.New("no logits captured")
	}
	return append([]float32(nil), s.logits...), nil
}

func (s *llamartSession) Truncate(n int) error {
	if n < 0 || n > s.pos {
		return fmt.Errorf("truncate position %d outside [0,%d]", n, s.pos)
	}
	mem, err := s.state.Memory()
	if err != nil {
		return err
	}
	ok, err := mem.SeqRm(0, int32(n), -1)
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

func (s *llamartSession) Clear() error {
	mem, err := s.state.Memory()
	if err != nil {
		return err
	}
	ok, err := mem.SeqRm(0, 0, -1)
	if err != nil {
		return err
	}
	if !ok {
		return errors.New("sequence clear rejected")
	}
	s.pos = 0
	s.logits = s.logits[:0]
	return nil
}

func (s *llamartSession) Position() int { return s.pos }

// Save copies the sequence KV through llama_state_seq_get_data, the call the
// production offload tier uses.
func (s *llamartSession) Save() ([]byte, error) {
	size, err := s.state.StateSeqSize(0)
	if err != nil {
		return nil, err
	}
	if size == 0 {
		return nil, errors.New("sequence has no state to save")
	}
	buf := make([]byte, size)
	n, err := s.state.StateSeqGetData(0, buf)
	if err != nil {
		return nil, err
	}
	if n != size {
		return nil, fmt.Errorf("state copied %d of %d bytes", n, size)
	}
	return buf, nil
}

// Restore copies a saved payload into an empty session and derives the
// position from llama.cpp's metadata, so a payload that restores fewer
// positions than expected is detected here instead of in the next decode.
func (s *llamartSession) Restore(data []byte) error {
	if s.pos != 0 || len(s.logits) != 0 {
		return errors.New("restore into a used session")
	}
	n, err := s.state.StateSeqSetData(0, data)
	if err != nil {
		return err
	}
	if n != len(data) {
		return fmt.Errorf("state restored %d of %d bytes", n, len(data))
	}
	mem, err := s.state.Memory()
	if err != nil {
		return err
	}
	last, err := mem.SeqPosMax(0)
	if err != nil {
		return err
	}
	if last < 0 {
		return errors.New("restored sequence is empty")
	}
	s.pos = int(last) + 1
	return nil
}

func (s *llamartSession) Close() error {
	if s.state != nil {
		err := s.state.Free()
		s.state = nil
		return err
	}
	return nil
}
