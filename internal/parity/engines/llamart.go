package engines

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/parity"
	"github.com/tingly-dev/tingly-infer/llama"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// LlamaRT exposes the self-owned llama binding through the parity contract. It
// implements the text path only: prefill/decode, logits, tokenization, greedy
// and sampler-driven chat, and the KV sequence operations prefix reuse needs.
// Embeddings, media projectors, LoRA adapters and llama.cpp's built-in chat
// template renderer are reported as unsupported with the symbol each needs.
type LlamaRT struct{}

func (LlamaRT) Name() string { return "llamart" }

func (LlamaRT) Open(o parity.Options) (parity.Model, error) {
	if o.Library == "" {
		return nil, fmt.Errorf("%w: no llama.cpp library directory (set -lib or YZMA_LIB)", parity.ErrUnsupported)
	}
	if o.Context <= 0 {
		return nil, errors.New("parity context must be positive")
	}
	// Report the missing binding surface before touching weights, so a case
	// that needs a later migration step skips with the exact symbol name.
	if o.Embeddings {
		return nil, fmt.Errorf("%w: embedding surface needs llama_get_embeddings_seq and llama_model_n_embd_out", parity.ErrUnsupported)
	}
	if o.Projector != "" {
		return nil, fmt.Errorf("%w: multimodal surface needs the mtmd_* symbols (mtmd_init_from_file, mtmd_tokenize, mtmd_helper_eval_chunks)", parity.ErrUnsupported)
	}
	if len(o.Adapters) > 0 {
		return nil, fmt.Errorf("%w: adapter surface needs llama_adapter_lora_init, llama_set_adapters_lora and llama_adapter_lora_free", parity.ErrUnsupported)
	}
	if o.Encoder {
		return nil, fmt.Errorf("%w: encoder checkpoints need llama_encode", parity.ErrUnsupported)
	}
	spec, err := model.Resolve(o.Path, false)
	if err != nil {
		return nil, err
	}
	if err := spec.CheckBackend("llama"); err != nil {
		return nil, err
	}
	if spec.EmbeddingOnly {
		return nil, fmt.Errorf("%w: embedding-only checkpoint needs llama_encode and llama_get_embeddings_seq", parity.ErrUnsupported)
	}
	if spec.Program != nil && spec.Program.Renderer == "llama" {
		return nil, fmt.Errorf("%w: native chat template rendering needs llama_chat_apply_template", parity.ErrUnsupported)
	}
	lib, err := sharedLibrary(o.Library)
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
	if spec.Tokens != nil && vocabSize < spec.Tokens.Size() {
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
	m.chat = chat
	return m, nil
}

// sharedLibrary loads the llama.cpp build once per process. llama.cpp's
// backend initialization is process-wide; re-opening it for every case would
// free and re-register state that the yzma engine in the other slot still
// relies on. The path is fixed for the process, matching the runtime's
// single trusted library directory; a failed load may be retried with another
// path.
var (
	sharedMu sync.Mutex
	shared   struct {
		once sync.Once
		path string
		lib  *llama.Library
		err  error
	}
)

func sharedLibrary(path string) (*llama.Library, error) {
	sharedMu.Lock()
	defer sharedMu.Unlock()
	if shared.lib != nil {
		if shared.path != path {
			return nil, fmt.Errorf("llamart: library already loaded from %s, cannot switch to %s", shared.path, path)
		}
		return shared.lib, nil
	}
	if shared.path != "" && shared.path != path {
		// The previous attempt failed for a different path; allow a retry.
		shared.once = sync.Once{}
		shared.err = nil
	}
	shared.path = path
	shared.once.Do(func() {
		shared.lib, shared.err = llama.New(llama.Options{LibraryPath: path})
		if errors.Is(shared.err, llama.ErrUnsupportedPlatform) {
			// A platform without purego struct-by-value support has no
			// binding, not a broken case: report it as a skip.
			shared.err = fmt.Errorf("%w: %v", parity.ErrUnsupported, shared.err)
		}
	})
	return shared.lib, shared.err
}

type llamartModel struct {
	lib       *llama.Library
	model     *llama.Model
	chat      *generation.Model
	vocabSize int
	window    int
	threads   int
	kvType    string
}

func (m *llamartModel) Info() parity.ModelInfo {
	return parity.ModelInfo{
		Backend: "llama", VocabSize: m.vocabSize, Context: m.window,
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

// Embed is unreachable: Open rejects an embeddings load before a model exists.
func (m *llamartModel) Embed(context.Context, []string) ([][]float32, error) {
	return nil, fmt.Errorf("%w: embedding surface needs llama_get_embeddings_seq and llama_model_n_embd_out", parity.ErrUnsupported)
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
		return 0, fmt.Errorf("%w: per-request LoRA adapter needs llama_adapter_lora_init and llama_set_adapters_lora", parity.ErrUnsupported)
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

func (m *llamartModel) NewSession() (parity.Session, error) {
	params, err := m.contextParams()
	if err != nil {
		return nil, err
	}
	state, err := m.lib.NewContext(m.model, params)
	if err != nil {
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
	if m.chat != nil {
		m.chat = nil
	}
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

func (s *llamartSession) Close() error {
	if s.state != nil {
		err := s.state.Free()
		s.state = nil
		return err
	}
	return nil
}
