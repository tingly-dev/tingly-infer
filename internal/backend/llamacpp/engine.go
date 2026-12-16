package llamacpp

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/hybridgroup/yzma/pkg/mtmd"
	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// mtmd symbols are loaded once per process from the same trusted directory
// as llama.cpp. A second path would mix symbol tables.
var mtmdLibraries struct {
	sync.Mutex
	path string
	err  error
}

func initMtmd(dir string) error {
	if dir == "" {
		return errors.New("mtmd requires a trusted library directory")
	}
	path, err := filepath.Abs(dir)
	if err != nil {
		return err
	}
	if st, err := os.Stat(path); err != nil || !st.IsDir() {
		return errors.New("invalid mtmd library directory")
	}
	mtmdLibraries.Lock()
	defer mtmdLibraries.Unlock()
	if mtmdLibraries.path != "" {
		if mtmdLibraries.path != path {
			return errors.New("cannot switch mtmd libraries in a running process")
		}
		return mtmdLibraries.err
	}
	mtmdLibraries.path = path
	mtmdLibraries.err = mtmd.Load(path)
	if mtmdLibraries.err != nil {
		mtmdLibraries.path = ""
	}
	return mtmdLibraries.err
}

func initLlama(dir string) error {
	_, err := initNative(dir, false)
	return err
}

type llamaModel struct {
	steps       *scheduler.Batcher[llama.Token]
	adapters    map[string]*loadedLoRA
	embedding   bool
	encoder     bool
	pooling     string
	embedDim    int
	embedTokens int
	*generation.Model
	account *memory.Account
	offload bool
	kvType  model.KVType
	timing  bool
	model   llama.Model
	vocab   llama.Vocab
	mtmd    mtmd.Context
	// mediaMu serializes mtmd tokenization against eval: both touch the
	// projector's shared preprocessor.
	mediaMu sync.Mutex
}

const (
	// DefaultEmbedTokens bounds one native embedding batch when the runtime
	// leaves BatchTokens unset. Texts beyond it are rejected before decoding.
	DefaultEmbedTokens = 1024
	// MaxEmbedInputs bounds the number of texts in one embedding request. The
	// engine splits larger requests into several native calls below.
	MaxEmbedInputs = 2048
	// maxEmbedSeqs is llama.cpp's n_seq_max limit for one context.
	maxEmbedSeqs = 256
	// embedSeqFloor is llama.cpp's minimum number of context positions per
	// sequence. A context of n sequences therefore occupies at least
	// n*embedSeqFloor positions, which the device ledger must charge.
	embedSeqFloor = 256
	// maxEmbedCtx bounds one native context's positions. Larger requests are
	// split across calls so one batch cannot allocate an unbounded KV cache.
	maxEmbedCtx = 8192
)

func Load(path string, spec model.Spec, opts backend.Config) (*backend.Engine, error) {
	if err := ValidateBinding(opts.LlamaBinding); err != nil {
		return nil, err
	}
	// Resolve may defer the Go tokenizer for a native built-in renderer;
	// generation still decodes output through it.
	if err := model.AttachTokens(path, &spec); err != nil {
		return nil, err
	}
	if opts.LlamaBinding == BindingOwn {
		return loadOwn(path, spec, opts)
	}
	m := &llamaModel{timing: opts.Timing}
	var encode func([]tokenizer.Segment, bool) ([]int, error)
	if spec.NativeTokenizer {
		encode = m.encodeNative
	}
	var chat *generation.Model
	if spec.EmbeddingOnly {
		// The Go tokenizer does not cover the encoder-only vocabulary and
		// there is no chat template. llama.cpp tokenizes for Embed.
		chat = &generation.Model{Spec: spec, Window: opts.Context}
	} else {
		chat = generation.Prepare(spec, opts.Context, encode)
	}
	if err := initLlama(opts.Library); err != nil {
		return nil, err
	}
	if spec.Program != nil && spec.Program.Renderer == "llama" {
		name := spec.Program.Builtin
		if !slices.Contains(llama.ChatBuiltinTemplates(), name) {
			return nil, fmt.Errorf("unknown llama.cpp chat template %q", name)
		}
		chat.NativeRender = func(input []tpl.Message) (string, error) { return renderNative(name, input) }
	}
	model, device, weights, measure, err := loadLlamaWeights(path, opts)
	if err != nil {
		return nil, err
	}
	m.Model, m.model, m.vocab = chat, model, llama.ModelGetVocab(model)
	// This backend can install a GBNF document as llama.cpp's native grammar
	// sampler; generation then stops building the Go logit masker for tools.
	chat.NativeGrammar = true
	m.VocabSize = int(llama.VocabNTokens(m.vocab))
	if spec.Tokens != nil && m.VocabSize < spec.Tokens.Size() {
		llama.ModelFree(model)
		weights.Release()
		return nil, errors.New("llama vocabulary smaller than the tokenizer")
	}
	infos := m.loadAdapters(model, opts.Adapters, spec.Architecture, spec.KV.Blocks)
	if weights != nil {
		m.account = weights.Account()
	}
	m.offload = device != ""
	m.kvType = opts.KVType
	m.Decode = m.decodeLlama
	m.Logprobs = true
	if opts.Projector != "" {
		if err := initMtmd(opts.Library); err != nil {
			llama.ModelFree(model)
			weights.Release()
			return nil, err
		}
		params := mtmd.ContextParamsDefault()
		params.UseGPU = m.offload
		params.Threads = int32(min(runtime.GOMAXPROCS(0), 8))
		ctx, err := mtmd.InitFromFile(opts.Projector, model, params)
		if err != nil {
			llama.ModelFree(model)
			weights.Release()
			return nil, fmt.Errorf("mtmd projector: %w", err)
		}
		audio := mtmd.SupportAudio(ctx)
		if !mtmd.SupportVision(ctx) && !audio {
			mtmd.Free(ctx)
			llama.ModelFree(model)
			weights.Release()
			return nil, errors.New("projector has no multimodal encoder")
		}
		m.mtmd = ctx
		m.MediaDecode = m.decodeMedia
		m.Vision = mtmd.SupportVision(ctx)
		m.Audio = audio
		// Media prompts must follow the checkpoint's own template: the
		// adapter metadata often falls back to a generic ChatML that lacks
		// the image/audio markers this model was trained with. Text-only
		// prompts keep the adapter rendering so tools and reasoning survive.
		if template := llama.ModelChatTemplate(model, ""); template != "" {
			chat.MediaProgram = &tpl.Program{Renderer: "llama"}
			chat.MediaRender = func(input []tpl.Message) (string, error) { return renderNative(template, input) }
		}
	}
	if spec.Embedding {
		if spec.Pooling == "" {
			llama.ModelFree(model)
			weights.Release()
			return nil, errors.New("embedding model has no supported pooling type")
		}
		m.embedding, m.pooling = true, spec.Pooling
		// llama.cpp's pooled width is authoritative for the native read.
		out := int(llama.ModelNEmbdOut(model))
		if spec.EmbeddingOnly && spec.EmbeddingDim > 0 && spec.EmbeddingDim != out {
			llama.ModelFree(model)
			weights.Release()
			return nil, fmt.Errorf("GGUF embedding length %d does not match llama.cpp output width %d", spec.EmbeddingDim, out)
		}
		m.embedDim = out
		// A chat model keeps its descriptor truthful when the two disagree.
		chat.EmbeddingDim = out
		m.embedTokens = opts.BatchTokens
		if !spec.EmbeddingOnly && opts.Batch && m.embedTokens < DefaultEmbedTokens {
			// Chat batching may set a small step; embeddings keep the default
			// budget so a normal text fits one native call.
			m.embedTokens = DefaultEmbedTokens
		}
		if m.embedTokens <= 0 {
			m.embedTokens = DefaultEmbedTokens
		}
		// Encoder-only checkpoints (no decoder tensors) must run through
		// llama_encode. yzma's has_encoder/has_decoder flags do not reliably
		// report this for BERT-family GGUFs, so use the descriptor that already
		// established the absence of decoder tensors.
		m.encoder = spec.EmbeddingOnly
	}
	if opts.Batch {
		if err := m.startBatch(opts.Parallel, opts.BatchTokens); err != nil {
			if m.mtmd != 0 {
				mtmd.Free(m.mtmd)
			}
			llama.ModelFree(model)
			weights.Release()
			return nil, err
		}
	}

	engine := &backend.Engine{
		Chat: chat, Backend: "llama", Device: device, Quant: "gguf", Account: m.account, Adapters: infos,
		NewState: func() cache.State { return &llamaKV{} },
		Close: func() error {
			if m.steps != nil {
				m.steps.Close()
			}
			if m.mtmd != 0 {
				mtmd.Free(m.mtmd)
			}
			m.closeAdapters()
			llama.ModelFree(model)
			weights.Release()
			return nil
		},
	}
	if m.steps != nil {
		engine.BatchStats = m.steps.Stats
	}
	if m.embedding {
		engine.Embedder = m
	}
	if measure != nil {
		// Includes weights and the shared batch context, not lazily created KV.
		engine.Memory = measure()
	}
	return engine, nil
}

func (m *llamaModel) decodeLlama(ctx context.Context, prompt []int, limit int, stateCache cache.State, sampling generation.Sampling, yield func(decoder.SampleInfo) error) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	lora, err := m.loraHandle(sampling.Adapter)
	if err != nil {
		return 0, err
	}
	params := sampling.SamplingParams
	ids := make([]llama.Token, len(prompt))
	for i, id := range prompt {
		if id < 0 || id >= m.VocabSize {
			return 0, fmt.Errorf("%w: invalid token", contracts.ErrBackend)
		}
		ids[i] = llama.Token(id)
	}
	kv, persistent := stateCache.(*llamaKV)
	var lane *scheduler.Step[llama.Token]
	cached := 0
	// The shared decode batch applies one adapter to the whole context, so
	// adapter requests get a private KV context instead of joining a lane.
	if m.steps != nil && !persistent && lora == 0 {
		lane = m.steps.Acquire()
		defer m.steps.Release(lane)
	} else {
		if !persistent {
			kv = &llamaKV{}
			defer kv.Dispose()
		}
		if kv.state == 0 {
			if err := m.initContext(kv, 1, min(m.Window, 256)); err != nil {
				return 0, err
			}
		} else if uint32(min(len(ids), 256)) > llama.NBatch(kv.state) {
			// A session left by a media request has a context sized for its
			// chunks; rebuild it before submitting a larger text chunk.
			kv.resetContext()
			if err := m.initContext(kv, 1, min(m.Window, 256)); err != nil {
				return 0, err
			}
		}
		if err := kv.applyPending(); err != nil {
			return 0, fmt.Errorf("%w: restore KV: %v", contracts.ErrBackend, err)
		}
		var err error
		cached, err = kv.rewind(ids)
		if err != nil {
			return 0, fmt.Errorf("%w: reset KV: %v", contracts.ErrBackend, err)
		}
		if lora != 0 {
			// A cached context only ever sees the adapter named in its cache
			// key. Scale zero leaves the base weights active.
			if code := llama.SetAdaptersLora(kv.state, []llama.AdapterLora{lora}, []float32{sampling.Adapter.Scale}); code != 0 {
				return 0, fmt.Errorf("%w: set LoRA adapter %q (code %d)", contracts.ErrBackend, sampling.Adapter.Name, code)
			}
		}
	}
	ids = ids[cached:]
	// A tool call arrives with a GBNF document compiled for this template.
	// llama.cpp's native sampler enforces it token by token (lazily, when the
	// request carries trigger patterns); if the library rejects the grammar,
	// keep decoding through the prompt parser.
	var grammar llama.Sampler
	var tokenData []llama.TokenData
	if sampling.Grammar != "" {
		if len(sampling.Triggers) > 0 {
			// A lazy grammar leaves decoding untouched until a trigger
			// pattern appears; from there the call must match the schema.
			grammar = llama.SamplerInitGrammarLazyPatterns(m.vocab, sampling.Grammar, "root", sampling.Triggers, nil)
		} else {
			grammar = llama.SamplerInitGrammar(m.vocab, sampling.Grammar, "root")
		}
		if grammar == 0 {
			sum := sha256.Sum256([]byte(sampling.Grammar))
			m.NoteGrammarFailure(fmt.Errorf("llama.cpp rejected the generated grammar %x", sum[:8]))
			if sampling.OnGrammarFallback != nil {
				sampling.OnGrammarFallback()
			}
		} else {
			defer llama.SamplerFree(grammar)
			tokenData = make([]llama.TokenData, m.VocabSize)
		}
	}
	sampler := decoder.NewSampler(params)
	// Presence and frequency penalties read the history, as in GoInfer's loop.
	sampler.Observe(prompt...)
	generated := make([]int, 0, limit)
	trace := observe.From(ctx)
	trace.StartPrefill(len(ids))
	for len(generated) < limit {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		n := min(len(ids), 256)
		// Cached prompts always replay the last position as a one-token step.
		// Use the same logits path on the initial fill to reduce rounding drift.
		if persistent && len(ids) > 1 {
			n = min(n, len(ids)-1)
		}
		var logits []float32
		var err error
		if lane != nil {
			// The batcher chunks the whole prompt under its step budget.
			n = len(ids)
			logits, err = m.steps.Submit(ctx, lane, ids)
			if err != nil {
				return 0, err
			}
		} else {
			state := kv.state
			var code int32
			code, err = llama.Decode(state, llama.BatchGetOne(ids[:n]))
			runtime.KeepAlive(ids)
			if err != nil || code != 0 {
				return 0, fmt.Errorf("%w: decode %d (%v)", contracts.ErrBackend, code, err)
			}
			if persistent {
				kv.tokens = append(kv.tokens, ids[:n]...)
			}
			if len(ids) == n {
				logits, err = llama.GetLogitsIth(state, -1, m.VocabSize)
			}
		}
		ids = ids[n:]
		if len(ids) > 0 {
			trace.Step()
			continue
		}
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if err != nil || len(logits) == 0 {
			return 0, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
		}
		if len(generated) == 0 {
			trace.FirstLogits()
		}
		if params.LogitProcessor != nil {
			params.LogitProcessor(generated, logits)
		}
		if grammar != 0 {
			// The grammar sampler masks logits for tokens that would break
			// the call; the goinfer sampler still chooses among the rest.
			n := min(len(logits), len(tokenData))
			for i := 0; i < n; i++ {
				tokenData[i] = llama.TokenData{Id: llama.Token(i), Logit: logits[i]}
			}
			arr := llama.TokenDataArray{Data: &tokenData[0], Size: uint64(n), Selected: -1}
			llama.SamplerApply(grammar, &arr)
			for i := 0; i < n; i++ {
				logits[i] = tokenData[i].Logit
			}
		}
		info, err := sampler.SampleWithInfo(logits)
		if err != nil {
			return 0, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		token := info.ID
		if slices.Contains(params.StopIDs, token) || llama.VocabIsEOG(m.vocab, llama.Token(token)) {
			break
		}
		if grammar != 0 {
			llama.SamplerAccept(grammar, llama.Token(token))
		}
		if err := yield(info); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				break
			}
			return 0, err
		}
		generated = append(generated, token)
		ids = []llama.Token{llama.Token(token)}
	}
	return cached, nil
}

// Embed tokenizes each text with the model's own special tokens (for example
// [CLS]/[SEP] for BERT) and pools one vector per sequence. Requests larger
// than one safe native call are split into several calls, so BatchTokens
// bounds each call's tokens while the sequence count and context positions
// stay within llama.cpp's limits. Vectors are L2-normalised, as
// sentence-transformers does for the mean, cls and last pooling modes.
// Inputs are used verbatim: Infer never adds instruction prefixes.
func (m *llamaModel) Embed(ctx context.Context, texts []string) (backend.Embeddings, error) {
	if err := ctx.Err(); err != nil {
		return backend.Embeddings{}, err
	}
	if len(texts) == 0 {
		return backend.Embeddings{}, errors.New("embedding input is empty")
	}
	if len(texts) > MaxEmbedInputs {
		return backend.Embeddings{}, fmt.Errorf("embedding input has %d texts, limit %d", len(texts), MaxEmbedInputs)
	}
	seqs := make([][]llama.Token, len(texts))
	total := 0
	for i, text := range texts {
		toks := llama.Tokenize(m.vocab, text, true, false)
		if len(toks) == 0 {
			return backend.Embeddings{}, fmt.Errorf("text %d tokenized to no tokens", i)
		}
		if len(toks) > m.Window {
			return backend.Embeddings{}, fmt.Errorf("text %d has %d tokens, context is %d", i, len(toks), m.Window)
		}
		if len(toks) > m.embedTokens {
			return backend.Embeddings{}, fmt.Errorf("text %d has %d tokens, batch limit %d", i, len(toks), m.embedTokens)
		}
		total += len(toks)
		seqs[i] = toks
	}
	out := backend.Embeddings{Vectors: make([][]float32, len(texts)), Tokens: total}
	for start := 0; start < len(seqs); {
		end, groupTokens, groupMax := embedGroup(seqs, start, m.embedTokens)
		if err := m.embedSeqs(ctx, seqs[start:end], groupTokens, groupMax, out.Vectors[start:end]); err != nil {
			return backend.Embeddings{}, err
		}
		// One native encode is real progress: a supervised worker forwards
		// this tick to the host so a long batch is not mistaken for a hang.
		observe.From(ctx).Step()
		start = end
	}
	return out, nil
}

// embedGroup returns the end of one native call starting at start, plus its
// token total and longest sequence. A single text always forms a group; the
// engine rejected texts above the batch limit before calling it. It is shared
// by both bindings so their chunking stays identical.
func embedGroup[T any](seqs [][]T, start, tokenLimit int) (end, total, maxLen int) {
	end = start
	for end < len(seqs) {
		length := len(seqs[end])
		nextTotal, nextMax := total+length, max(maxLen, length)
		count := end - start + 1
		// The first sequence is always accepted; one text cannot be split.
		if end > start && (nextTotal > tokenLimit || count > maxEmbedSeqs || count*max(embedSeqFloor, nextMax) > maxEmbedCtx) {
			break
		}
		total, maxLen = nextTotal, nextMax
		end++
	}
	return end, total, maxLen
}

// embedSeqs runs one native embedding call and fills out in sequence order.
func (m *llamaModel) embedSeqs(ctx context.Context, seqs [][]llama.Token, total, maxLen int, out [][]float32) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	// llama.cpp floors n_ctx per sequence at 256 positions and rounds the
	// total up. Request that shape explicitly so the context and the ledger
	// agree.
	nctx := len(seqs) * max(embedSeqFloor, maxLen)
	units := max(1, (nctx+m.Window-1)/m.Window)
	kv := &llamaKV{}
	if err := m.initEmbedContext(kv, len(seqs), nctx, total, units); err != nil {
		return err
	}
	defer kv.Dispose()
	pooling := llama.GetPoolingType(kv.state)
	if pooling == llama.PoolingTypeNone || pooling == llama.PoolingTypeUnspecified || pooling != poolingType(m.pooling) {
		return fmt.Errorf("%w: model context pooling %d does not match %s", contracts.ErrBackend, pooling, m.pooling)
	}
	batch := llama.BatchInit(int32(total), 0, 1)
	defer llama.BatchFree(batch)
	for i, toks := range seqs {
		for j, tok := range toks {
			// The output flag on the last token of each sequence asks
			// llama.cpp to pool that sequence.
			if err := batch.Add(tok, llama.Pos(j), []llama.SeqId{llama.SeqId(i)}, j == len(toks)-1); err != nil {
				return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
			}
		}
	}
	var code int32
	var err error
	if m.encoder {
		code, err = llama.Encode(kv.state, batch)
	} else {
		code, err = llama.Decode(kv.state, batch)
	}
	runtime.KeepAlive(seqs)
	if err != nil || code != 0 {
		return fmt.Errorf("%w: embed %d (%v)", contracts.ErrBackend, code, err)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	for i := range seqs {
		vec, err := llama.GetEmbeddingsSeq(kv.state, llama.SeqId(i), int32(m.embedDim))
		if err != nil || len(vec) != m.embedDim {
			return fmt.Errorf("%w: embedding %d (%v)", contracts.ErrBackend, i, err)
		}
		if !normalize(vec) {
			return fmt.Errorf("%w: embedding %d has zero norm", contracts.ErrBackend, i)
		}
		// GetEmbeddingsSeq borrows the context buffer, so copy the values
		// before the context is freed.
		out[i] = append([]float32(nil), vec...)
	}
	return nil
}

// initEmbedContext creates one context for a group. NCtx covers the
// llama.cpp per-sequence floor, and units is what the device ledger charges.
func (m *llamaModel) initEmbedContext(kv *llamaKV, n, nctx, total, units int) error {
	p := llama.ContextDefaultParams()
	p.Embeddings = 1
	p.NSeqMax = uint32(n)
	p.NCtx = uint32(nctx)
	p.NBatch = uint32(max(total, 1))
	p.NUbatch = p.NBatch
	p.NThreads = int32(min(runtime.GOMAXPROCS(0), 8))
	p.NThreadsBatch = p.NThreads
	if m.offload {
		p.Offload_kqv = 1
		p.OpOffload = 1
	}
	lease, err := m.account.Contexts(units)
	if err != nil {
		return err
	}
	state, err := llama.InitFromModel(m.model, p)
	if err != nil {
		lease.Release()
		return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	kv.lease, kv.state = lease, state
	return nil
}

// poolingType maps the descriptor's GGUF pooling name to llama.cpp's value.
func poolingType(name string) llama.PoolingType {
	switch name {
	case "mean":
		return llama.PoolingTypeMean
	case "cls":
		return llama.PoolingTypeCLS
	case "last":
		return llama.PoolingTypeLast
	}
	return llama.PoolingTypeUnspecified
}

// normalize scales vec to unit length and reports false for a zero vector.
func normalize(vec []float32) bool {
	var sum float64
	for _, v := range vec {
		sum += float64(v) * float64(v)
	}
	if sum == 0 {
		return false
	}
	scale := float32(1 / math.Sqrt(sum))
	for i := range vec {
		vec[i] *= scale
	}
	return true
}

// Use the native vocabulary for adapters that require it and
// only interpret control markers in the trusted portions of the template.
func (m *llamaModel) encodeNative(parts []tokenizer.Segment, addBOS bool) ([]int, error) {
	var ids []int
	for _, part := range parts {
		if part.Text == "" {
			continue
		}
		tokens := llama.Tokenize(m.vocab, part.Text, addBOS && len(ids) == 0, part.Special)
		if len(tokens) == 0 {
			return nil, errors.New("empty tokenization for nonempty segment")
		}
		for _, token := range tokens {
			ids = append(ids, int(token))
		}
	}
	return ids, nil
}

func (m *llamaModel) initContext(kv *llamaKV, n, batch int) error {
	p := llama.ContextDefaultParams()
	p.Offload_kqv = 0
	p.OpOffload = 0
	if m.offload {
		p.Offload_kqv = 1
		p.OpOffload = 1
	}
	if m.kvType.Quantized() {
		// K and V share the configured type. llama.cpp requires flash
		// attention for a quantized V cache; AUTO enables it on backends
		// that support it and InitFromModel reports the rest.
		kind := ggmlKVType(m.kvType)
		p.TypeK, p.TypeV = kind, kind
		p.FlashAttentionType = llama.FlashAttentionTypeAuto
	}
	p.NSeqMax = uint32(n)
	p.NCtx = uint32(m.Window * n)
	p.NBatch = uint32(batch)
	p.NUbatch = p.NBatch
	p.NThreads = int32(min(runtime.GOMAXPROCS(0), 8))
	p.NThreadsBatch = p.NThreads

	lease, err := m.account.Contexts(n)
	if err != nil {
		return err
	}
	started := time.Now()
	state, err := llama.InitFromModel(m.model, p)
	logStage(m.timing, "context_create", time.Since(started))
	if err != nil {
		lease.Release()
		if m.kvType.Quantized() {
			return fmt.Errorf("%w: %v (a %s KV cache requires flash attention support on this backend)", contracts.ErrBackend, err, m.kvType)
		}
		return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	if n > 1 && (llama.NSeqMax(state) < uint32(n) || llama.NCtxSeq(state) < uint32(m.Window)) {
		llama.Free(state)
		lease.Release()
		return fmt.Errorf("%w: insufficient context per sequence", contracts.ErrBackend)
	}
	kv.lease, kv.state = lease, state
	return nil
}

// ggmlKVType maps the configured KV type to llama.cpp's storage type.
func ggmlKVType(t model.KVType) llama.GGMLType {
	switch t {
	case model.KVTypeQ8_0:
		return llama.GGMLTypeQ8_0
	case model.KVTypeQ4_0:
		return llama.GGMLTypeQ4_0
	}
	return llama.GGMLTypeF16
}

func renderNative(name string, input []tpl.Message) (string, error) {
	msgs := make([]llama.ChatMessage, len(input))
	for i, m := range input {
		if strings.IndexByte(m.Content, 0) >= 0 {
			return "", errors.New("NUL in chat content")
		}
		msgs[i] = llama.NewChatMessage(m.Role, m.Content)
	}
	buf := make([]byte, 4096)
	n := llama.ChatApplyTemplate(name, msgs, true, buf)
	if n >= int32(len(buf)) && n <= tpl.MaxBytes {
		buf = make([]byte, int(n)+1)
		n = llama.ChatApplyTemplate(name, msgs, true, buf)
	}
	if n <= 0 || int(n) >= len(buf) {
		return "", errors.New("llama.cpp could not render template")
	}
	return string(buf[:n]), nil
}

// logStage reports a lazy load-time stage at debug, or at info when the
// runtime was started with -timing. It mirrors the runtime's model_stage
// records so one filter sees the whole cold start.
func logStage(timing bool, name string, d time.Duration) {
	level := applog.LevelDebug
	if timing {
		level = applog.LevelInfo
	}
	applog.Log(context.Background(), level, "model_stage", "stage", name, "duration_ms", float64(d)/1e6)
}
