package llamacpp

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"runtime"
	"slices"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// ownModel drives the text-only llama.cpp chat path through the self-owned
// public llama binding. It mirrors the yzma engine's decode loop, dynamic
// batching, KV session state and native grammar. Media, adapters, embeddings,
// KV offload and explicit device placement stay on yzma and are refused at
// load with a clear error.
type ownModel struct {
	*generation.Model
	lib     *llamabind.Library
	model   *llamabind.Model
	steps   *scheduler.Batcher[int32]
	account *memory.Account
	window  int
	kvType  model.KVType
}

// ownUnsupported names every surface the self-owned binding does not cover
// yet. The message names the fallback so an operator can switch back without
// reading release notes.
func ownUnsupported(what string) error {
	return fmt.Errorf("%s is not yet supported with the own llama binding; use -llama-binding=yzma (or runtime.llamaBinding: yzma)", what)
}

func loadOwn(path string, spec model.Spec, opts backend.Config) (*backend.Engine, error) {
	if opts.Library == "" {
		return nil, errors.New("llama requires a trusted library directory")
	}
	switch {
	case opts.Projector != "":
		return nil, ownUnsupported("media input (an mmproj projector)")
	case len(opts.Adapters) > 0:
		return nil, ownUnsupported("LoRA adapters")
	case spec.Embedding || spec.EmbeddingOnly:
		return nil, ownUnsupported("embeddings")
	case spec.Program != nil && spec.Program.Renderer == "llama":
		return nil, ownUnsupported("llama.cpp built-in chat template rendering")
	case opts.GPULayers != 0:
		return nil, ownUnsupported("GPU offload")
	case opts.GPUDevice != "" || opts.GPUSplit != "" || opts.GPUSplitMode != "":
		return nil, ownUnsupported("explicit GPU device placement or split")
	case opts.VRAM != nil || opts.GPUWeightMiB != 0:
		return nil, ownUnsupported("VRAM budgets")
	}
	if opts.Context <= 0 {
		return nil, errors.New("llama context must be positive")
	}
	lib, err := initOwnLlama(opts.Library)
	if err != nil {
		return nil, err
	}
	params, err := lib.DefaultModelParams()
	if err != nil {
		return nil, err
	}
	// The own binding is CPU-only in this migration. Pin zero GPU layers
	// explicitly: on a GPU-capable build the defaults still decide placement,
	// and the runtime has already refused a nonzero gpu-layers setting.
	params.NGpuLayers = 0
	m := &ownModel{lib: lib, window: opts.Context, kvType: opts.KVType}
	gguf, err := lib.LoadModel(path, params)
	if err != nil {
		return nil, err
	}
	vocab, err := gguf.VocabSize()
	if err != nil {
		gguf.Free()
		return nil, err
	}
	if spec.Tokens != nil && vocab < spec.Tokens.Size() {
		gguf.Free()
		return nil, errors.New("llama vocabulary smaller than the tokenizer")
	}
	var encode func([]tokenizer.Segment, bool) ([]int, error)
	if spec.NativeTokenizer {
		encode = m.encodeNative
	}
	m.model = gguf
	m.Model = generation.Prepare(spec, m.window, encode)
	m.Model.VocabSize = vocab
	m.Model.Decode = m.decodeOwn
	m.Model.Logprobs = true
	// Tool calls use llama.cpp's native grammar sampler, both the full grammar
	// for forced calls and the lazy trigger grammar for auto calls.
	m.Model.NativeGrammar = true
	if opts.Batch {
		if err := m.startBatch(opts.Parallel, opts.BatchTokens); err != nil {
			gguf.Free()
			return nil, err
		}
	}
	engine := &backend.Engine{
		Chat: m.Model, Backend: "llama", Quant: "gguf",
		NewState: func() cache.State { return &ownKV{} },
		Close: func() error {
			if m.steps != nil {
				m.steps.Close()
			}
			return gguf.Free()
		},
	}
	if m.steps != nil {
		engine.BatchStats = m.steps.Stats
	}
	// The process-wide library is never closed: the yzma binding or another
	// model may still use it, and llama.cpp has no safe unload while handles
	// exist.
	return engine, nil
}

// encodeNative mirrors the yzma backend: the native vocabulary encodes every
// segment, adding BOS only at the start and parsing special tokens only in
// trusted template segments.
func (m *ownModel) encodeNative(parts []tokenizer.Segment, addBOS bool) ([]int, error) {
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
		for _, token := range tokens {
			ids = append(ids, int(token))
		}
	}
	return ids, nil
}

// decodeOwn is the text decode loop over the self-owned binding. It mirrors
// decodeLlama step for step so the two bindings produce identical greedy
// output and logits on the same library: chunked prefill, the final prompt
// position replayed as a one-token step for persistent KV, the goinfer sampler
// hand-off, optional native grammar masking, cancellation between steps and
// the shared decode batcher.
func (m *ownModel) decodeOwn(ctx context.Context, prompt []int, limit int, stateCache cache.State, sampling generation.Sampling, yield func(decoder.SampleInfo) error) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if sampling.Adapter.Name != "" {
		return 0, ownUnsupported("per-request LoRA adapters")
	}
	ids := make([]int32, len(prompt))
	for i, id := range prompt {
		if id < 0 || id >= m.Model.VocabSize {
			return 0, fmt.Errorf("%w: invalid token", contracts.ErrBackend)
		}
		ids[i] = int32(id)
	}
	kv, persistent := stateCache.(*ownKV)
	var lane *scheduler.Step[int32]
	cached := 0
	if m.steps != nil && !persistent {
		lane = m.steps.Acquire()
		defer m.steps.Release(lane)
	} else {
		if !persistent {
			kv = &ownKV{}
			defer kv.Dispose()
		}
		if kv.state == nil {
			if err := m.initContext(kv, 1, min(m.window, 256)); err != nil {
				return 0, err
			}
		}
		var err error
		cached, err = m.rewind(kv, ids)
		if err != nil {
			return 0, fmt.Errorf("%w: reset KV: %v", contracts.ErrBackend, err)
		}
	}
	ids = ids[cached:]

	// A tool call arrives with a GBNF document compiled for this template.
	// llama.cpp's native sampler enforces it token by token (lazily, when the
	// request carries trigger patterns); if the library rejects the grammar,
	// keep decoding through the prompt parser.
	var grammar *llamabind.Sampler
	var tokenData []llamabind.TokenData
	if sampling.Grammar != "" {
		var g *llamabind.Sampler
		var gerr error
		if len(sampling.Triggers) > 0 {
			g, gerr = m.model.NewGrammarSamplerLazy(sampling.Grammar, "root", sampling.Triggers)
		} else {
			g, gerr = m.model.NewGrammarSampler(sampling.Grammar, "root")
		}
		if gerr != nil || g == nil {
			sum := sha256.Sum256([]byte(sampling.Grammar))
			m.NoteGrammarFailure(fmt.Errorf("llama.cpp rejected the generated grammar %x", sum[:8]))
			if sampling.OnGrammarFallback != nil {
				sampling.OnGrammarFallback()
			}
		} else {
			grammar = g
			defer grammar.Free()
			tokenData = make([]llamabind.TokenData, m.Model.VocabSize)
		}
	}

	params := sampling.SamplingParams
	sampler := decoder.NewSampler(params)
	// Presence and frequency penalties read the history, as in GoInfer's loop.
	sampler.Observe(prompt...)
	generated := make([]int, 0, limit)
	trace := observe.From(ctx)
	trace.StartPrefill(len(ids))
	pos := cached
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
		last := len(ids) == n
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
			logits, err = m.decodeChunk(kv, ids[:n], pos, last)
			if err != nil {
				return 0, err
			}
			if persistent {
				kv.tokens = append(kv.tokens, ids[:n]...)
			}
		}
		pos += n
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
		if grammar != nil {
			// The grammar sampler masks logits for tokens that would break the
			// call; the goinfer sampler still chooses among the rest.
			n := min(len(logits), len(tokenData))
			for i := 0; i < n; i++ {
				tokenData[i] = llamabind.TokenData{ID: int32(i), Logit: logits[i]}
			}
			if err := grammar.Apply(tokenData[:n]); err != nil {
				return 0, fmt.Errorf("%w: grammar sampler: %v", contracts.ErrBackend, err)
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
		ids = []int32{int32(token)}
	}
	return cached, nil
}

// decodeChunk decodes one prompt chunk into the state's reusable batch. The
// batch marks only the final entry for an output row, matching the yzma path.
func (m *ownModel) decodeChunk(kv *ownKV, ids []int32, pos int, wantLogits bool) ([]float32, error) {
	if len(ids) == 0 {
		return nil, nil
	}
	batch, err := m.batch(kv, len(ids))
	if err != nil {
		return nil, err
	}
	batch.Clear()
	for i, id := range ids {
		if err := batch.Add(id, int32(pos+i), 0, i == len(ids)-1); err != nil {
			return nil, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
	}
	if err := kv.state.Decode(batch); err != nil {
		return nil, fmt.Errorf("%w: decode: %v", contracts.ErrBackend, err)
	}
	if !wantLogits {
		return nil, nil
	}
	logits, err := kv.state.Logits(-1)
	if err != nil || len(logits) == 0 {
		return nil, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
	}
	return logits, nil
}

// batch reuses the state's native batch when it is large enough.
func (m *ownModel) batch(kv *ownKV, n int) (*llamabind.Batch, error) {
	if kv.batch != nil && kv.batchCap >= n {
		return kv.batch, nil
	}
	if kv.batch != nil {
		kv.batch.Free()
		kv.batch, kv.batchCap = nil, 0
	}
	b, err := m.lib.NewBatch(n)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	kv.batch, kv.batchCap = b, n
	return b, nil
}

// contextParams mirrors initContext's shape for one bound state.
func (m *ownModel) contextParams(n, batch int) (llamabind.ContextParams, error) {
	p, err := m.lib.DefaultContextParams()
	if err != nil {
		return llamabind.ContextParams{}, err
	}
	p.NSeqMax = uint32(n)
	p.NCtx = uint32(m.window * n)
	p.NBatch = uint32(batch)
	p.NUbatch = p.NBatch
	p.NThreads = int32(min(runtime.GOMAXPROCS(0), 8))
	p.NThreadsBatch = p.NThreads
	// CPU-only migration: never let a GPU-capable build move KQV or host ops
	// to a device that the runtime's (empty) account does not track.
	p.OffloadKQV = false
	p.OpOffload = false
	if m.kvType.Quantized() {
		// K and V share the configured type. llama.cpp requires flash
		// attention for a quantized V cache; AUTO enables it where the
		// backend supports it and NewContext reports the rest.
		kind := ownKVType(m.kvType)
		p.TypeK, p.TypeV = kind, kind
		p.FlashAttnType = llamabind.FlashAttnTypeAuto
	}
	return p, nil
}

// initContext creates the state's native context and charges its device lease.
func (m *ownModel) initContext(kv *ownKV, n, batch int) error {
	p, err := m.contextParams(n, batch)
	if err != nil {
		return err
	}
	lease, err := m.account.Contexts(n)
	if err != nil {
		return err
	}
	state, err := m.lib.NewContext(m.model, p)
	if err != nil {
		lease.Release()
		if m.kvType.Quantized() {
			return fmt.Errorf("%w: %v (a %s KV cache requires flash attention support on this backend)", contracts.ErrBackend, err, m.kvType)
		}
		return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	kv.lease, kv.state = lease, state
	return nil
}

// ownKVType maps the configured KV type to the binding's storage type.
func ownKVType(t model.KVType) llamabind.GgmlType {
	switch t {
	case model.KVTypeQ8_0:
		return llamabind.GgmlTypeQ80
	case model.KVTypeQ4_0:
		return llamabind.GgmlTypeQ40
	}
	return llamabind.GgmlTypeF16
}
