package llamacpp

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/hybridgroup/yzma/pkg/mtmd"
	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/ggml"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// yzma stores process-wide function pointers. Pin one trusted library for
// the process lifetime. Each model and each inference context is freed separately.
var libraries struct {
	sync.Mutex
	path string
	err  error
}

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
	if dir == "" {
		return errors.New("llama requires a trusted library directory")
	}
	path, err := filepath.Abs(dir)
	if err != nil {
		return err
	}
	if st, err := os.Stat(path); err != nil || !st.IsDir() {
		return errors.New("invalid llama library directory")
	}
	libraries.Lock()
	defer libraries.Unlock()
	if libraries.path != "" {
		if libraries.path != path {
			return errors.New("cannot switch llama libraries in a running process")
		}
		return libraries.err
	}
	libraries.path = path
	// Refuse a second, different ggml build in this process: the linker
	// shares it by SONAME with any engine already loaded.
	libraries.err = ggml.Guard("llama", path, func() error {
		if err := llama.Load(path); err != nil {
			return err
		}
		return llama.Init()
	})
	return libraries.err
}

type llamaModel struct {
	steps *scheduler.Batcher[llama.Token]
	*generation.Model
	account *memory.Account
	offload bool
	model   llama.Model
	vocab   llama.Vocab
	mtmd    mtmd.Context
}

func Load(path string, spec model.Spec, opts backend.Config) (*backend.Engine, error) {
	m := &llamaModel{}
	var encode func([]tokenizer.Segment, bool) ([]int, error)
	if spec.NativeTokenizer {
		encode = m.encodeNative
	}
	chat := generation.Prepare(spec, opts.Context, encode)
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
	m.VocabSize = int(llama.VocabNTokens(m.vocab))
	if m.VocabSize < spec.Tokens.Size() {
		llama.ModelFree(model)
		weights.Release()
		return nil, errors.New("llama vocabulary smaller than the tokenizer")
	}
	if weights != nil {
		m.account = weights.Account()
	}
	m.offload = device != ""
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
		if !mtmd.SupportVision(ctx) {
			mtmd.Free(ctx)
			llama.ModelFree(model)
			weights.Release()
			return nil, errors.New("projector has no vision encoder")
		}
		m.mtmd = ctx
		m.MediaDecode = m.decodeMedia
		m.Vision = true
		// Vision prompts must follow the checkpoint's own template: the
		// adapter metadata often falls back to a generic ChatML that lacks
		// the image/utterance markers this model was trained with. Text-only
		// prompts keep the adapter rendering so tools and reasoning survive.
		if template := llama.ModelChatTemplate(model, ""); template != "" {
			chat.MediaProgram = &tpl.Program{Renderer: "llama"}
			chat.MediaRender = func(input []tpl.Message) (string, error) { return renderNative(template, input) }
		}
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
		Chat: chat, Backend: "llama", Device: device, Quant: "gguf", Account: m.account,
		NewState: func() cache.State { return &llamaKV{} },
		Close: func() error {
			if m.steps != nil {
				m.steps.Close()
			}
			if m.mtmd != 0 {
				mtmd.Free(m.mtmd)
			}
			llama.ModelFree(model)
			weights.Release()
			return nil
		},
	}
	if m.steps != nil {
		engine.BatchStats = m.steps.Stats
	}
	if measure != nil {
		// Includes weights and the shared batch context, not lazily created KV.
		engine.Memory = measure()
	}
	return engine, nil
}

func (m *llamaModel) decodeLlama(ctx context.Context, prompt []int, limit int, stateCache cache.State, params decoder.SamplingParams, yield func(decoder.SampleInfo) error) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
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
	if m.steps != nil && !persistent {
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
		}
		if err := kv.applyPending(); err != nil {
			return 0, fmt.Errorf("%w: restore KV: %v", contracts.ErrBackend, err)
		}
		var err error
		cached, err = kv.rewind(ids)
		if err != nil {
			return 0, fmt.Errorf("%w: reset KV: %v", contracts.ErrBackend, err)
		}
	}
	ids = ids[cached:]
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
		info, err := sampler.SampleWithInfo(logits)
		if err != nil {
			return 0, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		token := info.ID
		if slices.Contains(params.StopIDs, token) || llama.VocabIsEOG(m.vocab, llama.Token(token)) {
			break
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
	state, err := llama.InitFromModel(m.model, p)
	if err != nil {
		lease.Release()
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
