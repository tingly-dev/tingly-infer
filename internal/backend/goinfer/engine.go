package goinfer

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync/atomic"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/townsendmerino/goinfer/decoder"
)

type Engine struct {
	backend.Engine
	Model      *decoder.Model
	deviceBusy atomic.Bool
}

func Load(path string, spec model.Spec, opts backend.Config) (*Engine, error) {
	// Resolve may defer the Go tokenizer for a native built-in renderer;
	// generation still decodes output through it.
	if err := model.AttachTokens(path, &spec); err != nil {
		return nil, err
	}
	base := generation.Prepare(spec, opts.Context, nil)
	quant := opts.Quant
	if quant == "" || quant == "auto" {
		quant = "w8a8"
		if spec.NativeExperts || opts.Backend != "cpu" {
			quant = "w4a8"
		}
	}
	options := decoder.Options{Backend: opts.Backend, KVShareOff: opts.Backend != "cpu" || opts.PrefixCache, Quant: "int8int8", DirectLoad: true, ResidentContext: opts.Context, CPUBatchDecode: decoder.CPUBatchOff}
	if opts.Backend != "cpu" {
		// KVShareOff alone still allows a continuation of an entire slot.
		// The worker has no GPU session identity, so disable that reuse too.
		options.Knobs = &decoder.Knobs{"GOINFER_NO_RESIDENT_REUSE": "1"}
		options.ResidentKVSlots = 1
	}
	if quant != "w8a8" {
		options.Quant = "int4"
		options.EmbedInt4 = quant == "w4a8-head4"
	}
	if spec.NativeExperts {
		if quant != "w4a8" {
			return nil, errors.New("Inkling requires w4a8 with native experts")
		}
		quant = "w4a8-native-experts"
		options.NativeExperts = true
	}
	if opts.Batch {
		options.CPUBatchDecode = decoder.CPUBatchOn
	}
	model, err := decoder.Load(path, options)
	if err != nil {
		return nil, err
	}
	if err := checkBackend(opts.Backend, opts.Context, model.EffectiveBackend(), model.ResidentActive(), model.ResidentContextCap()); err != nil {
		report := model.BackendReport()
		model.Close()
		return nil, fmt.Errorf("%w (%s)", err, report)
	}
	if opts.Batch && !model.EnableCPUBatch(opts.Parallel) {
		model.Close()
		return nil, fmt.Errorf("%s does not support batched CPU decode", spec.ID)
	}

	base.VocabSize = model.Shape().Vocab
	m := &Engine{Model: model}
	base.Decode = m.decodeGo
	m.Engine = backend.Engine{
		Chat: base, Backend: model.EffectiveBackend(), Resident: model.ResidentActive(), Quant: quant, Close: model.Close,
		NewState: func() cache.State { return &State{Session: model.NewSession(min(opts.Context, 128)), model: model} },
	}
	return m, nil
}

type State struct {
	*decoder.Session
	model *decoder.Model
}

func (g *State) Retained() int { return len(g.Tokens()) }

func (*State) Dispose() {}

func (g *State) Match(ids []int) int { return cache.ReusablePrefix(g.Tokens(), ids) }

// Offload serializes the session with decoder.Session.Snapshot. GoInfer
// refuses state it cannot carry (recurrent layers, MLA, multimodal) and
// those sessions are simply dropped on eviction.
func (g *State) Offload(id string) ([]int, []byte, error) {
	tokens := g.Tokens()
	if len(tokens) == 0 {
		return nil, nil, errors.New("no KV to offload")
	}
	data := g.Snapshot(id)
	if data == nil {
		return nil, nil, errors.New("GoInfer cannot snapshot this session")
	}
	return slices.Clone(tokens), data, nil
}

// Restore checks geometry, CRC and model identity in decoder.LoadSession,
// then requires the exact offloaded token sequence.
func (g *State) Restore(id string, tokens []int, data []byte, _ func()) error {
	if g.model == nil || len(g.Tokens()) > 0 {
		return errors.New("restore into a used KV state")
	}
	s, err := g.model.LoadSession(data, id)
	if err != nil {
		return err
	}
	if !slices.Equal(s.Tokens(), tokens) {
		return errors.New("restored KV token mismatch")
	}
	g.Session = s
	return nil
}

func (m *Engine) decodeGo(ctx context.Context, ids []int, limit int, state cache.State, opts generation.Sampling, yield func(sampling.Result) error) (int, error) {
	// A second simultaneous generation on a resident decoder
	// would otherwise silently consume a CPU fallback while the slot is busy.
	if m.Resident {
		if !m.deviceBusy.CompareAndSwap(false, true) {
			return 0, scheduler.ErrBusy
		}
		defer m.deviceBusy.Store(false)
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	generate := m.Model.Generate
	if kv, ok := state.(*State); ok && kv.Session != nil {
		generate = kv.Generate
	}
	// GoInfer keeps its existing path: the goinfer masker for forced calls or
	// prompt parsing for auto. It has no native GBNF sampler, so a grammar is
	// never installed here.
	tokens, gen := generate(ctx, ids, limit, decoder.SamplingParams(opts.Params))

	var err error
	for id := range tokens {
		// Drain even when the consumer cancels, before releasing the slot.
		if err == nil {
			err = ctx.Err()
		}
		if err == nil {
			err = yield(sampling.Result{ID: id})
			if err != nil {
				cancel()
			}
		}
	}
	// GoInfer's Session keeps its token record in step with the KV on
	// cancellation, so a halted generation leaves reusable state.
	if errors.Is(err, contracts.ErrHalt) {
		return gen.PrefillReused, nil
	}
	if err != nil {
		return 0, err
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if err := gen.Err(); err != nil {
		return 0, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	if m.Resident && gen.ResidentDeclined != "" {
		return 0, fmt.Errorf("%w: GPU declined generation: %s", contracts.ErrBackend, gen.ResidentDeclined)
	}
	return gen.PrefillReused, nil
}
