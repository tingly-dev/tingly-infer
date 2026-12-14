package goinfer

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/catalog"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/device"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/townsendmerino/goinfer/decoder"
)

type Engine struct {
	backend.Engine
	Model      *decoder.Model
	deviceBusy atomic.Bool
}

func Load(path, id string, opts backend.Config) (*Engine, error) {
	base, err := generation.Prepare(path, id, opts.Context, nil)
	if err != nil {
		return nil, err
	}
	quant := opts.Quant
	if quant == "" || quant == "auto" {
		quant = "w8a8"
		if id == catalog.InklingID || opts.Backend != "cpu" {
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
	if id == catalog.InklingID {
		if quant != "w4a8" {
			return nil, errors.New("Inkling requires w4a8 with native experts")
		}
		quant = "w4a8-native-experts"
		if base.Template.Name() != "inkling2" {
			return nil, errors.New("expected Inkling 2 template")
		}
		options.NativeExperts = true
	}
	if opts.Batch {
		options.CPUBatchDecode = decoder.CPUBatchOn
	}
	model, err := decoder.Load(path, options)
	if err != nil {
		return nil, err
	}
	if err := device.Check(opts.Backend, opts.Context, model.EffectiveBackend(), model.ResidentActive(), model.ResidentContextCap()); err != nil {
		report := model.BackendReport()
		model.Close()
		return nil, fmt.Errorf("%w (%s)", err, report)
	}
	if opts.Batch && !model.EnableCPUBatch(opts.Parallel) {
		model.Close()
		return nil, fmt.Errorf("%s does not support batched CPU decode", id)
	}

	base.VocabSize = model.Shape().Vocab
	m := &Engine{Model: model}
	base.Decode = m.decodeGo
	m.Engine = backend.Engine{
		Chat: base, Backend: model.EffectiveBackend(), Resident: model.ResidentActive(), Quant: quant, Close: model.Close,
		NewState: func() cache.State { return State{model.NewSession(min(opts.Context, 128))} },
	}
	return m, nil
}

type State struct{ *decoder.Session }

func (g State) Retained() int       { return len(g.Tokens()) }
func (State) Dispose()              {}
func (g State) Match(ids []int) int { return cache.ReusablePrefix(g.Tokens(), ids) }

func (m *Engine) decodeGo(ctx context.Context, ids []int, limit int, state cache.State, params decoder.SamplingParams, yield func(int) error) (int, error) {
	// Direct Go callers bypass the HTTP semaphore. A second GPU request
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
	if kv, ok := state.(State); ok && kv.Session != nil {
		generate = kv.Generate
	}
	tokens, gen := generate(ctx, ids, limit, params)

	var err error
	for id := range tokens {
		// Drain even when the consumer cancels, before releasing the slot.
		if err == nil {
			err = ctx.Err()
		}
		if err == nil {
			err = yield(id)
			if err != nil {
				cancel()
			}
		}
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
