package mlxgo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/mlx"
)

// Device names accepted by EngineOptions.Device.
const (
	DeviceGPU = "gpu"
	DeviceCPU = "cpu"
)

// EngineOptions configures LoadEngine.
type EngineOptions struct {
	// Library is the trusted mlx-c runtime: libmlxc itself or the directory
	// holding it (for example the setup-installed lib/mlx/<version>/<target>).
	Library string
	// Device is "gpu" (Metal, the default) or "cpu".
	Device string
	// Context is the token window the generation layer enforces.
	Context int
}

// sequence is the part of Model the engine drives; tests substitute a fake.
type sequence interface {
	Prefill([]int32) ([]float32, error)
	Step(int32) ([]float32, error)
	Close() error
}

// Engine serves one MLX model directory through the shared generation layer.
// The Go graph holds one KV cache, so an engine decodes one sequence at a
// time; the runtime enforces parallel=1 and a concurrent call is refused with
// scheduler.ErrBusy rather than corrupting the cache.
type Engine struct {
	backend.Engine
	seq sequence
	eog []int
	// vocab is the tokenizer size. Checkpoints pad the embedding rows above
	// it (Qwen2.5: 151665 tokens, 151936 rows); those ids decode to nothing
	// and are masked before sampling.
	vocab int
	busy  atomic.Bool
}

// LoadEngine opens the mlx-c library, loads the directory's weights onto the
// selected device and wires the generation layer to it.
func LoadEngine(dir string, spec model.Spec, opt EngineOptions) (*Engine, error) {
	if spec.MLX == nil || spec.MLX.Plan == nil {
		return nil, errors.New("MLX engine needs a descriptor from model.ResolveMLX")
	}
	device, err := ParseDevice(opt.Device)
	if err != nil {
		return nil, err
	}
	lib, err := OpenLibrary(opt.Library)
	if err != nil {
		return nil, err
	}
	m, err := Open(dir, Options{Library: lib, Plan: spec.MLX.Plan, Device: device})
	if err != nil {
		return nil, err
	}
	name := DeviceGPU
	if device == mlx.CPU {
		name = DeviceCPU
	}
	return newEngine(m, spec, opt.Context, name), nil
}

func newEngine(seq sequence, spec model.Spec, window int, device string) *Engine {
	base := generation.Prepare(spec, window, nil)
	base.VocabSize = spec.MLX.Plan.Dims.Vocab
	base.Logprobs = true
	e := &Engine{seq: seq, eog: slices.Clone(spec.MLX.EOG), vocab: spec.Tokens.Size()}
	base.Decode = e.decode
	e.Engine = backend.Engine{
		Chat: base, Backend: "mlx", Quant: spec.Quantization, Device: device,
		Resident: device == DeviceGPU, Close: seq.Close,
	}
	return e
}

// ParseDevice maps an option value to an MLX device. Empty selects the GPU.
func ParseDevice(s string) (mlx.Device, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", DeviceGPU, "metal":
		return mlx.GPU, nil
	case DeviceCPU:
		return mlx.CPU, nil
	}
	return mlx.CPU, fmt.Errorf("MLX device must be gpu or cpu, got %q", s)
}

// OpenLibrary opens the process-wide mlx-c binding from a file or a runtime
// directory. MLX allows one library per process; opening the same path again
// returns it.
func OpenLibrary(path string) (*mlx.Library, error) {
	if strings.TrimSpace(path) == "" {
		return nil, errors.New("MLX backend needs Library: the mlx-c runtime directory (setup installs it for darwin/arm64) or libmlxc itself")
	}
	dir := path
	if st, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("MLX library: %w", err)
	} else if !st.IsDir() {
		dir = filepath.Dir(path)
	}
	if err := preloadCore(dir); err != nil {
		return nil, fmt.Errorf("MLX library: load libmlx: %w", err)
	}
	return mlx.Open(path)
}

func (e *Engine) stop(id int, extra []int) bool {
	return slices.Contains(extra, id) || slices.Contains(e.eog, id)
}

// decode runs the prompt through Prefill and samples up to limit tokens with
// the shared internal/sampling sampler. Forced tool calls, structured output and
// thinking budgets arrive as LogitProcessor masks, exactly as on the llama
// path; there is no native grammar, so a lazy grammar stays on prompt parsing.
func (e *Engine) decode(ctx context.Context, ids []int, limit int, _ cache.State, s generation.Sampling, yield func(sampling.Result) error) (int, error) {
	if s.Adapter.Name != "" {
		return 0, fmt.Errorf("%w: MLX has no LoRA adapters", contracts.ErrBackend)
	}
	if len(ids) == 0 {
		return 0, fmt.Errorf("%w: empty prompt", contracts.ErrBackend)
	}
	if !e.busy.CompareAndSwap(false, true) {
		return 0, scheduler.ErrBusy
	}
	defer e.busy.Store(false)
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	params := s.Params
	sampler := sampling.New(params)
	sampler.Observe(ids...)
	prompt := make([]int32, len(ids))
	for i, id := range ids {
		prompt[i] = int32(id)
	}
	trace := observe.From(ctx)
	trace.StartPrefill(len(ids))
	logits, err := e.seq.Prefill(prompt)
	if err != nil {
		return 0, fmt.Errorf("%w: prefill: %v", contracts.ErrBackend, err)
	}
	generated := make([]int, 0, min(limit, 4096))
	for len(generated) < limit {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if len(logits) == 0 {
			return 0, fmt.Errorf("%w: logits unavailable", contracts.ErrBackend)
		}
		if len(generated) == 0 {
			trace.FirstLogits()
		} else {
			trace.Step()
		}
		for i := e.vocab; i < len(logits); i++ {
			logits[i] = float32(math.Inf(-1))
		}
		if params.LogitProcessor != nil {
			params.LogitProcessor(generated, logits)
		}
		info, err := sampler.SampleWithInfo(logits)
		if err != nil {
			return 0, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		if e.stop(info.ID, params.StopIDs) {
			break
		}
		if err := yield(info); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				break
			}
			return 0, err
		}
		generated = append(generated, info.ID)
		if len(generated) == limit {
			break
		}
		if logits, err = e.seq.Step(int32(info.ID)); err != nil {
			return 0, fmt.Errorf("%w: step: %v", contracts.ErrBackend, err)
		}
	}
	return 0, nil
}
