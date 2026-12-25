package runtime

import (
	"errors"
	"fmt"
	goruntime "runtime"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgo"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

// BackendMLX is CPUOptions.Backend for an MLX safetensors directory.
const BackendMLX = "mlx"

// mlxPlatform reports whether this process may load the MLX runtime. MLX is
// provisioned for Apple Silicon only; tests replace it to drive the Linux
// CPU reference build.
var mlxPlatform = func() bool { return goruntime.GOOS == "darwin" && goruntime.GOARCH == "arm64" }

// errMLXPlatform is the ErrUnsupported cause for the MLX backend off macOS
// arm64.
var errMLXPlatform = fmt.Errorf("%w: the mlx backend runs on macOS with Apple Silicon (darwin/arm64) only, this is %s/%s", ErrUnsupported, goruntime.GOOS, goruntime.GOARCH)

// resolveMLX describes an MLX directory and checks that the Go graph
// implements its architecture, so an unsupported checkpoint fails at
// registration instead of at the first request.
func resolveMLX(path string, opts CPUOptions, pinned bool) (model.Spec, error) {
	// Fail before hashing the weights on a host that cannot load MLX.
	if !mlxPlatform() {
		return model.Spec{}, errMLXPlatform
	}
	if opts.MMProj != "" {
		return model.Spec{}, fmt.Errorf("%w: the mlx backend has no multimodal projector", ErrUnsupported)
	}
	spec, err := model.ResolveMLX(path, pinned, opts.resolveOptions())
	if err != nil {
		if errors.Is(err, model.ErrMLXPinned) {
			return model.Spec{}, fmt.Errorf("%w: %v", ErrUnsupported, err)
		}
		return model.Spec{}, err
	}
	if err := mlxgo.CheckPlan(spec.MLX.Plan); err != nil {
		return model.Spec{}, fmt.Errorf("%w: %v", ErrUnsupported, err)
	}
	return spec, nil
}

// validateMLX narrows the options to what the MLX engine implements: one
// sequence per instance, no KV reuse, no llama.cpp features.
func (o CPUOptions) validateMLX(spec model.Spec) error {
	if spec.MLX == nil {
		return fmt.Errorf("%w: the mlx backend serves an MLX safetensors directory, not a GGUF file", ErrUnsupported)
	}
	if !mlxPlatform() {
		return errMLXPlatform
	}
	if o.Library == "" {
		return errors.New("the mlx backend needs Library: the mlx-c runtime directory installed by setup (lib/mlx/<version>/darwin-arm64) or libmlxc itself")
	}
	if _, err := mlxgo.ParseDevice(o.MLXDevice); err != nil {
		return err
	}
	switch {
	case o.Isolation != nil:
		return fmt.Errorf("%w: isolated workers run llama.cpp; the mlx backend loads in-process", ErrUnsupported)
	case o.Parallel != 1 || o.Sessions != 0 || o.PrefixSlots != 0 || o.Batch:
		return fmt.Errorf("%w: the mlx backend holds one KV cache per instance and requires parallel=1, sessions=0, prefix slots=0 and batching off; add replicas for concurrency", ErrUnsupported)
	case o.Quant != "" && o.Quant != "auto":
		return fmt.Errorf("%w: the mlx backend uses the checkpoint's own quantization", ErrUnsupported)
	case len(o.Adapters) > 0:
		return fmt.Errorf("%w: LoRA adapters require the llama backend", ErrUnsupported)
	}
	return nil
}

// loadMLX loads an MLX directory in this process.
func loadMLX(path string, spec model.Spec, opts CPUOptions) (*endpoint, error) {
	opts, err := opts.resolve(spec)
	if err != nil {
		return nil, err
	}
	started := time.Now()
	engine, err := mlxgo.LoadEngine(path, spec, mlxgo.EngineOptions{Library: opts.Library, Device: opts.MLXDevice, Context: opts.Context})
	if err != nil {
		return nil, err
	}
	opts.stage("native_load", time.Since(started), false)
	ep, err := newEndpoint(&engine.Engine, opts)
	if err != nil {
		engine.Close()
		return nil, err
	}
	return ep, nil
}
