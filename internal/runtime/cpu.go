package runtime

import (
	"context"
	"errors"
	"net/http"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/goinfer"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

// CPU runs a trusted GGUF checkpoint without a native runtime.
// Close it after all requests have drained.
type CPU struct {
	engine   *goinfer.Engine
	endpoint *endpoint
}

func OpenCPU(path string) (*CPU, error) {
	return OpenCPUWithOptions(path, CPUOptions{})
}

func OpenCPUWithOptions(path string, opts CPUOptions) (*CPU, error) {
	spec, err := model.ResolveConfigured(path, false, nil, opts.resolveOptions())
	if err != nil {
		return nil, err
	}
	if err := model.AttachTokens(path, &spec); err != nil {
		return nil, err
	}
	return loadCPU(path, spec, opts)
}

func loadCPU(path string, spec model.Spec, opts CPUOptions) (*CPU, error) {
	opts, err := opts.resolve(spec)
	if err != nil {
		return nil, err
	}

	if opts.Backend == "llama" {
		return nil, errors.New("use Open for llama")
	}

	started := time.Now()
	engine, err := goinfer.Load(path, spec, opts.config())
	if err != nil {
		return nil, err
	}
	opts.stage("native_load", time.Since(started), false)
	started = time.Now()
	ep, err := newEndpoint(&engine.Engine, opts)
	if err != nil {
		engine.Close()
		return nil, err
	}
	opts.stage("endpoint", time.Since(started), false)
	return &CPU{engine: engine, endpoint: ep}, nil
}

func (m *CPU) Capabilities() Capabilities { return m.endpoint.caps }

func (m *CPU) Chat(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
	return m.endpoint.run(ctx, msgs, opt, emit, contracts.SessionRequest{})
}

func (m *CPU) ID() string { return m.engine.Chat.ID }

func (m *CPU) Close() error { return m.endpoint.close() }

func (m *CPU) Handler() http.Handler { return modelHandler(map[string]*endpoint{m.ID(): m.endpoint}) }
