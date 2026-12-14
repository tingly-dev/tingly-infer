package backend

import (
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// Config carries only the resolved execution settings. Queue, policy and
// cache lifetimes stay with the runtime.
type Config struct {
	GPUWeightMiB                                 uint64 // partial offload estimate, zero charges the entire file
	Backend, Quant, Library, GPUDevice, GPUSplit string
	GPULayers, Parallel, Context                 int
	Batch, PrefixCache                           bool
	VRAM                                         *memory.VRAMBudget
}

// Engine is the result of loading a backend. The runtime drains requests and
// disposes every State before closing the engine.
type Engine struct {
	Chat                   *generation.Model
	NewState               func() cache.State
	Close                  func() error
	Backend, Quant, Device string
	Resident               bool
	Account                *memory.Account
	BatchStats             func() *scheduler.BatchStats
}
