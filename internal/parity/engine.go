// Package parity defines a small engine contract for running the same
// workload through two independent implementations and comparing the results.
//
// The contract sits at the binding boundary: loading a checkpoint, encoding
// text, evaluating prefill/decode batches, reading logits and embeddings,
// multimodal media, LoRA adapters and KV sequence operations. A production
// backend (today the yzma-backed llama.cpp path) implements it as a thin
// adapter; a replacement binding implements the same surface. The harness in
// this package owns the workload and the comparisons so both sides execute
// identical inputs.
package parity

import (
	"context"
	"errors"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

// ErrUnsupported marks an operation an engine cannot provide. The harness
// reports the case as skipped instead of failed so missing local features do
// not hide real regressions.
var ErrUnsupported = errors.New("parity operation unsupported")

// Engine opens one implementation of the contract.
type Engine interface {
	Name() string
	Open(Options) (Model, error)
}

// Adapter is one LoRA adapter and its scale.
type Adapter struct {
	Path  string  `yaml:"path"`
	Scale float32 `yaml:"scale"`
}

// Options fixes one loaded model. The harness runs CPU-only, one sequence at a
// time, so implementations can treat these as the whole configuration.
type Options struct {
	Path       string
	Library    string
	Projector  string
	Context    int
	Threads    int
	KVType     string // "", "f16" or "q8_0"
	Embeddings bool   // load for pooled embeddings rather than chat
	Encoder    bool   // encoder-only checkpoints decode with llama_encode
	Adapters   []Adapter
}

// ModelInfo is a path-free snapshot used in reports and capability checks.
type ModelInfo struct {
	Backend    string
	VocabSize  int
	Context    int
	Embeddings bool
	Media      bool
	Adapters   bool
}

// Model is one loaded checkpoint.
type Model interface {
	Info() ModelInfo

	// Chat runs the production prompt, sampling and streaming path. Temperature
	// zero must be greedy so two engines receive identical decoding inputs.
	Chat(ctx context.Context, messages []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error)

	// Tokenize and Detokenize expose the engine vocabulary directly.
	Tokenize(text string, addBOS, special bool) ([]int, error)
	Detokenize(tokens []int) (string, error)
	IsEOG(token int) bool

	// NewSession creates one sequence with its own KV cache.
	NewSession() (Session, error)

	// Embed returns one normalized vector per text.
	Embed(ctx context.Context, texts []string) ([][]float32, error)

	Close() error
}

// MediaModel is implemented by engines that can evaluate media input with a
// multimodal projector. Prompt uses "{{media}}" where the engine should insert
// its model-specific media marker. Engines that only support a subset return
// ErrUnsupported for the formats they cannot read.
type MediaModel interface {
	Answer(ctx context.Context, prompt string, files []string, maxTokens int) (string, error)
}

// Session is one sequence's KV state. Positions advance with every Prefill and
// Decode call. Logits returns a copy of the row produced by the most recent
// evaluation, so it stays valid across later calls.
type Session interface {
	Prefill(tokens []int) error
	Decode(token int) error
	Logits() ([]float32, error)
	Truncate(n int) error
	Clear() error
	Position() int
	Close() error
}

// OffloadSession is implemented by sessions that can copy their sequence KV
// out and back through the binding's sequence-state interface. The harness
// closes the source session before restoring, so the state must come entirely
// from the payload, like an evicted entry restored from host RAM.
type OffloadSession interface {
	Save() ([]byte, error)
	Restore(data []byte) error
}
