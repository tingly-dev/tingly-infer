package model

import (
	"fmt"
	"io"
	"os"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// Descriptor is the bounded-header metadata capacity planning needs. It
// deliberately omits the file digest, tokenizer and template, so a
// multi-gigabyte checkpoint can be described without hashing or paging in its
// weights. Sizes and geometry are not trusted identities; call Resolve when
// the content digest matters.
type Descriptor struct {
	Name          string
	Architecture  string
	Quantization  string
	FileType      uint64
	Context       int
	FileBytes     int64
	KV            KVGeometry
	EmbeddingOnly bool
	// Weights is the tensor table for exact device demand; nil when the
	// header could not be sized.
	Weights *Weights
	// Experts, ExpertsUsed and Hadamard mirror Info: expert_count,
	// expert_used_count and prism.hadamard.version, zero when absent.
	Experts, ExpertsUsed, Hadamard uint64
}

// Describe reads at most 32 MiB of the GGUF header and returns the architecture,
// context window and exact KV geometry. It validates the same header fields as
// Resolve, but does not stream the rest of the file.
func Describe(path string) (Descriptor, error) {
	f, err := os.Open(path)
	if err != nil {
		return Descriptor{}, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return Descriptor{}, err
	}
	if !st.Mode().IsRegular() {
		return Descriptor{}, fmt.Errorf("expected a regular GGUF file: %s", path)
	}
	if st.Size() == 0 {
		return Descriptor{}, fmt.Errorf("empty GGUF file: %s", path)
	}
	header := make([]byte, min(st.Size(), maxHeader))
	if _, err = io.ReadFull(f, header); err != nil {
		return Descriptor{}, err
	}
	g, err := gguf.OpenGGUFBytes(header)
	if err != nil {
		return Descriptor{}, fmt.Errorf("invalid GGUF or header exceeds 32 MiB: %w", err)
	}
	defer g.Close()
	if kind, ok := g.Str("general.type"); ok && kind != "model" {
		return Descriptor{}, fmt.Errorf("expected a model, got %q", kind)
	}
	if shards, _ := g.Uint("split.count"); shards > 1 {
		return Descriptor{}, fmt.Errorf("split GGUF is unsupported")
	}
	arch, _ := g.Str("general.architecture")
	name, _ := g.Str("general.name")
	limit, _ := g.Uint(arch + ".context_length")
	dims, _ := g.Dims("token_embd.weight")
	poolRaw, hasPool := g.Uint(arch + ".pooling_type")
	_, embedding := poolingName(poolRaw, hasPool)
	// Match Resolve's decoder test: encoder families have no causal decoder
	// even when they carry attention-normalisation tensors.
	decoder := !encoderArch(arch) && g.Has("blk.0.attn_norm.weight")
	if len(arch) == 0 || len(arch) > 128 || len(name) > 512 || limit < 128 || limit > 1<<31-1 || len(dims) != 2 || dims[0] < 1 || dims[1] < 1 || !decoder && !embedding {
		return Descriptor{}, fmt.Errorf("missing or invalid architecture, context length or decoder tensors")
	}
	weights, _ := ReadWeights(header, uint64(st.Size()), arch)
	return Descriptor{
		Weights:       weights,
		Name:          name,
		Architecture:  arch,
		Quantization:  quantization(g),
		FileType:      func() uint64 { v, _ := g.Uint("general.file_type"); return v }(),
		Context:       int(limit),
		FileBytes:     st.Size(),
		KV:            geometry(g, arch),
		EmbeddingOnly: embedding && !decoder,
		Experts:       func() uint64 { v, _ := g.Uint(arch + ".expert_count"); return v }(),
		ExpertsUsed:   func() uint64 { v, _ := g.Uint(arch + ".expert_used_count"); return v }(),
		Hadamard:      func() uint64 { v, _ := g.Uint("prism.hadamard.version"); return v }(),
	}, nil
}
