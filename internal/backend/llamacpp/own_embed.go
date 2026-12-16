package llamacpp

import (
	"context"
	"errors"
	"fmt"
	"runtime"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// setupEmbedding prepares the pooled-embedding surface on the self-owned
// binding. It mirrors the yzma loader: the checkpoint must declare a supported
// pooling type, llama.cpp's output width is authoritative, and an encoder-only
// checkpoint runs through llama_encode.
func (m *ownModel) setupEmbedding(spec model.Spec, opts backend.Config) error {
	if spec.Pooling == "" {
		return errors.New("embedding model has no supported pooling type")
	}
	out, err := m.model.NEmbdOut()
	if err != nil {
		return err
	}
	if spec.EmbeddingOnly && spec.EmbeddingDim > 0 && spec.EmbeddingDim != out {
		return fmt.Errorf("GGUF embedding length %d does not match llama.cpp output width %d", spec.EmbeddingDim, out)
	}
	m.embedding, m.pooling, m.embedDim = true, spec.Pooling, out
	// A chat model keeps its descriptor truthful when the two disagree.
	m.Model.EmbeddingDim = out
	m.embedTokens = opts.BatchTokens
	if !spec.EmbeddingOnly && opts.Batch && m.embedTokens < DefaultEmbedTokens {
		// Chat batching may set a small step; embeddings keep the default
		// budget so a normal text fits one native call.
		m.embedTokens = DefaultEmbedTokens
	}
	if m.embedTokens <= 0 {
		m.embedTokens = DefaultEmbedTokens
	}
	// Encoder-only checkpoints (no decoder tensors) must run through
	// llama_encode; the descriptor already established that absence.
	m.encoder = spec.EmbeddingOnly
	return nil
}

// Embed tokenizes each text with the model's own special tokens (for example
// [CLS]/[SEP] for BERT) and pools one vector per sequence. Requests larger
// than one safe native call are split into several calls, so BatchTokens
// bounds each call's tokens while the sequence count and context positions
// stay within llama.cpp's limits. Vectors are L2-normalised, as
// sentence-transformers does for the mean, cls and last pooling modes.
// Inputs are used verbatim: Infer never adds instruction prefixes.
func (m *ownModel) Embed(ctx context.Context, texts []string) (backend.Embeddings, error) {
	if err := ctx.Err(); err != nil {
		return backend.Embeddings{}, err
	}
	if len(texts) == 0 {
		return backend.Embeddings{}, errors.New("embedding input is empty")
	}
	if len(texts) > MaxEmbedInputs {
		return backend.Embeddings{}, fmt.Errorf("embedding input has %d texts, limit %d", len(texts), MaxEmbedInputs)
	}
	seqs := make([][]int32, len(texts))
	total := 0
	for i, text := range texts {
		toks, err := m.model.Tokenize(text, true, false)
		if err != nil {
			return backend.Embeddings{}, fmt.Errorf("text %d: %w", i, err)
		}
		if len(toks) == 0 {
			return backend.Embeddings{}, fmt.Errorf("text %d tokenized to no tokens", i)
		}
		if len(toks) > m.window {
			return backend.Embeddings{}, fmt.Errorf("text %d has %d tokens, context is %d", i, len(toks), m.window)
		}
		if len(toks) > m.embedTokens {
			return backend.Embeddings{}, fmt.Errorf("text %d has %d tokens, batch limit %d", i, len(toks), m.embedTokens)
		}
		total += len(toks)
		seqs[i] = toks
	}
	out := backend.Embeddings{Vectors: make([][]float32, len(texts)), Tokens: total}
	for start := 0; start < len(seqs); {
		end, groupTokens, groupMax := embedGroup(seqs, start, m.embedTokens)
		if err := m.embedSeqs(ctx, seqs[start:end], groupTokens, groupMax, out.Vectors[start:end]); err != nil {
			return backend.Embeddings{}, err
		}
		// One native encode is real progress: a supervised worker forwards
		// this tick to the host so a long batch is not mistaken for a hang.
		observe.From(ctx).Step()
		start = end
	}
	return out, nil
}

// embedSeqs runs one native embedding call and fills out in sequence order.
func (m *ownModel) embedSeqs(ctx context.Context, seqs [][]int32, total, maxLen int, out [][]float32) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	// llama.cpp floors n_ctx per sequence at 256 positions and rounds the
	// total up. Request that shape explicitly so the context and the ledger
	// agree.
	nctx := len(seqs) * max(embedSeqFloor, maxLen)
	units := max(1, (nctx+m.window-1)/m.window)
	p, err := m.lib.DefaultContextParams()
	if err != nil {
		return err
	}
	p.Embeddings = true
	p.NSeqMax = uint32(len(seqs))
	p.NCtx = uint32(nctx)
	p.NBatch = uint32(max(total, 1))
	p.NUbatch = p.NBatch
	p.NThreads = int32(min(runtime.GOMAXPROCS(0), 8))
	p.NThreadsBatch = p.NThreads
	// Match the yzma path: a device-resident model also keeps KQV and host ops
	// on the device. A CPU load leaves both off so a GPU-capable build cannot
	// move work the VRAM account is not tracking.
	p.OffloadKQV = m.offload
	p.OpOffload = m.offload
	lease, err := m.account.Contexts(units)
	if err != nil {
		return err
	}
	state, err := m.lib.NewContext(m.model, p)
	if err != nil {
		lease.Release()
		return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	defer func() {
		state.Free()
		lease.Release()
	}()
	pooling := state.PoolingType()
	if pooling == llamabind.PoolingTypeNone || pooling == llamabind.PoolingTypeUnspecified || pooling != ownPoolingType(m.pooling) {
		return fmt.Errorf("%w: model context pooling %d does not match %s", contracts.ErrBackend, pooling, m.pooling)
	}
	batch, err := m.lib.NewBatch(total)
	if err != nil {
		return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	defer batch.Free()
	for i, toks := range seqs {
		for j, tok := range toks {
			// The output flag on the last token of each sequence asks
			// llama.cpp to pool that sequence.
			if err := batch.Add(tok, int32(j), int32(i), j == len(toks)-1); err != nil {
				return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
			}
		}
	}
	if m.encoder {
		err = state.Encode(batch)
	} else {
		err = state.Decode(batch)
	}
	if err != nil {
		return fmt.Errorf("%w: embed: %v", contracts.ErrBackend, err)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	for i := range seqs {
		vec, err := state.EmbeddingsSeq(int32(i), m.embedDim)
		if err != nil || len(vec) != m.embedDim {
			return fmt.Errorf("%w: embedding %d (%v)", contracts.ErrBackend, i, err)
		}
		if !normalize(vec) {
			return fmt.Errorf("%w: embedding %d has zero norm", contracts.ErrBackend, i)
		}
		// The binding copies the context buffer, but copy again so the vector
		// never aliases a context the caller may still hold.
		out[i] = append([]float32(nil), vec...)
	}
	return nil
}

// ownPoolingType maps the descriptor's GGUF pooling name to the binding's
// value.
func ownPoolingType(name string) llamabind.PoolingType {
	switch name {
	case "mean":
		return llamabind.PoolingTypeMean
	case "cls":
		return llamabind.PoolingTypeCls
	case "last":
		return llamabind.PoolingTypeLast
	}
	return llamabind.PoolingTypeUnspecified
}
