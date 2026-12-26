package llamacpp

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/townsendmerino/aikit/v2/gguf"
)

const (
	// DefaultEmbedTokens bounds one native embedding batch when the runtime
	// leaves BatchTokens unset. Texts beyond it are rejected before decoding.
	DefaultEmbedTokens = 1024
	// MaxEmbedInputs bounds the number of texts in one embedding request. The
	// engine splits larger requests into several native calls below.
	MaxEmbedInputs = 2048
	// maxEmbedSeqs is llama.cpp's n_seq_max limit for one context.
	maxEmbedSeqs = 256
	// embedSeqFloor is llama.cpp's minimum number of context positions per
	// sequence. A context of n sequences therefore occupies at least
	// n*embedSeqFloor positions, which the device ledger must charge.
	embedSeqFloor = 256
	// maxEmbedCtx bounds one native context's positions. Larger requests are
	// split across calls so one batch cannot allocate an unbounded KV cache.
	maxEmbedCtx = 8192
	// maxMediaBatch bounds one mtmd helper batch. The helper splits batches
	// larger than the context anyway.
	maxMediaBatch = 2048
	// maxLoRAHeader bounds the LoRA metadata and tensor-info entries read into
	// memory. Adapters are small, so this covers every real file.
	maxLoRAHeader = 32 << 20
)

// errEmptyKV reports a KV state with no decoded tokens or payload to offload.
var errEmptyKV = errors.New("no KV to offload")

// embedGroup returns the end of one native call starting at start, plus its
// token total and longest sequence. A single text always forms a group; the
// engine rejected texts above the batch limit before calling it.
func embedGroup[T any](seqs [][]T, start, tokenLimit int) (end, total, maxLen int) {
	end = start
	for end < len(seqs) {
		length := len(seqs[end])
		nextTotal, nextMax := total+length, max(maxLen, length)
		count := end - start + 1
		// The first sequence is always accepted; one text cannot be split.
		if end > start && (nextTotal > tokenLimit || count > maxEmbedSeqs || count*max(embedSeqFloor, nextMax) > maxEmbedCtx) {
			break
		}
		total, maxLen = nextTotal, nextMax
		end++
	}
	return end, total, maxLen
}

// normalize scales vec to unit length and reports false for a zero vector.
func normalize(vec []float32) bool {
	var sum float64
	for _, v := range vec {
		sum += float64(v) * float64(v)
	}
	if sum == 0 {
		return false
	}
	scale := float32(1 / math.Sqrt(sum))
	for i := range vec {
		vec[i] *= scale
	}
	return true
}

func contains(ids []int, id int) bool {
	for _, v := range ids {
		if v == id {
			return true
		}
	}
	return false
}

// inspectLoRA verifies the pinned digest and the base-model metadata before
// llama.cpp sees the file. llama.cpp validates tensor names and shapes on
// init; the architecture and block count checks turn the common mismatches
// into a specific error instead of a generic native failure.
func inspectLoRA(a backend.LoRA, arch string, blocks uint64) (int64, error) {
	f, err := os.Open(a.Path)
	if err != nil {
		// The recorded failure is returned to API callers and published in
		// /healthz, so it must not disclose the operator's filesystem layout.
		return 0, pathless(err)
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return 0, pathless(err)
	}
	if !st.Mode().IsRegular() {
		return 0, fmt.Errorf("expected a regular GGUF file")
	}
	size := st.Size()
	header := make([]byte, min(size, maxLoRAHeader))
	if _, err = io.ReadFull(f, header); err != nil {
		return size, err
	}
	h := sha256.New()
	h.Write(header)
	if _, err = io.Copy(h, f); err != nil {
		return size, err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != a.SHA256 {
		return size, fmt.Errorf("digest %s does not match pinned %s", got, a.SHA256)
	}
	g, err := gguf.OpenGGUFBytes(header)
	if err != nil {
		return size, fmt.Errorf("invalid GGUF: %w", err)
	}
	defer g.Close()
	if kind, _ := g.Str("general.type"); kind != "adapter" {
		return size, fmt.Errorf("expected general.type adapter, got %q", kind)
	}
	if kind, _ := g.Str("adapter.type"); kind != "lora" {
		return size, fmt.Errorf("expected adapter.type lora, got %q", kind)
	}
	if base, ok := g.Str("general.architecture"); !ok || base != arch {
		return size, fmt.Errorf("base architecture %q does not match model %q", base, arch)
	}
	if blocks > 0 {
		for _, name := range g.Names() {
			if n, ok := blockIndex(name); ok && uint64(n)+1 > blocks {
				return size, fmt.Errorf("targets block %d beyond the model's %d blocks", n, blocks)
			}
		}
	}
	return size, nil
}

// pathless keeps the operation and cause of a file error but drops the path.
func pathless(err error) error {
	var pe *os.PathError
	if errors.As(err, &pe) {
		return fmt.Errorf("%s: %w", pe.Op, pe.Err)
	}
	return err
}

// blockIndex returns N for "blk.N.<...>" tensor names.
func blockIndex(name string) (int, bool) {
	rest, ok := strings.CutPrefix(name, "blk.")
	if !ok {
		return 0, false
	}
	digits, _, ok := strings.Cut(rest, ".")
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(digits)
	return n, err == nil && n >= 0
}

// LayerRatios returns relative weights in device order, defaulting to equal shares.
func LayerRatios(names, ratios string, layers int) ([]float32, error) {
	ids := strings.Split(names, ",")
	if len(ids) == 1 {
		if ratios != "" {
			return nil, errors.New("split requires multiple devices")
		}
		return []float32{1}, nil
	}
	if layers == 0 || layers < -1 {
		return nil, errors.New("multiple devices require explicit GPU offload")
	}
	parts := strings.Split(ratios, ",")
	if ratios != "" && len(parts) != len(ids) {
		return nil, errors.New("one split weight required per device")
	}
	seen := map[string]bool{}
	weights := make([]float32, len(ids))
	var sum float32
	for i, id := range ids {
		if id == "" || strings.TrimSpace(id) != id || seen[id] {
			return nil, fmt.Errorf("empty, invalid or duplicate device %q", id)
		}
		seen[id] = true
		weights[i] = 1
		if ratios != "" {
			n, err := strconv.ParseFloat(parts[i], 32)
			if err != nil || !(n > 0) || math.IsInf(n, 0) {
				return nil, fmt.Errorf("invalid split weight %q", parts[i])
			}
			weights[i] = float32(n)
		}
		next := sum + weights[i]
		if next == sum || math.IsInf(float64(next), 0) {
			return nil, errors.New("split weights out of range")
		}
		sum = next
	}
	return weights, nil
}

// ValidSplitMode accepts the resolved llama.cpp multi-device modes: layer
// (default), row and tensor. Row and tensor splitting are llama.cpp's own
// implementations; Infer only selects them. The runtime resolves the "auto"
// policy before Load.
func ValidSplitMode(mode string) bool {
	return mode == "" || mode == "layer" || mode == "row" || mode == "tensor"
}
