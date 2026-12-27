package model

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer/gguf"
)

// Weights summarises a GGUF tensor table for device planning. Sizes are the
// bytes each tensor occupies in the file, which is what llama.cpp copies into
// a device buffer. They follow llama.cpp's layer assignment
// (llama_model::load_tensors): token embeddings form the input layer and
// always stay in host memory; blk.N.* tensors form repeating layer N; the
// output head and final norm form layer n_layer, the first layer a partial
// offload moves to a device. A checkpoint without output.weight ties the head
// to token_embd, which llama.cpp loads a second time into the output layer.
type Weights struct {
	// Embedding is the input layer (token_embd.*), kept on the host.
	Embedding uint64 `json:"embedding_bytes"`
	// Output is the output layer: output.*, output_norm.*, or the tied
	// token embedding duplicated into the output layer.
	Output uint64 `json:"output_bytes"`
	// Blocks holds one entry per repeating layer, index = layer.
	Blocks []BlockWeights `json:"blocks"`
	// Other is every tensor outside those groups (for example rope_freqs);
	// planning charges it with the output layer.
	Other uint64 `json:"other_bytes"`
	// Tied reports that Output includes the duplicated token embedding.
	Tied bool `json:"tied"`
	// Vocab, Embd and FeedForward are the dimensions the compute-buffer
	// estimate uses: rows and width of token_embd and the FFN width.
	Vocab, Embd, FeedForward, Heads uint64
}

// BlockWeights is one repeating layer, split by role.
type BlockWeights struct {
	Attention uint64 `json:"attention_bytes"`
	// FFN holds dense and shared-expert feed-forward tensors.
	FFN uint64 `json:"ffn_bytes"`
	// Experts holds routed MoE expert tensors (ffn_*_exps).
	Experts uint64 `json:"experts_bytes"`
	// Other is norms, routers and anything else in the block.
	Other uint64 `json:"other_bytes"`
}

// Total is the layer's weight bytes.
func (b BlockWeights) Total() uint64 { return b.Attention + b.FFN + b.Experts + b.Other }

// BlockBytes returns each repeating layer's total weight bytes.
func (w *Weights) BlockBytes() []uint64 {
	if w == nil {
		return nil
	}
	out := make([]uint64, len(w.Blocks))
	for i, b := range w.Blocks {
		out[i] = b.Total()
	}
	return out
}

// OutputBytes is the output layer as placement charges it, including tensors
// outside the known groups.
func (w *Weights) OutputBytes() uint64 {
	if w == nil {
		return 0
	}
	return w.Output + w.Other
}

// DeviceBytes is every weight byte a full offload places on devices: all
// repeating layers plus the output layer. The input layer stays on the host.
func (w *Weights) DeviceBytes() uint64 {
	if w == nil {
		return 0
	}
	n := w.OutputBytes()
	for _, b := range w.Blocks {
		n += b.Total()
	}
	return n
}

// LayeredBytes is the weight bytes llama.cpp places on devices for
// n_gpu_layers = n: the output layer and the last n-1 repeating layers.
// n beyond the layer count means a full offload; n <= 0 means none.
func (w *Weights) LayeredBytes(n int) uint64 {
	if w == nil || n <= 0 {
		return 0
	}
	if n > len(w.Blocks) {
		return w.DeviceBytes()
	}
	total := w.OutputBytes()
	for _, b := range w.Blocks[len(w.Blocks)-(n-1):] {
		total += b.Total()
	}
	return total
}

type tensorInfo struct {
	name   string
	dims   []uint64
	typ    gguf.Type
	offset uint64
	size   uint64 // zero until resolved
}

var errTensorTable = errors.New("GGUF tensor table")

// ReadWeights parses the tensor table of a GGUF header (the bytes up to the
// tensor data, at most the 32 MiB Resolve reads) without touching tensor
// data. fileSize is the whole file's size and sizes the last tensor when its
// type is unknown; zero means unknown. arch selects the FFN width key.
func ReadWeights(header []byte, fileSize uint64, arch string) (*Weights, error) {
	ffKey, headsKey := arch+".feed_forward_length", arch+".attention.head_count"
	g, err := gguf.Read(bytes.NewReader(header), int64(len(header)), gguf.Options{
		Limit: int64(len(header)),
		Keep:  func(k string) bool { return k == ffKey || k == headsKey },
	})
	if err != nil {
		return nil, fmt.Errorf("%w: %v", errTensorTable, err)
	}
	// Per-layer widths are arrays: keep the widest layer.
	w := &Weights{FeedForward: maxUint(g.Metadata[ffKey]), Heads: maxUint(g.Metadata[headsKey])}
	tensors := make([]tensorInfo, len(g.Tensors))
	for i, t := range g.Tensors {
		tensors[i] = tensorInfo{name: t.Name, dims: t.Dims, typ: t.Type, offset: t.Offset}
	}
	if err := sizeTensors(tensors, fileSize, g.DataOffset); err != nil {
		return nil, err
	}
	tied := true
	for _, t := range tensors {
		switch {
		case strings.HasPrefix(t.name, "token_embd."):
			w.Embedding += t.size
			if t.name == "token_embd.weight" && len(t.dims) == 2 {
				w.Embd, w.Vocab = t.dims[0], t.dims[1]
			}
		case strings.HasPrefix(t.name, "output.") || strings.HasPrefix(t.name, "output_norm."):
			w.Output += t.size
			if t.name == "output.weight" {
				tied = false
			}
		case strings.HasPrefix(t.name, "blk."):
			rest := t.name[len("blk."):]
			dot := strings.IndexByte(rest, '.')
			n, err := strconv.Atoi(rest[:max(dot, 0)])
			if dot <= 0 || err != nil || n < 0 || n > 65534 {
				w.Other += t.size
				continue
			}
			for len(w.Blocks) <= n {
				w.Blocks = append(w.Blocks, BlockWeights{})
			}
			b := &w.Blocks[n]
			role := rest[dot+1:]
			switch {
			case strings.Contains(role, "_exps"):
				b.Experts += t.size
			case strings.HasPrefix(role, "ffn_") && !strings.HasPrefix(role, "ffn_norm") && !strings.HasPrefix(role, "ffn_gate_inp"):
				b.FFN += t.size
			case strings.HasPrefix(role, "attn_") && !strings.HasPrefix(role, "attn_norm"):
				b.Attention += t.size
			default:
				b.Other += t.size
			}
		default:
			w.Other += t.size
		}
	}
	if tied {
		w.Tied = true
		for _, t := range tensors {
			if t.name == "token_embd.weight" {
				w.Output += t.size
			}
		}
	}
	if len(w.Blocks) == 0 {
		return nil, fmt.Errorf("%w: no repeating layers", errTensorTable)
	}
	return w, nil
}

// sizeTensors fills each tensor's byte size from its type, or from the gap
// to the next offset (the last tensor uses the end of the file).
func sizeTensors(ts []tensorInfo, fileSize, dataStart uint64) error {
	order := make([]int, len(ts))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		switch {
		case ts[a].offset < ts[b].offset:
			return -1
		case ts[a].offset > ts[b].offset:
			return 1
		}
		return 0
	})
	for k, i := range order {
		t := &ts[i]
		if _, _, known := t.typ.Layout(); known {
			ti := gguf.TensorInfo{Type: t.typ, Dims: t.dims}
			size, ok := ti.Bytes()
			if !ok {
				return fmt.Errorf("%w: tensor %q (%s) is not a whole number of blocks", errTensorTable, t.name, t.typ)
			}
			if size > 1<<50 {
				return fmt.Errorf("%w: tensor %q is too large", errTensorTable, t.name)
			}
			t.size = size
			continue
		}
		end := uint64(0)
		if k+1 < len(order) {
			end = ts[order[k+1]].offset
		} else if fileSize > dataStart {
			end = fileSize - dataStart
		}
		if end <= t.offset {
			return fmt.Errorf("%w: cannot size tensor %q of ggml type %d", errTensorTable, t.name, t.typ)
		}
		t.size = end - t.offset
	}
	return nil
}

// maxUint reads an integer metadata value, or the largest element of a
// numeric array; floats truncate, negative values and other types read as 0.
func maxUint(v any) uint64 {
	rv := reflect.ValueOf(v)
	if !rv.IsValid() {
		return 0
	}
	if rv.Kind() == reflect.Slice {
		var m uint64
		for i := range rv.Len() {
			m = max(m, maxUint(rv.Index(i).Interface()))
		}
		return m
	}
	switch rv.Kind() {
	case reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return rv.Uint()
	case reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return uint64(max(rv.Int(), 0))
	case reflect.Float32, reflect.Float64:
		if f := rv.Float(); f > 0 && f < math.MaxUint64 {
			return uint64(f)
		}
	}
	return 0
}

// tensorDims returns a tensor's dimensions (GGUF order) when present.
func tensorDims(g *gguf.File, name string) ([]uint64, bool) {
	t, ok := g.Tensor(name)
	return t.Dims, ok
}

func hasTensor(g *gguf.File, name string) bool {
	_, ok := g.Tensor(name)
	return ok
}
