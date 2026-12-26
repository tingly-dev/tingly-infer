package model

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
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

// ggmlTypeSize maps enum ggml_type (llama/headers/ggml.h, b13368) to elements
// and bytes per block. Types missing here are sized from the gap to the next
// tensor's offset.
var ggmlTypeSize = map[uint32][2]uint64{
	0: {1, 4}, 1: {1, 2}, 2: {32, 18}, 3: {32, 20}, 6: {32, 22}, 7: {32, 24}, 8: {32, 34}, 9: {32, 36},
	10: {256, 84}, 11: {256, 110}, 12: {256, 144}, 13: {256, 176}, 14: {256, 210}, 15: {256, 292},
	16: {256, 66}, 17: {256, 74}, 18: {256, 98}, 19: {256, 50}, 20: {32, 18}, 21: {256, 110}, 22: {256, 82},
	23: {256, 136}, 24: {1, 1}, 25: {1, 2}, 26: {1, 4}, 27: {1, 8}, 28: {1, 8}, 29: {256, 56}, 30: {1, 2},
	34: {256, 54}, 35: {256, 66}, 39: {32, 17}, 40: {64, 36}, 43: {1, 1},
}

type tensorInfo struct {
	name   string
	dims   []uint64
	typ    uint32
	offset uint64
	size   uint64 // zero until resolved
}

var errTensorTable = errors.New("GGUF tensor table")

// ReadWeights parses the tensor table of a GGUF header (the bytes up to the
// tensor data, at most the 32 MiB Resolve reads) without touching tensor
// data. fileSize is the whole file's size and sizes the last tensor when its
// type is unknown; zero means unknown. arch selects the FFN width key.
func ReadWeights(header []byte, fileSize uint64, arch string) (*Weights, error) {
	r := ggufReader{b: header}
	if r.u32() != 0x46554747 {
		return nil, fmt.Errorf("%w: bad magic", errTensorTable)
	}
	if v := r.u32(); v != 2 && v != 3 {
		return nil, fmt.Errorf("%w: unsupported version %d", errTensorTable, v)
	}
	nt, nkv := r.u64(), r.u64()
	if r.err != nil || nt > uint64(len(header))/24 || nkv > uint64(len(header))/12 {
		return nil, fmt.Errorf("%w: counts exceed header", errTensorTable)
	}
	align := uint64(32)
	var ff, heads uint64
	for i := uint64(0); i < nkv && r.err == nil; i++ {
		key := r.str()
		typ := r.u32()
		switch {
		case key == "general.alignment" && typ == 4:
			align = uint64(r.u32())
		case (key == arch+".feed_forward_length" || key == arch+".attention.head_count") && typ <= 12 && typ != 8 && typ != 7:
			// Per-layer widths are arrays: keep the widest layer.
			v := r.maxUint(typ)
			if strings.HasSuffix(key, "head_count") {
				heads = v
			} else {
				ff = v
			}
		default:
			r.skip(typ, 0)
		}
	}
	if align == 0 || align > 1<<20 {
		return nil, fmt.Errorf("%w: invalid alignment %d", errTensorTable, align)
	}
	tensors := make([]tensorInfo, 0, nt)
	for i := uint64(0); i < nt && r.err == nil; i++ {
		t := tensorInfo{name: r.str()}
		nd := r.u32()
		if nd > 8 {
			return nil, fmt.Errorf("%w: tensor %q has %d dims", errTensorTable, t.name, nd)
		}
		for range nd {
			t.dims = append(t.dims, r.u64())
		}
		t.typ, t.offset = r.u32(), r.u64()
		tensors = append(tensors, t)
	}
	if r.err != nil {
		return nil, fmt.Errorf("%w: %v", errTensorTable, r.err)
	}
	start := (uint64(r.p) + align - 1) / align * align
	if err := sizeTensors(tensors, fileSize, start); err != nil {
		return nil, err
	}
	w := &Weights{FeedForward: ff, Heads: heads}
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
		if bs, ok := ggmlTypeSize[t.typ]; ok {
			n := uint64(1)
			for _, d := range t.dims {
				if d != 0 && n > math.MaxUint64/d {
					return fmt.Errorf("%w: tensor %q overflows", errTensorTable, t.name)
				}
				n *= d
			}
			if n%bs[0] != 0 {
				return fmt.Errorf("%w: tensor %q has %d elements, not a multiple of %d", errTensorTable, t.name, n, bs[0])
			}
			t.size = n / bs[0] * bs[1]
			if t.size > 1<<50 {
				return fmt.Errorf("%w: tensor %q is too large", errTensorTable, t.name)
			}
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

type ggufReader struct {
	b   []byte
	p   int
	err error
}

func (r *ggufReader) need(n uint64) []byte {
	if r.err != nil {
		return nil
	}
	if n > uint64(len(r.b)-r.p) {
		r.err = errors.New("header truncated")
		return nil
	}
	s := r.b[r.p : r.p+int(n)]
	r.p += int(n)
	return s
}

func (r *ggufReader) u32() uint32 {
	if s := r.need(4); s != nil {
		return binary.LittleEndian.Uint32(s)
	}
	return 0
}

func (r *ggufReader) u64() uint64 {
	if s := r.need(8); s != nil {
		return binary.LittleEndian.Uint64(s)
	}
	return 0
}

func (r *ggufReader) str() string { return string(r.need(r.u64())) }

// scalar sizes of GGUF metadata value types; 8 (string) and 9 (array) vary.
var ggufScalar = [13]uint64{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}

// uint reads an integer metadata value of type typ (floats truncate).
func (r *ggufReader) uint(typ uint32) uint64 {
	s := r.need(ggufScalar[typ])
	if s == nil {
		return 0
	}
	switch len(s) {
	case 1:
		return uint64(s[0])
	case 2:
		return uint64(binary.LittleEndian.Uint16(s))
	case 4:
		v := binary.LittleEndian.Uint32(s)
		if typ == 6 {
			return uint64(math.Float32frombits(v))
		}
		return uint64(v)
	}
	v := binary.LittleEndian.Uint64(s)
	if typ == 12 {
		return uint64(math.Float64frombits(v))
	}
	return v
}

// maxUint reads an integer scalar, or the largest element of a numeric
// array, of metadata type typ. Other arrays are skipped and read as zero.
func (r *ggufReader) maxUint(typ uint32) uint64 {
	if typ != 9 {
		return r.uint(typ)
	}
	start := r.p
	et, n := r.u32(), r.u64()
	if r.err != nil {
		return 0
	}
	if et >= 13 || et == 7 || ggufScalar[et] == 0 || n > uint64(len(r.b)) {
		r.p = start
		r.skip(9, 0)
		return 0
	}
	var v uint64
	for i := uint64(0); i < n && r.err == nil; i++ {
		v = max(v, r.uint(et))
	}
	return v
}

func (r *ggufReader) skip(typ uint32, depth int) {
	switch {
	case r.err != nil:
	case typ == 8:
		r.need(r.u64())
	case typ == 9:
		if depth > 4 {
			r.err = errors.New("nested arrays too deep")
			return
		}
		et, n := r.u32(), r.u64()
		if et < 13 && ggufScalar[et] > 0 {
			if n > uint64(len(r.b)) {
				r.err = errors.New("header truncated")
				return
			}
			r.need(n * ggufScalar[et])
			return
		}
		for i := uint64(0); i < n && r.err == nil; i++ {
			r.skip(et, depth+1)
		}
	case typ < 13:
		r.need(ggufScalar[typ])
	default:
		r.err = fmt.Errorf("unknown metadata type %d", typ)
	}
}
