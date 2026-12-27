package model

import (
	"regexp"
	"strconv"

	"github.com/tingly-dev/tingly-infer/gguf"
)

// ExpertPattern matches the routed-expert weights of a repeating block in
// llama.cpp's tensor naming (blk.N.ffn_{gate,up,down,gate_up}_exps), the
// tensors llama.cpp's --cpu-moe keeps on the CPU. Shared experts (_shexp),
// attention and norms do not match.
const ExpertPattern = `\.ffn_(up|down|gate|gate_up)_exps`

// expertName sizes what the CPU rule moves: the rule is searched anywhere
// in the name, so companion tensors (bias, scales) count too.
var expertName = regexp.MustCompile(`^blk\.(\d+)` + ExpertPattern)

// TensorSize is one GGUF tensor's stored size.
type TensorSize struct {
	Name  string
	Bytes uint64
}

// TensorSizes lists the tensors of a GGUF checkpoint with their stored
// bytes. It reads only the header, skipping metadata values. A tensor whose
// type size is unknown is estimated from the file's average bytes per
// element.
func TensorSizes(path string) ([]TensorSize, error) {
	g, err := gguf.Open(path, gguf.Options{Keep: func(string) bool { return false }})
	if err != nil {
		return nil, err
	}
	out := make([]TensorSize, len(g.Tensors))
	var known, knownElems uint64
	for i, t := range g.Tensors {
		out[i].Name = t.Name
		if size, ok := t.Bytes(); ok {
			out[i].Bytes = size
			known += size
			knownElems += t.Elements()
		}
	}
	for i, t := range g.Tensors {
		if _, ok := t.Bytes(); !ok && knownElems > 0 {
			out[i].Bytes = uint64(float64(t.Elements()) * float64(known) / float64(knownElems))
		}
	}
	return out, nil
}

// ExpertBlocks sizes the routed experts per repeating block (index = block,
// zero for a block without experts). A dense checkpoint returns nil.
func ExpertBlocks(tensors []TensorSize) []uint64 {
	var per []uint64
	for _, t := range tensors {
		m := expertName.FindStringSubmatch(t.Name)
		if m == nil {
			continue
		}
		block, err := strconv.Atoi(m[1])
		if err != nil || block > 65535 {
			continue
		}
		for len(per) <= block {
			per = append(per, 0)
		}
		per[block] += t.Bytes
	}
	return per
}
