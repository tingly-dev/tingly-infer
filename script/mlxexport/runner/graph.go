//go:build mlxspike && (darwin || freebsd || linux || netbsd) && !android

package main

import (
	"fmt"
	"unsafe"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgraph"
)

// graphStep runs one exported step graph and owns its KV buffers. It
// implements oracle.Step. Position is tracked here: Prefill starts at 0 and
// Step appends at the next position.
type graphStep struct {
	m       *mlxc
	g       *mlxgraph.Graph
	file    mlxgraph.File
	fn      handle
	weights handle
	stream  handle
	kv      []handle
	cap     int
	chunk   int
	vocab   int
	pos     int
	// perturb shifts every position offset by one, which gives the graph the
	// wrong RoPE positions and the wrong causal visibility, like a wrong rope
	// theta or a dropped mask. It exists to prove the oracle detects errors.
	perturb bool
}

// openGraph matches modelDir to a graph in store, imports it, loads the
// checkpoint's own weights and allocates zeroed KV buffers. need is the
// highest sequence position that will be reached; vocab is the reference's
// vocabulary size (0 means check shape only against the file).
func openGraph(m *mlxc, store, modelDir, device string, need, vocab int) (*graphStep, error) {
	man, err := mlxgraph.Load(store)
	if err != nil {
		return nil, err
	}
	g, err := man.Find(modelDir, mlxgraph.Runtime{MLX: m.mlxVersion(), Device: device})
	if err != nil {
		return nil, err
	}
	gf, err := g.File(need)
	if err != nil {
		return nil, err
	}
	kvDT, ok := dtypes[g.KVDType]
	if !ok {
		return nil, fmt.Errorf("kv dtype %s", g.KVDType)
	}
	path, err := g.Open(gf)
	if err != nil {
		return nil, err
	}
	fn := m.importNew(path)
	if fn == 0 {
		return nil, fmt.Errorf("import %s: %s", gf.Path, lastErr)
	}
	stream := m.cpuStream()
	if device == "gpu" {
		stream = m.gpuStream()
	}
	weights, err := m.loadWeights(modelDir, g, stream)
	if err != nil {
		m.importFree(fn)
		return nil, err
	}
	gs := &graphStep{
		m: m, g: g, file: gf, fn: fn, weights: weights, stream: stream,
		cap: gf.Cap, chunk: gf.Chunks[len(gf.Chunks)-1], vocab: vocab,
	}
	for _, l := range g.Layers {
		for _, d := range []int{l.KDim, l.VDim} {
			shape := []int32{1, int32(l.KVHeads), int32(gf.Cap), int32(d)}
			var a handle
			m.must(m.zeros(&a, &shape[0], 4, kvDT, stream), "zeros")
			gs.kv = append(gs.kv, a)
		}
	}
	return gs, nil
}

// Prefill consumes tokens in chunk-length calls (the tail padded to the chunk
// length) and returns the logits of the last token. When the padded tail would
// overrun the buffer, the tail goes token by token.
func (g *graphStep) Prefill(tokens []int32) ([]float32, error) {
	if len(tokens) == 0 {
		return nil, fmt.Errorf("empty prompt")
	}
	if len(tokens) > g.cap {
		return nil, fmt.Errorf("prompt %d exceeds capacity %d", len(tokens), g.cap)
	}
	var logits []float32
	pos := 0
	for pos < len(tokens) {
		n := min(g.chunk, len(tokens)-pos)
		if n == 1 || pos+g.chunk > g.cap {
			var err error
			if logits, err = g.call(tokens[pos:pos+1], pos, 0); err != nil {
				return nil, err
			}
			pos++
			continue
		}
		buf := make([]int32, g.chunk)
		copy(buf, tokens[pos:pos+n])
		var err error
		if logits, err = g.call(buf, pos, n-1); err != nil {
			return nil, err
		}
		pos += n
	}
	g.pos = len(tokens)
	return logits, nil
}

// Step appends one token at the current position and returns its logits.
func (g *graphStep) Step(token int32) ([]float32, error) {
	if g.pos >= g.cap {
		return nil, fmt.Errorf("position %d exceeds capacity %d", g.pos, g.cap)
	}
	logits, err := g.call([]int32{token}, g.pos, 0)
	if err != nil {
		return nil, err
	}
	g.pos++
	return logits, nil
}

// call runs the traced function for tokens at pos and returns the logits row
// selected by last.
func (g *graphStep) call(tokens []int32, pos, last int) ([]float32, error) {
	m := g.m
	offset := pos
	if g.perturb {
		offset++
	}
	if offset+len(tokens) > g.cap {
		return nil, fmt.Errorf("offset %d + %d exceeds capacity %d", offset, len(tokens), g.cap)
	}
	args := m.vecNew()
	shape := []int32{1, int32(len(tokens))}
	tok := m.arrNewData(unsafe.Pointer(&tokens[0]), &shape[0], 2, dtInt32)
	off := m.arrNewInt(int32(offset))
	l32 := int32(last)
	one := []int32{1}
	lastArr := m.arrNewData(unsafe.Pointer(&l32), &one[0], 1, dtInt32)
	free := []handle{tok, off, lastArr}
	for _, a := range append([]handle{tok, off, lastArr}, g.kv...) {
		m.must(m.vecAppend(args, a), "append")
	}
	res := m.vecNew()
	if rc := m.importKw(&res, g.fn, args, g.weights); rc != 0 {
		return nil, fmt.Errorf("imported_function_apply_kwargs: %s", lastErr)
	}
	if n := m.vecSize(res); n != uintptr(1+len(g.kv)) {
		return nil, fmt.Errorf("got %d outputs, want %d", n, 1+len(g.kv))
	}
	var logits, f32 handle
	m.must(m.vecGet(&logits, res, 0), "get logits")
	free = append(free, logits)
	m.must(m.astype(&f32, logits, dtFloat32, g.stream), "astype float32")
	free = append(free, f32)
	m.must(m.arrEval(f32), "eval logits")
	n := m.arrNdim(f32)
	dims := unsafe.Slice(m.arrShape(f32), n)
	got := int(dims[n-1])
	if g.vocab != 0 && got != g.vocab {
		return nil, fmt.Errorf("graph vocabulary %d, reference %d", got, g.vocab)
	}
	out := make([]float32, got)
	copy(out, unsafe.Slice(m.arrF32(f32), got))
	for i := range g.kv { // assigns into the existing handles
		m.must(m.vecGet(&g.kv[i], res, uintptr(1+i)), "get kv")
	}
	for _, a := range free {
		m.arrFree(a)
	}
	m.vecFree(args)
	m.vecFree(res)
	return out, nil
}

// Close releases the graph's handles. The KV outputs are freed; positions
// already written are not needed after a run.
func (g *graphStep) Close() {
	for _, a := range g.kv {
		g.m.arrFree(a)
	}
	g.kv = nil
	g.m.mapFree(g.weights)
	g.m.importFree(g.fn)
	g.m.clearCache()
}
