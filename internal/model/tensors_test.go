package model

import (
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"testing"
)

type fakeTensor struct {
	name string
	dims []uint64
	typ  uint32
}

// tensorGGUF writes a header-only GGUF with metadata and a tensor table whose
// offsets are packed in order with 32-byte alignment. sizes lists the byte
// size used for each tensor's offset step (needed for unknown types).
func tensorGGUF(t testing.TB, arch string, kv map[string]uint32, ts []fakeTensor, sizes []uint64) []byte {
	t.Helper()
	var b bytes.Buffer
	w := func(v any) {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { w(uint64(len(s))); b.WriteString(s) }
	w(uint32(0x46554747))
	w(uint32(3))
	w(uint64(len(ts)))
	w(uint64(len(kv) + 2))
	str("general.architecture")
	w(uint32(8))
	str(arch)
	// An array of strings exercises skip.
	str("tokenizer.ggml.tokens")
	w(uint32(9))
	w(uint32(8))
	w(uint64(2))
	str("a")
	str("bc")
	for k, v := range kv {
		str(k)
		w(uint32(4))
		w(v)
	}
	var off uint64
	for i, x := range ts {
		str(x.name)
		w(uint32(len(x.dims)))
		for _, d := range x.dims {
			w(d)
		}
		w(x.typ)
		w(off)
		off += (sizes[i] + 31) / 32 * 32
	}
	return b.Bytes()
}

func TestReadWeightsClassifies(t *testing.T) {
	ts := []fakeTensor{
		{"token_embd.weight", []uint64{64, 1000}, 8}, // Q8_0: 64000/32*34
		{"output_norm.weight", []uint64{64}, 0},
		{"blk.0.attn_q.weight", []uint64{64, 64}, 1},
		{"blk.0.attn_norm.weight", []uint64{64}, 0},
		{"blk.0.ffn_up.weight", []uint64{64, 128}, 1},
		{"blk.1.ffn_up_exps.weight", []uint64{64, 128, 4}, 12}, // Q4_K: 32768/256*144
		{"blk.1.ffn_gate_inp.weight", []uint64{64, 4}, 0},
		{"blk.1.ffn_up_shexp.weight", []uint64{64, 128}, 1},
		{"rope_freqs.weight", []uint64{32}, 0},
		{"blk.1.attn_k.weight", []uint64{100}, 41}, // unknown size: offset gap
	}
	sizes := []uint64{68000, 256, 8192, 256, 16384, 18432, 1024, 16384, 128, 77}
	h := tensorGGUF(t, "qwen2", map[string]uint32{"qwen2.feed_forward_length": 128, "qwen2.attention.head_count": 8}, ts, sizes)
	start := (uint64(len(h)) + 31) / 32 * 32
	var data uint64
	for _, s := range sizes[:len(sizes)-1] {
		data += (s + 31) / 32 * 32
	}
	w, err := ReadWeights(h, start+data+77, "qwen2")
	if err != nil {
		t.Fatal(err)
	}
	// No output.weight: the tied embedding is duplicated into the output layer.
	if !w.Tied || w.Embedding != 68000 || w.Output != 68000+256 || w.Other != 128 {
		t.Fatalf("embedding/output/other = %d/%d/%d", w.Embedding, w.Output, w.Other)
	}
	if len(w.Blocks) != 2 || w.Blocks[0] != (BlockWeights{Attention: 8192, FFN: 16384, Other: 256}) ||
		w.Blocks[1] != (BlockWeights{Attention: 77, FFN: 16384, Experts: 18432, Other: 1024}) {
		t.Fatalf("blocks = %+v", w.Blocks)
	}
	if w.Vocab != 1000 || w.Embd != 64 || w.FeedForward != 128 || w.Heads != 8 {
		t.Fatalf("dims = %+v", w)
	}
	b0, b1, out := w.Blocks[0].Total(), w.Blocks[1].Total(), w.OutputBytes()
	if w.LayeredBytes(0) != 0 || w.LayeredBytes(1) != out || w.LayeredBytes(2) != out+b1 || w.LayeredBytes(3) != out+b1+b0 || w.LayeredBytes(-1) != 0 || w.LayeredBytes(9) != w.DeviceBytes() {
		t.Fatal("LayeredBytes does not follow llama.cpp's output-first order")
	}
	// Without the file size the trailing unknown tensor cannot be sized.
	if _, err := ReadWeights(h, 0, "qwen2"); err == nil {
		t.Fatal("unsized trailing tensor accepted")
	}
	for _, bad := range [][]byte{nil, []byte("GGUF"), h[:len(h)-3]} {
		if _, err := ReadWeights(bad, 0, "qwen2"); err == nil {
			t.Errorf("accepted %d bytes", len(bad))
		}
	}
}

// TestReadWeightsReal checks a real checkpoint: every tensor byte is accounted
// for, so input + device weights equal the data section up to alignment.
func TestReadWeightsReal(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN")
	if path == "" {
		t.Skip("set TINGLY_QWEN")
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	st, _ := f.Stat()
	header := make([]byte, min(st.Size(), maxHeader))
	if _, err := io.ReadFull(f, header); err != nil {
		t.Fatal(err)
	}
	d, err := Describe(path)
	if err != nil || d.Weights == nil {
		t.Fatal(d.Weights, err)
	}
	w := d.Weights
	if uint64(len(w.Blocks)) != d.KV.Blocks || w.Vocab == 0 || w.Embd == 0 || w.FeedForward == 0 {
		t.Fatalf("blocks %d vs %d, dims %d/%d/%d", len(w.Blocks), d.KV.Blocks, w.Vocab, w.Embd, w.FeedForward)
	}
	stored := w.Embedding + w.DeviceBytes()
	if w.Tied {
		stored -= w.Embedding // tied head counted twice
	}
	t.Logf("%s: file %d, embedding %d, output %d, layer0 %+v, stored %d", path, st.Size(), w.Embedding, w.Output, w.Blocks[0], stored)
	if stored > uint64(st.Size()) || uint64(st.Size())-stored > 8<<20 {
		t.Fatalf("tensor bytes %d vs file %d", stored, st.Size())
	}
}

func TestMaxUintArray(t *testing.T) {
	enc := func(vs ...any) []byte {
		var b bytes.Buffer
		for _, v := range vs {
			if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		return b.Bytes()
	}
	// A per-layer feed_forward_length array reads as its widest layer.
	r := ggufReader{b: enc(uint32(4), uint64(3), uint32(8192), uint32(14336), uint32(4096), uint32(7))}
	if v := r.maxUint(9); v != 14336 || r.err != nil || r.u32() != 7 {
		t.Fatal(v, r.err)
	}
	// A string array is skipped and reads as zero.
	r = ggufReader{b: enc(uint32(8), uint64(1), uint64(2), []byte("ab"), uint32(7))}
	if v := r.maxUint(9); v != 0 || r.err != nil || r.u32() != 7 {
		t.Fatal(v, r.err)
	}
}
