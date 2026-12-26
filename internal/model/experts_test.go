package model

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

type sizedTensor struct {
	name string
	dims []uint64
	typ  uint32 // 0 f32, 1 f16
}

// expertGGUF writes a GGUF v3 file with the given tensors (zero data) and
// one architecture key.
func expertGGUF(t testing.TB, arch string, experts uint32, tensors []sizedTensor) string {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(len(tensors)))
	write(uint64(2))
	str("general.architecture")
	write(uint32(8))
	str(arch)
	str(arch + ".expert_count")
	write(uint32(4))
	write(experts)
	var offset uint64
	for _, tn := range tensors {
		str(tn.name)
		write(uint32(len(tn.dims)))
		n := uint64(1)
		for _, d := range tn.dims {
			write(d)
			n *= d
		}
		write(tn.typ)
		write(offset)
		size := n * 4
		if tn.typ == 1 {
			size = n * 2
		}
		offset += (size + 31) / 32 * 32
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(make([]byte, offset))
	path := filepath.Join(t.TempDir(), "moe.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestTensorSizesAndExperts(t *testing.T) {
	path := expertGGUF(t, "qwen3moe", 4, []sizedTensor{
		{"token_embd.weight", []uint64{8, 16}, 1},
		{"blk.0.attn_q.weight", []uint64{8, 8}, 1},
		{"blk.0.ffn_gate_exps.weight", []uint64{8, 4, 4}, 1},
		{"blk.0.ffn_up_exps.weight", []uint64{8, 4, 4}, 1},
		{"blk.0.ffn_down_exps.weight", []uint64{4, 8, 4}, 1},
		{"blk.0.ffn_up_shexp.weight", []uint64{8, 4}, 1},
		{"blk.1.ffn_gate_up_exps.weight", []uint64{8, 8, 4}, 0},
		{"output.weight", []uint64{8, 16}, 1},
	})
	sizes, err := TensorSizes(path)
	if err != nil || len(sizes) != 8 {
		t.Fatal(sizes, err)
	}
	per := ExpertBlocks(sizes)
	if len(per) != 2 || per[0] != 3*128*2 || per[1] != 256*4 {
		t.Fatalf("per %v", per)
	}
	dense := expertGGUF(t, "qwen2", 0, []sizedTensor{{"blk.0.ffn_up.weight", []uint64{8, 8}, 1}})
	if sizes, err := TensorSizes(dense); err != nil || ExpertBlocks(sizes) != nil || sizes[0].Bytes != 128 {
		t.Fatal(sizes, err)
	}
	if _, err := TensorSizes(filepath.Join(t.TempDir(), "missing.gguf")); err == nil {
		t.Fatal("missing file")
	}

}
