package model

import "testing"

func TestParseKVType(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want KVType
	}{
		{"", KVTypeF16},
		{"f16", KVTypeF16},
		{"F16", KVTypeF16},
		{" q8_0 ", KVTypeQ8_0},
		{"Q4_0", KVTypeQ4_0},
	} {
		got, err := ParseKVType(tc.in)
		if err != nil || got != tc.want {
			t.Errorf("ParseKVType(%q) = %q, %v; want %q", tc.in, got, err, tc.want)
		}
	}
	for _, bad := range []string{"f32", "q4_k", "q8", "bf16", "none"} {
		if _, err := ParseKVType(bad); err == nil {
			t.Errorf("ParseKVType(%q) accepted", bad)
		}
	}
	if !KVTypeQ8_0.Quantized() || !KVTypeQ4_0.Quantized() || KVTypeF16.Quantized() || KVType("").Quantized() {
		t.Fatal("quantized classification")
	}
}

// Row sizes must match ggml ggml_row_size: one f16 scale per 32 elements plus
// 32 int8 (q8_0, 34 bytes/block) or 32 four-bit values (q4_0, 18 bytes/block).
func TestKVRowBytes(t *testing.T) {
	for _, tc := range []struct {
		elements uint64
		kind     KVType
		want     uint64
	}{
		{32, KVTypeF16, 64},
		{128, KVTypeF16, 256},
		{32, KVTypeQ8_0, 34},
		{64, KVTypeQ8_0, 68},
		{128, KVTypeQ8_0, 136},
		{32, KVTypeQ4_0, 18},
		{64, KVTypeQ4_0, 36},
		{128, KVTypeQ4_0, 72},
	} {
		if got := tc.kind.RowBytes(tc.elements); got != tc.want {
			t.Errorf("%s RowBytes(%d) = %d, want %d", tc.kind, tc.elements, got, tc.want)
		}
	}
	if KVTypeQ8_0.Aligned(97) || !KVTypeQ8_0.Aligned(96) || !KVTypeQ8_0.Aligned(128) || !KVTypeF16.Aligned(97) {
		t.Fatal("block alignment")
	}
}

func TestKVBytesPerToken(t *testing.T) {
	// Qwen2.5-0.5B: 24 layers, 2 KV heads, 64-wide K and V.
	qwen := KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}
	// A wider GQA layout: 32 layers, 8 KV heads, 128-wide K and V.
	gqa := KVGeometry{Blocks: 32, KVHeads: 8, KeyLength: 128, ValueLength: 128}
	for _, tc := range []struct {
		name string
		g    KVGeometry
		kind KVType
		want uint64
	}{
		{"qwen f16", qwen, KVTypeF16, 12288},
		{"qwen q8_0", qwen, KVTypeQ8_0, 6528}, // 53.1% of f16
		{"qwen q4_0", qwen, KVTypeQ4_0, 3456}, // 28.1% of f16
		{"gqa f16", gqa, KVTypeF16, 131072},
		{"gqa q8_0", gqa, KVTypeQ8_0, 69632},
		{"gqa q4_0", gqa, KVTypeQ4_0, 36864},
		{"zero type", qwen, "", 12288},
	} {
		if got := tc.g.BytesPerToken(tc.kind); got != tc.want {
			t.Errorf("%s = %d, want %d", tc.name, got, tc.want)
		}
	}
	if qwen.DefaultBytesPerToken() != 12288 {
		t.Fatal("default estimate")
	}
	// Several windows, so slot arithmetic at the call sites has a fixed basis.
	for _, tc := range []struct {
		window int
		kind   KVType
		want   uint64
	}{
		{512, KVTypeF16, 6291456},   // 6 MiB
		{2048, KVTypeF16, 25165824}, // 24 MiB
		{4096, KVTypeF16, 50331648},
		{512, KVTypeQ8_0, 3342336},
		{2048, KVTypeQ8_0, 13369344},
		{4096, KVTypeQ8_0, 26738688},
		{2048, KVTypeQ4_0, 7077888},
	} {
		if got := qwen.BytesPerToken(tc.kind) * uint64(tc.window); got != tc.want {
			t.Errorf("%d tokens %s = %d, want %d", tc.window, tc.kind, got, tc.want)
		}
	}
}

func TestKVGeometryValidity(t *testing.T) {
	if (KVGeometry{}).Valid() || (KVGeometry{Blocks: 24}).Valid() {
		t.Fatal("incomplete geometry must not be valid")
	}
	g := KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}
	if !g.Valid() || g.KeyRow() != 128 || g.ValueRow() != 128 || !g.Aligned(KVTypeQ8_0) {
		t.Fatal(g)
	}
	if (KVGeometry{Blocks: 24, KVHeads: 1, KeyLength: 10, ValueLength: 10}).Aligned(KVTypeQ4_0) {
		t.Fatal("unaligned rows accepted")
	}
}
