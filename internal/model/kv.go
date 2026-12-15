package model

import (
	"fmt"
	"strings"
)

// KVType is the element storage type of the llama.cpp KV cache. The same type
// applies to the key and value buffers.
type KVType string

const (
	KVTypeF16  KVType = "f16"
	KVTypeQ8_0 KVType = "q8_0"
	KVTypeQ4_0 KVType = "q4_0"
)

// kvBlockSize is ggml's quantization block size. Every quantized type used
// here stores one f16 scale per 32 elements.
const kvBlockSize = 32

// ParseKVType maps configuration strings to a supported type. The empty string
// selects the unquantized default.
func ParseKVType(s string) (KVType, error) {
	switch t := KVType(strings.ToLower(strings.TrimSpace(s))); t {
	case "", KVTypeF16:
		return KVTypeF16, nil
	case KVTypeQ8_0, KVTypeQ4_0:
		return t, nil
	default:
		return "", fmt.Errorf("unsupported kv type %q (expected f16, q8_0 or q4_0)", s)
	}
}

// Quantized reports whether the type stores blocks of integers plus a scale.
func (t KVType) Quantized() bool { return t == KVTypeQ8_0 || t == KVTypeQ4_0 }

// String returns the configured spelling, mapping the zero value to f16.
func (t KVType) String() string {
	if t == "" {
		return string(KVTypeF16)
	}
	return string(t)
}

// blockBytes returns the bytes occupied by one ggml storage block of a
// quantized type. RowBytes reads this for q8_0 and q4_0; the default branch is
// a guard for future callers and is not used for f16, which has no blocks.
func (t KVType) blockBytes() uint64 {
	switch t {
	case KVTypeQ8_0:
		// One f16 scale plus 32 int8 values.
		return 34
	case KVTypeQ4_0:
		// One f16 scale plus 32 four-bit values.
		return 18
	default:
		return 2 * kvBlockSize
	}
}

// RowBytes is ggml_row_size for a row of ne elements. Quantized rows must be a
// whole number of blocks; callers validate that with Aligned before allocating.
func (t KVType) RowBytes(ne uint64) uint64 {
	if ne == 0 {
		return 0
	}
	if t.Quantized() {
		return (ne + kvBlockSize - 1) / kvBlockSize * t.blockBytes()
	}
	return ne * 2
}

// Aligned reports whether rows of ne elements fit the type's block size.
func (t KVType) Aligned(ne uint64) bool {
	return !t.Quantized() || ne%kvBlockSize == 0
}

// KVGeometry is the dense-attention layout used for KV estimates. Hybrid and
// sliding-window models are treated as full attention, matching llama.cpp's
// worst case for a configured window. Zero means the header lacked metadata.
type KVGeometry struct {
	Blocks, KVHeads, KeyLength, ValueLength uint64
}

// Valid reports whether every dimension needed for an estimate is present and
// within the bounds accepted at inspection time.
func (g KVGeometry) Valid() bool {
	return g.Blocks > 0 && g.Blocks <= 65534 && g.KVHeads > 0 && g.KVHeads <= 65536 &&
		g.KeyLength > 0 && g.KeyLength <= 65536 && g.ValueLength > 0 && g.ValueLength <= 65536
}

// KeyRow/ValueRow are the elements stored per layer for one token.
func (g KVGeometry) KeyRow() uint64   { return g.KVHeads * g.KeyLength }
func (g KVGeometry) ValueRow() uint64 { return g.KVHeads * g.ValueLength }

// Aligned reports whether both cached rows are a whole number of blocks.
func (g KVGeometry) Aligned(t KVType) bool {
	return t.Aligned(g.KeyRow()) && t.Aligned(g.ValueRow())
}

// BytesPerToken is the exact storage cost of one token at the configured type.
// It returns zero when the geometry is unavailable, which disables automatic
// KV estimates.
func (g KVGeometry) BytesPerToken(t KVType) uint64 {
	if !g.Valid() {
		return 0
	}
	return g.Blocks * (t.RowBytes(g.KeyRow()) + t.RowBytes(g.ValueRow()))
}

// KVBytesPerToken keeps the unquantized estimate for callers that only need
// the descriptor's baseline.
func (g KVGeometry) DefaultBytesPerToken() uint64 { return g.BytesPerToken(KVTypeF16) }
