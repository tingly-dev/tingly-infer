package tokenizer

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
)

// GGUF metadata keys used by the tokenizer loaders.
const (
	keyModel          = "tokenizer.ggml.model"
	keyTokens         = "tokenizer.ggml.tokens"
	keyMerges         = "tokenizer.ggml.merges"
	keyScores         = "tokenizer.ggml.scores"
	keyTokenType      = "tokenizer.ggml.token_type"
	keyPre            = "tokenizer.ggml.pre"
	keyChatTemplate   = "tokenizer.chat_template"
	keyBOS            = "tokenizer.ggml.bos_token_id"
	keyEOS            = "tokenizer.ggml.eos_token_id"
	keyUnk            = "tokenizer.ggml.unknown_token_id"
	keyPad            = "tokenizer.ggml.padding_token_id"
	keyAddPrefixSpace = "tokenizer.ggml.add_space_prefix"
	keyAddBOSToken    = "tokenizer.ggml.add_bos_token"
	keyGeneralName    = "general.name"
	keyArchitecture   = "general.architecture"
)

// GGML token types (tokenizer.ggml.token_type values). NORMAL and BYTE pieces
// go through the BPE core; the rest are matched literally in text.
const (
	ggufTokNormal      = 1
	ggufTokUnknown     = 2
	ggufTokControl     = 3
	ggufTokUserDefined = 4
	ggufTokUnused      = 5
	ggufTokByte        = 6
)

type ggufWant uint8

const (
	wantSkip ggufWant = iota
	wantString
	wantInt
	wantStringArray
	wantIntArray
	wantFloatArray
)

func wantFor(key string) ggufWant {
	switch key {
	case keyModel, keyPre, keyChatTemplate, keyGeneralName, keyArchitecture:
		return wantString
	case keyBOS, keyEOS, keyUnk, keyPad, keyAddPrefixSpace, keyAddBOSToken:
		return wantInt
	case keyTokens, keyMerges:
		return wantStringArray
	case keyTokenType:
		return wantIntArray
	case keyScores:
		return wantFloatArray
	}
	return wantSkip
}

type ggufMeta struct {
	strs        map[string]string
	uints       map[string]uint64
	strArrays   map[string][]string
	intArrays   map[string][]int32
	floatArrays map[string][]float32
	present     map[string]bool
}

func (m *ggufMeta) str(key string) string { return m.strs[key] }

func (m *ggufMeta) uint(key string) (uint64, bool) {
	v, ok := m.uints[key]
	return v, ok
}

const (
	maxGGUFString  = 16 << 20
	maxGGUFArray   = 1 << 22
	maxGGUFTotal   = 512 << 20
	maxSkipElems   = 1 << 28
	ggufMaxNesting = 8
)

// skipValue skips one GGUF metadata value of the given type.
func skipValue(r io.Reader, vtype uint32, depth int) error {
	switch vtype {
	case 0, 1, 7:
		return discardN(r, 1)
	case 2, 3:
		return discardN(r, 2)
	case 4, 5, 6:
		return discardN(r, 4)
	case 8:
		n, err := readU64(r)
		if err != nil {
			return err
		}
		if n > maxGGUFString*16 {
			return fmt.Errorf("GGUF string length %d is out of range", n)
		}
		return discardN(r, int64(n))
	case 10, 11, 12:
		return discardN(r, 8)
	case 9:
		if depth >= ggufMaxNesting {
			return fmt.Errorf("GGUF metadata arrays nest too deeply")
		}
		elemType, err := readU32(r)
		if err != nil {
			return err
		}
		count, err := readU64(r)
		if err != nil {
			return err
		}
		if count > maxSkipElems {
			return fmt.Errorf("GGUF array length %d is out of range", count)
		}
		switch elemType {
		case 0, 1, 7:
			return discardN(r, int64(count))
		case 2, 3:
			return discardN(r, int64(count)*2)
		case 4, 5, 6:
			return discardN(r, int64(count)*4)
		case 10, 11, 12:
			return discardN(r, int64(count)*8)
		case 8:
			for range count {
				n, err := readU64(r)
				if err != nil {
					return err
				}
				if n > maxGGUFString*16 {
					return fmt.Errorf("GGUF string length %d is out of range", n)
				}
				if err := discardN(r, int64(n)); err != nil {
					return err
				}
			}
			return nil
		case 9:
			for range count {
				if err := skipValue(r, 9, depth+1); err != nil {
					return err
				}
			}
			return nil
		default:
			return fmt.Errorf("unknown GGUF array element type %d", elemType)
		}
	default:
		return fmt.Errorf("unknown GGUF value type %d", vtype)
	}
}

func discardN(r io.Reader, n int64) error {
	_, err := io.CopyN(io.Discard, r, n)
	return err
}

func readU32(r io.Reader) (uint32, error) {
	var b [4]byte
	if _, err := io.ReadFull(r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func readU64(r io.Reader) (uint64, error) {
	var b [8]byte
	if _, err := io.ReadFull(r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

func readGGUFString(r io.Reader, limit uint64) (string, error) {
	n, err := readU64(r)
	if err != nil {
		return "", err
	}
	if n > limit {
		return "", fmt.Errorf("GGUF string length %d exceeds %d", n, limit)
	}
	if n == 0 {
		return "", nil
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func readFixed(r io.Reader, n int) ([]byte, error) {
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

// readUintValue reads a GGUF scalar integer or bool as uint64.
func readUintValue(r io.Reader, vtype uint32) (uint64, error) {
	switch vtype {
	case 0, 7:
		b, err := readFixed(r, 1)
		if err != nil {
			return 0, err
		}
		return uint64(b[0]), nil
	case 1:
		b, err := readFixed(r, 1)
		if err != nil {
			return 0, err
		}
		return uint64(int64(int8(b[0]))), nil
	case 2:
		b, err := readFixed(r, 2)
		if err != nil {
			return 0, err
		}
		return uint64(binary.LittleEndian.Uint16(b)), nil
	case 3:
		b, err := readFixed(r, 2)
		if err != nil {
			return 0, err
		}
		return uint64(int64(int16(binary.LittleEndian.Uint16(b)))), nil
	case 4:
		b, err := readFixed(r, 4)
		if err != nil {
			return 0, err
		}
		return uint64(binary.LittleEndian.Uint32(b)), nil
	case 5:
		b, err := readFixed(r, 4)
		if err != nil {
			return 0, err
		}
		return uint64(int64(int32(binary.LittleEndian.Uint32(b)))), nil
	case 10:
		return readU64(r)
	case 11:
		v, err := readU64(r)
		if err != nil {
			return 0, err
		}
		return uint64(int64(v)), nil
	}
	return 0, fmt.Errorf("GGUF key expects an integer, got value type %d", vtype)
}

func readInt32Value(r io.Reader, vtype uint32) (int32, error) {
	v, err := readUintValue(r, vtype)
	if err != nil {
		return 0, err
	}
	if int64(v) < -1<<31 || int64(v) > 1<<31-1 {
		return 0, fmt.Errorf("GGUF integer %d is outside int32 range", int64(v))
	}
	return int32(int64(v)), nil
}

func readFloatValue(r io.Reader, vtype uint32) (float32, error) {
	b, err := readFixed(r, 4)
	if err != nil {
		return 0, err
	}
	return math.Float32frombits(binary.LittleEndian.Uint32(b)), nil
}

// remainingBytes reports how many bytes the reader still holds, when it can
// tell (bytes.Reader or an opened file). It lets a declared array length be
// checked against the real input before allocating its slice.
func remainingBytes(r io.Reader) (int64, bool) {
	switch v := r.(type) {
	case interface{ Len() int }:
		return int64(v.Len()), true
	case *os.File:
		st, err := v.Stat()
		if err != nil {
			return 0, false
		}
		cur, err := v.Seek(0, io.SeekCurrent)
		if err != nil {
			return 0, false
		}
		return st.Size() - cur, true
	}
	return 0, false
}

// ggufElemMinBytes is the smallest encoded element size for a GGUF value type,
// or 0 when the type is unsupported in an integer/float array.
func ggufElemMinBytes(vtype uint32) int64 {
	switch vtype {
	case 0, 1, 7:
		return 1
	case 2, 3:
		return 2
	case 4, 5, 6:
		return 4
	case 10, 11, 12:
		return 8
	}
	return 0
}

func checkGGUFArrayFits(r io.Reader, key string, count uint64, minElem int64) error {
	if minElem <= 0 {
		return fmt.Errorf("GGUF key %q: unsupported array element size", key)
	}
	if rem, ok := remainingBytes(r); ok && count > uint64(rem/minElem) {
		return fmt.Errorf("GGUF key %q: array length %d exceeds the remaining %d bytes", key, count, rem)
	}
	return nil
}

func readGGUFMeta(r io.Reader) (*ggufMeta, error) {
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return nil, err
	}
	if string(magic[:]) != "GGUF" {
		return nil, fmt.Errorf("missing GGUF magic")
	}
	version, err := readU32(r)
	if err != nil {
		return nil, err
	}
	if version < 2 || version > 3 {
		return nil, fmt.Errorf("unsupported GGUF version %d", version)
	}
	_, err = readU64(r) // tensor count
	if err != nil {
		return nil, err
	}
	kvCount, err := readU64(r)
	if err != nil {
		return nil, err
	}
	if kvCount > 1<<20 {
		return nil, fmt.Errorf("GGUF metadata entry count %d is out of range", kvCount)
	}
	m := &ggufMeta{
		strs:        map[string]string{},
		uints:       map[string]uint64{},
		strArrays:   map[string][]string{},
		intArrays:   map[string][]int32{},
		floatArrays: map[string][]float32{},
		present:     map[string]bool{},
	}
	total := 0
	for range kvCount {
		key, err := readGGUFString(r, 1<<16)
		if err != nil {
			return nil, err
		}
		vtype, err := readU32(r)
		if err != nil {
			return nil, err
		}
		want := wantFor(key)
		if want == wantSkip {
			if err := skipValue(r, vtype, 0); err != nil {
				return nil, fmt.Errorf("GGUF key %q: %w", key, err)
			}
			continue
		}
		m.present[key] = true
		switch want {
		case wantString:
			if vtype != 8 {
				return nil, fmt.Errorf("GGUF key %q: expected string, got type %d", key, vtype)
			}
			s, err := readGGUFString(r, maxGGUFString)
			if err != nil {
				return nil, fmt.Errorf("GGUF key %q: %w", key, err)
			}
			m.strs[key] = s
		case wantInt:
			v, err := readUintValue(r, vtype)
			if err != nil {
				return nil, fmt.Errorf("GGUF key %q: %w", key, err)
			}
			m.uints[key] = v
		case wantStringArray:
			if vtype != 9 {
				return nil, fmt.Errorf("GGUF key %q: expected array, got type %d", key, vtype)
			}
			elemType, err := readU32(r)
			if err != nil {
				return nil, fmt.Errorf("GGUF key %q: %w", key, err)
			}
			if elemType != 8 {
				return nil, fmt.Errorf("GGUF key %q: expected string array, got element type %d", key, elemType)
			}
			count, err := readU64(r)
			if err != nil {
				return nil, fmt.Errorf("GGUF key %q: %w", key, err)
			}
			if count > maxGGUFArray {
				return nil, fmt.Errorf("GGUF key %q: array length %d is out of range", key, count)
			}
			// Every element carries at least an 8-byte length prefix.
			if err := checkGGUFArrayFits(r, key, count, 8); err != nil {
				return nil, err
			}
			limit := uint64(maxGGUFString)
			if key == keyTokens || key == keyMerges {
				limit = 1 << 20
			}
			out := make([]string, count)
			for i := range out {
				s, err := readGGUFString(r, limit)
				if err != nil {
					return nil, fmt.Errorf("GGUF key %q[%d]: %w", key, i, err)
				}
				total += len(s)
				if total > maxGGUFTotal {
					return nil, fmt.Errorf("GGUF tokenizer metadata exceeds %d bytes", maxGGUFTotal)
				}
				out[i] = s
			}
			m.strArrays[key] = out
		case wantIntArray:
			if vtype != 9 {
				return nil, fmt.Errorf("GGUF key %q: expected array, got type %d", key, vtype)
			}
			elemType, err := readU32(r)
			if err != nil {
				return nil, fmt.Errorf("GGUF key %q: %w", key, err)
			}
			count, err := readU64(r)
			if err != nil {
				return nil, fmt.Errorf("GGUF key %q: %w", key, err)
			}
			if count > maxGGUFArray {
				return nil, fmt.Errorf("GGUF key %q: array length %d is out of range", key, count)
			}
			if err := checkGGUFArrayFits(r, key, count, ggufElemMinBytes(elemType)); err != nil {
				return nil, err
			}
			out := make([]int32, count)
			for i := range out {
				v, err := readInt32Value(r, elemType)
				if err != nil {
					return nil, fmt.Errorf("GGUF key %q[%d]: %w", key, i, err)
				}
				out[i] = v
			}
			m.intArrays[key] = out
		case wantFloatArray:
			if vtype != 9 {
				return nil, fmt.Errorf("GGUF key %q: expected array, got type %d", key, vtype)
			}
			elemType, err := readU32(r)
			if err != nil {
				return nil, fmt.Errorf("GGUF key %q: %w", key, err)
			}
			count, err := readU64(r)
			if err != nil {
				return nil, fmt.Errorf("GGUF key %q: %w", key, err)
			}
			if count > maxGGUFArray {
				return nil, fmt.Errorf("GGUF key %q: array length %d is out of range", key, count)
			}
			if elemType != 6 && elemType != 12 {
				return nil, fmt.Errorf("GGUF key %q: expected float array, got element type %d", key, elemType)
			}
			minElem := int64(4)
			if elemType == 12 {
				minElem = 8
			}
			if err := checkGGUFArrayFits(r, key, count, minElem); err != nil {
				return nil, err
			}
			out := make([]float32, count)
			for i := range out {
				switch elemType {
				case 6:
					v, err := readFloatValue(r, elemType)
					if err != nil {
						return nil, fmt.Errorf("GGUF key %q[%d]: %w", key, i, err)
					}
					out[i] = v
				case 12:
					b, err := readFixed(r, 8)
					if err != nil {
						return nil, fmt.Errorf("GGUF key %q[%d]: %w", key, i, err)
					}
					out[i] = float32(math.Float64frombits(binary.LittleEndian.Uint64(b)))
				default:
					return nil, fmt.Errorf("GGUF key %q: expected float array, got element type %d", key, elemType)
				}
			}
			m.floatArrays[key] = out
		}
	}
	return m, nil
}

// LoadGGUF reads a .gguf file's embedded tokenizer metadata without mapping or
// reading the weights.
func LoadGGUF(path string) (*Tokenizer, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadGGUF: %w", err)
	}
	defer f.Close()
	if st, err := f.Stat(); err != nil {
		return nil, fmt.Errorf("tokenizer.LoadGGUF: %w", err)
	} else if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("tokenizer.LoadGGUF: %s is not a regular file", path)
	}
	meta, err := readGGUFMeta(f)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadGGUF: %w", err)
	}
	t, err := fromGGUF(meta)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadGGUF %s: %w", path, err)
	}
	return t, nil
}

// LoadGGUFBytes loads the tokenizer from an in-memory GGUF header slice.
func LoadGGUFBytes(raw []byte) (*Tokenizer, error) {
	meta, err := readGGUFMeta(bytes.NewReader(raw))
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadGGUFBytes: %w", err)
	}
	t, err := fromGGUF(meta)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadGGUFBytes: %w", err)
	}
	return t, nil
}

func ggufTokenID(g *ggufMeta, key string, nTokens int) int {
	v, ok := g.uint(key)
	if !ok {
		return -1
	}
	id := int(v)
	if v > uint64(nTokens) || id < 0 || id >= nTokens {
		return -1
	}
	return id
}

func fromGGUF(g *ggufMeta) (*Tokenizer, error) {
	model := g.str(keyModel)
	if model == "" {
		return nil, fmt.Errorf("missing %s (not a GGUF with an embedded tokenizer)", keyModel)
	}
	if model == "gemma4" {
		model = "llama"
	}
	if model != "llama" && model != "gpt2" {
		return nil, fmt.Errorf("unsupported tokenizer model %q (have: llama [SPM byte-fallback], gpt2 [byte-level])", model)
	}
	tokens := g.strArrays[keyTokens]
	if len(tokens) == 0 {
		return nil, fmt.Errorf("%s is empty or missing", keyTokens)
	}
	if len(tokens)-1 > maxTokenID {
		return nil, fmt.Errorf("tokenizer: GGUF has %d tokens, above the supported maximum %d", len(tokens), maxTokenID+1)
	}
	t := &Tokenizer{
		vocab:     make(map[string]int32, len(tokens)),
		idToPiece: tokens,
		byteToVal: make(map[int32]byte, 256),
	}
	for i, tok := range tokens {
		if _, ok := t.vocab[tok]; !ok {
			t.vocab[tok] = int32(i)
		}
	}

	if g.present[keyMerges] {
		merges := g.strArrays[keyMerges]
		t.merges = newMergeTable(len(merges))
		for i, m := range merges {
			l, r, ok := strings.Cut(m, " ")
			if !ok {
				return nil, fmt.Errorf("%s[%d] %q has no space separator", keyMerges, i, m)
			}
			t.merges.add(t, l, r, int32(i))
		}
		if len(merges) == 0 {
			if scores := g.floatArrays[keyScores]; len(scores) == len(tokens) {
				t.scoreRank = buildScoreRank(scores)
			}
		}
	} else if scores := g.floatArrays[keyScores]; len(scores) == len(tokens) {
		// Some SPM exports omit the merges key entirely and rank by score.
		t.scoreRank = buildScoreRank(scores)
	}

	t.special = SpecialTokens{
		BOS:         ggufTokenID(g, keyBOS, len(tokens)),
		EOS:         ggufTokenID(g, keyEOS, len(tokens)),
		Pad:         ggufTokenID(g, keyPad, len(tokens)),
		Unk:         ggufTokenID(g, keyUnk, len(tokens)),
		StartOfTurn: -1,
		EndOfTurn:   -1,
	}
	t.resolveTurnMarkers()
	t.chatTemplate = g.str(keyChatTemplate)

	switch model {
	case "llama":
		setupGGUFSPM(t, g, tokens)
	case "gpt2":
		setupGGUFByteLevel(t, g)
	}

	t.added = newAddedTrie()
	t.addedRaw = newAddedTrie()
	types := g.intArrays[keyTokenType]
	if len(types) == len(tokens) {
		if t.scoreRank != nil {
			t.mergeable = make([]bool, len(tokens))
		}
		for i, ty := range types {
			switch ty {
			case ggufTokUnknown, ggufTokControl, ggufTokUserDefined:
				if err := t.added.add(tokens[i], int32(i)); err != nil {
					return nil, fmt.Errorf("tokenizer: token %d: %w", i, err)
				}
				if err := t.addedRaw.add(tokens[i], int32(i)); err != nil {
					return nil, fmt.Errorf("tokenizer: token %d: %w", i, err)
				}
				t.markAdded(i)
			}
			if t.mergeable != nil {
				t.mergeable[i] = ty == ggufTokNormal || ty == ggufTokUserDefined
			}
			if ty == ggufTokUserDefined {
				t.content.plain = append(t.content.plain, addedToken{raw: tokens[i], norm: tokens[i], id: int32(i)})
			}
		}
	} else {
		for _, id := range []int{t.special.BOS, t.special.EOS, t.special.Pad} {
			if id >= 0 && id < len(tokens) {
				if err := t.added.add(tokens[id], int32(id)); err != nil {
					return nil, fmt.Errorf("tokenizer: token %d: %w", id, err)
				}
				if err := t.addedRaw.add(tokens[id], int32(id)); err != nil {
					return nil, fmt.Errorf("tokenizer: token %d: %w", id, err)
				}
				t.markAdded(id)
			}
		}
	}
	setGGUFRstrip(t, g, tokens, types)
	return t, nil
}

func setupGGUFSPM(t *Tokenizer, g *ggufMeta, tokens []string) {
	t.mode = modeSPM
	t.preName = "llama"
	hasByte := false
	for b := range 256 {
		p := fmt.Sprintf("<0x%02X>", b)
		t.bytePiece[b] = p
		if id, ok := t.vocab[p]; ok {
			t.byteToVal[id] = byte(b)
			hasByte = true
		}
	}
	t.byteFallback = hasByte

	t.unkPiece, t.unkID = "<unk>", 0
	if unk := ggufTokenID(g, keyUnk, len(tokens)); unk >= 0 {
		t.unkID, t.unkPiece = int32(unk), tokens[unk]
	} else if id, ok := t.vocab["<unk>"]; ok {
		t.unkID = id
	}

	t.prependSpace = true
	if v, ok := g.uint(keyAddPrefixSpace); ok {
		t.prependSpace = v != 0
	}
	if t.prependSpace {
		t.stripLeadingSpace = 1
	}
}

func setupGGUFByteLevel(t *Tokenizer, g *ggufMeta) {
	t.mode = modeByteLevel
	t.byteEncoder, t.byteDecoder = buildByteLevelTables()
	pre := g.str(keyPre)
	t.preName = pre
	cfg, ok := preRegistry[pre]
	if !ok {
		t.preShape = shapeUnknown
		t.maxDigits = 1
		t.preDecline = fmt.Sprintf("GGUF tokenizer.ggml.pre=%q is not a supported pre-tokenizer; "+
			"falling back to the cl100k walker would change this model's token ids", pre)
		return
	}
	t.applyPreConfig(cfg)
}

func (t *Tokenizer) applyPreConfig(cfg preConfig) {
	t.preShape = cfg.shape
	t.maxDigits = cfg.maxDigits
	t.splitDigits = cfg.splitDigits
	t.normForm = cfg.normForm
	t.normOn = cfg.normOn
	t.ignoreMerges = cfg.ignoreMerges
	if cfg.seq != "" {
		splits, digits, ok := compileSequencePreset(cfg.seq)
		if !ok {
			t.preShape = shapeUnknown
			t.preDecline = fmt.Sprintf("GGUF tokenizer.ggml.pre=%q names a multi-stage pipeline this build cannot compile", cfg.name)
			return
		}
		t.seqSplits, t.seqDigits = splits, digits
	}
}

// setGGUFRstrip restores the AddedToken.rstrip flag GGUF does not carry for
// Phi-3 checkpoints, matching llama.cpp's name-based rule.
func setGGUFRstrip(t *Tokenizer, g *ggufMeta, tokens []string, types []int32) {
	name := strings.ToLower(g.str(keyGeneralName))
	if !strings.Contains(name, "phi-3") && !strings.Contains(name, "phi3") {
		return
	}
	for i, ty := range types {
		if i < len(tokens) && (ty == ggufTokUnknown || ty == ggufTokControl || ty == ggufTokUserDefined) {
			t.setRstrip(int32(i), true)
		}
	}
	for _, s := range []struct {
		piece string
		on    bool
	}{{"</s>", true}, {"<unk>", false}, {"<s>", false}, {"<|endoftext|>", false}} {
		if id, ok := t.vocab[s.piece]; ok {
			t.setRstrip(int32(id), s.on)
		}
	}
}
