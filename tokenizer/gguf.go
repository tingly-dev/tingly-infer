package tokenizer

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"os"
	"reflect"
	"strings"

	"github.com/tingly-dev/tingly-infer/gguf"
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
	maxGGUFString = 16 << 20
	maxGGUFArray  = 1 << 22
	maxGGUFTotal  = 512 << 20
)

// readGGUFMeta reads the tokenizer keys of a GGUF metadata section from r
// (size bytes in total, at most limit read) through the shared gguf reader;
// other values are skipped without being decoded, and the tensor table is
// not read. The array caps apply after decoding; limit bounds allocation.
func readGGUFMeta(r io.Reader, size, limit int64) (*ggufMeta, error) {
	g, err := gguf.Read(r, size, gguf.Options{
		Limit:        limit,
		MetadataOnly: true,
		Keep:         func(k string) bool { return wantFor(k) != wantSkip },
	})
	if err != nil {
		return nil, err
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
	// File order keeps the first reported error stable.
	for _, key := range g.Keys {
		v, kept := g.Metadata[key]
		if !kept {
			continue
		}
		m.present[key] = true
		switch wantFor(key) {
		case wantString:
			s, ok := v.(string)
			if !ok {
				return nil, fmt.Errorf("GGUF key %q: expected string, got %T", key, v)
			}
			if len(s) > maxGGUFString {
				return nil, fmt.Errorf("GGUF key %q: string length %d exceeds %d", key, len(s), maxGGUFString)
			}
			m.strs[key] = s
		case wantInt:
			u, ok := intBits(v)
			if !ok {
				return nil, fmt.Errorf("GGUF key %q: expected an integer, got %T", key, v)
			}
			m.uints[key] = u
		case wantStringArray:
			arr, ok := v.([]string)
			if !ok {
				return nil, fmt.Errorf("GGUF key %q: expected string array, got %T", key, v)
			}
			if len(arr) > maxGGUFArray {
				return nil, fmt.Errorf("GGUF key %q: array length %d is out of range", key, len(arr))
			}
			limit := maxGGUFString
			if key == keyTokens || key == keyMerges {
				limit = 1 << 20
			}
			for i, s := range arr {
				if len(s) > limit {
					return nil, fmt.Errorf("GGUF key %q[%d]: string length %d exceeds %d", key, i, len(s), limit)
				}
				total += len(s)
				if total > maxGGUFTotal {
					return nil, fmt.Errorf("GGUF tokenizer metadata exceeds %d bytes", maxGGUFTotal)
				}
			}
			m.strArrays[key] = arr
		case wantIntArray:
			if x, ok := v.([]int32); ok {
				if len(x) > maxGGUFArray {
					return nil, fmt.Errorf("GGUF key %q: array length %d is out of range", key, len(x))
				}
				m.intArrays[key] = x
				continue
			}
			rv := reflect.ValueOf(v)
			if rv.Kind() != reflect.Slice {
				return nil, fmt.Errorf("GGUF key %q: expected integer array, got %T", key, v)
			}
			if rv.Len() > maxGGUFArray {
				return nil, fmt.Errorf("GGUF key %q: array length %d is out of range", key, rv.Len())
			}
			out := make([]int32, rv.Len())
			for i := range out {
				u, ok := intBits(rv.Index(i).Interface())
				if !ok {
					return nil, fmt.Errorf("GGUF key %q: expected integer array, got %T", key, v)
				}
				if n := int64(u); n < math.MinInt32 || n > math.MaxInt32 {
					return nil, fmt.Errorf("GGUF key %q[%d]: GGUF integer %d is outside int32 range", key, i, n)
				}
				out[i] = int32(int64(u))
			}
			m.intArrays[key] = out
		case wantFloatArray:
			var out []float32
			switch x := v.(type) {
			case []float32:
				out = x
			case []float64:
				out = make([]float32, len(x))
				for i, f := range x {
					out[i] = float32(f)
				}
			default:
				return nil, fmt.Errorf("GGUF key %q: expected float array, got %T", key, v)
			}
			if len(out) > maxGGUFArray {
				return nil, fmt.Errorf("GGUF key %q: array length %d is out of range", key, len(out))
			}
			m.floatArrays[key] = out
		}
	}
	return m, nil
}

// intBits reads an integer or bool scalar as uint64; signed values keep
// their two's-complement bits.
func intBits(v any) (uint64, bool) {
	switch x := v.(type) {
	case bool:
		if x {
			return 1, true
		}
		return 0, true
	case uint8:
		return uint64(x), true
	case uint16:
		return uint64(x), true
	case uint32:
		return uint64(x), true
	case uint64:
		return x, true
	case int8:
		return uint64(int64(x)), true
	case int16:
		return uint64(int64(x)), true
	case int32:
		return uint64(int64(x)), true
	case int64:
		return uint64(x), true
	}
	return 0, false
}

// LoadGGUF reads a .gguf file's embedded tokenizer metadata without mapping or
// reading the weights.
func LoadGGUF(path string) (*Tokenizer, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadGGUF: %w", err)
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadGGUF: %w", err)
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("tokenizer.LoadGGUF: %s is not a regular file", path)
	}
	meta, err := readGGUFMeta(f, st.Size(), maxGGUFTotal)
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
	meta, err := readGGUFMeta(bytes.NewReader(raw), int64(len(raw)), int64(len(raw)))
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
