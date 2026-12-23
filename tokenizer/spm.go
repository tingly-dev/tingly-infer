package tokenizer

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// SentencePiece ModelProto loading. ChatGLM and InternLM ship only a
// tokenizer.model protobuf (no tokenizer.json); this parses the small schema
// subset those models use and feeds it through the same SentencePiece
// byte-fallback pipeline as the tokenizer.json/GGUF paths.

const (
	spmPieceNormal      = 1
	spmPieceUnknown     = 2
	spmPieceControl     = 3
	spmPieceUserDefined = 4
	spmPieceUnused      = 5
	spmPieceByte        = 6

	spmModelUnigram = 1
	spmModelBPE     = 2
)

type spmPiece struct {
	piece string
	score float32
	typ   int
}

// spmSpec is the ModelProto subset this package reproduces. The normalizer
// booleans start at the protobuf defaults (all true) and are overridden by any
// field present in the message.
type spmSpec struct {
	pieces                 []spmPiece
	modelType              int
	normName               string
	hasCharsmap            bool
	addDummyPrefix         bool
	removeExtraWhitespaces bool
	escapeWhitespaces      bool
}

// protoReader is a bounded protocol-buffer wire reader for ModelProto.
type protoReader struct {
	b []byte
	i int
}

func (r *protoReader) more() bool { return r.i < len(r.b) }

func (r *protoReader) varint() (uint64, error) {
	var v uint64
	var s uint
	for {
		if r.i >= len(r.b) {
			return 0, errors.New("truncated varint")
		}
		c := r.b[r.i]
		r.i++
		if s >= 64 {
			return 0, errors.New("varint overflows uint64")
		}
		v |= uint64(c&0x7f) << s
		if c&0x80 == 0 {
			return v, nil
		}
		s += 7
	}
}

func (r *protoReader) view() ([]byte, error) {
	n, err := r.varint()
	if err != nil {
		return nil, err
	}
	if n > uint64(len(r.b)-r.i) {
		return nil, fmt.Errorf("length-delimited field of %d bytes exceeds the remaining %d", n, len(r.b)-r.i)
	}
	v := r.b[r.i : r.i+int(n)]
	r.i += int(n)
	return v, nil
}

func (r *protoReader) skip(wire int) error {
	switch wire {
	case 0:
		_, err := r.varint()
		return err
	case 1:
		if len(r.b)-r.i < 8 {
			return errors.New("truncated fixed64 field")
		}
		r.i += 8
	case 2:
		_, err := r.view()
		return err
	case 5:
		if len(r.b)-r.i < 4 {
			return errors.New("truncated fixed32 field")
		}
		r.i += 4
	default:
		return fmt.Errorf("unsupported protobuf wire type %d", wire)
	}
	return nil
}

func parseSPMPiece(raw []byte) (spmPiece, error) {
	p := spmPiece{typ: spmPieceNormal}
	r := &protoReader{b: raw}
	for r.more() {
		key, err := r.varint()
		if err != nil {
			return p, err
		}
		field, wire := int(key>>3), int(key&7)
		switch field {
		case 1: // piece
			v, err := r.view()
			if err != nil {
				return p, err
			}
			p.piece = string(v)
		case 2: // score, fixed32 float
			if wire != 5 || len(r.b)-r.i < 4 {
				return p, errors.New("malformed SentencePiece score")
			}
			p.score = math.Float32frombits(binary.LittleEndian.Uint32(r.b[r.i : r.i+4]))
			r.i += 4
		case 3: // type
			v, err := r.varint()
			if err != nil {
				return p, err
			}
			p.typ = int(v)
		default:
			if err := r.skip(wire); err != nil {
				return p, err
			}
		}
	}
	return p, nil
}

func parseSPM(raw []byte) (*spmSpec, error) {
	spec := &spmSpec{
		modelType:              spmModelUnigram,
		addDummyPrefix:         true,
		removeExtraWhitespaces: true,
		escapeWhitespaces:      true,
	}
	r := &protoReader{b: raw}
	for r.more() {
		key, err := r.varint()
		if err != nil {
			return nil, err
		}
		field, wire := int(key>>3), int(key&7)
		switch field {
		case 1: // repeated SentencePiece
			msg, err := r.view()
			if err != nil {
				return nil, err
			}
			// Bound the slice while parsing: a hostile file of empty piece
			// messages would otherwise allocate millions of entries before the
			// token-id check in fromSPM runs.
			if len(spec.pieces) > maxTokenID {
				return nil, errors.New("SentencePiece model has too many pieces")
			}
			p, err := parseSPMPiece(msg)
			if err != nil {
				return nil, err
			}
			spec.pieces = append(spec.pieces, p)
		case 2: // TrainerSpec.model_type
			msg, err := r.view()
			if err != nil {
				return nil, err
			}
			sub := &protoReader{b: msg}
			for sub.more() {
				k, err := sub.varint()
				if err != nil {
					return nil, err
				}
				f, w := int(k>>3), int(k&7)
				if f == 3 && w == 0 {
					v, err := sub.varint()
					if err != nil {
						return nil, err
					}
					spec.modelType = int(v)
					continue
				}
				if err := sub.skip(w); err != nil {
					return nil, err
				}
			}
		case 3: // NormalizerSpec
			msg, err := r.view()
			if err != nil {
				return nil, err
			}
			if err := parseSPMNormalizer(msg, spec); err != nil {
				return nil, err
			}
		default:
			if err := r.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	if len(spec.pieces) == 0 {
		return nil, errors.New("SentencePiece model has no pieces")
	}
	return spec, nil
}

func parseSPMNormalizer(raw []byte, spec *spmSpec) error {
	r := &protoReader{b: raw}
	for r.more() {
		key, err := r.varint()
		if err != nil {
			return err
		}
		field, wire := int(key>>3), int(key&7)
		switch field {
		case 1: // name
			v, err := r.view()
			if err != nil {
				return err
			}
			spec.normName = string(v)
		case 2: // precompiled_charsmap
			v, err := r.view()
			if err != nil {
				return err
			}
			// Any non-empty charsmap is rejected by fromSPM; remember only
			// that it was present instead of copying up to 256 MiB.
			if len(v) != 0 {
				spec.hasCharsmap = true
			}
		case 3, 4, 5: // add_dummy_prefix, remove_extra_whitespaces, escape_whitespaces
			v, err := r.varint()
			if err != nil {
				return err
			}
			on := v != 0
			switch field {
			case 3:
				spec.addDummyPrefix = on
			case 4:
				spec.removeExtraWhitespaces = on
			default:
				spec.escapeWhitespaces = on
			}
		default:
			if err := r.skip(wire); err != nil {
				return err
			}
		}
	}
	return nil
}

// LoadSentencePiece loads a SentencePiece tokenizer.model protobuf (path may be
// the file or a directory containing it) plus its sibling
// tokenizer_config.json.
func LoadSentencePiece(path string) (*Tokenizer, error) {
	modelPath, siblingDir := modelFilePath(path)
	raw, err := readFileBounded(modelPath, 256<<20)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadSentencePiece: %w", err)
	}
	spec, err := parseSPM(raw)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadSentencePiece %s: %w", modelPath, err)
	}
	return fromSPM(spec, siblingDir)
}

func fromSPM(spec *spmSpec, siblingDir string) (*Tokenizer, error) {
	switch {
	case spec.modelType != spmModelBPE:
		return nil, fmt.Errorf("tokenizer: unsupported SentencePiece model type %d (want BPE=%d)", spec.modelType, spmModelBPE)
	case spec.normName != "" && spec.normName != "identity":
		return nil, fmt.Errorf("tokenizer: SentencePiece normalizer %q is not supported (want identity)", spec.normName)
	case spec.hasCharsmap:
		return nil, errors.New("tokenizer: a SentencePiece precompiled_charsmap normalizer is not supported")
	case spec.removeExtraWhitespaces:
		return nil, errors.New("tokenizer: SentencePiece remove_extra_whitespaces is not supported")
	case !spec.escapeWhitespaces:
		return nil, errors.New("tokenizer: SentencePiece escape_whitespaces=false is not supported")
	}

	cfg := readTokenizerConfig(siblingDir)
	maxID := len(spec.pieces) - 1
	for _, a := range cfg.AddedTokens {
		if int(a.ID) > maxID {
			maxID = int(a.ID)
		}
	}
	if maxID > maxTokenID {
		return nil, errors.New("tokenizer: SentencePiece token id exceeds the supported maximum")
	}

	t := &Tokenizer{
		mode:          modeSPM,
		preName:       "sentencepiece",
		vocab:         make(map[string]int32, len(spec.pieces)),
		idToPiece:     make([]string, maxID+1),
		byteToVal:     make(map[int32]byte, 256),
		scoreRank:     make([]int32, len(spec.pieces)),
		spaceToMarker: true,
		prependSpace:  spec.addDummyPrefix,
	}
	if spec.addDummyPrefix {
		t.stripLeadingSpace = 1
	}
	scores := make([]float32, len(spec.pieces))
	mergeable := make([]bool, len(spec.pieces))
	normalPieces, userDefinedPieces := 0, 0
	for i, p := range spec.pieces {
		t.idToPiece[i] = p.piece
		if _, ok := t.vocab[p.piece]; !ok {
			t.vocab[p.piece] = int32(i)
		}
		scores[i] = p.score
		switch p.typ {
		case spmPieceNormal:
			normalPieces++
			mergeable[i] = true
		case spmPieceUserDefined:
			userDefinedPieces++
			mergeable[i] = true
		}
	}
	copy(t.scoreRank, buildScoreRank(scores))
	t.mergeable = mergeable
	// SentencePiece treats USER_DEFINED pieces as a prefix matcher. InternLM3
	// marks every non-special piece USER_DEFINED, which is equivalent to a
	// greedy longest match; a model that also has NORMAL pieces keeps the BPE
	// path (the user-defined ones are added tokens there).
	if normalPieces == 0 && userDefinedPieces > 0 {
		t.spmGreedy = true
		t.greedy = newAddedTrie()
		for i, p := range spec.pieces {
			if p.typ == spmPieceNormal || p.typ == spmPieceUserDefined {
				if err := t.greedy.add(p.piece, int32(i)); err != nil {
					return nil, fmt.Errorf("tokenizer: piece %d: %w", i, err)
				}
			}
		}
	}

	bytePieces := 0
	for b := range 256 {
		p := fmt.Sprintf("<0x%02X>", b)
		t.bytePiece[b] = p
		if id, ok := t.vocab[p]; ok {
			t.byteToVal[id] = byte(b)
			bytePieces++
		}
	}
	if bytePieces != 0 && bytePieces != 256 {
		return nil, fmt.Errorf("tokenizer: SentencePiece model has %d of 256 byte pieces", bytePieces)
	}
	t.byteFallback = bytePieces == 256

	t.unkID = -1
	for i, p := range spec.pieces {
		if p.typ == spmPieceUnknown {
			t.unkID, t.unkPiece = int32(i), p.piece
			break
		}
	}
	if t.unkID < 0 {
		if id, ok := t.vocab["<unk>"]; ok {
			t.unkID, t.unkPiece = id, "<unk>"
		} else {
			return nil, errors.New("tokenizer: SentencePiece model has no unknown piece")
		}
	}

	t.added = newAddedTrie()
	t.addedRaw = newAddedTrie()
	t.addedNorm = newAddedTrie()
	added := map[int32]bool{}
	for i, p := range spec.pieces {
		if p.typ != spmPieceControl && p.typ != spmPieceUnknown {
			continue
		}
		id := int32(i)
		if err := t.added.add(p.piece, id); err != nil {
			return nil, fmt.Errorf("tokenizer: piece %d: %w", i, err)
		}
		if err := t.addedRaw.add(p.piece, id); err != nil {
			return nil, fmt.Errorf("tokenizer: piece %d: %w", i, err)
		}
		t.markAdded(int(id))
		added[id] = true
	}
	for _, a := range cfg.AddedTokens {
		if a.SingleWord {
			return nil, fmt.Errorf("tokenizer: added token %q uses single_word, which is not supported", a.Content)
		}
		// The SentencePiece wrappers (ChatGLM, InternLM) split their added
		// tokens out of the raw text before encoding, regardless of the
		// AddedToken.normalized flag, so match them raw here too.
		if !added[a.ID] {
			if err := t.added.add(a.Content, a.ID); err != nil {
				return nil, fmt.Errorf("tokenizer: added token %q: %w", a.Content, err)
			}
			if err := t.addedRaw.add(a.Content, a.ID); err != nil {
				return nil, fmt.Errorf("tokenizer: added token %q: %w", a.Content, err)
			}
			added[a.ID] = true
		}
		t.idToPiece[a.ID] = a.Content
		t.vocab[a.Content] = a.ID
		t.markAdded(int(a.ID))
		if !a.Special {
			t.content.plain = append(t.content.plain, addedToken{raw: a.Content, norm: a.Content, id: a.ID})
		}
		if a.RStrip {
			t.setRstrip(a.ID, true)
		}
		if a.LStrip {
			t.setLstrip(a.ID, true)
		}
	}

	lookup := func(piece string) int {
		if id, ok := t.vocab[piece]; ok {
			return int(id)
		}
		return -1
	}
	t.special = SpecialTokens{BOS: -1, EOS: -1, Pad: -1, Unk: int(t.unkID), StartOfTurn: -1, EndOfTurn: -1}
	for _, p := range []string{cfg.BosToken, "<s>"} {
		if id := lookup(p); id >= 0 {
			t.special.BOS = id
			break
		}
	}
	for _, p := range []string{cfg.EosToken, "</s>"} {
		if id := lookup(p); id >= 0 {
			t.special.EOS = id
			break
		}
	}
	for _, p := range []string{cfg.PadToken, "</s>"} {
		if id := lookup(p); id >= 0 {
			t.special.Pad = id
			break
		}
	}
	if cfg.UnkToken != "" {
		if id := lookup(cfg.UnkToken); id >= 0 {
			t.special.Unk = id
		}
	}
	t.resolveTurnMarkers()
	t.chatTemplate = cfg.ChatTemplate
	return t, nil
}
